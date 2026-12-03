# -*- coding: utf-8 -*-
"""
tests/unit/test_v2_match_table_and_ten_states.py - Wave 2 专项验收测试套件

完整覆盖：
1. v2 GLOBAL_MATCH_STATE (Copy-on-Write 快照不可变性、O(1) Bitmask 位运算、无 star 字段、
   trailblaze_power、match_bosses/current_boss、enemy_affixes 预留、selected_chimeras 钩子、
   MatchSessionStore 异步脏写落盘 + flush() + restore_to_runtime() 恢复闭环、arbiter 全链路同步)
2. 视觉装备与星徽全动态同步 (slot_front + slot_bench 下方 slot_item 几何归属、无遮挡帧实时拆装/
   换装/卖卡更新 equipped_items/bag_items/bag_emblems/equipped_emblems 与 DynamicSynergyEngine、
   商店遮挡帧冻结保留、get_effective_role_bonds 与 DynamicSynergyEngine 双向一致)
3. 10 大状态节点精准行为：
   1) LOBBY 全链路清表与精简开局词
   2) BOSS_PREVIEW 识别 334x783 (bossck / ~2.34) 三首领卡、匹配 bwiki_bosses.json 写入 match_bosses 并推进
   3) ENV_SELECT 无隐藏 T0 加分、达标/心愿单不盲刷
   4) STRATEGY_SELECT 按列锁高刷低 + InvestmentSpecialHandler 负向防踩坑扣分
   5) PROTAGONIST_SELECT 0..2 刷新键识别 + satisfactory 不被场下角色骗停刷 + 第2高角色拖拽
   6) SUPPLY 星徽/神装停刷保护 + 背包散件直合高优装备加分 + 去高费偏置
   7) ENCOUNTER 绝不刷新、稳选低难度
   8) SHOP_DECISION 买空 0 卡仍留店 + >=3 解锁追三星 + 不买阿哈小道具
   9) COMBAT Tier 5.0 保护场上对子/高分/心愿单且未满席仅跨 10G 利息卖杂牌 + Tier 5.5 gold>=3 免费开店
  10) SETTLEMENT 单小局战败/「完美通关」不清表、0 血遥测保留
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import MappingProxyType
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.dynamic_synergy_engine import DynamicSynergyEngine
from core.decision.equipment_engine import EquipmentManager
from core.decision.placement_engine import PlacementManager
from core.decision.rules.supply_rules import SupplyRules
from core.decision.rules.synergy_and_role_rules import get_effective_role_bonds
from core.infra.action import ActionExecutor
from core.season.fuzzy_matcher import ProtagonistHaloMatcher
from core.season.manager import get_season_manager
from core.season.repository import get_data_repository
from core.state_machine import MultiModalScorer, StateID
from core.state_machine._scorer.types import is_boss_preview_card
from core.state_machine.arbiter import build_currency_war_state_machine
from core.state_machine.base import BaseStateNode
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import (
    GLOBAL_MATCH_STATE,
    MatchRuntimeState,
    UnitSlotRecord,
)
from core.state_machine.nodes import (
    BossPreviewStateNode,
    CombatStateNode,
    DecisionMakeNode,
    EncounterStateNode,
    EnvSelectStateNode,
    LobbyStateNode,
    ProtagonistSelectStateNode,
    SettlementStateNode,
    SpecialMultiSelectStateNode,
    StrategySelectStateNode,
    SupplyStateNode,
)
from core.state_machine.nodes.modals.base import SpecialModalContext
from core.state_machine.nodes.special_multi_select_node import find_modal_confirm_button
from core.state_machine.nodes.modals.chimera_garden import ChimeraGardenHandler
from core.state_machine.nodes.shared_helpers import _reset_three_card_refresh_state
from core.state_machine.session_store import MatchSessionStore
from core.telemetry.combat_analytics import CombatTelemetryCollector


def _make_role_matcher_det(class_name: str, box: list[int], role_name: str, **extra) -> dict:
    cx = int((box[0] + box[2]) / 2)
    cy = int((box[1] + box[3]) / 2)
    det = {
        "class_name": class_name,
        "box": box,
        "center": (cx, cy),
        "confidence": 0.95,
        "is_empty": False,
        "match": {"canonical_name": role_name, "friendly_name": role_name, "similarity": 0.95},
    }
    det.update(extra)
    return det


def _make_item_det(box: list[int], item_name: str, **extra) -> dict:
    cx = int((box[0] + box[2]) / 2)
    cy = int((box[1] + box[3]) / 2)
    det = {
        "class_name": "slot_item",
        "box": box,
        "center": (cx, cy),
        "confidence": 0.92,
        "is_empty": False,
        "match": {"canonical_name": item_name, "friendly_name": item_name, "similarity": 0.92},
    }
    det.update(extra)
    return det


class TestV2MatchTableAndSessionStore(unittest.TestCase):
    """验证 v2 GLOBAL_MATCH_STATE 双轨存储、Bitmask、新字段与 MatchSessionStore 闭环"""

    def setUp(self) -> None:
        GLOBAL_MATCH_STATE.reset_for_new_match("test_v2_setup")
        _reset_three_card_refresh_state()

    def tearDown(self) -> None:
        GLOBAL_MATCH_STATE.reset_for_new_match("test_v2_teardown")
        _reset_three_card_refresh_state()

    def test_cow_immutability_bitmask_no_star_and_v2_fields(self) -> None:
        # UnitSlotRecord 不含 star 字段
        self.assertNotIn("star", UnitSlotRecord.__dataclass_fields__)
        u = UnitSlotRecord(slot_id=0, role_name="停云", row="前排", equipments=("追击星徽", None, None), emblems=("追击星徽",))
        self.assertFalse(hasattr(u, "star"))
        self.assertNotIn("star", u.to_dict())

        ms = MatchRuntimeState()
        snap0 = ms.snapshot()
        # CoW 不可变性
        with self.assertRaises((FrozenInstanceError, TypeError, AttributeError)):
            snap0.hp = 50  # type: ignore[misc]
        self.assertIsInstance(snap0.active_synergies, MappingProxyType)
        with self.assertRaises(TypeError):
            snap0.active_synergies["追击"] = 99  # type: ignore[index]

        # 相同值未改变时不递增 version、不更换快照实例
        self.assertTrue(ms.update_hp(88))
        snap1 = ms.snapshot()
        self.assertFalse(ms.update_hp(88))
        self.assertIs(ms.snapshot(), snap1)

        # slot_special_shop 提取 trailblaze_power
        ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_special_shop", "box": [120, 80, 220, 130], "ocr_text": "开拓力 6"},
                {"class_name": "num_stage", "box": [800, 20, 920, 60], "ocr_text": "1-4"},
            ]
        )
        self.assertTrue(ms.update_from_perception(ctx))
        self.assertEqual(ms.trailblaze_power, 6)
        self.assertEqual(ms.stage, "1-4")

        # match_bosses & current_boss 随 1-x / 2-x / 3-x 自动映射
        self.assertTrue(ms.set_match_bosses(["可可利亚", "杰帕德", "史瓦罗"]))
        self.assertEqual(ms.current_boss, "可可利亚")
        ms.update_stage("2-2")
        self.assertEqual(ms.current_boss, "杰帕德")
        ms.update_stage("3-7")
        self.assertEqual(ms.current_boss, "史瓦罗")

        # enemy_affixes 预留字段 + selected_chimeras 钩子
        self.assertTrue(ms.set_enemy_affixes(["狂暴", "强袭"]))
        self.assertEqual(ms.enemy_affixes, ("狂暴", "强袭"))
        self.assertTrue(ms.add_selected_chimera("赤红奇美拉"))
        self.assertEqual(ms.selected_chimeras, ("赤红奇美拉",))

        # O(1) Bitmask 查询
        ms.add_investment_strategy("利息上调")
        ms.sync_active_synergies({"追击": 4, "奇兽花园": 2})
        ms.sync_field_characters(
            [FieldSlotState(slot_id=0, role_name="停云", is_occupied=True, equipped_items=["追击星徽"])]
        )
        ms.sync_bag_items(["击破星徽", "拳套"])
        snap2 = ms.snapshot()
        self.assertTrue(snap2.has_strategy("利息上调"))
        self.assertTrue(snap2.has_synergy("追击"))
        self.assertFalse(snap2.has_synergy("能量"))
        self.assertTrue(snap2.has_emblem("追击星徽", equipped_only=True))
        self.assertTrue(snap2.has_emblem("击破星徽", equipped_only=False))
        self.assertFalse(snap2.has_emblem("击破星徽", equipped_only=True))
        self.assertTrue(snap2.has_field_role("停云"))
        self.assertNotEqual(snap2.intersect_synergy_mask(["追击", "能量"]), 0)
        self.assertEqual(snap2.intersect_synergy_mask(["能量", "召唤"]), 0)

    def test_session_store_async_dirty_write_flush_and_restore_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = MatchSessionStore(session_dir=tmpdir)
            try:
                store.start_new_match(assigned_partner="三月兔", season_id="season_2")
                GLOBAL_MATCH_STATE.update_hp(77)
                GLOBAL_MATCH_STATE.update_stage("2-3")
                GLOBAL_MATCH_STATE.update_trailblaze_power(9)
                GLOBAL_MATCH_STATE.set_match_bosses(["可可利亚", "杰帕德", "史瓦罗"])
                GLOBAL_MATCH_STATE.add_investment_environment("进化算法")
                GLOBAL_MATCH_STATE.add_investment_strategy("利息上调")
                GLOBAL_MATCH_STATE.set_main_bond("奇兽花园")
                GLOBAL_MATCH_STATE.set_secondary_bonds(["追击"])
                GLOBAL_MATCH_STATE.add_selected_chimera("测试奇美拉")
                GLOBAL_MATCH_STATE.sync_field_characters(
                    [FieldSlotState(slot_id=0, role_name="阿格莱雅", is_occupied=True, equipped_items=["追击星徽"])]
                )
                GLOBAL_MATCH_STATE.sync_bag_items(["击破星徽", "拳套"])

                # 异步脏写同步 -> 同步 flush() -> 新实例恢复闭环
                store.sync_from_match_state(GLOBAL_MATCH_STATE)
                store.flush()
                self.assertTrue(store.state_file.exists())
            finally:
                store.close()

            GLOBAL_MATCH_STATE.reset_for_new_match("sim_reboot")
            self.assertIsNone(GLOBAL_MATCH_STATE.trailblaze_power)
            self.assertEqual(GLOBAL_MATCH_STATE.match_bosses, (None, None, None))

            store2 = MatchSessionStore(session_dir=tmpdir)
            try:
                bl2 = BoardLedger()
                pe2 = CurrencyWarPolicyEngine()
                self.assertTrue(store2.restore_to_runtime(board_ledger=bl2, policy_engine=pe2))
                self.assertEqual(GLOBAL_MATCH_STATE.hp, 77)
                self.assertEqual(GLOBAL_MATCH_STATE.stage, "2-3")
                self.assertEqual(GLOBAL_MATCH_STATE.trailblaze_power, 9)
                self.assertEqual(GLOBAL_MATCH_STATE.current_boss, "杰帕德")
                self.assertEqual(GLOBAL_MATCH_STATE.selected_chimeras, ("测试奇美拉",))
                self.assertEqual(GLOBAL_MATCH_STATE.main_bond, "奇兽花园")
                self.assertEqual(GLOBAL_MATCH_STATE.secondary_bonds, ("追击",))
                self.assertEqual(pe2.main_bond, "奇兽花园")
                self.assertEqual(pe2.secondary_bonds, ["追击"])
                self.assertTrue(GLOBAL_MATCH_STATE.has_emblem("追击星徽", equipped_only=True))
                self.assertTrue(GLOBAL_MATCH_STATE.has_emblem("击破星徽", equipped_only=False))
            finally:
                store2.close()

    def test_chimera_garden_selected_chimeras_hook(self) -> None:
        handler = ChimeraGardenHandler()
        node = SpecialMultiSelectStateNode(policy_engine=CurrencyWarPolicyEngine(), board_ledger=BoardLedger())
        ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "box": [300, 300, 500, 600], "center": (400, 450), "ocr_text": "星焰奇美拉"},
                {"class_name": "slot_shop", "box": [700, 300, 900, 600], "center": (800, 450), "ocr_text": "霜翼奇美拉"},
                {"class_name": "btn_battle", "box": [850, 820, 1050, 890], "center": (950, 855), "ocr_text": "确认选择"},
            ]
        )
        mctx = SpecialModalContext(
            node=node,
            ctx=ctx,
            shop_cards=ctx.detections[:2],
            cards_with_ocr=[
                (ctx.detections[0], "星焰奇美拉"),
                (ctx.detections[1], "霜翼奇美拉"),
            ],
            all_card_text="星焰奇美拉 霜翼奇美拉",
            full_ocr_text="奇美拉花园",
            modal_confirm_btn=ctx.detections[2],
            chimera_cfg={
                "by_name": {
                    "星焰奇美拉": {"weight": 95.0, "aliases": []},
                    "霜翼奇美拉": {"weight": 60.0, "aliases": []},
                    "TODO_占位": {"weight": 999.0, "aliases": []},
                }
            },
            ui_keywords=get_data_repository().get_ui_keywords("special_multi_select"),
        )
        matched = handler.match(mctx)
        self.assertIsNotNone(matched)
        res = handler.execute(mctx, matched, ActionExecutor(dry_run=True))
        self.assertTrue(res.success)
        self.assertIn("星焰奇美拉", GLOBAL_MATCH_STATE.selected_chimeras)

    def test_arbiter_and_ledger_cross_module_full_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = MatchSessionStore(session_dir=tmpdir)
            try:
                pe = CurrencyWarPolicyEngine()
                bl = BoardLedger(policy_engine=pe)
                em = EquipmentManager(policy_engine=pe)
                sm = build_currency_war_state_machine(
                    dry_run=True,
                    policy_engine=pe,
                    board_ledger=bl,
                    equipment_mgr=em,
                    session_store=store,
                )
                # 确认 BoardLedger 与 EquipmentManager 已自动互绑
                self.assertIs(bl.equipment_mgr, em)

                # 构造战斗整备帧 + slot_special_shop 开拓力 + 场上角色带星徽
                dets = [
                    {"class_name": "btn_battle", "box": [1650, 920, 1850, 1000], "center": (1750, 960), "ocr_text": "敌方行动中"},
                    {"class_name": "num_gold", "box": [800, 950, 880, 990], "center": (840, 970), "extracted_value": 30},
                    {"class_name": "num_pop", "box": [700, 950, 780, 990], "center": (740, 970), "extracted_value": 2},
                    {"class_name": "slot_special_shop", "box": [100, 80, 200, 130], "ocr_text": "开拓力 12"},
                    _make_role_matcher_det("slot_front", [400, 420, 500, 520], "阿格莱雅"),
                    _make_role_matcher_det("slot_front", [600, 420, 700, 520], "不死途"),
                    _make_role_matcher_det("slot_front", [800, 420, 900, 520], "托帕&账账"),
                    _make_item_det([430, 525, 470, 565], "追击星徽"),
                ]
                for i in range(4):
                    dets.append({
                        "class_name": "slot_bench",
                        "box": [200 + i * 120, 800, 300 + i * 120, 900],
                        "center": (250 + i * 120, 850),
                        "is_empty": True,
                    })

                ctx = PerceptionContext(
                    detections=dets,
                    extra_info={"gold": 30, "current_pop": 3, "max_pop": 5},
                    resolution=(1920, 1080),
                )
                res = sm.step(ctx, ActionExecutor(dry_run=True))
                self.assertTrue(res.success)

                self.assertEqual(GLOBAL_MATCH_STATE.trailblaze_power, 12)
                self.assertTrue(GLOBAL_MATCH_STATE.main_bond)
                self.assertEqual(GLOBAL_MATCH_STATE.main_bond, pe.main_bond)
                self.assertTrue(GLOBAL_MATCH_STATE.has_emblem("追击星徽", equipped_only=True))
                self.assertIn("追击", GLOBAL_MATCH_STATE.active_synergies)
                self.assertTrue(GLOBAL_MATCH_STATE.has_synergy("追击"))
                store.flush()
                persisted = store.state
                self.assertEqual(persisted["trailblaze_power"], 12)
                self.assertEqual(persisted["main_bond"], pe.main_bond)
                self.assertIn("追击星徽", persisted["equipped_emblems"])
            finally:
                store.close()


class TestVisualEquipmentAndEmblemSync(unittest.TestCase):
    """验证 slot_front + slot_bench 装备/星徽视觉全动态同步与 DynamicSynergyEngine 双向一致"""

    def setUp(self) -> None:
        GLOBAL_MATCH_STATE.reset_for_new_match("test_eq_sync_setup")

    def tearDown(self) -> None:
        GLOBAL_MATCH_STATE.reset_for_new_match("test_eq_sync_teardown")

    def test_front_and_bench_real_time_equip_detach_sell_and_shop_freeze(self) -> None:
        pe = CurrencyWarPolicyEngine()
        em = EquipmentManager(policy_engine=pe)
        bl = BoardLedger(policy_engine=pe, equipment_mgr=em)
        static_bonds, static_champs = get_season_manager().get_static_synergy_dataset()
        syn_engine = DynamicSynergyEngine(static_bonds=static_bonds, static_champions=static_champs)

        # Frame 1: 无遮挡帧，场上「克拉拉」装备「追击星徽」，备战席「阿格莱雅」装备「拳套」，右侧背包「击破星徽」
        dets_f1 = [
            _make_role_matcher_det("slot_front", [400, 420, 500, 520], "克拉拉"),
            _make_item_det([430, 525, 470, 565], "追击星徽"),
            _make_role_matcher_det("slot_bench", [300, 760, 400, 860], "阿格莱雅"),
            _make_item_det([335, 868, 375, 908], "拳套"),
            _make_item_det([1650, 500, 1710, 560], "击破星徽"),
        ]
        ctx1 = PerceptionContext(detections=dets_f1, resolution=(1920, 1080))
        bl.sync_from_perception(ctx1)

        self.assertEqual(bl.field_slots[0].equipped_items, ["追击星徽"])
        self.assertEqual(bl.bench_slots[0].equipped_items, ["拳套"])
        self.assertIn("追击星徽", GLOBAL_MATCH_STATE.equipped_emblems)
        self.assertEqual(GLOBAL_MATCH_STATE.bag_emblems, ("击破星徽",))
        self.assertEqual(GLOBAL_MATCH_STATE.bench_units[0].equipments, ("拳套", None, None))

        # DynamicSynergyEngine 自动映射星徽，且与 get_effective_role_bonds 双向一致
        syns1 = syn_engine.evaluate_board(list(bl.field_slots))
        self.assertIn("克拉拉", syns1["追击"].emblem_holders)
        self.assertGreaterEqual(syns1["追击"].total_effective_count, 1)
        eff_bonds1 = get_effective_role_bonds("克拉拉", base_bonds=pe.get_character_bonds("克拉拉"))
        self.assertIn("追击", eff_bonds1)

        # Frame 2: 商店展开遮挡帧 (slot_shop >= 3) -> 冻结保留旧装备
        dets_shop = dets_f1[:1] + [
            {"class_name": "slot_shop", "box": [200 + i * 220, 220, 380 + i * 220, 420], "center": (290 + i * 220, 320)}
            for i in range(4)
        ]
        ctx_shop = PerceptionContext(detections=dets_shop, resolution=(1920, 1080))
        bl.sync_from_perception(ctx_shop)
        self.assertEqual(bl.field_slots[0].equipped_items, ["追击星徽"])

        # Frame 3: 无遮挡帧拆装星徽（追击星徽从克拉拉脚下移回右侧背包）-> 立即清空克拉拉星徽并归还背包
        dets_f3 = [
            _make_role_matcher_det("slot_front", [400, 420, 500, 520], "克拉拉"),
            _make_role_matcher_det("slot_bench", [300, 760, 400, 860], "阿格莱雅"),
            _make_item_det([1650, 500, 1710, 560], "追击星徽"),
            _make_item_det([1650, 580, 1710, 640], "击破星徽"),
        ]
        ctx3 = PerceptionContext(detections=dets_f3, resolution=(1920, 1080))
        bl.sync_from_perception(ctx3)

        self.assertEqual(bl.field_slots[0].equipped_items, [])
        self.assertEqual(bl.bench_slots[0].equipped_items, [])
        self.assertEqual(GLOBAL_MATCH_STATE.equipped_emblems, {})
        self.assertEqual(set(GLOBAL_MATCH_STATE.bag_emblems), {"追击星徽", "击破星徽"})
        self.assertEqual(em.get_hero_equipped_items(bl.field_slots[0]), [])

        syns3 = syn_engine.evaluate_board(list(bl.field_slots))
        self.assertEqual(syns3["追击"].emblem_holders, [])
        eff_bonds3 = get_effective_role_bonds("克拉拉", base_bonds=pe.get_character_bonds("克拉拉"))
        self.assertNotIn("追击", eff_bonds3)


class TestTenStatesV2Behavior(unittest.TestCase):
    """完整覆盖 10 大状态节点的专项验收"""

    def setUp(self) -> None:
        GLOBAL_MATCH_STATE.reset_for_new_match("test_10_states_setup")
        _reset_three_card_refresh_state()

    def tearDown(self) -> None:
        GLOBAL_MATCH_STATE.reset_for_new_match("test_10_states_teardown")
        _reset_three_card_refresh_state()

    def test_01_lobby_decoupled_inheritance_keywords_and_full_reset(self) -> None:
        self.assertFalse(issubclass(LobbyStateNode, CombatStateNode))
        self.assertTrue(issubclass(LobbyStateNode, BaseStateNode))

        # 精简开局词：非实机「准备就绪」「开始匹配」不得触发 LOBBY
        removed_ctx = PerceptionContext(
            detections=[{"class_name": "btn_battle", "box": [800, 800, 1000, 900], "center": (900, 850), "ocr_text": "准备就绪"}]
        )
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.LOBBY, removed_ctx)), 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            store = MatchSessionStore(session_dir=tmpdir)
            try:
                pe = CurrencyWarPolicyEngine()
                bl = BoardLedger(policy_engine=pe)
                em = EquipmentManager(policy_engine=pe)
                sm = build_currency_war_state_machine(
                    dry_run=True,
                    policy_engine=pe,
                    board_ledger=bl,
                    equipment_mgr=em,
                    session_store=store,
                )
                # 注入脏状态
                GLOBAL_MATCH_STATE.set_partner("绯绯狐", "feifeihu_1", "绯绯狐1号")
                GLOBAL_MATCH_STATE.set_match_bosses(["可可利亚", "杰帕德", "史瓦罗"])
                pe.main_bond = "奇兽花园"
                pe.secondary_bonds = ["追击"]
                bl.round_num = 9
                bl.record_temporary_bond("丹恒·饮月", "追击")
                sm.synergy_engine.set_empowered_synergy_roles({"追击": {"丹恒·饮月"}})
                sup_node = sm.get_state(StateID.SUPPLY)
                sup_node.has_refreshed = True
                sm.refresh_tracker["in_strat_flow"] = True
                em._tracker.hero_equipped_items_by_role["克拉拉"] = ["拳套"]
                old_mid = GLOBAL_MATCH_STATE.match_id

                # 多 btn_battle，第二个才命中「开始博弈」
                lobby_ctx = PerceptionContext(
                    detections=[
                        {"class_name": "btn_battle", "box": [100, 800, 300, 880], "center": (200, 840), "ocr_text": "图鉴"},
                        {"class_name": "btn_battle", "box": [1500, 900, 1800, 980], "center": (1650, 940), "ocr_text": "开始博弈"},
                    ]
                )
                res = sm.step(lobby_ctx, ActionExecutor(dry_run=True))
                self.assertTrue(res.success)
                self.assertEqual(res.action_type, "lobby_ready")
                self.assertEqual(sm.current_state, StateID.LOBBY)
                self.assertNotEqual(GLOBAL_MATCH_STATE.match_id, old_mid)
                self.assertIsNone(GLOBAL_MATCH_STATE.partner)
                self.assertEqual(GLOBAL_MATCH_STATE.match_bosses, (None, None, None))
                self.assertEqual(pe.main_bond, "")
                self.assertEqual(pe.secondary_bonds, [])
                self.assertEqual(bl.round_num, 1)
                self.assertEqual(bl.empowered_synergy_roles, {})
                self.assertFalse(sup_node.has_refreshed)
                self.assertFalse(sm.refresh_tracker["in_strat_flow"])
                self.assertEqual(em._tracker.hero_equipped_items_by_role, {})
                store.flush()
                self.assertEqual(store.state["match_id"], GLOBAL_MATCH_STATE.match_id)
            finally:
                store.close()

    def test_02_boss_preview_card_detection_bwiki_match_and_partner_safety(self) -> None:
        # 334x783 (高宽比 ~2.34) 模板卡框判定
        boss_det = {"class_name": "slot_shop", "box": [200, 120, 534, 903], "center": (367, 511), "ocr_text": "凛冬经贸联合体 可可利亚"}
        self.assertTrue(is_boss_preview_card(boss_det, 1920, 1080))
        normal_shop = {"class_name": "slot_shop", "box": [200, 300, 420, 560], "center": (310, 430)}
        self.assertFalse(is_boss_preview_card(normal_shop, 1920, 1080))

        boss_ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "box": [200, 120, 534, 903], "center": (367, 511), "ocr_text": "可可利亚"},
                {"class_name": "slot_shop", "box": [700, 120, 1034, 903], "center": (867, 511), "ocr_text": "铁盾安保集团"},
                {"class_name": "slot_shop", "box": [1200, 120, 1534, 903], "center": (1367, 511), "ocr_text": "「星核猎手」萨姆"},
                {"class_name": "btn_battle", "box": [860, 920, 1060, 990], "center": (960, 955), "ocr_text": "继续"},
            ],
            resolution=(1920, 1080),
        )
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.BOSS_PREVIEW, boss_ctx)), 0.98)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.ENV_SELECT, boss_ctx)), 0.0)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.SETTLEMENT, boss_ctx)), 0.0)

        # 进行中局：绝不误清已选伙伴
        GLOBAL_MATCH_STATE.set_partner("三月兔", "sanyuetu_1", "三月兔1号")
        sm = build_currency_war_state_machine(dry_run=True)
        res = sm.step(boss_ctx, ActionExecutor(dry_run=True))
        self.assertTrue(res.success)
        self.assertEqual(res.action_type, "boss_preview_confirmed")
        self.assertEqual(sm.current_state, StateID.BOSS_PREVIEW)
        self.assertIsNotNone(GLOBAL_MATCH_STATE.partner)
        self.assertEqual(GLOBAL_MATCH_STATE.match_bosses[0], "可可利亚")
        self.assertEqual(GLOBAL_MATCH_STATE.match_bosses[1], "杰帕德")
        self.assertEqual(GLOBAL_MATCH_STATE.match_bosses[2], "「星核猎手」萨姆")

        # 若已结束 (is_match_ended=True) 再进入 BOSS_PREVIEW -> 先清表再写新局首领
        GLOBAL_MATCH_STATE.mark_match_ended("stage_3_7_final_battle")
        old_mid = GLOBAL_MATCH_STATE.match_id
        sm.reset_history()
        res2 = sm.step(boss_ctx, ActionExecutor(dry_run=True))
        self.assertTrue(res2.success)
        self.assertNotEqual(GLOBAL_MATCH_STATE.match_id, old_mid)
        self.assertIsNone(GLOBAL_MATCH_STATE.partner)
        self.assertEqual(GLOBAL_MATCH_STATE.match_bosses[0], "可可利亚")

    def test_03_env_select_no_t0_bonus_and_satisfactory_stops_refresh(self) -> None:
        pe = CurrencyWarPolicyEngine()
        node = EnvSelectStateNode(policy_engine=pe, board_ledger=BoardLedger())
        exe = ActionExecutor(dry_run=True)

        # 进化算法 (T0, weight=100) 与 策略大师 (T1, weight=85)：无 T0 暗加分，均 >= 75 不刷新直选最高分
        high_ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "box": [200, 300, 420, 600], "center": (310, 450), "ocr_text": "策略大师"},
                {"class_name": "slot_shop", "box": [700, 300, 920, 600], "center": (810, 450), "ocr_text": "进化算法"},
                {"class_name": "slot_shop", "box": [1200, 300, 1420, 600], "center": (1310, 450), "ocr_text": "反击概念股"},
                {"class_name": "btn_refresh", "box": [900, 850, 1020, 900], "center": (960, 875)},
            ]
        )
        res = node.step(high_ctx, exe)
        self.assertEqual(res.action_type, "env_selected")
        self.assertIn("进化算法", res.message)
        self.assertTrue(
            "进化算法" in GLOBAL_MATCH_STATE.investment_environments
            or "8580" in GLOBAL_MATCH_STATE.investment_environments
        )

        # 心愿单低分卡也停刷直选
        _reset_three_card_refresh_state(node)
        pe.client_override_environments.add("反击概念股")
        wish_ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "box": [200, 300, 420, 600], "center": (310, 450), "ocr_text": "反击概念股"},
                {"class_name": "slot_shop", "box": [700, 300, 920, 600], "center": (810, 450), "ocr_text": "欢愉概念股"},
                {"class_name": "slot_shop", "box": [1200, 300, 1420, 600], "center": (1310, 450), "ocr_text": "召唤概念股"},
                {"class_name": "btn_refresh", "box": [900, 850, 1020, 900], "center": (960, 875)},
            ]
        )
        res_w = node.step(wish_ctx, exe)
        self.assertEqual(res_w.action_type, "env_selected")
        self.assertIn("反击概念股", res_w.message)

    def test_04_strategy_select_per_col_lock_and_special_handler_penalties(self) -> None:
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "奇兽花园"
        node = StrategySelectStateNode(policy_engine=pe, board_ledger=BoardLedger())
        exe = ActionExecutor(dry_run=True)

        # 第0列「利息上调」(高分>=80锁定), 第1列「买断制」(与已选「利息上调」冲突 -40), 第2列「追击星徽套组」(异羁绊 -25)
        GLOBAL_MATCH_STATE.add_investment_strategy("利息上调")
        strat_ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "box": [200, 300, 420, 600], "center": (310, 450), "ocr_text": "战术义眼"},
                {"class_name": "slot_shop", "box": [700, 300, 920, 600], "center": (810, 450), "ocr_text": "买断制"},
                {"class_name": "slot_shop", "box": [1200, 300, 1420, 600], "center": (1310, 450), "ocr_text": "追击星徽套组"},
                {"class_name": "btn_refresh", "box": [260, 750, 360, 810], "center": (310, 780)},
                {"class_name": "btn_refresh", "box": [760, 750, 860, 810], "center": (810, 780)},
                {"class_name": "btn_refresh", "box": [1260, 750, 1360, 810], "center": (1310, 780)},
            ]
        )
        # 先验证第1列「买断制」(-40冲突扣分) 最低分 -> 仅刷第2个(index=1)刷新键，锁住第0列高分卡
        res = node.step(strat_ctx, exe)
        self.assertEqual(res.action_type, "strategy_refreshed")
        self.assertIn("第2个刷新按钮", res.message)
        # 刷新后 in_strat_flow=True，即使仅剩1个刷新键，打分器仍保持 0.96 锁定 STRATEGY_SELECT
        one_ref_ctx = PerceptionContext(
            detections=strat_ctx.detections[:4],
            extra_info={"in_strat_flow": True},
        )
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.STRATEGY_SELECT, one_ref_ctx)), 0.96)

    def test_05_protagonist_select_0_to_2_refresh_and_no_off_field_false_satisfactory(self) -> None:
        # 0 个 btn_refresh + 1 个 slot_front 也必须命中 PROTAGONIST_SELECT
        p_ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "box": [300, 260, 560, 560], "center": (430, 410), "ocr_text": "蚁群效应"},
                {"class_name": "slot_shop", "box": [900, 260, 1160, 560], "center": (1030, 410), "ocr_text": "一瞬提拔"},
                _make_role_matcher_det("slot_front", [700, 420, 800, 520], "停云"),
                {"class_name": "num_gold", "box": [800, 950, 880, 990], "center": (840, 970), "extracted_value": 40},
                {"class_name": "btn_battle", "box": [1650, 920, 1850, 1000], "center": (1750, 960), "ocr_text": "确认"},
            ]
        )
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.PROTAGONIST_SELECT, p_ctx)), 0.95)

        # satisfactory 不得被未上场目标阵容角色骗停刷
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "奇兽花园"
        pe.target_roles = ["阿格莱雅"]  # 不在场上！
        matcher = ProtagonistHaloMatcher()
        node = ProtagonistSelectStateNode(
            policy_engine=pe,
            halo_matcher=matcher,
            satisfactory_weight=95.0,
        )
        # 注入 2 张权重大于 0 但 < 95 且仅适配场下「阿格莱雅」的光环
        with mock.patch.object(
            matcher,
            "match",
            side_effect=[
                ({"halo_id": "h1", "title": "光环甲", "weight": 60.0, "suitable_roles": ["阿格莱雅"], "suitable_bonds": []}, 0.95),
                ({"halo_id": "h2", "title": "光环乙", "weight": 70.0, "suitable_roles": [], "suitable_bonds": []}, 0.95),
            ],
        ):
            matcher.entries = {"光环甲": {"halo_id": "h1", "title": "光环甲", "description": ""}}
            reroll_ctx = PerceptionContext(
                detections=[
                    {"class_name": "slot_shop", "box": [300, 260, 560, 560], "center": (430, 410), "ocr_text": "光环甲"},
                    {"class_name": "slot_shop", "box": [900, 260, 1160, 560], "center": (1030, 410), "ocr_text": "光环乙"},
                    {"class_name": "btn_refresh", "box": [380, 600, 480, 660], "center": (430, 630)},
                    {"class_name": "btn_refresh", "box": [980, 600, 1080, 660], "center": (1030, 630)},
                    _make_role_matcher_det("slot_front", [700, 420, 800, 520], "克拉拉"),
                    {"class_name": "num_gold", "box": [800, 950, 880, 990], "center": (840, 970), "ocr_text": "50", "extracted_value": 50},
                    {"class_name": "btn_battle", "box": [1650, 920, 1850, 1000], "center": (1750, 960), "ocr_text": "确认"},
                ]
            )
            res = node.step(reroll_ctx, ActionExecutor(dry_run=True))
            self.assertEqual(res.action_type, "protagonist_rerolled")

    def test_06_supply_emblem_protection_bag_synthesis_bonus_and_no_cost_bias(self) -> None:
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "奇兽花园"
        em = EquipmentManager(policy_engine=pe)
        bl = BoardLedger(policy_engine=pe, equipment_mgr=em)
        bl.update_field_slot(0, role_name="阿格莱雅", is_occupied=True)
        # 背包已有 1 个「轮滑鞋」，再拿 1 个「轮滑鞋」即可直合阿格莱雅最优神装「反重力皮靴」
        GLOBAL_MATCH_STATE.sync_bag_items(["轮滑鞋"])

        score, name, is_hv = SupplyRules.score_supply_item(
            pe,
            {"name": "轮滑鞋"},
            em,
            [("阿格莱雅", em.get_character_optimal_equipments("阿格莱雅"))],
        )
        self.assertEqual(name, "轮滑鞋")
        self.assertTrue(is_hv)
        self.assertGreater(score, 35.0)

        # 出现主羁绊星徽时即使角色分低于阈值也停刷直拿
        sup_node = SupplyStateNode(policy_engine=pe, board_ledger=bl, equipment_mgr=em, role_refresh_threshold=999.0)
        emblem_ctx = PerceptionContext(
            detections=[
                {"class_name": "num_stage", "box": [800, 20, 920, 70], "center": (860, 45), "ocr_text": "1-3"},
                {"class_name": "slot_shop", "box": [320, 300, 480, 520], "center": (400, 410), "name": "灵砂"},
                {"class_name": "slot_item", "box": [350, 540, 450, 620], "center": (400, 580), "name": "奇兽花园星徽"},
                {"class_name": "slot_shop", "box": [720, 300, 880, 520], "center": (800, 410), "name": "瓦尔特"},
                {"class_name": "slot_item", "box": [750, 540, 850, 620], "center": (800, 580), "name": "拳套"},
                {"class_name": "btn_refresh", "box": [200, 820, 300, 890], "center": (250, 855)},
                {"class_name": "btn_battle", "box": [850, 820, 1050, 890], "center": (950, 855), "ocr_text": "确认"},
            ]
        )
        res = sup_node.step(emblem_ctx, ActionExecutor(dry_run=True))
        self.assertEqual(res.action_type, "supply_picked")
        self.assertIn("奇兽花园星徽", res.message)

        # 同分排序去高费偏置：mock 同分时选择最靠左列而非高费列
        with mock.patch.object(pe, "_score_role_effective", return_value=10.0), \
             mock.patch.object(pe, "get_character_cost", side_effect=lambda r: 5 if r == "瓦尔特" else 1):
            plan = pe.plan_supply_decision(
                ctx=PerceptionContext(
                    detections=[
                        {"class_name": "slot_shop", "box": [320, 300, 480, 520], "center": (400, 410), "name": "停云"},
                        {"class_name": "slot_shop", "box": [720, 300, 880, 520], "center": (800, 410), "name": "瓦尔特"},
                    ]
                ),
                field_units=[],
                bench_units=[],
                has_refreshed=True,
                equipment_mgr=em,
            )
            self.assertEqual(plan["role_name"], "停云")

    def test_07_encounter_never_refreshes_and_picks_low_risk(self) -> None:
        node = EncounterStateNode(policy_engine=CurrencyWarPolicyEngine(), board_ledger=BoardLedger())
        exe = ActionExecutor(dry_run=True)
        enc_ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "box": [300, 300, 550, 650], "center": (425, 475), "ocr_text": "极难 强敌 难度5"},
                {"class_name": "slot_shop", "box": [950, 300, 1200, 650], "center": (1075, 475), "ocr_text": "普通 巡逻 难度1"},
                {"class_name": "btn_refresh", "box": [200, 820, 300, 890], "center": (250, 855)},
                {"class_name": "btn_battle", "box": [850, 820, 1050, 890], "center": (950, 855), "ocr_text": "确认"},
            ]
        )
        with mock.patch.object(exe, "click_box", return_value=True) as m_click_box:
            res = node.step(enc_ctx, exe)
            self.assertEqual(res.action_type, "encounter_confirmed")
            clicked_boxes = [c.args[0] for c in m_click_box.call_args_list if c.args]
            # 绝不点 btn_refresh ([200, 820, 300, 890])，且优先选低难度右卡 ([950, 300, 1200, 650])
            self.assertNotIn([200, 820, 300, 890], clicked_boxes)
            self.assertIn([950, 300, 1200, 650], clicked_boxes)

    def test_08_shop_decision_zero_cards_stay_three_star_chase_and_ignore_props(self) -> None:
        # 买空商店 (0 张 slot_shop) 但有 btn_refresh==1 & btn_buy_exp>=1 -> 仍留在 SHOP_DECISION
        empty_shop_ctx = PerceptionContext(
            detections=[
                {"class_name": "btn_refresh", "box": [120, 840, 220, 900], "center": (170, 870)},
                {"class_name": "btn_buy_exp", "box": [120, 920, 220, 980], "center": (170, 950)},
                {"class_name": "num_gold", "box": [800, 950, 880, 990], "center": (840, 970), "extracted_value": 30},
                {"class_name": "btn_battle", "box": [1650, 920, 1850, 1000], "center": (1750, 960)},
            ]
            + [{"class_name": "slot_bench", "box": [200 + i * 110, 800, 290 + i * 110, 900], "center": (245 + i * 110, 850)} for i in range(6)]
        )
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.SHOP_DECISION, empty_shop_ctx)), 0.90)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.COMBAT, empty_shop_ctx)), 0.0)

        # >=3 解锁追三星：场上已有阿格莱雅 + 备战席已有 2 张阿格莱雅，仍允许买第 3 张；同时不买阿哈小道具
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "奇兽花园"
        field = [FieldSlotState(slot_id=0, role_name="阿格莱雅", is_occupied=True)]
        bench_2 = [
            BenchSlotState(slot_id=1, role_name="阿格莱雅", is_occupied=True, center=(250, 850)),
            BenchSlotState(slot_id=2, role_name="阿格莱雅", is_occupied=True, center=(360, 850)),
            BenchSlotState(slot_id=3, role_name="", is_occupied=False, center=(470, 850)),
        ]
        plan = pe.plan_shop_decision(
            bench_units=bench_2,
            field_units=field,
            shop_cards=[
                {"box": [300, 700, 450, 900], "center": (375, 800), "name": "奇异果"},  # 非角色阿哈小道具
                {"box": [500, 700, 650, 900], "center": (575, 800), "name": "阿格莱雅", "cost": 1},
            ],
            current_gold=20,
            current_pop=1,
            max_pop=5,
        )
        self.assertEqual(plan["buy_indices"], [1])

    def test_09_combat_tier50_interest_threshold_and_tier55_free_shop_open(self) -> None:
        from dataclasses import replace
        import time
        from core.settings import GLOBAL_SETTINGS

        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "奇兽花园"
        bl = BoardLedger(policy_engine=pe)
        bl.current_pop = 1
        bl.max_capacity = 1
        bl.update_field_slot(0, role_name="阿格莱雅", is_occupied=True, center=(500, 480))
        # 备战席未满 (2/8)：1 个场上同名对子「阿格莱雅」+ 1 个无关杂牌「希露瓦」，其余为空位
        bl.update_bench_slot(1, role_name="阿格莱雅", is_occupied=True, center=(250, 850))
        bl.update_bench_slot(2, role_name="希露瓦", is_occupied=True, center=(360, 850))
        for sid in range(3, 9):
            bl.update_bench_slot(sid, role_name="", is_occupied=False, center=(250 + sid * 100, 850))
        bl.round_shop_opened = True  # 屏蔽 Tier 5.5 干扰，纯测 Tier 5.0

        combat_ctx = PerceptionContext(
            detections=[
                {"class_name": "num_gold", "box": [800, 950, 880, 990], "center": (840, 970), "extracted_value": 15},
                {"class_name": "btn_battle", "box": [1650, 920, 1850, 1000], "center": (1750, 960), "ocr_text": "出战"},
            ],
            resolution=(1920, 1080),
        )

        # 1) 默认开启每回合整备自助清理无关备战席（auto_clean_unrelated_bench=True）：
        #    即使未满席且 gold=15 未跨整十利息，也直接出售无关角色「希露瓦」，保留对子「阿格莱雅」
        bl.current_gold = 15
        bid_proactive = pe.evaluate_combat_action_bidding(bl, combat_ctx)
        self.assertEqual(bid_proactive["action_type"], "role_replacement_sell")
        self.assertEqual(bid_proactive["role_name"], "希露瓦")

        # 刚买下的乐观占位保护（optimistic_buy_until 未过期）不得被提前清理
        bl.bench_slots[1].optimistic_buy_until = time.time() + 10.0
        bid_opt_prot = pe.evaluate_combat_action_bidding(bl, combat_ctx)
        self.assertEqual(bid_opt_prot["action_type"], "combat_started")
        bl.bench_slots[1].optimistic_buy_until = 0.0

        # 未识别掉落物不得在未满席时被 Tier 5.0 提前卖掉，应留给 Tier 5.8 点击开启
        bl.update_bench_slot(2, role_name="神秘奇遇礼盒", is_occupied=True, center=(360, 850))
        bid_drop = pe.evaluate_combat_action_bidding(bl, combat_ctx)
        self.assertEqual(bid_drop["action_type"], "click_item")
        self.assertEqual(bid_drop["item_name"], "神秘奇遇礼盒")

        # 2) 关闭自动清理开关（auto_clean_unrelated_bench=False）时，回退至原整十利息门槛模式：
        bl.update_bench_slot(2, role_name="希露瓦", is_occupied=True, center=(360, 850))
        orig_bench_cfg = GLOBAL_SETTINGS.bench
        try:
            GLOBAL_SETTINGS.bench = replace(orig_bench_cfg, auto_clean_unrelated_bench=False)
            # gold=15 (15%10 + 1 = 6 < 10) -> 不跨整十利息，保留备战席不动，直接进入出战
            bl.current_gold = 15
            bid_keep = pe.evaluate_combat_action_bidding(bl, combat_ctx)
            self.assertEqual(bid_keep["action_type"], "combat_started")

            # gold=19 (19%10 + 1 = 10 >= 10) -> 仅卖杂牌「希露瓦」凑 20G 利息，绝不卖对子「阿格莱雅」
            bl.current_gold = 19
            bid_sell = pe.evaluate_combat_action_bidding(bl, combat_ctx)
            self.assertEqual(bid_sell["action_type"], "role_replacement_sell")
            self.assertEqual(bid_sell["role_name"], "希露瓦")
        finally:
            GLOBAL_SETTINGS.bench = orig_bench_cfg

        # 3) 清理完无关角色后（仅剩对子「阿格莱雅」），默认模式下绝不误卖对子，正常触发 Tier 5.5 免费开店
        bl.round_shop_opened = False
        bl.current_gold = 3
        bl.update_bench_slot(2, role_name="", is_occupied=False, center=(360, 850))
        bid_open = pe.evaluate_combat_action_bidding(bl, combat_ctx)
        self.assertEqual(bid_open["action_type"], "shop_open")

    def test_10_settlement_round_defeat_and_perfect_clear_keep_table_zero_hp_preserved(self) -> None:
        bl = BoardLedger()
        bl.round_num = 4
        bl.update_field_slot(0, role_name="阿格莱雅", is_occupied=True)
        telemetry = CombatTelemetryCollector()
        node = SettlementStateNode(board_ledger=bl, telemetry_collector=telemetry)
        exe = ActionExecutor(dry_run=True)

        GLOBAL_MATCH_STATE.set_partner("三月兔", "sanyuetu_1", "三月兔1号")
        GLOBAL_MATCH_STATE.update_stage("2-3")
        GLOBAL_MATCH_STATE.update_hp(35)
        old_mid = GLOBAL_MATCH_STATE.match_id

        # 1) 单小局「战败」/「完美通关」不得误清表
        round_defeat_ctx = PerceptionContext(
            detections=[
                {"class_name": "btn_battle", "box": [850, 820, 1050, 890], "center": (950, 855), "ocr_text": "继续"},
                {"class_name": "slot_front", "box": [400, 420, 500, 520], "center": (450, 470)},
            ],
            extra_info={"hp": 35, "stage_code": "2-3"},
            all_ocr_text="本局战败 完美通关",
        )
        res1 = node.step(round_defeat_ctx, exe)
        self.assertTrue(res1.success)
        self.assertFalse(GLOBAL_MATCH_STATE.is_match_ended)
        self.assertEqual(GLOBAL_MATCH_STATE.match_id, old_mid)
        self.assertIsNotNone(GLOBAL_MATCH_STATE.partner)
        self.assertEqual(len(bl.field_slots), 1)
        self.assertEqual(telemetry.round_snapshots[-1].player_hp, 35)
        self.assertFalse(telemetry.round_snapshots[-1].won)

        # 2) HP == 0 时遥测保留 0 血（绝不被 or 100 覆盖）且触发整局结束清表
        zero_hp_ctx = PerceptionContext(
            detections=[
                {"class_name": "btn_battle", "box": [850, 820, 1050, 890], "center": (950, 855), "ocr_text": "继续"},
            ],
            extra_info={"hp": 0, "stage_code": "2-3"},
            all_ocr_text="本局战败 结算",
        )
        res2 = node.step(zero_hp_ctx, exe)
        self.assertTrue(res2.success)
        self.assertEqual(telemetry.round_snapshots[-1].player_hp, 0)
        self.assertTrue(GLOBAL_MATCH_STATE.is_match_ended)

    # ------------------------------------------------------------------
    # 以下 3 项迁移自一次性测试套件，仅保留唯一回归断言
    # ------------------------------------------------------------------
    def test_11_special_multi_select_equip_branch_and_modal_confirm_button(self) -> None:
        """特殊多选：弹窗确认键排除「幕间茶歇」；装备选择分支按主 C Top 推荐成装选出反重力皮靴。"""
        base_bg = [
            {"class_name": "slot_bench", "box": [200 + i * 90, 850, 280 + i * 90, 940], "center": (240 + i * 90, 895)}
            for i in range(6)
        ] + [
            {"class_name": "num_gold", "box": [1400, 840, 1500, 920], "center": (1450, 880), "ocr_text": "30"},
            {"class_name": "btn_battle", "box": [1650, 700, 1850, 780], "center": (1750, 740), "ocr_text": "幕间茶歇"},
        ]
        sp_ctx = PerceptionContext(
            detections=base_bg + [
                {"class_name": "slot_shop", "box": [300, 300, 500, 550], "center": (400, 425), "ocr": {"raw_text": "黑天鹅"}},
                {"class_name": "slot_shop", "box": [550, 300, 750, 550], "center": (650, 425), "ocr": {"raw_text": "黄泉"}},
                {"class_name": "slot_shop", "box": [800, 300, 1000, 550], "center": (900, 425), "ocr": {"raw_text": "花火"}},
                {"class_name": "btn_battle", "box": [850, 620, 1050, 690], "center": (950, 655), "ocr_text": "确认选择"},
            ]
        )
        modal_btn = find_modal_confirm_button(sp_ctx)
        self.assertIsNotNone(modal_btn)
        self.assertEqual(modal_btn["center"], (950, 655), "确认键必须排除「幕间茶歇」")

        with tempfile.TemporaryDirectory() as td:
            sp_db = Path(td) / "special.json"
            dw_db = Path(td) / "dreamweave.json"
            sp_db.write_text(
                json.dumps(
                    {
                        "train_shop": {
                            "trigger_keywords": ["列车", "瓦尔特", "三月七", "星期日", "姬子·启行"],
                            "by_title": {
                                "姬子·启行": {"price": 60, "weight": 95.0, "aliases": ["姬子·启行"]},
                                "瓦尔特启行": {"price": 30, "weight": 80.0, "aliases": ["瓦尔特"]},
                            },
                        },
                        "ignored_panels": {"keywords": ["翡翠", "黑市"]},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            dw_db.write_text(
                json.dumps(
                    {
                        "emblem_keywords": ["梦境交织星徽"],
                        "default_unlisted_weight": 50.0,
                        "by_role": {"黑天鹅": {"weight": 90.0}, "黄泉": {"weight": 95.0}},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            pe = CurrencyWarPolicyEngine()
            pe.main_bond = "奇兽花园"
            ledger = BoardLedger()
            ledger.update_field_slot(0, role_name="阿格莱雅", row="前排", is_occupied=True)
            node = SpecialMultiSelectStateNode(
                policy_engine=pe,
                board_ledger=ledger,
                equipment_mgr=EquipmentManager(),
                special_db_path=sp_db,
                dreamweave_db_path=dw_db,
            )
            eq_ctx = PerceptionContext(
                detections=base_bg + [
                    {"class_name": "slot_shop", "box": [300, 300, 500, 550], "center": (400, 425), "ocr": {"raw_text": "轮滑鞋"}},
                    {"class_name": "slot_shop", "box": [550, 300, 750, 550], "center": (650, 425), "ocr": {"raw_text": "反重力皮靴"}},
                ]
            )
            res_eq = node.step(eq_ctx, ActionExecutor(dry_run=True))
            self.assertEqual(res_eq.action_type, "special_equip_picked")
            self.assertIn("反重力皮靴", res_eq.message)

    def test_12_supply_strict_single_refresh_per_node(self) -> None:
        """补给节点每个节点严格仅刷新 1 次；出现主 C 神装即停刷；0 slot_shop 奇遇补给也能正常选列。"""
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "奇兽花园"
        ledger = BoardLedger()
        ledger.update_field_slot(0, role_name="阿格莱雅", is_occupied=True)
        sup_node = SupplyStateNode(policy_engine=pe, board_ledger=ledger, role_refresh_threshold=150.0)
        exe = ActionExecutor(dry_run=True)

        low_role_supply_ctx = PerceptionContext(
            detections=[
                {"class_name": "num_stage", "box": [800, 20, 920, 70], "center": (860, 45), "ocr_text": "1-3"},
                {"class_name": "slot_shop", "box": [320, 300, 480, 520], "center": (400, 410), "name": "灵砂"},
                {"class_name": "slot_item", "box": [350, 540, 450, 620], "center": (400, 580), "name": "拳套"},
                {"class_name": "slot_shop", "box": [720, 300, 880, 520], "center": (800, 410), "name": "瓦尔特"},
                {"class_name": "slot_item", "box": [750, 540, 850, 620], "center": (800, 580), "name": "量产型装甲"},
                {"class_name": "btn_refresh", "box": [200, 820, 300, 890], "center": (250, 855)},
                {"class_name": "btn_battle", "box": [850, 820, 1050, 890], "center": (950, 855), "ocr_text": "确认"},
            ]
        )
        # 第一次：角色分均 < 150 且无高价值神装/星徽 -> 刷新 1 次
        self.assertEqual(sup_node.step(low_role_supply_ctx, exe).action_type, "supply_refreshed")

        refreshed_ctx = PerceptionContext(
            detections=[
                {"class_name": "num_stage", "box": [800, 20, 920, 70], "center": (860, 45), "ocr_text": "1-3"},
                {"class_name": "slot_shop", "box": [320, 300, 480, 520], "center": (400, 410), "name": "灵砂"},
                {"class_name": "slot_item", "box": [350, 540, 450, 620], "center": (400, 580), "name": "拳套"},
                {"class_name": "slot_shop", "box": [720, 300, 880, 520], "center": (800, 410), "name": "瓦尔特"},
                {"class_name": "slot_item", "box": [750, 540, 850, 620], "center": (800, 580), "name": "反重力皮靴"},
                {"class_name": "btn_refresh", "box": [200, 820, 300, 890], "center": (250, 855)},
                {"class_name": "btn_battle", "box": [850, 820, 1050, 890], "center": (950, 855), "ocr_text": "确认"},
            ]
        )
        # 第二次（同一 1-3 节点仍有 btn_refresh）：禁止再刷，直接按角色分+装备分选中神装列
        r2 = sup_node.step(refreshed_ctx, exe)
        self.assertEqual(r2.action_type, "supply_picked")
        self.assertIn("反重力皮靴", r2.message)

        # 未刷新时若已出现主 C 最优神装，停刷直拿
        fresh_node = SupplyStateNode(policy_engine=pe, board_ledger=ledger, role_refresh_threshold=150.0)
        r_hv = fresh_node.step(refreshed_ctx, exe)
        self.assertEqual(r_hv.action_type, "supply_picked")
        self.assertIn("反重力皮靴", r_hv.message)

        # 0 slot_shop 奇遇补给（无刷新按钮）也能正常按装备分选出反重力皮靴列
        zero_shop_ctx = PerceptionContext(
            detections=[
                {"class_name": "num_stage", "box": [800, 20, 920, 70], "center": (860, 45), "ocr_text": "1-3"},
                {"class_name": "slot_item", "box": [350, 400, 450, 500], "center": (400, 450), "name": "拳套"},
                {"class_name": "slot_item", "box": [700, 400, 800, 500], "center": (750, 450), "name": "反重力皮靴"},
                {"class_name": "slot_item", "box": [1050, 400, 1150, 500], "center": (1100, 450), "name": "生命之环"},
                {"class_name": "btn_battle", "box": [850, 820, 1050, 890], "center": (950, 855), "ocr_text": "确认选择"},
            ]
        )
        r3 = sup_node.step(zero_shop_ctx, exe)
        self.assertEqual(r3.action_type, "supply_picked")
        self.assertIn("反重力皮靴", r3.message)

    def test_13_partner_variant_resolution_and_no_copy_version(self) -> None:
        """奇遇伙伴变体解析不回退、1-1 前写入不被误清，相同值重复写入零拷贝不递增 version。"""
        with tempfile.TemporaryDirectory() as td:
            pv_path = Path(td) / "partner_variants.json"
            pv_path.write_text(
                json.dumps(
                    {
                        "by_variant_id": {
                            "feifeihu_1": {
                                "partner_name": "绯绯狐",
                                "display_label": "绯绯狐1号",
                                "effect_keywords": ["金币", "利息"],
                            },
                            "feifeihu_2": {
                                "partner_name": "绯绯狐",
                                "display_label": "绯绯狐2号",
                                "effect_keywords": ["装备", "锻造"],
                            },
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            ms = MatchRuntimeState(partner_db_path=pv_path)
            rec = ms.resolve_and_set_partner_from_text("本局奇遇伙伴：绯绯狐 - 每回合额外锻造随机装备")
            self.assertIsNotNone(rec)
            self.assertEqual(rec.variant_id, "feifeihu_2")
            self.assertEqual(rec.display_label, "绯绯狐2号")

            ms.set_investment_environment("8097")
            ms.update_stage("1-1")
            ms.update_hp(100)
            self.assertEqual(ms.partner.variant_id, "feifeihu_2")
            self.assertEqual(ms.investment_environment, "8097")

            v_before = ms.version
            self.assertFalse(ms.update_hp(100))
            self.assertFalse(ms.update_stage("1-1"))
            self.assertEqual(ms.version, v_before)


if __name__ == "__main__":
    unittest.main()
