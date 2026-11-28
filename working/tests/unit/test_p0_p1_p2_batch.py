# -*- coding: utf-8 -*-
"""
回归测试：验证第一批并行落地的全部 P0/P1/P2 新特性：
1. 星神★阿哈（虚照）彻底去后门：可正常卖卡/吃消耗品/参与普通规则，且仅在场上欢愉>=2 时基础分拉至 130
2. P0-1 软性加权多辅助羁绊：无基础角色交集的非陷阱辅助羁绊（如 开拓银轨 + 小小巨人）亦可被选中
3. P1-1 三类弹窗兜底：丹恒 4 选 1（场上人数最多优先，全 0 排除反击随机）、奇美拉最左、茶歇较上方非返回
4. P0-3 多帧装备共识滤波、动作 DirtyMask 映射与静止帧缓存失效
5. P2-1 推理模型状态 API（Flask /api/lineup-model-status 与 FastAPI /api/v1/engine/lineup-model）
"""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.mechanics.equip_consensus import (
    DirtyMask,
    MultiFrameEquipConsensus,
    dirty_mask_for_action,
)
from core.decision.mechanics.traits import get_trait_registry
from core.decision.rules.combat_bid_rules import CombatBidRules
from core.perception._recognizer.yolo_runtime import YoloRuntime
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.modals.base import SpecialModalContext
from core.state_machine.nodes.modals.chimera_garden import ChimeraGardenHandler, match_chimera_garden_cards
from core.state_machine.nodes.modals.danheng_bond_select import DanhengBondSelectHandler, match_danheng_bond_cards
from core.state_machine.nodes.tea_break_node import TeaBreakStateNode


class _DummyExecutor:
    def __init__(self) -> None:
        self.clicks = []

    def click(self, x: int, y: int, **kwargs):
        self.clicks.append((int(x), int(y)))
        return {"ok": True}


class TestAhaNormalRoleAndElationBoost(unittest.TestCase):
    def test_aha_no_longer_protected_and_boosted_only_when_elation_active(self) -> None:
        reg = get_trait_registry()
        reg.reload()
        self.assertFalse(reg.is_protected_from_sell("星神★阿哈"))
        self.assertFalse(reg.is_special_entity("星神★阿哈"))

        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "开拓银轨"
        # 无欢愉羁绊（0人）：星神★阿哈按普通分处理且可正常被备战席淘汰
        pe.derive_main_bond(
            [FieldSlotState(slot_id=1, role_name="瓦尔特", is_occupied=True, center=(400, 400))],
            [],
        )
        base_no_elation = pe.calculate_role_score("星神★阿哈")
        self.assertLess(base_no_elation, 130.0)

        bench = [
            BenchSlotState(slot_id=1, role_name="瓦尔特", is_occupied=True, center=(300, 850)),
            BenchSlotState(slot_id=2, role_name="星神★阿哈", is_occupied=True, center=(500, 850)),
        ]
        evict = CombatBidRules.get_eviction_candidate(pe, bench)
        self.assertIsNotNone(evict)
        self.assertEqual(evict.role_name, "星神★阿哈")

        # 场上触发【欢愉】羁绊（欢愉角色 >= 2）：基础权重分自动拉至 130
        elation_roles = [r for r, bs in pe._char_bonds.items() if "欢愉" in (bs or ()) and r != "星神★阿哈"][:2]
        self.assertGreaterEqual(len(elation_roles), 2)
        pe.derive_main_bond(
            [
                FieldSlotState(slot_id=1, role_name=elation_roles[0], is_occupied=True, center=(400, 400)),
                FieldSlotState(slot_id=2, role_name=elation_roles[1], is_occupied=True, center=(520, 400)),
            ],
            [],
        )
        score_with_elation = pe.calculate_role_score("星神★阿哈")
        self.assertGreaterEqual(score_with_elation, 130.0)


class TestP0SoftSupportBonds(unittest.TestCase):
    def test_non_overlapping_support_bond_allowed_via_soft_weighting(self) -> None:
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "开拓银轨"
        # 开拓银轨与小小巨人基础角色交集为空，但场上/商店出现小小巨人角色时应通过软性加权纳入 support_bonds
        field = [
            FieldSlotState(slot_id=1, role_name="瓦尔特", is_occupied=True, center=(400, 400)),
            FieldSlotState(slot_id=2, role_name="花火", is_occupied=True, center=(520, 400)),
            FieldSlotState(slot_id=3, role_name="刻律德菈", is_occupied=True, center=(640, 400)),
        ]
        chosen = pe.derive_support_bonds(field, auto_commit=True)
        self.assertIn("小小巨人", chosen)
        self.assertIn("小小巨人", pe.support_bonds)
        # 绝不包含用户标死的陷阱羁绊
        for sb in chosen:
            self.assertFalse(pe.is_trap_bond(sb))


class TestP1ModalFallbacks(unittest.TestCase):
    def test_danheng_picks_max_field_bond_or_random_excluding_counter(self) -> None:
        cards = [
            ({"box": [100, 200, 260, 400], "center": (180, 300)}, "召唤"),
            ({"box": [300, 200, 460, 400], "center": (380, 300)}, "连击"),
            ({"box": [500, 200, 660, 400], "center": (580, 300)}, "守护"),
            ({"box": [700, 200, 860, 400], "center": (780, 300)}, "反击"),
        ]
        # 即使配置全是 TODO_ 占位也能识别真实 4 选 1
        matched = match_danheng_bond_cards(cards, {"candidate_bonds": ["TODO_1", "TODO_2"]})
        self.assertEqual(len(matched), 4)

        pe = CurrencyWarPolicyEngine()
        bl = BoardLedger(policy_engine=pe)
        bl.field_slots = [
            FieldSlotState(slot_id=1, role_name="砂金", is_occupied=True, center=(400, 400)),
            FieldSlotState(slot_id=2, role_name="符玄", is_occupied=True, center=(500, 400)),
        ]
        from types import SimpleNamespace

        ctx = PerceptionContext(detections=[c for c, _ in cards], resolution=(1920, 1080))
        fake_node = SimpleNamespace(policy_engine=pe, board_ledger=bl, equipment_mgr=None)
        mctx = SpecialModalContext(
            node=fake_node,
            ctx=ctx,
            shop_cards=[c for c, _ in cards],
            cards_with_ocr=cards,
            all_card_text="召唤 连击 守护 反击",
            full_ocr_text="召唤 连击 守护 反击",
            modal_confirm_btn={"box": [860, 900, 1060, 970], "center": (960, 935)},
        )
        exe = _DummyExecutor()
        res = DanhengBondSelectHandler().execute(mctx, matched, exe)
        self.assertTrue(res.success)
        self.assertIn("守护", res.message)

        # 场上全 0 对应羁绊时：排除【反击】，在 召唤/连击/守护 中随机选择
        bl.field_slots = []
        pe.main_bond = ""
        for _ in range(12):
            res2 = DanhengBondSelectHandler().execute(mctx, matched, _DummyExecutor())
            self.assertTrue(res2.success)
            self.assertNotIn("【反击】", res2.message)

    def test_chimera_picks_leftmost_when_todo_and_teabreak_picks_upper_btn(self) -> None:
        cards = [
            ({"box": [700, 200, 860, 420], "center": (780, 310)}, "未知奇美拉右"),
            ({"box": [200, 200, 360, 420], "center": (280, 310)}, "未知奇美拉左"),
        ]
        matched = match_chimera_garden_cards(
            cards,
            {"by_name": {"TODO_1": {"weight": 80}}, "trigger_keywords": ["奇美拉"]},
            full_ocr_text="奇美拉花园 请选择一个奇美拉",
        )
        self.assertEqual(len(matched), 2)
        self.assertEqual(matched[0][0]["center"], (280, 310))

        # 幕间茶歇：两个未录入选项 + 底部返回 -> 必选较上方（cy 更小）的非返回选项
        btns = [
            {"class_name": "btn_battle", "box": [1100, 620, 1600, 700], "center": (1350, 660), "ocr_text": "返回"},
            {"class_name": "btn_battle", "box": [1100, 480, 1600, 560], "center": (1350, 520), "ocr_text": "未知选项下"},
            {"class_name": "btn_battle", "box": [1100, 340, 1600, 420], "center": (1350, 380), "ocr_text": "未知选项上"},
        ]
        ctx_tb = PerceptionContext(detections=btns, resolution=(1920, 1080))
        node = TeaBreakStateNode()
        exe = _DummyExecutor()
        res = node.step(ctx_tb, exe)
        self.assertEqual(res.action_type, "tea_break_select_option")
        self.assertEqual(exe.clicks[0], (1350, 380))


class TestP03EquipConsensusDirtyROIAndP21API(unittest.TestCase):
    def test_equip_consensus_dirty_mask_and_static_frame_invalidation(self) -> None:
        cons = MultiFrameEquipConsensus(window_size=3, min_votes=2, min_conf_threshold=0.65, high_conf_threshold=0.90)
        # 单帧低置信噪声不入库
        self.assertEqual(cons.observe_role("瓦尔特", [("噪声装备", 0.50)]), [])
        # 单帧中等置信暂不入库（防单帧误检）
        self.assertEqual(cons.observe_role("瓦尔特", [("火力风暴潮", 0.78)]), [])
        # 第 2 帧多数投票通过 -> 确认落表
        self.assertEqual(cons.observe_role("瓦尔特", [("火力风暴潮", 0.80)]), ["火力风暴潮"])
        # 高置信单帧 (>=0.90) 可立即确认
        self.assertEqual(cons.observe_role("星期日", [("蓄能帆", 0.94)]), ["蓄能帆"])

        self.assertEqual(dirty_mask_for_action("equip_drag"), DirtyMask.EQUIP | DirtyMask.FIELD)
        self.assertEqual(dirty_mask_for_action("shop_refresh"), DirtyMask.SHOP | DirtyMask.GOLD)
        self.assertEqual(dirty_mask_for_action("combat_idle"), DirtyMask.NONE)

        import threading

        class _Owner:
            _last_frame_gray_thumb = None
            _lock = threading.Lock()
            def _get_cache_lock(self):
                return self._lock
        owner = _Owner()
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        self.assertFalse(YoloRuntime.is_static_frame(owner, frame))
        self.assertTrue(YoloRuntime.is_static_frame(owner, frame))
        YoloRuntime.invalidate_static_frame_cache(owner)
        self.assertFalse(YoloRuntime.is_static_frame(owner, frame))

    def test_p21_lineup_model_status_endpoints(self) -> None:
        from web import server as web_server

        client = web_server.app.test_client()
        resp = client.get("/api/lineup-model-status")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertGreaterEqual(data["guides_count"], 100)
        self.assertIn("val_metrics", data)

    def test_shop_rules_forwards_bag_items_to_lineup_model_scorer(self) -> None:
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.state_machine.match_state import GLOBAL_MATCH_STATE

        engine = CurrencyWarPolicyEngine()
        captured = {}

        class _SpyScorer:
            is_available = True

            def score_candidates(self, **kwargs):
                captured.update(kwargs)
                return {r: 1.5 for r in kwargs.get("candidate_roles", [])}

        engine.lineup_model_scorer = _SpyScorer()
        prev_items = list(GLOBAL_MATCH_STATE.bag_items)
        try:
            GLOBAL_MATCH_STATE.sync_bag_items([{"item_name": "红钻"}, {"item_name": "光能电池"}])
            engine.plan_shop_decision(
                bench_units=[],
                gold=20,
                shop_cards=[{"name": "瓦尔特", "cost": 1, "box": [100, 800, 220, 960]}],
                field_units=[{"name": "三月七"}],
                current_pop=1,
                max_pop=4,
                stage="1-3",
            )
        finally:
            GLOBAL_MATCH_STATE.sync_bag_items(prev_items)

        self.assertEqual(captured.get("items"), ("红钻", "光能电池"))
        self.assertEqual(captured.get("stage_plane"), 1)

    def test_danheng_real_config_matches_four_bonds(self) -> None:
        from core.season.repository import get_data_repository

        repo = get_data_repository()
        dh_cfg = repo.get_weights("special_multi_select").get("danheng_bond_select") or {}
        dh_kw = (repo.get_ui_keywords("special_multi_select") or {}).get("danheng_bond_select") or {}
        self.assertEqual(dh_cfg.get("candidate_bonds"), ["召唤", "连击", "守护", "反击"])
        self.assertEqual(dh_kw.get("placeholder_bonds"), ["召唤", "连击", "守护", "反击"])
        cards = [
            ({"box": [100, 200, 260, 400], "center": (180, 300)}, "召唤"),
            ({"box": [300, 200, 460, 400], "center": (380, 300)}, "连击"),
            ({"box": [500, 200, 660, 400], "center": (580, 300)}, "守护"),
            ({"box": [700, 200, 860, 400], "center": (780, 300)}, "反击"),
        ]
        matched = match_danheng_bond_cards(cards, dh_cfg)
        self.assertEqual([b for _, b in matched], ["召唤", "连击", "守护", "反击"])

    def test_star_probs_and_reconcile_visual_slots_wired_end_to_end(self) -> None:
        from core.decision.equipment_engine import EquipmentManager
        from core.state_machine.nodes.combat_node import CombatStateNode

        pe = CurrencyWarPolicyEngine()
        bl = BoardLedger(policy_engine=pe)
        eq_mgr = EquipmentManager(policy_engine=pe)
        node = CombatStateNode(policy_engine=pe, board_ledger=bl, equipment_mgr=eq_mgr)

        ctx = PerceptionContext(
            detections=[
                {
                    "class_name": "slot_front",
                    "box": [400, 380, 500, 480],
                    "center": (450, 430),
                    "name": "瓦尔特",
                    "star_level": 2,
                    "star_probs": {1: 0.05, 2: 0.90, 3: 0.05, 4: 0.0},
                },
                {
                    "class_name": "slot_bench",
                    "box": [300, 820, 400, 920],
                    "center": (350, 870),
                    "name": "三月七",
                    "star_level": 3,
                    "star_probs": {1: 0.02, 2: 0.03, 3: 0.95, 4: 0.0},
                },
                {
                    "class_name": "slot_item",
                    "box": [430, 495, 470, 535],
                    "center": (450, 515),
                    "name": "蓄能帆",
                },
            ],
            resolution=(1920, 1080),
        )
        # 连续两帧在 CombatStateNode.step 中同步台账并触发多帧视觉装备共识
        with mock.patch.object(pe, "evaluate_combat_action_bidding", return_value={"action_type": "combat_idle", "message": "wait"}):
            node.step(ctx, _DummyExecutor())
            node.step(ctx, _DummyExecutor())

        self.assertEqual(len(bl.field_slots), 1)
        self.assertEqual(bl.field_slots[0].star, 2)
        self.assertEqual(len(bl.bench_slots), 1)
        self.assertEqual(bl.bench_slots[0].star, 3)
        self.assertEqual(eq_mgr._tracker.equip_consensus.get_confirmed("瓦尔特"), ["蓄能帆"])
        self.assertEqual(eq_mgr._hero_equipped_items_by_role.get("瓦尔特"), ["蓄能帆"])

    def test_dreamweave_recognizes_emblem_holder_and_avoids_deselecting_already_selected(self) -> None:
        from core.state_machine.nodes.modals.dreamweave import DreamweaveHandler

        pe = CurrencyWarPolicyEngine()
        bl = BoardLedger(policy_engine=pe)
        confirm = {"class_name": "btn_confirm", "box": [1300, 560, 1620, 620], "center": (1460, 590), "ocr_text": "确认选择"}
        card_a = {"class_name": "slot_shop", "box": [820, 200, 1020, 410], "center": (920, 305)}
        card_b = {"class_name": "slot_shop", "box": [1050, 200, 1250, 410], "center": (1150, 305)}
        ctx = PerceptionContext(detections=[card_a, card_b, confirm], resolution=(1920, 1080))

        # 场景 1：佩戴梦境交织星徽的非原生角色（昔涟）+ 原生角色（长夜月），即使装备记忆未录入也能命中并依次点击 2 张卡 + 确认
        mctx1 = SpecialModalContext(
            node=None,
            ctx=ctx,
            shop_cards=[card_a, card_b],
            cards_with_ocr=[(card_a, "长夜月"), (card_b, "昔涟")],
            all_card_text="长夜月昔涟",
            full_ocr_text="梦境交织选择2个角色进行共舞长夜月昔涟确认选择",
            modal_confirm_btn=confirm,
            special_cfg={},
            dreamweave_cfg={"by_role": {"长夜月": {"weight": 70.0}}},
            chimera_cfg={},
            ui_keywords={"dreamweave": {"title_keywords": ["梦境交织", "进行共舞"], "selected_keywords": ["已选择"]}},
            special_prefs={},
        )
        mctx1.node = type("_N", (), {"policy_engine": pe, "board_ledger": bl, "equipment_mgr": None})()
        h = DreamweaveHandler()
        matched1 = h.match(mctx1)
        self.assertIsNotNone(matched1)
        exe1 = _DummyExecutor()
        res1 = h.execute(mctx1, matched1, exe1)
        self.assertTrue(res1.success)
        self.assertEqual(res1.action_type, "special_dreamweave_picked")
        # 点击 2 张卡 + 1 次确认 = 3 次点击
        self.assertEqual(len(exe1.clicks), 3)
        self.assertEqual(exe1.clicks[-1], (1460, 590))

        # 场景 2：两张卡均已标记「已选择」-> 绝不重复点击反选，直接点确认选择（仅 1 次点击）
        mctx2 = SpecialModalContext(
            node=mctx1.node,
            ctx=ctx,
            shop_cards=[card_a, card_b],
            cards_with_ocr=[(card_a, "已选择 长夜月"), (card_b, "已选择 昔涟")],
            all_card_text="已选择长夜月已选择昔涟",
            full_ocr_text="梦境交织已选择长夜月已选择昔涟确认选择",
            modal_confirm_btn=confirm,
            special_cfg={},
            dreamweave_cfg={"by_role": {"长夜月": {"weight": 70.0}}},
            chimera_cfg={},
            ui_keywords={"dreamweave": {"title_keywords": ["梦境交织", "进行共舞"], "selected_keywords": ["已选择"]}},
            special_prefs={},
        )
        matched2 = h.match(mctx2)
        self.assertIsNotNone(matched2)
        exe2 = _DummyExecutor()
        res2 = h.execute(mctx2, matched2, exe2)
        self.assertTrue(res2.success)
        self.assertEqual(exe2.clicks, [(1460, 590)])

    def test_four_live_run_bugfixes_regression(self) -> None:
        """回归验证 11-28 实测暴露的 4 个核心缺陷：首领预览页、原始别名主动穿装、HP毛刺防抖、分阶段商店访问记录。"""
        from core.decision.board_ledger import BoardLedger
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.decision.equipment_engine import EquipmentManager
        from core.decision.mechanics.ledger_models import FieldSlotState, ItemSlotState
        from core.state_machine._scorer.types import is_boss_preview_card
        from core.state_machine.context import PerceptionContext
        from core.state_machine.match_state import MatchRuntimeState
        from core.state_machine.nodes.boss_preview_node import BossPreviewStateNode

        # 1) 首领预览卡 rel_h=0.531 (2K 实测尺寸) 必须命中 is_boss_preview_card，且仅点击「下一步」绝不点 slot_shop
        boss_det = {
            "class_name": "slot_shop",
            "box": [240, 379, 564, 1168],
            "center": [402, 773],
            "ocr": {"raw_text": "阵营 造梦兄弟影业"},
        }
        self.assertTrue(is_boss_preview_card(boss_det, 2560.0, 1480.0))
        # 普通三选一投资策略卡 (aspect≈1.45) 绝不可误判为首领预览卡
        strat_det = {"class_name": "slot_shop", "box": [340, 295, 860, 1050], "center": [600, 672]}
        self.assertFalse(is_boss_preview_card(strat_det, 2560.0, 1480.0))

        next_btn = {"class_name": "btn_battle", "box": [1602, 1298, 2122, 1391], "center": [1862, 1344], "ocr": {"raw_text": "下一步"}}
        ctx_boss = PerceptionContext(detections=[boss_det, next_btn], resolution=(2560, 1480))
        node_bp = BossPreviewStateNode()
        exe_bp = _DummyExecutor()
        res_bp = node_bp.step(ctx_boss, exe_bp)
        self.assertTrue(res_bp.success)
        self.assertEqual(res_bp.action_type, "boss_preview_confirmed")
        self.assertEqual(exe_bp.clicks, [(1862, 1344)])
        self.assertIn("昔在、今在、永在的剧目", res_bp.message)

        # 2) 背包存放 DeepMetric 原始拼音别名散件 (lcxzj / ytzt) 时，EquipmentManager 必须主动规划穿装
        pe = CurrencyWarPolicyEngine()
        eq_mgr = EquipmentManager(policy_engine=pe)
        ledger = BoardLedger(policy_engine=pe, equipment_mgr=eq_mgr)
        ledger.field_slots.append(
            FieldSlotState(slot_id=0, role_name="fx", is_occupied=True, center=(600, 700), row="后排", equipped_items=[])
        )
        ledger.unassigned_items = [
            ItemSlotState(slot_id=0, item_name="lcxzj", center=(2460, 360)),
            ItemSlotState(slot_id=1, item_name="ytzt", center=(2460, 460)),
            ItemSlotState(slot_id=2, item_name="ytzt", center=(2460, 560)),
        ]
        acts = eq_mgr.plan_equipment_actions(ledger, policy_engine=pe)
        self.assertTrue(acts and len(acts) >= 1)
        self.assertEqual(acts[0]["action_type"], "equip_item")
        self.assertIn(acts[0]["item_name"], ("量产型装甲", "以太钻头"))

        # 3) MatchRuntimeState.update_hp(strict_filter=True) 屏蔽 84->4 / 86->6 / 34->134 / 单帧0 毛刺
        ms = MatchRuntimeState()
        ms.update_hp(84, strict_filter=True)
        self.assertEqual(ms.hp, 84)
        self.assertFalse(ms.update_hp(4, strict_filter=True))
        self.assertEqual(ms.hp, 84)
        self.assertFalse(ms.update_hp(0, strict_filter=True))
        self.assertFalse(ms.is_match_ended)
        self.assertEqual(ms.hp, 84)
        # 正常掉血 84 -> 72 立即生效
        self.assertTrue(ms.update_hp(72, strict_filter=True))
        self.assertEqual(ms.hp, 72)

        # 4) BoardLedger 按真实 stage 记录是否已看过商店：同阶段点击出战推进 round_num 后绝不重复开店，切新阶段后自动放行
        ledger.mark_shop_visited("1-6")
        self.assertTrue(ledger.has_visited_shop_in_stage("1-6"))
        ledger.record_combat_started("1-6")
        ledger.advance_round_on_combat()
        self.assertTrue(ledger.has_visited_shop_in_stage("1-6"))
        self.assertFalse(ledger.has_visited_shop_in_stage("1-7"))


if __name__ == "__main__":
    unittest.main()
