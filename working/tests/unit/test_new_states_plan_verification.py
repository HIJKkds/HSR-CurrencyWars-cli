# -*- coding: utf-8 -*-
"""
三大方案落地综合验证测试套件：
1. 全局金币意愿函数 + 主角光环选择 (StateID.PROTAGONIST_SELECT) + 首领整备入口防误推回合
2. 特殊多选 (StateID.SPECIAL_MULTI_SELECT) 提前分流与 5 大分支
3. 补给 (StateID.SUPPLY) 分流改造、x 坐标聚列叠加评分与每节点严格单次刷新
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core.decision.board_ledger import BoardLedger, FieldSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.economy_willingness import check_gold_intention, get_spend_willingness
from core.decision.equipment_engine import EquipmentManager
from core.infra.action import ActionExecutor
from core.season.fuzzy_matcher import ProtagonistHaloMatcher, extract_stage_code
from core.state_machine.arbiter import build_currency_war_state_machine
from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.combat_node import CombatStateNode
from core.state_machine.nodes.protagonist_node import ProtagonistSelectStateNode
from core.state_machine.nodes.special_multi_select_node import (
    SpecialMultiSelectStateNode,
    find_modal_confirm_button,
)
from core.state_machine.nodes.supply_node import SupplyStateNode
from core.state_machine.scorer import MultiModalScorer


class TestNewStatesPlanVerification(unittest.TestCase):
    """验证 3 大方案的核心状态分流、算法逻辑与数据空头文件"""

    def test_00_empty_header_json_files_exist_and_valid(self) -> None:
        """0. 验证 4 个空头文件已创建且为合法 JSON"""
        data_dir = Path(__file__).resolve().parents[2] / "data"
        for fname in (
            "protagonist_halo_weights.json",
            "special_multi_select_weights.json",
            "dreamweave_weights.json",
            "stage_schedule.json",
            "partner_variants.json",
        ):
            p = data_dir / fname
            self.assertTrue(p.exists(), f"缺失空头文件: {p}")
            obj = json.loads(p.read_text(encoding="utf-8"))
            self.assertIsInstance(obj, dict)

    def test_01_global_economy_willingness_and_extra_weight(self) -> None:
        """1a. 验证全局金币意愿函数独立可用、保底金币<=10熔断与 extra_weight 正向加成"""
        self.assertEqual(get_spend_willingness(10), 0.0)
        self.assertFalse(check_gold_intention(10, extra_weight=0.5))

        base_w = get_spend_willingness(25)
        boosted_w = get_spend_willingness(25, extra_weight=0.20)
        self.assertAlmostEqual(boosted_w - base_w, 0.20, places=4)

        pe = CurrencyWarPolicyEngine()
        self.assertAlmostEqual(pe.get_spend_willingness(25), base_w, places=4)

    def test_02_protagonist_scoring_and_combat_entry_no_round_advance(self) -> None:
        """1b. 验证主角光环实机分流（无 slot_bench、2 refresh、2 shop、多 front、num_gold）及首领入口不误推回合"""
        protag_ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "box": [300, 260, 620, 560], "center": (460, 410), "ocr": {"raw_text": "光环A"}},
                {"class_name": "slot_shop", "box": [900, 260, 1220, 560], "center": (1060, 410), "ocr": {"raw_text": "光环B"}},
                {"class_name": "btn_refresh", "box": [420, 580, 500, 630], "center": (460, 605)},
                {"class_name": "btn_refresh", "box": [1020, 580, 1100, 630], "center": (1060, 605)},
                {"class_name": "slot_front", "box": [720, 110, 820, 210], "center": (770, 160), "name": "灵砂"},
                {"class_name": "slot_front", "box": [600, 680, 700, 780], "center": (650, 730), "name": "阿格莱雅"},
                {"class_name": "slot_front", "box": [760, 680, 860, 780], "center": (810, 730), "name": "流萤"},
                {"class_name": "num_gold", "box": [1400, 820, 1520, 900], "center": (1460, 860), "ocr_text": "40"},
                {"class_name": "btn_battle", "box": [1550, 820, 1750, 900], "center": (1650, 860), "ocr_text": "确认选择"},
            ]
        )
        p_score = float(MultiModalScorer.evaluate_state(StateID.PROTAGONIST_SELECT, protag_ctx))
        s_score = float(MultiModalScorer.evaluate_state(StateID.SHOP_DECISION, protag_ctx))
        sp_score = float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, protag_ctx))
        self.assertGreaterEqual(p_score, 0.95)
        self.assertEqual(s_score, 0.0)
        self.assertEqual(sp_score, 0.0)

        # 一旦出现 slot_bench，则绝不判为 PROTAGONIST_SELECT
        protag_with_bench = PerceptionContext(
            detections=list(protag_ctx.detections) + [{"class_name": "slot_bench", "box": [200, 880, 300, 980], "center": (250, 930)}]
        )
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.PROTAGONIST_SELECT, protag_with_bench)), 0.0)

        # 首领整备点击 OCR 为「主角选择」的 btn_battle -> 进入 PROTAGONIST_SELECT 且 round_num 不推进
        ledger = BoardLedger()
        ledger.round_num = 4
        pe = CurrencyWarPolicyEngine()
        combat_node = CombatStateNode(policy_engine=pe, board_ledger=ledger)
        exe = ActionExecutor(dry_run=True)
        boss_prep_ctx = PerceptionContext(
            detections=[
                {"class_name": "btn_battle", "box": [1550, 820, 1750, 900], "center": (1650, 860), "ocr_text": "主角选择"},
            ]
        )
        with mock.patch.object(
            pe,
            "evaluate_combat_action_bidding",
            return_value={
                "action_type": "combat_started",
                "target": boss_prep_ctx.detections[0],
                "reason": "准备点击主角选择",
            },
        ):
            res = combat_node.step(boss_prep_ctx, exe)
        self.assertTrue(res.success)
        self.assertEqual(res.action_type, "enter_protagonist_select")
        self.assertEqual(res.next_state, StateID.PROTAGONIST_SELECT)
        self.assertEqual(ledger.round_num, 4)

    def test_03_protagonist_refresh_role_match_and_second_highest_drag(self) -> None:
        """1c. 验证主角光环：刷新弱卡、角色适配严格优先、以及高权重光环拖动第 2 高场上角色到最上方主角位"""
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "halos.json"
            db_path.write_text(
                json.dumps(
                    {
                        "default_satisfactory_weight": 80.0,
                        "by_title": {
                            "低分废光环": {"tier": "T3", "weight": 30.0, "suitable_roles": [], "suitable_bonds": []},
                            "中等废光环": {"tier": "T2", "weight": 55.0, "suitable_roles": [], "suitable_bonds": []},
                            "奇兽专属光环": {"tier": "T1", "weight": 70.0, "suitable_roles": ["阿格莱雅"], "suitable_bonds": ["奇兽花园"]},
                            "泛用超级光环": {"tier": "T0", "weight": 95.0, "suitable_roles": [], "suitable_bonds": []},
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            matcher = ProtagonistHaloMatcher(db_path=db_path)
            pe = CurrencyWarPolicyEngine()
            pe.main_bond = "奇兽花园"
            node = ProtagonistSelectStateNode(policy_engine=pe, halo_matcher=matcher)
            exe = ActionExecutor(dry_run=True)

            # 场景 A：两张都不满意且金币充足 -> 刷新弱卡 (左卡 30 < 右卡 55)
            ctx_refresh = PerceptionContext(
                detections=[
                    {"class_name": "slot_shop", "box": [300, 260, 620, 560], "center": (460, 410), "ocr": {"raw_text": "低分废光环"}},
                    {"class_name": "slot_shop", "box": [900, 260, 1220, 560], "center": (1060, 410), "ocr": {"raw_text": "中等废光环"}},
                    {"class_name": "btn_refresh", "box": [420, 580, 500, 630], "center": (460, 605)},
                    {"class_name": "btn_refresh", "box": [1020, 580, 1100, 630], "center": (1060, 605)},
                    {"class_name": "slot_front", "box": [720, 110, 820, 210], "center": (770, 160), "name": "灵砂"},
                    {"class_name": "slot_front", "box": [600, 680, 700, 780], "center": (650, 730), "name": "阿格莱雅"},
                    {"class_name": "num_gold", "box": [1400, 820, 1520, 900], "center": (1460, 860), "ocr_text": "60"},
                    {"class_name": "btn_battle", "box": [1550, 820, 1750, 900], "center": (1650, 860), "ocr_text": "确认"},
                ]
            )
            with mock.patch("core.state_machine.nodes.protagonist_node.check_gold_intention", return_value=True):
                res_r = node.step(ctx_refresh, exe)
            self.assertEqual(res_r.action_type, "protagonist_rerolled")
            self.assertIn("低分废光环", res_r.message)

            # 场景 B：角色适配光环 (70分命中场上阿格莱雅) vs 泛用超级光环 (95分) -> 角色适配严格优先，拖阿格莱雅至最上方主角位
            ctx_role_hit = PerceptionContext(
                detections=[
                    {"class_name": "slot_shop", "box": [300, 260, 620, 560], "center": (460, 410), "ocr": {"raw_text": "奇兽专属光环"}},
                    {"class_name": "slot_shop", "box": [900, 260, 1220, 560], "center": (1060, 410), "ocr": {"raw_text": "泛用超级光环"}},
                    {"class_name": "btn_refresh", "box": [420, 580, 500, 630], "center": (460, 605)},
                    {"class_name": "btn_refresh", "box": [1020, 580, 1100, 630], "center": (1060, 605)},
                    {"class_name": "slot_front", "box": [720, 110, 820, 210], "center": (770, 160), "name": "灵砂"},
                    {"class_name": "slot_front", "box": [600, 680, 700, 780], "center": (650, 730), "name": "阿格莱雅"},
                    {"class_name": "num_gold", "box": [1400, 820, 1520, 900], "center": (1460, 860), "ocr_text": "60"},
                    {"class_name": "btn_battle", "box": [1550, 820, 1750, 900], "center": (1650, 860), "ocr_text": "确认"},
                ]
            )
            res_drag = node.step(ctx_role_hit, exe)
            self.assertEqual(res_drag.action_type, "protagonist_role_placed")
            self.assertIn("阿格莱雅", res_drag.message)

            # 场景 C：泛用超级光环 (95分) 胜出，无角色适配命中 -> 拖场上权重第 2 高角色至最上方主角位
            # 场上 3 人：阿格莱雅 (最高)、星期日 (次高)、灵砂 (在主角位，最低) -> 应拖动次高角色至主角位
            with mock.patch.object(
                pe,
                "calculate_role_score",
                side_effect=lambda rn: {"阿格莱雅": 300.0, "星期日": 220.0, "灵砂": 100.0}.get(rn, 100.0),
            ):
                ctx_weight = PerceptionContext(
                    detections=[
                        {"class_name": "slot_shop", "box": [300, 260, 620, 560], "center": (460, 410), "ocr": {"raw_text": "低分废光环"}},
                        {"class_name": "slot_shop", "box": [900, 260, 1220, 560], "center": (1060, 410), "ocr": {"raw_text": "泛用超级光环"}},
                        {"class_name": "btn_refresh", "box": [420, 580, 500, 630], "center": (460, 605)},
                        {"class_name": "btn_refresh", "box": [1020, 580, 1100, 630], "center": (1060, 605)},
                        {"class_name": "slot_front", "box": [720, 110, 820, 210], "center": (770, 160), "name": "灵砂"},
                        {"class_name": "slot_front", "box": [600, 680, 700, 780], "center": (650, 730), "name": "阿格莱雅"},
                        {"class_name": "slot_front", "box": [760, 680, 860, 780], "center": (810, 730), "name": "星期日"},
                        {"class_name": "num_gold", "box": [1400, 820, 1520, 900], "center": (1460, 860), "ocr_text": "60"},
                        {"class_name": "btn_battle", "box": [1550, 820, 1750, 900], "center": (1650, 860), "ocr_text": "确认"},
                    ]
                )
                res_second = node.step(ctx_weight, exe)
            self.assertEqual(res_second.action_type, "protagonist_role_placed")
            self.assertIn("星期日", res_second.message)

    def test_04_special_multi_select_scoring_and_five_branches(self) -> None:
        """2. 验证特殊多选与常规商店按 btn_refresh==0/1 严格提前分流、弹窗确认键排除背景键，以及 5 大分支"""
        # 验证状态机已注册 SPECIAL_MULTI_SELECT
        sm = build_currency_war_state_machine(dry_run=True)
        self.assertIn(StateID.SPECIAL_MULTI_SELECT, sm.nodes)

        base_bg = [
            {"class_name": "slot_bench", "box": [200 + i * 90, 850, 280 + i * 90, 940], "center": (240 + i * 90, 895)}
            for i in range(6)
        ] + [
            {"class_name": "num_gold", "box": [1400, 840, 1500, 920], "center": (1450, 880), "ocr_text": "30"},
            {"class_name": "btn_battle", "box": [1650, 700, 1850, 780], "center": (1750, 740), "ocr_text": "幕间茶歇"},
        ]

        # 无 btn_refresh -> SPECIAL_MULTI_SELECT 命中，SHOP_DECISION 为 0
        sp_ctx = PerceptionContext(
            detections=base_bg + [
                {"class_name": "slot_shop", "box": [300, 300, 500, 550], "center": (400, 425), "ocr": {"raw_text": "黑天鹅"}},
                {"class_name": "slot_shop", "box": [550, 300, 750, 550], "center": (650, 425), "ocr": {"raw_text": "黄泉"}},
                {"class_name": "slot_shop", "box": [800, 300, 1000, 550], "center": (900, 425), "ocr": {"raw_text": "花火"}},
                {"class_name": "btn_battle", "box": [850, 620, 1050, 690], "center": (950, 655), "ocr_text": "确认选择"},
            ]
        )
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, sp_ctx)), 0.90)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.SHOP_DECISION, sp_ctx)), 0.0)

        # 验证弹窗确认键排除了「幕间茶歇」，精准锁定第 2 个「确认选择」btn_battle
        modal_btn = find_modal_confirm_button(sp_ctx)
        self.assertIsNotNone(modal_btn)
        self.assertEqual(modal_btn["center"], (950, 655))

        # 有 1 个 btn_refresh -> SHOP_DECISION 命中，SPECIAL_MULTI_SELECT 为 0
        normal_shop_ctx = PerceptionContext(
            detections=sp_ctx.detections + [{"class_name": "btn_refresh", "box": [120, 820, 200, 900], "center": (160, 860)}]
        )
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.SHOP_DECISION, normal_shop_ctx)), 0.90)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, normal_shop_ctx)), 0.0)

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
                        "by_role": {
                            "黑天鹅": {"weight": 90.0},
                            "黄泉": {"weight": 95.0},
                            "花火": {"weight": 70.0},
                            "流萤": {"weight": 99.0},
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            ledger = BoardLedger()
            # 场上前排：不死途 + 阿格莱雅 + 流萤（流萤戴上了梦境交织星徽）
            ledger.update_field_slot(0, role_name="不死途", row="前排", is_occupied=True)
            ledger.update_field_slot(1, role_name="阿格莱雅", row="前排", is_occupied=True)
            ledger.update_field_slot(2, role_name="流萤", row="前排", is_occupied=True, equipped_items=["梦境交织星徽"])
            pe = CurrencyWarPolicyEngine()
            pe.main_bond = "奇兽花园"
            eq_mgr = EquipmentManager()
            node = SpecialMultiSelectStateNode(
                policy_engine=pe,
                board_ledger=ledger,
                equipment_mgr=eq_mgr,
                special_db_path=sp_db,
                dreamweave_db_path=dw_db,
            )
            exe = ActionExecutor(dry_run=True)

            # 分支 2：列车商店门控验证
            # 2a) 未开启「开拓银轨」羁绊时，绝不检查/触发列车商店分支
            train_ctx = PerceptionContext(
                detections=base_bg + [
                    {"class_name": "slot_special_shop", "box": [1200, 200, 1350, 260], "center": (1275, 230), "ocr_text": "开拓力 40"},
                    {"class_name": "slot_shop", "box": [250, 300, 420, 550], "center": (335, 425), "ocr": {"raw_text": "列车 姬子·启行"}},
                    {"class_name": "slot_shop", "box": [450, 300, 620, 550], "center": (535, 425), "ocr": {"raw_text": "瓦尔特"}},
                    {"class_name": "slot_shop", "box": [650, 300, 820, 550], "center": (735, 425), "ocr": {"raw_text": "三月七"}},
                    {"class_name": "slot_shop", "box": [850, 300, 1020, 550], "center": (935, 425), "ocr": {"raw_text": "星期日"}},
                ]
            )
            res_train_blocked = node.step(train_ctx, exe)
            self.assertNotEqual(res_train_blocked.action_type, "special_train_shop_bought")

            # 2b) 激活「开拓银轨」羁绊后（开拓力 40 -> 买不起 60 的姬子·启行，买 30 的瓦尔特启行）
            pe.sync_active_synergies({"开拓银轨": 2})
            res_train = node.step(train_ctx, exe)
            self.assertEqual(res_train.action_type, "special_train_shop_bought")
            self.assertIn("瓦尔特启行", res_train.message)
            pe.sync_active_synergies({})

            # 分支 3：梦境交织（含佩戴星徽的流萤(99) + 黄泉(95) + 黑天鹅(90) -> 应连续选流萤+黄泉并确认）
            dw_ctx = PerceptionContext(
                detections=base_bg + [
                    {"class_name": "slot_shop", "box": [300, 300, 500, 550], "center": (400, 425), "ocr": {"raw_text": "黑天鹅"}},
                    {"class_name": "slot_shop", "box": [550, 300, 750, 550], "center": (650, 425), "ocr": {"raw_text": "流萤"}},
                    {"class_name": "slot_shop", "box": [800, 300, 1000, 550], "center": (900, 425), "ocr": {"raw_text": "黄泉"}},
                    {"class_name": "btn_battle", "box": [850, 620, 1050, 690], "center": (950, 655), "ocr_text": "确认"},
                ]
            )
            res_dw = node.step(dw_ctx, exe)
            self.assertEqual(res_dw.action_type, "special_dreamweave_picked")
            self.assertIn("流萤", res_dw.message)
            self.assertIn("黄泉", res_dw.message)

            # 分支 4：巡海游侠（3 个前排角色 + 确认键 -> 选阿格莱雅(主羁绊高权)并记录巡海游侠临时羁绊）
            ledger.update_field_slot(3, role_name="灵砂", row="前排", is_occupied=True)
            ranger_ctx = PerceptionContext(
                detections=base_bg + [
                    {"class_name": "slot_shop", "box": [300, 300, 500, 550], "center": (400, 425), "ocr": {"raw_text": "灵砂"}},
                    {"class_name": "slot_shop", "box": [550, 300, 750, 550], "center": (650, 425), "ocr": {"raw_text": "阿格莱雅"}},
                    {"class_name": "slot_shop", "box": [800, 300, 1000, 550], "center": (900, 425), "ocr": {"raw_text": "流萤"}},
                    {"class_name": "btn_battle", "box": [850, 620, 1050, 690], "center": (950, 655), "ocr_text": "确定"},
                ]
            )
            res_ranger = node.step(ranger_ctx, exe)
            self.assertEqual(res_ranger.action_type, "special_ranger_picked")
            self.assertIn("阿格莱雅", res_ranger.message)
            self.assertIn("阿格莱雅", ledger.get_temporary_bond_roles("巡海游侠"))

            # 分支 1：装备选择类（反重力皮靴 vs 轮滑鞋 -> 选反重力皮靴）
            eq_ctx = PerceptionContext(
                detections=base_bg + [
                    {"class_name": "slot_shop", "box": [300, 300, 500, 550], "center": (400, 425), "ocr": {"raw_text": "轮滑鞋"}},
                    {"class_name": "slot_shop", "box": [550, 300, 750, 550], "center": (650, 425), "ocr": {"raw_text": "反重力皮靴"}},
                ]
            )
            res_eq = node.step(eq_ctx, exe)
            self.assertEqual(res_eq.action_type, "special_equip_picked")
            self.assertIn("反重力皮靴", res_eq.message)

            # 分支 5：翡翠黑市 -> 点击左下角安全空位退出
            jade_ctx = PerceptionContext(
                detections=base_bg + [
                    {"class_name": "slot_shop", "box": [300, 300, 500, 550], "center": (400, 425), "ocr": {"raw_text": "翡翠黑市契约"}},
                    {"class_name": "slot_shop", "box": [550, 300, 750, 550], "center": (650, 425), "ocr": {"raw_text": "高息借贷"}},
                ]
            )
            res_jade = node.step(jade_ctx, exe)
            self.assertEqual(res_jade.action_type, "special_ignored_exit")

    def test_05_supply_stage_scoring_bundle_sum_and_strict_single_refresh(self) -> None:
        """3. 验证补给状态改造：num_stage 软加权压过兵装箱、角色分+装备分聚列、0 slot_shop 奇遇补给与每节点严格限 1 次刷新"""
        self.assertEqual(extract_stage_code("位面 1-3"), "1-3")

        # 0 slot_shop + 3 slot_item，且 num_stage 命中 supply_stages -> SUPPLY 得分压过 ARMAMENT_BOX
        zero_shop_ctx = PerceptionContext(
            detections=[
                {"class_name": "num_stage", "box": [800, 20, 920, 70], "center": (860, 45), "ocr_text": "1-3"},
                {"class_name": "slot_item", "box": [350, 400, 450, 500], "center": (400, 450), "name": "拳套"},
                {"class_name": "slot_item", "box": [700, 400, 800, 500], "center": (750, 450), "name": "反重力皮靴"},
                {"class_name": "slot_item", "box": [1050, 400, 1150, 500], "center": (1100, 450), "name": "生命之环"},
                {"class_name": "btn_battle", "box": [850, 820, 1050, 890], "center": (950, 855), "ocr_text": "确认选择"},
            ]
        )
        with mock.patch("core.state_machine.scorer.load_stage_schedule", return_value={"supply_stages": ["1-3"]}):
            sup_s = float(MultiModalScorer.evaluate_state(StateID.SUPPLY, zero_shop_ctx))
            arm_s = float(MultiModalScorer.evaluate_state(StateID.ARMAMENT_BOX, zero_shop_ctx))
        self.assertGreater(sup_s, arm_s)

        # 验证每补给节点严格仅刷新 1 次：即使后续帧仍然检测到 btn_refresh 也绝不再刷新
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
        r1 = sup_node.step(low_role_supply_ctx, exe)
        self.assertEqual(r1.action_type, "supply_refreshed")
        # 第二次（同一 1-3 补给节点仍检测到 btn_refresh）：禁止再刷，直接按 角色分+装备分 选中带高分装备列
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
        r2 = sup_node.step(refreshed_ctx, exe)
        self.assertEqual(r2.action_type, "supply_picked")
        self.assertIn("反重力皮靴", r2.message)

        # 未刷新时若已出现主 C 最优神装（反重力皮靴），停刷直拿
        sup_node_fresh = SupplyStateNode(policy_engine=pe, board_ledger=ledger, role_refresh_threshold=150.0)
        r_hv = sup_node_fresh.step(refreshed_ctx, exe)
        self.assertEqual(r_hv.action_type, "supply_picked")
        self.assertIn("反重力皮靴", r_hv.message)

        # 验证 0 slot_shop 奇遇补给（无刷新按钮）也能正常按装备分选出反重力皮靴列
        r3 = sup_node.step(zero_shop_ctx, exe)
        self.assertEqual(r3.action_type, "supply_picked")
        self.assertIn("反重力皮靴", r3.message)

    def test_06_global_match_runtime_state_lifecycle_and_temp_table(self) -> None:
        """4. 验证单局全局变量(hp/stage/partner)与高性能临时表、脏检测、3-7终局结束及非1-1误清"""
        from core.state_machine.match_state import GLOBAL_MATCH_STATE, MatchRuntimeState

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

            # 1-1 前写入奇遇伙伴变体与投资环境，随后进入 1-1 绝不能被误清
            rec = ms.resolve_and_set_partner_from_text("本局奇遇伙伴：绯绯狐 - 每回合额外锻造随机装备")
            self.assertIsNotNone(rec)
            self.assertEqual(rec.variant_id, "feifeihu_2")
            self.assertEqual(rec.display_label, "绯绯狐2号")
            ms.set_investment_environment("8097")
            ms.update_stage("1-1")
            ms.update_hp(100)
            self.assertEqual(ms.partner.variant_id, "feifeihu_2")
            self.assertEqual(ms.investment_environment, "8097")

            # 相同值重复写入零拷贝不递增 version
            v_before = ms.version
            self.assertFalse(ms.update_hp(100))
            self.assertFalse(ms.update_stage("1-1"))
            self.assertEqual(ms.version, v_before)

            # 可扩展投资策略（超过 3 个/6 个自由追加且 O(1) 查询）
            for sid in ("s1", "s2", "s3", "s4", "s5", "s6", "s7"):
                self.assertTrue(ms.add_investment_strategy(sid))
            self.assertEqual(len(ms.investment_strategies), 7)
            self.assertTrue(ms.has_strategy("s7"))

            # 场上角色：固定 3 槽装备元组 + 主角光环跨同步保留
            ms.assign_protagonist_halo("瓦尔特", "halo_001")
            slots = [
                FieldSlotState(slot_id=0, is_occupied=True, role_name="瓦尔特", equipped_items=["火力风暴潮", "光速螺旋桨"]),
                FieldSlotState(slot_id=1, is_occupied=True, role_name="三月七", equipped_items=["信心注入器"]),
            ]
            self.assertTrue(ms.sync_field_characters(slots))
            self.assertFalse(ms.sync_field_characters(slots))  # 相同槽位零拷贝 no-op
            welt = ms.get_character_record("瓦尔特")
            self.assertEqual(welt.equipments, ("火力风暴潮", "光速螺旋桨", None))
            self.assertEqual(welt.protagonist_halos, ("halo_001",))
            self.assertTrue(ms.has_protagonist_halo("halo_001"))

            # 已触发羁绊 O(1) 查询
            ms.sync_active_synergies({"开拓银轨": 2, "连击": 4})
            self.assertTrue(ms.has_synergy("开拓银轨"))
            self.assertTrue(ms.has_synergy("连击"))

            # 模拟 3-7 点击出战 -> 标记单局结束
            GLOBAL_MATCH_STATE.reset_for_new_match("unit_test_init")
            GLOBAL_MATCH_STATE.update_stage("3-7")
            pe = CurrencyWarPolicyEngine()
            ledger = BoardLedger()
            cnode = CombatStateNode(policy_engine=pe, board_ledger=ledger)
            exe = ActionExecutor(dry_run=True)
            final_ctx = PerceptionContext(
                detections=[
                    {"class_name": "num_stage", "box": [800, 20, 920, 70], "center": (860, 45), "ocr_text": "3-7"},
                    {"class_name": "btn_battle", "box": [1550, 820, 1750, 900], "center": (1650, 860), "ocr_text": "出战"},
                ]
            )
            with mock.patch.object(
                pe,
                "evaluate_combat_action_bidding",
                return_value={"action_type": "combat_started", "target": final_ctx.detections[1], "reason": "终局出战"},
            ):
                res_final = cnode.step(final_ctx, exe)
            self.assertTrue(res_final.success)
            self.assertTrue(GLOBAL_MATCH_STATE.is_match_ended)
            self.assertEqual(GLOBAL_MATCH_STATE.end_reason, "stage_3_7_final_battle")

            # 检测到货币战争开始游戏界面 -> 自动清表重置
            GLOBAL_MATCH_STATE.update_from_perception(PerceptionContext(extra_info={"is_match_start_screen": True}))
            self.assertFalse(GLOBAL_MATCH_STATE.is_match_ended)
            self.assertEqual(GLOBAL_MATCH_STATE.stage, "")
            self.assertIsNone(GLOBAL_MATCH_STATE.partner)
            self.assertEqual(GLOBAL_MATCH_STATE.investment_strategies, [])


if __name__ == "__main__":
    unittest.main()
