# -*- coding: utf-8 -*-
"""
/grill-me 6 项核心重构与算法修复验证测试套件
"""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState, ItemSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.dynamic_synergy_engine import DynamicSynergyEngine
from core.decision.equipment_engine import EquipmentManager
from core.decision.equipment_reforge_engine import EquipmentReforgeEngine
from core.infra.action import ActionExecutor
from core.season.fuzzy_matcher import FuzzyCardMatcher, normalize_card_text
from core.season.manager import get_season_manager
from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.armament_node import ArmamentBoxStateNode
from core.state_machine.nodes.shared_helpers import _extract_slot_ocr_if_needed
from core.state_machine.scorer import MultiModalScorer


class TestGrillMeRefactorVerification(unittest.TestCase):
    """验证 /grill-me 对齐的 6 大核心重构项"""

    def test_01_board_ledger_aha_protection_and_no_auto_3in1_merge(self) -> None:
        """1. 验证 BoardLedger 合并星神阿哈机制、UUID 追踪、硬性防卖保护，且不包含三合一升星推断"""
        ledger = BoardLedger()
        for idx in range(9):
            ledger.bench_slots.append(BenchSlotState(slot_id=idx + 1, center=(200 + idx * 100, 900)))
        for idx in range(5):
            ledger.field_slots.append(FieldSlotState(slot_id=idx, center=(400 + idx * 120, 500), row="前排"))

        # 购买 3 张同名角色卡：在 BoardLedger 中只记录 3 个独立备战席实例，不触发三合一自动合成
        ledger.current_gold = 20
        for _ in range(3):
            ok = ledger.record_shop_buy("流萤", cost=3)
            self.assertTrue(ok)
        occupied = [s for s in ledger.bench_slots if s.is_occupied]
        self.assertEqual(len(occupied), 3)
        self.assertEqual(len({s.instance_id for s in occupied}), 3)

        # 购买星神阿哈：初始总星级 < 20 为 Tier 4，且不计入常规星级统计，备战席与场上均硬性禁售
        self.assertTrue(ledger.record_shop_buy("星神★阿哈", cost=4))
        self.assertTrue(ledger.aha_present)
        self.assertEqual(ledger.aha_tier, 4)

        aha_bench_slot = next(s for s in ledger.bench_slots if s.role_name == "星神★阿哈")
        self.assertFalse(ledger.record_shop_sell("星神★阿哈", from_pos=aha_bench_slot.center))

        # 部署阿哈上场后同样触发硬性禁售保护
        self.assertTrue(ledger.record_deploy("星神★阿哈", aha_bench_slot.center, ledger.field_slots[0].center))
        self.assertFalse(ledger.record_shop_sell("星神★阿哈", from_pos=ledger.field_slots[0].center))

        # 当全队常规角色总星级达到 12 和 18 时，阿哈动态位阶升级为 5 和 7
        for idx in range(1, 5):
            ledger.update_field_slot(idx, role_name=f"角色{idx}", star=3, is_occupied=True)
        self.assertEqual(ledger.aha_tier, 5)
        ledger.update_field_slot(1, role_name="角色1", star=9, is_occupied=True)
        self.assertEqual(ledger.aha_tier, 7)

    def test_01b_dynamic_synergy_engine_syncs_with_policy_engine(self) -> None:
        """1b. 验证 DynamicSynergyEngine 评估结果通过 sync_active_synergies 赋能主羁绊推导"""
        pe = CurrencyWarPolicyEngine()
        static_bonds, static_champions = get_season_manager().get_static_synergy_dataset()
        syn_eng = DynamicSynergyEngine(static_bonds=static_bonds, static_champions=static_champions)
        slots = [
            FieldSlotState(slot_id=0, is_occupied=True, role_name="流萤"),
            FieldSlotState(slot_id=1, is_occupied=True, role_name="卡芙卡"),
        ]
        active = syn_eng.evaluate(slots)
        pe.sync_active_synergies(active)
        self.assertGreater(len(pe._active_synergies), 0)

    def test_02_equipment_reforge_tier52b_and_branch23_guard(self) -> None:
        """2. 验证 Tier 5.2b 拆卸扳手对 1 星过渡卡生效、重铸器参数完整传递，以及 2.3 散件不污染有 Top6 配装的角色"""
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "奇兽花园"
        eq_mgr = EquipmentManager()

        # 背包中有拆卸扳手 czbs，且空闲槽位充足 -> 即使主 C 为 1 星也应规划拆卸过渡卡上的成装
        reforge_eng = EquipmentReforgeEngine()
        action = reforge_eng.plan_reforge_and_detachment(
            bag_items=[{"item_name": "czbs", "slot_id": 0}],
            field_units=[
                {
                    "role_name": "阿格莱雅",
                    "slot_id": 0,
                    "star": 1,
                    "equipped_items": [],
                },
                {
                    "role_name": "灵砂",
                    "slot_id": 1,
                    "star": 1,
                    "equipped_items": ["反重力皮靴"],
                },
            ],
            main_carry_name="阿格莱雅",
            desired_completed_items=list(eq_mgr.get_character_optimal_equipments("阿格莱雅")),
        )
        self.assertIsNotNone(action)
        self.assertEqual(action.action_type.value, "use_wrench_detach")
        self.assertEqual(action.target_role_name, "灵砂")

        # 验证 EquipmentManager 分支 2.3：拥有 Top6 推荐配装的角色不应盲目穿戴完全不沾边的单件散件
        ledger = BoardLedger()
        ledger.update_field_slot(0, role_name="阿格莱雅", star=1, is_occupied=True, center=(500, 500))
        # 找到一件完全不在阿格莱雅 Top6 合成配方原料中的基础散件
        ag_opts = eq_mgr.get_character_optimal_equipments("阿格莱雅")
        ag_comps = set()
        for adv in ag_opts:
            c_pair = eq_mgr.get_advanced_item_components(adv)
            if c_pair:
                ag_comps.update(c_pair)
        unrelated_basic = next(
            (b for b in ("生命之环", "防御盾牌", "能量电池", "拳套") if eq_mgr.is_basic_item(b) and b not in ag_comps),
            None,
        )
        if unrelated_basic:
            ledger.unassigned_items.append(ItemSlotState(slot_id=0, item_name=unrelated_basic, center=(1500, 700)))
            eq_actions = eq_mgr.plan_equipment_actions(ledger, policy_engine=pe)
            self.assertFalse(eq_actions)

        # 验证拼音代号可在 get_equipment_weight 中正确解析为高权重成装
        self.assertGreater(eq_mgr.get_equipment_weight("fzlpx"), 1.0)

    def test_03_multiline_card_no_det_skip_and_scorer_anti_hijack(self) -> None:
        """3. 验证多行高卡片不走 skip_detection=True 旁路、DIALOGUE/PROTAGONIST 不劫持普通策略卡、且 tobeAchived.py 已清理"""
        project_root = Path(__file__).resolve().parents[2]
        self.assertFalse((project_root / "core" / "tobeAchived.py").exists())

        # 模拟带 recognize_rois_bypass_batch 与 recognize_roi 的真实形态 OCR 引擎（无 _is_mock）
        class DummyRealOcr:
            def __init__(self) -> None:
                self.bypass_called = 0
                self.roi_called = 0

            def recognize_rois_bypass_batch(self, frame, boxes, use_cache=True):
                self.bypass_called += 1
                return [("单行文本", 0.9) for _ in boxes]

            def recognize_roi(self, frame, box=None):
                self.roi_called += 1
                return ("投资策略\n对首领造成额外伤害并可重选伙伴", 0.92)

        dummy_ocr = DummyRealOcr()
        rng = np.random.default_rng(42)
        ctx = PerceptionContext(
            frame=rng.integers(0, 255, size=(1080, 1920, 3), dtype=np.uint8),
            detections=[],
            extra_info={"ocr_engine": dummy_ocr},
        )
        # 2 张高尺寸多行卡片 (宽 300, 高 420 -> bh=420 > 64)
        tall_cards = [
            {"class_name": "slot_shop", "box": [200, 200, 500, 620]},
            {"class_name": "slot_shop", "box": [600, 200, 900, 620]},
        ]
        _extract_slot_ocr_if_needed(tall_cards, ctx)
        self.assertEqual(dummy_ocr.bypass_called, 0, "多行高卡片严禁进入 skip_detection=True 批量旁路")
        self.assertEqual(dummy_ocr.roi_called, 2)

        # 验证含"首领"、"伙伴"、"重选"描述的普通投资策略三选一界面不会被 DIALOGUE 或 PROTAGONIST_SELECT 劫持
        strat_ctx = PerceptionContext(
            detections=[
                {
                    "class_name": "slot_shop",
                    "box": [200, 250, 500, 650],
                    "center": (350, 450),
                    "ocr": {"raw_text": "投资策略：首领克星\n伙伴攻击首领时伤害提升20%，获得1次免费重选", "confidence": 0.95},
                },
                {
                    "class_name": "slot_shop",
                    "box": [600, 250, 900, 650],
                    "center": (750, 450),
                    "ocr": {"raw_text": "投资策略：财富自由\n立即获得18金币", "confidence": 0.95},
                },
                {
                    "class_name": "slot_shop",
                    "box": [1000, 250, 1300, 650],
                    "center": (1150, 450),
                    "ocr": {"raw_text": "投资策略：战意奔涌\n全队速度提升", "confidence": 0.95},
                },
            ]
        )
        protag_score = float(MultiModalScorer.evaluate_state(StateID.PROTAGONIST_SELECT, strat_ctx))
        env_score = float(MultiModalScorer.evaluate_state(StateID.ENV_SELECT, strat_ctx))
        self.assertEqual(protag_score, 0.0)
        self.assertGreater(env_score, 0.85)

    def test_04_round_advancement_idempotency_and_armament_box_scoring(self) -> None:
        """4. 验证点击出战与结算推进的回合幂等防重计，以及兵装箱对场上主C配装与拼音代号的联动评分"""
        ledger = BoardLedger()
        self.assertEqual(ledger.round_num, 1)

        # 同一回合内连续点击出战按钮：仅首次推进回合 1 -> 2
        self.assertTrue(ledger.advance_round_on_combat())
        self.assertEqual(ledger.round_num, 2)
        self.assertFalse(ledger.advance_round_on_combat())
        self.assertEqual(ledger.round_num, 2)

        # 随后进入结算界面点击确认（含多页连续点击）：解锁回合锁但绝不重复 +1
        self.assertFalse(ledger.on_settlement_confirmed())
        self.assertEqual(ledger.round_num, 2)
        self.assertFalse(ledger.on_settlement_confirmed())
        self.assertEqual(ledger.round_num, 2)

        # 下一回合再次点击出战：正常推进 2 -> 3
        self.assertTrue(ledger.advance_round_on_combat())
        self.assertEqual(ledger.round_num, 3)

        # 验证兵装箱节点 ArmamentBoxStateNode 能解析拼音并优先选择场上主 C 的 Top6 核心神装
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "奇兽花园"
        ledger.update_field_slot(0, role_name="阿格莱雅", star=2, is_occupied=True)
        arm_node = ArmamentBoxStateNode(policy_engine=pe, board_ledger=ledger)
        arm_ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_item", "name": "拳套", "box": [400, 400, 500, 500], "center": (450, 450)},
                {"class_name": "slot_item", "name": "fzlpx", "box": [700, 400, 800, 500], "center": (750, 450)},
                {"class_name": "btn_battle", "box": [850, 800, 1050, 860], "center": (950, 830), "ocr_text": "确认选择"},
            ]
        )
        exe = ActionExecutor(dry_run=True)
        res = arm_node.step(arm_ctx, exe)
        self.assertTrue(res.success)
        # fzlpx (反重力皮靴) 是阿格莱雅的 Top 推荐成装，评分显著高于普通散件拳套
        self.assertIn("反重力皮靴", res.message)

    def test_05_shop_buy_vs_bench_sell_anti_loop_and_bench_stalled_cap(self) -> None:
        """5. 验证商店买牌与备战席清理闭环：100分过渡白板不被听牌乘数抬过买线，且在场+备战席>=2张同名卡时停止追买"""
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "星核猎手"

        # 备战席已有 1 张非主羁绊、非心愿单的 100 分白板卡（如瓦尔特，属开拓银轨/群攻）
        # 商店再出现 1 张瓦尔特时：虽处于 count==1 听牌态，但因基础分=100<=105，不应被抬至 120 分买入后又在 Tier 5 被卖掉
        dec_filler = pe.plan_shop_decision(
            shop_cards=[{"name": "瓦尔特", "cost": 2, "slot": 0}],
            current_gold=30,
            current_level=5,
            current_field_chars=["流萤"],
            current_bench_chars=["瓦尔特"],
            bench_free_slots=7,
            field_free_slots=0,
        )
        self.assertNotEqual(dec_filler.get("action"), "buy")

        # 当主羁绊角色流萤已在场上 1 张，且备战席已囤积 2 张同名卡未触发游戏内自动合成（说明场外已有2星导致卡槽）时，停止继续购买
        dec_stalled = pe.plan_shop_decision(
            shop_cards=[{"name": "流萤", "cost": 3, "slot": 0}],
            current_gold=50,
            current_level=7,
            current_field_chars=["流萤"],
            current_bench_chars=["流萤", "流萤"],
            bench_free_slots=5,
            field_free_slots=0,
        )
        self.assertNotEqual(dec_stalled.get("action"), "buy")

    def test_06_fuzzy_matcher_stage3_short_title_recovery_on_long_ocr(self) -> None:
        """6. 验证 FuzzyCardMatcher 在未传 tokens 且长文本含短标题 OCR 错字时，Stage 3 不会因 12 字切片剪枝死区而漏配"""
        titles = ["纯美骑士", "强化攻击", "超级大乐透", "财富自由"]
        entries = {t: {"description": f"{t}的专属效果说明文本", "weight": 1.0} for t in titles}
        matcher = FuzzyCardMatcher.__new__(FuzzyCardMatcher)
        matcher.entries = entries
        matcher.title_list = list(titles)
        matcher._clean_titles = [(t, normalize_card_text(t)) for t in titles]
        matcher._desc_cache = [(t, normalize_card_text(v["description"])) for t, v in entries.items()]
        matcher._fuzzy_memo = {}

        # 情况 A：多行/空格拼接长 OCR 文本，4 字短标题含 1 个错字（"纯美骑土"）
        item_a, score_a = matcher.match("纯美骑土\n战斗开始时全队获得神圣守护并回复能量", tokens=None)
        self.assertIsNotNone(item_a)
        self.assertEqual(item_a["title"], "纯美骑士")
        self.assertEqual(item_a["match_type"], "fuzzy")
        self.assertGreaterEqual(score_a, 0.70)

        # 情况 B：无空格紧邻拼接的长 OCR 文本，4 字短标题含 1 个错字（靠多尺度前缀 [:4] 命中）
        item_b, score_b = matcher.match("纯美骑土战斗开始时全队获得神圣守护并回复能量", tokens=None)
        self.assertIsNotNone(item_b)
        self.assertEqual(item_b["title"], "纯美骑士")
        self.assertEqual(item_b["match_type"], "fuzzy")
        self.assertGreaterEqual(score_b, 0.70)


if __name__ == "__main__":
    unittest.main()
