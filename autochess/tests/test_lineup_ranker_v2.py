# -*- coding: utf-8 -*-
"""v2.0 阵容排序模型定向场景回归测试（对应 RETRAIN_HANDOFF_LINEUP_RANKER_V2.md 第 5.2 节）。"""
from __future__ import annotations

import ctypes
import json
import sys
import unittest
from pathlib import Path

import numpy as np

if sys.platform != "win32":
    class _DummyDll:
        def __getattr__(self, _name):
            return lambda *_a, **_k: 0

    class _DummyWindll:
        def __getattr__(self, _name):
            return _DummyDll()

    if not hasattr(ctypes, "windll"):
        ctypes.windll = _DummyWindll()  # type: ignore[attr-defined]
    if not hasattr(ctypes, "WinDLL"):
        ctypes.WinDLL = lambda *_a, **_k: _DummyDll()  # type: ignore[attr-defined]

AUTOCHESS_ROOT = Path(__file__).resolve().parents[1]
if str(AUTOCHESS_ROOT) not in sys.path:
    sys.path.insert(0, str(AUTOCHESS_ROOT))

from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.lineup_model_scorer import LineupModelScorer
from core.ml.feature_extractor import ECONOMY_ACTIONS, ECONOMY_FEATURE_NAMES, FEATURE_NAMES, LineupFeatureExtractor


class TestLineupRankerV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = CurrencyWarPolicyEngine()
        cls.scorer = LineupModelScorer(policy_engine=cls.engine)
        cls.meta_path = AUTOCHESS_ROOT / "data" / "ml" / "models" / "lineup_ranker.meta.json"
        cls.meta = json.loads(cls.meta_path.read_text(encoding="utf-8"))

    def test_00_model_loaded_and_v2_contract(self) -> None:
        self.assertTrue(self.scorer.is_available, "v2.1 ONNX 模型未能正常加载")
        self.assertIn(self.meta.get("schema_version"), ("2.0", "2.1", "2.2"))
        self.assertEqual(list(self.meta.get("feature_names") or []), list(FEATURE_NAMES))
        self.assertLess(float(self.meta.get("onnx_max_abs_diff", 1.0)), 1e-5)
        self.assertLess(float(self.meta.get("single_vs_batch_diff", 1.0)), 1e-5)
        self.assertTrue(bool(self.meta.get("extreme_input_finite", False)))
        if self.meta.get("schema_version") in ("2.1", "2.2"):
            self.assertTrue(self.scorer.has_economy_head)
            self.assertEqual(list(self.meta.get("macro_feature_names") or []), list(ECONOMY_FEATURE_NAMES))
            self.assertEqual(list(self.meta.get("economy_actions") or []), list(ECONOMY_ACTIONS))
            self.assertLess(float(self.meta.get("economy_onnx_max_abs_diff", 1.0)), 1e-5)

    def test_01_batch_matches_single_extraction(self) -> None:
        ext = LineupFeatureExtractor(policy_engine=self.engine)
        board = [{"role": "雪衣", "star": 2, "zone": "front", "items": ["火力风暴潮"]}, {"role": "寒鸦", "star": 1, "zone": "back"}]
        v1 = ext.extract_candidate_features(
            board, ["缇宝"], "翡翠", stage_plane=2, stage_code="2-3", gold=30, hp=65,
            main_bond="连击", affixes=["侵蚀•随从强化"], bosses=["堕神之血•亚婆离"],
            bag_items=["反螺旋舞步", "精密拆装扳手"],
        )
        vb = ext.extract_batch(
            board, ["缇宝"], ["翡翠"], stage_plane=2, stage_code="2-3", gold=30, hp=65,
            main_bond="连击", affixes=["侵蚀•随从强化"], bosses=["堕神之血•亚婆离"],
            bag_items=["反螺旋舞步", "精密拆装扳手"],
        )[0]
        self.assertTrue(np.allclose(v1, vb, atol=1e-6))

    def test_02_field_triggers_useful_breakpoint(self) -> None:
        """场景 1：场上差 1 人激活主羁绊断点时，凑羁绊卡显著高于无关同费卡。"""
        board = [{"role": "那刻夏", "star": 2, "zone": "back"}, {"role": "大黑塔", "star": 1, "zone": "back"}]
        scores = self.scorer.score_candidates(
            board_roles=board, bench_roles=[], candidate_roles=["翡翠", "乱破"],
            stage_plane=2, stage_code="2-2", gold=35, hp=85, current_pop=2, max_pop=6,
            main_bond="群攻",
        )
        self.assertIn("翡翠", scores)
        self.assertIn("乱破", scores)
        self.assertGreater(scores["翡翠"], scores["乱破"])

    def test_03_early_high_pressure_low_hp_favors_tempo_upgrade(self) -> None:
        """场景 2：第一位面高压词缀 + 低血量时，差 1 张合 2★ / 即时战力卡高于无关慢启动卡。"""
        board = [{"role": "雪衣", "star": 1, "zone": "front"}, {"role": "寒鸦", "star": 1, "zone": "back"}]
        bench = ["雪衣"]
        scores = self.scorer.score_candidates(
            board_roles=board, bench_roles=bench, candidate_roles=["雪衣", "白厄"],
            stage_plane=1, stage_code="1-4", gold=18, hp=35, current_pop=2, max_pop=4,
            main_bond="连击", affixes=["侵蚀•随从强化", "战个痛快"],
        )
        self.assertGreater(scores["雪衣"], scores["白厄"])

    def test_04_affix_mechanic_positive_utilization(self) -> None:
        """场景 3：正向耦合词缀（正当防卫利好反击/烧血）下，刃的词缀特征与得分较无词缀基线抬升。"""
        ext = LineupFeatureExtractor(policy_engine=self.engine)
        v_base = ext.extract_candidate_features(["风堇"], [], "刃", stage_plane=2, affixes=[])
        v_aff = ext.extract_candidate_features(["风堇"], [], "刃", stage_plane=2, affixes=["正当防卫"])
        idx = FEATURE_NAMES.index("affix_mechanic_synergy")
        self.assertGreater(float(v_aff[idx]), float(v_base[idx]))

    def test_05_equipment_tier_and_wrench_flexibility(self) -> None:
        """场景 4：1~2 位面持有成长装与拆装扳手时，高吃满率主 C 成长特征激活且拆装标志位为 1。"""
        ext = LineupFeatureExtractor(policy_engine=self.engine)
        v_scale = ext.extract_candidate_features(
            ["风堇"], [], "翡翠", stage_plane=1, bag_items=["火力风暴潮", "精密拆装扳手"],
        )
        v_none = ext.extract_candidate_features(["风堇"], [], "翡翠", stage_plane=1, bag_items=[])
        self.assertGreater(float(v_scale[FEATURE_NAMES.index("scaling_equip_fit")]),
                           float(v_none[FEATURE_NAMES.index("scaling_equip_fit")]))
        self.assertEqual(float(v_scale[FEATURE_NAMES.index("has_wrench_or_reclaim")]), 1.0)

    def test_06_interest_tier_guardrail(self) -> None:
        """场景 5：金币卡在 30 利息线边缘时，非关键低费无关挂件不得拿到高正分，且 breaks_interest_tier=1。"""
        ext = LineupFeatureExtractor(policy_engine=self.engine)
        v_edge = ext.extract_candidate_features(["雪衣", "寒鸦"], [], "桂乃芬", stage_plane=2, gold=30, hp=85, main_bond="连击")
        self.assertEqual(float(v_edge[FEATURE_NAMES.index("breaks_interest_tier")]), 1.0)
        scores = self.scorer.score_candidates(
            board_roles=["雪衣", "寒鸦"], bench_roles=[], candidate_roles=["桂乃芬"],
            stage_plane=2, stage_code="2-3", gold=30, hp=85, current_pop=2, max_pop=6, main_bond="连击",
        )
        self.assertLessEqual(scores["桂乃芬"], 0.0, f"利息线边缘无关挂件得分过高: {scores}")

    def test_07_v21_economy_head_stabilize_vs_level_and_masking(self) -> None:
        """v2.1 经济头：残血 1★ 优先刷新稳血，健康高经济优先买经验，非法动作硬掩码为 0。"""
        self.assertTrue(self.scorer.has_economy_head)
        low_hp = self.scorer.predict_economy_action(
            gold=24, hp=15, stage_plane=2, stage_code="2-4", current_pop=7, max_pop=7,
            avg_board_star=1.0, primary_carry_star=1, pair_count=2,
            shop_open=True, round_shop_opened=True,
            allowed_actions=("hold_close", "buy_exp", "refresh_shop"),
        )
        self.assertIsNotNone(low_hp)
        self.assertEqual(low_hp["action"], "refresh_shop")

        healthy_rich = self.scorer.predict_economy_action(
            gold=54, hp=88, stage_plane=2, stage_code="2-2", current_pop=6, max_pop=6,
            bench_count=2, deployable_bench_count=1,
            avg_board_star=1.8, primary_carry_star=2, pair_count=0,
            shop_open=True, round_shop_opened=True,
            allowed_actions=("hold_close", "buy_exp", "refresh_shop"),
        )
        self.assertIsNotNone(healthy_rich)
        self.assertEqual(healthy_rich["action"], "buy_exp")

        prep_first = self.scorer.predict_economy_action(
            gold=35, hp=80, stage_plane=2, stage_code="2-2", current_pop=6, max_pop=6,
            avg_board_star=1.4, primary_carry_star=1, pair_count=1,
            shop_open=False, round_shop_opened=False,
            allowed_actions=("hold_close", "open_shop"),
        )
        self.assertIsNotNone(prep_first)
        self.assertEqual(prep_first["action"], "open_shop")

        prep_visited = self.scorer.predict_economy_action(
            gold=20, hp=80, stage_plane=2, stage_code="2-2", current_pop=6, max_pop=6,
            avg_board_star=1.5, primary_carry_star=2, pair_count=0,
            shop_open=False, round_shop_opened=True,
            allowed_actions=("hold_close", "open_shop"),
        )
        self.assertIsNotNone(prep_visited)
        self.assertEqual(prep_visited["action"], "hold_close")

        illegal_exp = self.scorer.predict_economy_action(
            gold=3, hp=15, stage_plane=2, stage_code="2-4", current_pop=7, max_pop=7,
            avg_board_star=1.0, primary_carry_star=1, pair_count=2,
            shop_open=True, round_shop_opened=True,
            allowed_actions=("hold_close", "buy_exp", "refresh_shop"),
        )
        self.assertIsNotNone(illegal_exp)
        self.assertEqual(float(illegal_exp["probs"]["buy_exp"]), 0.0)
        self.assertEqual(float(illegal_exp["probs"]["open_shop"]), 0.0)

    def test_08_shop_occlusion_shortage_guard_and_live_model_wiring(self) -> None:
        """商店遮挡下不得因 current_pop 低报而触发缺人补齐乱买，且残血 2-4 由 v2.1 模型触发 refresh_shop。"""
        from core.decision.mechanics.ledger_models import FieldSlotState
        from core.decision.rules.shop_rules import ShopRules

        field = [
            FieldSlotState(slot_id=i, role_name=nm, star=1, is_occupied=True, center=(400 + i * 80, 450))
            for i, nm in enumerate(("那刻夏", "雪衣", "寒鸦", "丹恒", "风堇"))
        ]
        junk_shop = [
            {"role_name": "流萤", "cost": 4, "center": (500, 900), "box": [480, 880, 520, 920]},
            {"role_name": "罗刹", "cost": 3, "center": (650, 900), "box": [630, 880, 670, 920]},
        ]
        # Pass occluded current_pop=3 while field actually has 5 occupied units (max_pop=5)
        plan = ShopRules.plan_shop_decision(
            self.engine,
            bench_units=[],
            shop_cards=junk_shop,
            field_units=field,
            current_gold=24,
            current_pop=3,
            max_pop=5,
            player_hp=15,
            stage="2-4",
            round_num=9,
        )
        acts = plan.get("actions") or []
        self.assertTrue(acts, "expected a shop decision action")
        act_types = [a.get("action_type") or a.get("action") for a in acts]
        self.assertNotIn("buy", act_types, f"occluded current_pop=3 must not trigger shortage filler buy: {plan}")
        self.assertIn("v2.1 model economy", str(acts[0].get("reason", "")))

        # Mirror last match 2-4 crisis: lv7, 1-star board, HP=15, 24G -> v2.1 model must choose refresh_shop over buy_exp
        field_lv7 = [
            FieldSlotState(slot_id=i, role_name=nm, star=1, is_occupied=True, center=(300 + i * 70, 450))
            for i, nm in enumerate(("那刻夏", "雪衣", "寒鸦", "丹恒", "风堇", "三月七", "佩拉"))
        ]
        plan_lv7 = ShopRules.plan_shop_decision(
            self.engine,
            bench_units=[],
            shop_cards=junk_shop,
            field_units=field_lv7,
            current_gold=24,
            current_pop=7,
            max_pop=7,
            player_hp=15,
            stage="2-4",
            round_num=9,
        )
        acts_lv7 = plan_lv7.get("actions") or []
        self.assertTrue(acts_lv7)
        self.assertEqual(
            acts_lv7[0].get("action_type") or acts_lv7[0].get("action"),
            "refresh_shop",
            f"low-HP lv7 1-star board should refresh_shop via v2.1 model: {plan_lv7}",
        )


if __name__ == "__main__":
    unittest.main()
