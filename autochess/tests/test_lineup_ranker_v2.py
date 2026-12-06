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
from core.ml.feature_extractor import FEATURE_NAMES, LineupFeatureExtractor


class TestLineupRankerV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = CurrencyWarPolicyEngine()
        cls.scorer = LineupModelScorer(policy_engine=cls.engine)
        cls.meta_path = AUTOCHESS_ROOT / "data" / "ml" / "models" / "lineup_ranker.meta.json"
        cls.meta = json.loads(cls.meta_path.read_text(encoding="utf-8"))

    def test_00_model_loaded_and_v2_contract(self) -> None:
        self.assertTrue(self.scorer.is_available, "v2.0 ONNX 模型未能正常加载")
        self.assertEqual(self.meta.get("schema_version"), "2.0")
        self.assertEqual(list(self.meta.get("feature_names") or []), list(FEATURE_NAMES))
        self.assertLess(float(self.meta.get("onnx_max_abs_diff", 1.0)), 1e-5)
        self.assertLess(float(self.meta.get("single_vs_batch_diff", 1.0)), 1e-5)
        self.assertTrue(bool(self.meta.get("extreme_input_finite", False)))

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


if __name__ == "__main__":
    unittest.main()
