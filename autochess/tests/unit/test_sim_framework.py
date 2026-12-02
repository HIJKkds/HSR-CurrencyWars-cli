# -*- coding: utf-8 -*-
"""
autochess/tests/unit/test_sim_framework.py - 货币战争无头运营仿真框架 + 社区样本校准 + 策略 OCR 容错测试
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_AUTOCHESS_ROOT = Path(__file__).resolve().parents[2]
if str(_AUTOCHESS_ROOT) not in sys.path:
    sys.path.insert(0, str(_AUTOCHESS_ROOT))

from core.season.fuzzy_matcher import FuzzyCardMatcher
from sim.calibrator import evaluate_community_benchmarks, load_community_samples
from sim.data_loader import load_sim_data
from sim.environment import CurrencyWarSimEnv
from sim.policy_adapter import RealPolicySimAgent
from sim.runner import compare_configs, run_simulation_batch
from sim.schemas import SimConfig, SimShopSlot


class TestSimEconomyAndCardPoolRules(unittest.TestCase):
    """验证用户确认的底层经济、卡池与晶矿异步规则不变量。"""

    def setUp(self) -> None:
        self.bundle = load_sim_data()

    def test_initial_level_interest_and_win_streak_rules(self) -> None:
        env = CurrencyWarSimEnv(SimConfig(seed=101), bundle=self.bundle)
        # 初始 Lv3
        self.assertEqual(env.level, 3)
        self.assertEqual(env.max_pop, 3)

        # 利息：每 10 金币 +1，最高 +5
        self.assertEqual(env.compute_interest(0), 0)
        self.assertEqual(env.compute_interest(9), 0)
        self.assertEqual(env.compute_interest(10), 1)
        self.assertEqual(env.compute_interest(29), 2)
        self.assertEqual(env.compute_interest(50), 5)
        self.assertEqual(env.compute_interest(95), 5)

        # 连胜：1->+1, 2->+2, >=3->+3；失败清零
        self.assertEqual(env.compute_win_streak_bonus(0), 0)
        self.assertEqual(env.compute_win_streak_bonus(1), 1)
        self.assertEqual(env.compute_win_streak_bonus(2), 2)
        self.assertEqual(env.compute_win_streak_bonus(3), 3)
        self.assertEqual(env.compute_win_streak_bonus(7), 3)

    def test_nine_copy_pool_and_crystal_drop_async_with_unrefreshed_shop(self) -> None:
        env = CurrencyWarSimEnv(SimConfig(seed=202), bundle=self.bundle)
        self.assertEqual(env.pool.copies_per_card, 9)
        self.assertTrue(env.pool.crystal_drop_independent_of_shop)

        # 挑一个 1 费角色
        one_cost_spec = env.pool.chars_by_cost[1][0]
        hero = one_cost_spec.name

        # 先给玩家 8 张（合出 2 个 2★ + 2 个 1★），同时让第 9 张停留在未刷新商店中
        for _ in range(8):
            env.add_hero_to_roster(one_cost_spec)
        env.pool.remaining[hero] = 0
        env.shop_slots = [
            SimShopSlot(slot_idx=0, role_name=hero, cost=1, bonds=one_cost_spec.bonds, purchased=False, drawn_from_pool=True)
        ]

        # 晶矿掉落不受未刷新商店锁定，直接补齐第 9 张触发 3★
        env.add_hero_to_roster(one_cost_spec)
        self.assertIn(hero, env.get_three_star_roles())

        # 关键断言：未刷新的当前商店依然保留该角色槽位！
        self.assertEqual(env.shop_slots[0].role_name, hero)
        self.assertFalse(env.shop_slots[0].purchased)

        # 一旦执行刷新商店，已 3★ 角色不再出现在新刷出的商店中
        env.refresh_shop(free=True)
        self.assertNotIn(hero, [s.role_name for s in env.shop_slots])

    def test_bwiki_real_shop_odds_loaded(self) -> None:
        odds_lv4 = self.bundle.shop_odds["level_cost_odds"]["4"]
        odds_lv10 = self.bundle.shop_odds["level_cost_odds"]["10"]
        self.assertEqual(sum(odds_lv4.values()), 100)
        self.assertEqual(sum(odds_lv10.values()), 100)
        self.assertEqual(int(odds_lv10["5"]), 25)


class TestHeadlessPolicySimulation(unittest.TestCase):
    """验证真实 CurrencyWarPolicyEngine 接入仿真器能够稳定跑完 1-1 ~ 3-7 并复现 A/B 对照。"""

    def test_single_episode_deterministic_and_ab_compare(self) -> None:
        cfg_a = SimConfig(
            difficulty="standard",
            adventure="绯绯狐",
            affixes=["第二位面强化"],
            seed=77,
            enable_lineup_model=False,
            policy_overrides={"buy_score_threshold": 100.0},
        )
        cfg_b = SimConfig(
            difficulty="standard",
            adventure="绯绯狐",
            affixes=["第二位面强化"],
            seed=77,
            enable_lineup_model=False,
            policy_overrides={"buy_score_threshold": 120.0},
        )

        # 同种子两次运行结果完全确定一致
        res1 = run_simulation_batch(cfg_a, episodes=2, base_seed=77)
        res2 = run_simulation_batch(cfg_a, episodes=2, base_seed=77)
        self.assertEqual(res1["metrics"]["avg_final_hp"], res2["metrics"]["avg_final_hp"])
        self.assertEqual(res1["summaries"][0].final_stage, res2["summaries"][0].final_stage)
        self.assertGreater(res1["summaries"][0].rounds_played, 0)

        # 配对 A/B 对照正常产出指标差分
        cmp = compare_configs("t100", cfg_a, "t120", cfg_b, episodes=2, base_seed=77)
        self.assertIn("delta(t120 - t100)", cmp)
        self.assertEqual(cmp["episodes"], 2)


class TestCommunitySamplesAndOcrHardening(unittest.TestCase):
    """验证社区高段位 A8 SSS 样本加载校准，以及策略卡 OCR 残缺描述模糊纠错。"""

    def test_community_a8_sss_benchmarks(self) -> None:
        samples = load_community_samples()
        self.assertGreaterEqual(len(samples), 3)
        evals = evaluate_community_benchmarks()
        self.assertEqual(len(evals), len(samples))
        for item in evals:
            self.assertGreater(item["team_power"], 0.0)
            self.assertGreater(item["boss_3_7_power"], 0.0)
            # 真实 A8 SSS 满血通关阵容理论战力应超过 3-7 首领门槛
            self.assertGreaterEqual(item["power_ratio"], 0.95)

    def test_strategy_ocr_garbled_description_fallback(self) -> None:
        matcher = FuzzyCardMatcher(
            db_filename="investment_strategy_weights.json",
            kind_label="策略",
        )
        # 模拟晚间日志中的残缺/形近字 OCR 文本（如 `会币` -> `金币`、`随机的同费用` 漏字）
        sample_title = next(
            (t for t, info in matcher.entries.items() if len(str(info.get("description", ""))) >= 14),
            None,
        )
        self.assertIsNotNone(sample_title)
        desc = str(matcher.entries[sample_title]["description"])
        # 人为注入 OCR 噪点与形近字（去掉首尾、替换“金币”为“会币”、插一个错字）
        corrupted = desc[1:16].replace("金币", "会币")
        if len(corrupted) >= 6:
            corrupted = corrupted[:3] + "久" + corrupted[4:]
        matched, score = matcher.match(corrupted)
        self.assertIsNotNone(matched)
        self.assertGreaterEqual(score, 0.56)


if __name__ == "__main__":
    unittest.main()
