# -*- coding: utf-8 -*-
"""
cw_sim/tests/test_cw_sim.py - 独立货币战争仿真框架 (cw_sim) 单元测试（零 autochess 依赖）
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cw_sim import (
    DEFAULT_POLICY_DNA,
    DualAxisCombatModel,
    HeuristicSelfPlayAgent,
    RandomBaselineAgent,
    SimConfig,
    SimMineralOrb,
    SimShopSlot,
    StandaloneCurrencyWarEnv,
    compare_dna,
    evaluate_calibration_suite,
    evolve_policy_dna,
    export_self_play_dataset,
    load_sim_data,
    run_batch,
)
from cw_sim.calibrator import (
    NEG_MAX_WIN_PROB,
    POS_MAX_CLEAR_TIME_RATIO,
    POS_MIN_WIN_PROB,
    build_concentration_board,
    evaluate_concentration_sweep,
)
from cw_sim.combat_model import SURVIVAL_SF_FLOOR, SURVIVAL_WIPE_GATE
from cw_sim.self_play import export_ranking_pairs


class TestStandaloneIndependenceAndRules(unittest.TestCase):
    """验证 cw_sim 100% 独立于 autochess 且严格满足全部底层机制。"""

    def setUp(self) -> None:
        self.bundle = load_sim_data()

    def test_zero_autochess_dependency_and_rich_data(self) -> None:
        self.assertNotIn("core.decision.currency_war_policy", sys.modules)
        self.assertGreaterEqual(len(self.bundle.characters), 50)
        self.assertGreaterEqual(len(self.bundle.bond_tiers), 20)
        self.assertGreaterEqual(len(self.bundle.affix_effects), 40)
        self.assertGreaterEqual(len(self.bundle.strategy_cards), 100)
        self.assertEqual(len(self.bundle.stage_flow), 23)

    def test_economy_lv3_streak_and_interest_invariants(self) -> None:
        env = StandaloneCurrencyWarEnv(SimConfig(seed=11), bundle=self.bundle)
        self.assertEqual(env.level, 3)
        self.assertEqual(env.max_pop, 3)

        # 连胜：1->1, 2->2, >=3->3，失败归零
        self.assertEqual(env.compute_win_streak_bonus(0), 0)
        self.assertEqual(env.compute_win_streak_bonus(1), 1)
        self.assertEqual(env.compute_win_streak_bonus(2), 2)
        self.assertEqual(env.compute_win_streak_bonus(3), 3)
        self.assertEqual(env.compute_win_streak_bonus(6), 3)

        # 利息：每 10 金币 +1，上限 +5
        self.assertEqual(env.compute_interest(9), 0)
        self.assertEqual(env.compute_interest(10), 1)
        self.assertEqual(env.compute_interest(49), 4)
        self.assertEqual(env.compute_interest(50), 5)
        self.assertEqual(env.compute_interest(120), 5)

    def test_nine_copy_pool_and_crystal_drop_async_shop(self) -> None:
        env = StandaloneCurrencyWarEnv(SimConfig(seed=22), bundle=self.bundle)
        self.assertEqual(env.pool.copies_per_card, 9)
        spec = env.pool.chars_by_cost[1][0]
        hero = spec.name

        for _ in range(8):
            env.add_hero_to_roster(spec)
        env.pool.remaining[hero] = 0
        env.shop_slots = [
            SimShopSlot(slot_idx=0, role_name=hero, cost=1, bonds=spec.bonds, purchased=False, drawn_from_pool=True)
        ]

        # 晶矿英雄球掉落使角色合成 3★，未刷新的商店仍保留该卡
        env.open_mineral_orbs([SimMineralOrb(kind="hero", value=hero)])
        self.assertIn(hero, env.get_three_star_roles())
        self.assertEqual(env.shop_slots[0].role_name, hero)
        self.assertFalse(env.shop_slots[0].purchased)

        # 刷新商店后，已 3★ 角色不再被刷出
        env.refresh_shop(free=True)
        self.assertNotIn(hero, [s.role_name for s in env.shop_slots])

    def test_affix_financing_crisis_and_wrench_detach(self) -> None:
        env = StandaloneCurrencyWarEnv(
            SimConfig(seed=33, affixes=["融资危机", "开局不利"]),
            bundle=self.bundle,
        )
        self.assertEqual(env.refresh_cost, 3)
        # BWIKI 真实口径：开局不利 = 生命值 -20（100 -> 80），已与 effect_parser 对齐
        self.assertEqual(env.hp, 80)

        spec = next(iter(self.bundle.characters.values()))
        env.add_hero_to_roster(spec)
        u = env.bench_units[0]
        env.deploy_unit(u.uid)
        env.bag_items = ["折叠小刀", "量产型装甲", "以太钻头"]
        env.equip_bag_item(0, u.uid)
        env.equip_bag_item(0, u.uid)  # 自动合成为进阶装备
        self.assertEqual(len(u.equipped_items), 1)

        env.wrench_count = 1
        detached = env.use_wrench_detach(u.uid)
        self.assertEqual(len(detached), 1)
        self.assertEqual(len(u.equipped_items), 0)
        self.assertIn(detached[0], env.bag_items)


class TestSurvivalCollapseModel(unittest.TestCase):
    """阵线崩溃（Survival Collapse）分段模型：单调性、连续性、量级与地板。"""

    def setUp(self) -> None:
        self.bundle = load_sim_data()
        self.cm = DualAxisCombatModel(self.bundle)

    def test_collapse_factor_monotone_and_continuous(self) -> None:
        ratios = [i / 100.0 for i in range(3, 401)]
        sfs = [self.cm.survival_collapse_factor(1.0, r) for r in ratios]
        for a, b in zip(sfs, sfs[1:]):
            self.assertGreaterEqual(b, a - 1e-9, "survival_factor 必须随阵线存活比单调不减")
        for v in sfs:
            self.assertGreaterEqual(v, SURVIVAL_SF_FLOOR - 1e-12)
            self.assertLessEqual(v, 1.06 + 1e-12)

        # s = 1.0 附近必须连续（不出现"过一秒突然团灭"的硬跳变）
        self.assertAlmostEqual(self.cm.survival_collapse_factor(1.0, 0.999), 
                               self.cm.survival_collapse_factor(1.0, 1.001), delta=0.01)
        # 团灭门控阈值处也连续
        self.assertAlmostEqual(self.cm.survival_collapse_factor(1.0, SURVIVAL_WIPE_GATE - 1e-6),
                               self.cm.survival_collapse_factor(1.0, SURVIVAL_WIPE_GATE + 1e-6), delta=0.01)

    def test_collapse_factor_penalizes_glass_line_hard(self) -> None:
        # 玻璃队（8 纯输出 0 生存）在 A8_20 3-7 的存活比约 0.63，旧公式只给 0.77 效率（胜率 0.77）
        # 新公式必须把有效输出压到 0.6 以下，使其无法在倒计时内清场。
        self.assertLessEqual(self.cm.survival_collapse_factor(1.0, 0.626), 0.60)
        # 深度崩溃（< 30% 存活时间）必须被门控到接近团灭
        self.assertLessEqual(self.cm.survival_collapse_factor(1.0, 0.30), 0.25)
        self.assertLessEqual(self.cm.survival_collapse_factor(1.0, 0.10), 0.10)
        # 充分续航（>= 清场时间）不额外惩罚，且过度续航有上限奖励
        self.assertGreaterEqual(self.cm.survival_collapse_factor(1.0, 1.0), 0.999)
        self.assertLessEqual(self.cm.survival_collapse_factor(1.0, 9.0), 1.06)


class TestCombatCalibrationAndSelfPlay(unittest.TestCase):
    """验证双轴战斗公式校准、高速自博弈、进化迭代与训练数据导出。"""

    def setUp(self) -> None:
        self.bundle = load_sim_data()

    def test_a8_sss_calibration_separation(self) -> None:
        report = evaluate_calibration_suite(self.bundle)
        self.assertTrue(
            report["calibration_passed"],
            f"Calibration failed: {json.dumps(report, ensure_ascii=False)}",
        )
        self.assertGreaterEqual(report["positive_avg_win_prob"], POS_MIN_WIN_PROB)
        self.assertLessEqual(report["negative_avg_win_prob"], NEG_MAX_WIN_PROB)
        self.assertGreaterEqual(report["separation_gap"], 0.70)

        # 每一份真实 A8 SSS 满血样本都必须单独达标（不允许靠平均分掩盖个例崩盘）
        self.assertEqual(len(report["positives"]), 3)
        for pos in report["positives"]:
            self.assertGreaterEqual(pos["win_prob"], POS_MIN_WIN_PROB, pos["id"])
            self.assertLessEqual(pos["clear_time_ratio"], POS_MAX_CLEAR_TIME_RATIO, pos["id"])
            self.assertTrue(pos["passed"], pos["id"])
        self.assertGreaterEqual(report["worst_positive_win_prob"], POS_MIN_WIN_PROB)
        self.assertLessEqual(report["max_positive_clear_time_ratio"], POS_MAX_CLEAR_TIME_RATIO)

    def test_all_five_negatives_fail_hard(self) -> None:
        report = evaluate_calibration_suite(self.bundle)
        negs = {n["id"]: n for n in report["negatives"]}
        self.assertEqual(len(negs), 5)
        self.assertIn("neg_no_sustain_glass", negs)
        self.assertIn("neg_scattered_items", negs)

        for name, neg in negs.items():
            self.assertLessEqual(neg["win_prob"], NEG_MAX_WIN_PROB, f"{name} 仍在首领战中有过高胜率")
            self.assertTrue(neg["passed"], name)

        # 曾经的瑕疵样本：8 纯输出 0 生存玻璃队必须被硬性压制
        glass = negs["neg_no_sustain_glass"]
        self.assertLessEqual(glass["win_prob"], 0.35)
        self.assertGreater(glass["clear_time_ratio"], 1.0)
        self.assertLessEqual(glass["survival_factor"], 0.60)

        # 装备散乱平摊：主 C 裸装、同样 12 件装备全在 1 费挂件身上
        scattered = negs["neg_scattered_items"]
        self.assertLessEqual(scattered["win_prob"], 0.35)
        self.assertEqual(scattered["items"], 12)

    def test_equipment_concentration_monotonicity(self) -> None:
        sweep = evaluate_concentration_sweep(self.bundle)
        rows = sweep["rows"]
        self.assertEqual([r["carry_items"] for r in rows], [0, 1, 2, 3])
        # 装备总量必须恒定，才能把"集中度"隔离成唯一自变量
        self.assertTrue(sweep["item_budget_constant"], rows)
        self.assertEqual({r["total_items"] for r in rows}, {12})
        self.assertTrue(sweep["monotonic_in_win_prob"], rows)

        probs = [r["win_prob"] for r in rows]
        for a, b in zip(probs, probs[1:]):
            self.assertGreaterEqual(b, a - 1e-9, f"胜率未随主C装备集中度单调递增: {probs}")

        self.assertLessEqual(sweep["scattered_win_prob"], 0.35)
        self.assertGreaterEqual(sweep["concentrated_win_prob"], 0.85)
        self.assertGreaterEqual(sweep["concentration_spread"], 0.40)

        # 板子本身自洽：主 C 装备件数就是 carry_items，其余 12-k 件必须落在别处
        for k in (0, 1, 3):
            units, total = build_concentration_board(self.bundle, k)
            self.assertEqual(total, 12)
            self.assertEqual(len(units[0].equipped_items), k)
            self.assertEqual(sum(len(u.equipped_items) for u in units[1:]), 12 - k)

    def test_community_alias_resolution_avoids_underestimation(self) -> None:
        # 社区样本里写的是简写（开拓者 / 三月七），数据里是觉醒全名；
        # 解析必须命中真实 spec，否则会回退成"3 费无职责无羁绊"并系统性低估第 3 份样本。
        from cw_sim.calibrator import _resolve_spec

        self.assertEqual(_resolve_spec(self.bundle, "开拓者").name, "开拓者·欢愉")
        self.assertEqual(_resolve_spec(self.bundle, "三月七").name, "三月七·巡猎")
        self.assertEqual(_resolve_spec(self.bundle, "三月七").cost, 1)
        # 官方 resolve_character 优先；中点变体仍要能兜住（data_loader 未必覆盖 •/· 差异）
        self.assertTrue(callable(getattr(self.bundle, "resolve_character", None)))
        self.assertEqual(_resolve_spec(self.bundle, "遐蝶").name, "遐蝶")
        self.assertIsNone(_resolve_spec(self.bundle, "绝对不存在的角色名"))

        s3 = next(s for s in self.bundle.community_samples if "zhoutiange" in str(s.get("id")))
        names = [str(u.get("role_name")) for u in s3["lineup"]]
        self.assertIn("三月七", names)
        self.assertIn("开拓者", names)
        # 两个简写都必须解析成真实角色（cost 不再退化为默认 3）
        self.assertEqual(_resolve_spec(self.bundle, "三月七").cost, 1)
        self.assertIn("开拓银轨", _resolve_spec(self.bundle, "开拓者").bonds)

    def test_cross_seed_and_hashseed_determinism(self) -> None:
        # (a) 同种子重复运行必须逐位一致
        a = run_batch(episodes=6, base_seed=321, difficulty="A8_20", bundle=self.bundle)["metrics"]
        b = run_batch(episodes=6, base_seed=321, difficulty="A8_20", bundle=self.bundle)["metrics"]
        for key in ("clear_rate", "sss_rate", "avg_final_hp", "avg_wins", "grade_distribution"):
            self.assertEqual(a[key], b[key], key)

        # (b) 跨进程 PYTHONHASHSEED=1 / =2 必须完全一致（集合遍历序不得影响结果）
        script = (
            "import hashlib, json, tempfile\n"
            "from pathlib import Path\n"
            "from cw_sim.self_play import run_batch, export_ranking_pairs\n"
            "m = run_batch(episodes=6, base_seed=321, difficulty='A8_20')['metrics']\n"
            "td = Path(tempfile.mkdtemp()) / 'p.jsonl'\n"
            "rep = export_ranking_pairs(td, episodes=6, base_seed=321)\n"
            "fp = {'clear': m['clear_rate'], 'sss': m['sss_rate'], 'hp': m['avg_final_hp'],\n"
            "      'grades': m['grade_distribution'], 'rows': rep['rows_written'],\n"
            "      'md5': hashlib.md5(td.read_bytes()).hexdigest()}\n"
            "print(json.dumps(fp, sort_keys=True, ensure_ascii=False))\n"
        )
        fingerprints = []
        for hashseed in ("1", "2"):
            env = dict(os.environ, PYTHONHASHSEED=hashseed, PYTHONIOENCODING="utf-8")
            proc = subprocess.run(
                [sys.executable, "-c", script],
                cwd=str(_REPO_ROOT), env=env,
                capture_output=True, text=True, timeout=600,
            )
            self.assertEqual(proc.returncode, 0, f"PYTHONHASHSEED={hashseed} 子进程失败: {proc.stderr[-1500:]}")
            fingerprints.append(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(fingerprints[0], fingerprints[1], "PYTHONHASHSEED 影响结果，仍存在集合遍历非确定性")

    def test_heuristic_beats_random_and_is_fast(self) -> None:
        res_h = run_batch(episodes=20, base_seed=100, difficulty="A8_20", bundle=self.bundle)
        res_r = run_batch(episodes=20, base_seed=100, difficulty="A8_20", use_random_baseline=True, bundle=self.bundle)
        self.assertGreater(res_h["metrics"]["fitness_score"], res_r["metrics"]["fitness_score"])
        # 吞吐量只作"蒙特卡洛管线未退化成逐帧模拟"的活性下限：
        # (a) 主判据用【进程 CPU 时间】口径，同机并行跑其他重任务时墙钟被抢占不会造成假失败；
        # (b) 墙钟只保留极宽松的存活下限，用于捕捉整体卡死/退化成逐帧模拟。
        self.assertGreater(res_h["metrics"]["episodes_per_cpu_sec"], 1.5)
        self.assertGreater(res_h["metrics"]["episodes_per_sec"], 0.2)
        # 阵线崩溃模型收紧后，启发式智能体仍应保持可观的通关能力（管线不能整体失效）
        self.assertGreaterEqual(res_h["metrics"]["clear_rate"], 0.3)

    def test_dna_evolution_train_val_blind_split(self) -> None:
        val_seed = 987654
        evo = evolve_policy_dna(
            generations=2,
            population_size=3,
            episodes_per_eval=8,
            val_episodes=5,
            difficulty="A8_20",
            seed=123,
            val_seed=val_seed,
            bundle=self.bundle,
        )
        self.assertEqual(evo["val_seed"], val_seed)
        self.assertEqual(evo["val_episodes"], 5)
        self.assertEqual(len(evo["history"]), 2)
        self.assertIn("best_val_metrics", evo)
        self.assertIn("mean_train_val_gap", evo)

        for gen_rec in evo["history"]:
            # 训练/验证种子必须完全隔离
            self.assertEqual(gen_rec["val_base_seed"], val_seed)
            self.assertNotEqual(gen_rec["train_base_seed"], gen_rec["val_base_seed"])
            self.assertEqual(gen_rec["val_episodes"], 5)
            # 每代都要有 train / val 双打分，且 overfit_gap 口径一致
            for key in ("train_fitness", "val_fitness", "baseline_val_fitness", "overfit_gap"):
                self.assertIn(key, gen_rec)
                self.assertTrue(math.isfinite(float(gen_rec[key])), key)
            self.assertAlmostEqual(
                float(gen_rec["overfit_gap"]),
                round(float(gen_rec["train_fitness"]) - float(gen_rec["val_fitness"]), 3),
                delta=1e-6,
            )
            self.assertGreaterEqual(float(gen_rec["best_fitness"]), float(gen_rec["baseline_fitness"]) - 1e-6)

    def test_dna_evolution_and_jsonl_export(self) -> None:
        evo = evolve_policy_dna(
            generations=2, population_size=4, episodes_per_eval=10,
            difficulty="A8_20", seed=77, bundle=self.bundle,
        )
        self.assertEqual(len(evo["history"]), 2)
        for gen_rec in evo["history"]:
            self.assertGreaterEqual(gen_rec["best_fitness"], gen_rec["baseline_fitness"] - 1e-6)

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "traj.jsonl"
            exp = export_self_play_dataset(out_p, episodes=5, base_seed=50, difficulty="A8_20", bundle=self.bundle)
            self.assertTrue(out_p.is_file())
            self.assertGreater(exp["rows_written"], 50)
            first_row = json.loads(out_p.read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("outcome_reward", first_row)
            self.assertIn("field_units", first_row)

    def test_export_ranking_pairs_for_lineup_ranker(self) -> None:
        required = {
            "stage_id", "winner_board", "loser_board", "winner_bonds", "loser_bonds",
            "winner_reward", "loser_reward", "role_value_delta",
        }
        with tempfile.TemporaryDirectory() as td:
            # --- Pairwise ---
            p_pw = Path(td) / "pairs.jsonl"
            rep = export_ranking_pairs(
                p_pw, episodes=24, base_seed=42, difficulty="A8_20",
                realism="realistic", realism_overrides={"enemy_ehp_soft_mult": 1.15, "auto_affix_count": 2, "action_budget_per_round": 18},
                winner_min_hp=25,
                bundle=self.bundle,
            )
            self.assertTrue(p_pw.is_file())
            self.assertEqual(rep["pair_format"], "pairwise")
            self.assertGreater(rep["winners_found"], 0)
            self.assertGreater(rep["losers_found"], 0)
            self.assertGreater(rep["rows_written"], 0)
            self.assertGreaterEqual(rep["shared_stages"], 1)

            rows = [json.loads(line) for line in p_pw.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), rep["rows_written"])
            stage_ids = {s.get("stage_id") for s in self.bundle.stage_flow}
            for row in rows:
                self.assertTrue(required.issubset(set(row)), sorted(set(row)))
                self.assertIn(row["stage_id"], stage_ids)
                self.assertGreater(len(row["winner_board"]), 0)
                self.assertGreater(len(row["loser_board"]), 0)
                self.assertIsInstance(row["winner_bonds"], dict)
                self.assertIsInstance(row["loser_bonds"], dict)
                self.assertGreater(row["winner_reward"], row["loser_reward"])
                self.assertGreater(row["reward_margin"], 0.0)
                self.assertGreater(len(row["role_value_delta"]), 0)
                for k, v in row["role_value_delta"].items():
                    self.assertIsInstance(k, str)
                    self.assertTrue(math.isfinite(float(v)))
                # 强样本必须真的更强：胜率/血量层面不得反转
                self.assertGreaterEqual(row["winner_meta"]["final_hp"], 25)
                self.assertTrue(
                    row["loser_meta"]["final_hp"] <= 20 or row["loser_meta"]["rank_grade"] == "FAIL"
                )

            # --- Listwise ---
            p_lw = Path(td) / "lists.jsonl"
            rep_lw = export_ranking_pairs(
                p_lw, episodes=24, base_seed=42, difficulty="A8_20",
                pair_format="listwise",
                realism="realistic", realism_overrides={"enemy_ehp_soft_mult": 1.15, "auto_affix_count": 2, "action_budget_per_round": 18},
                winner_min_hp=25,
                bundle=self.bundle,
            )
            self.assertEqual(rep_lw["pair_format"], "listwise")
            self.assertGreater(rep_lw["rows_written"], 0)
            lrows = [json.loads(line) for line in p_lw.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lrows), rep_lw["rows_written"])
            for row in lrows:
                self.assertIn("ranked_boards", row)
                self.assertGreaterEqual(row["group_size"], 2)
                self.assertEqual(len(row["ranked_boards"]), row["group_size"])
                rewards = [b["reward"] for b in row["ranked_boards"]]
                self.assertEqual(rewards, sorted(rewards, reverse=True), "listwise 必须按 reward 降序")
                self.assertEqual(row["rewards_desc"], rewards)
                for b in row["ranked_boards"]:
                    self.assertGreater(len(b["board"]), 0)
                    self.assertIn(b["label"], ("win", "lose"))

            # 非法格式必须显式报错，而不是静默产出错误文件
            with self.assertRaises(ValueError):
                export_ranking_pairs(Path(td) / "bad.jsonl", episodes=2, base_seed=1,
                                     pair_format="triplet", bundle=self.bundle)


class TestRealismPenaltiesAndDedupGuard(unittest.TestCase):
    """验证重复同名角色上阵拦截与真实对局失误/操作落后惩罚模型。"""

    def setUp(self) -> None:
        self.bundle = load_sim_data()

    def test_duplicate_same_role_deploy_blocked_but_twins_allowed(self) -> None:
        env = StandaloneCurrencyWarEnv(SimConfig(seed=51), bundle=self.bundle)
        spec = sorted(self.bundle.characters.values(), key=lambda s: s.name)[0]
        env.add_hero_to_roster(spec)
        env.add_hero_to_roster(spec)
        u1, u2 = env.bench_units[0], env.bench_units[1]
        self.assertTrue(env.deploy_unit(u1.uid))
        self.assertFalse(env.deploy_unit(u2.uid), "默认不允许两名同名角色同时上阵")
        self.assertEqual(len(env.field_units), 1)

        # 丹恒双形态（饮月 + 腾荒）属于不同卡，允许同时上阵
        dh1 = self.bundle.characters.get("丹恒·饮月")
        dh2 = self.bundle.characters.get("丹恒·腾荒")
        if dh1 and dh2:
            env2 = StandaloneCurrencyWarEnv(SimConfig(seed=52), bundle=self.bundle)
            env2.add_hero_to_roster(dh1)
            env2.add_hero_to_roster(dh2)
            self.assertTrue(env2.deploy_unit(env2.bench_units[0].uid))
            self.assertTrue(env2.deploy_unit(env2.bench_units[0].uid))
            self.assertEqual({u.role_name for u in env2.field_units}, {"丹恒·饮月", "丹恒·腾荒"})

    def test_realism_presets_apply_affixes_and_penalties_monotonically(self) -> None:
        with self.assertRaises(ValueError):
            StandaloneCurrencyWarEnv(SimConfig(seed=1, realism="unknown_mode"), bundle=self.bundle)

        env_r = StandaloneCurrencyWarEnv(SimConfig(seed=77, realism="realistic"), bundle=self.bundle)
        self.assertEqual(len(env_r.modifiers.active_affixes), 4, "realistic 模式应自动抽取 4 条 A8 词缀")
        self.assertLess(env_r.modifiers.team_dps_mult, 1.0)
        self.assertLess(env_r.modifiers.team_ehp_mult, 1.0)

        m_ideal = run_batch(episodes=25, base_seed=200, difficulty="A8_20", realism="ideal", bundle=self.bundle)["metrics"]
        m_real = run_batch(episodes=25, base_seed=200, difficulty="A8_20", realism="realistic", bundle=self.bundle)["metrics"]
        m_harsh = run_batch(episodes=25, base_seed=200, difficulty="A8_20", realism="harsh", bundle=self.bundle)["metrics"]

        self.assertEqual(m_real["realism"], "realistic")
        self.assertIn("avg_penalties", m_real)
        self.assertEqual(m_real["avg_penalties"]["auto_affixes"], 4.0)
        self.assertGreater(m_real["avg_penalties"]["shop_ocr_misses"], 0.0)
        self.assertGreater(m_real["avg_penalties"]["drag_failures"], 0.0)
        self.assertGreater(m_ideal["fitness_score"], m_real["fitness_score"])
        self.assertGreater(m_real["fitness_score"], m_harsh["fitness_score"])

    def test_realistic_mode_is_hashseed_deterministic(self) -> None:
        script = (
            "import json\n"
            "from cw_sim.self_play import run_batch\n"
            "m = run_batch(episodes=8, base_seed=42, difficulty='A8_20', realism='realistic')['metrics']\n"
            "fp = {'clear': m['clear_rate'], 'sss': m['sss_rate'], 'hp': m['avg_final_hp'],\n"
            "      'grades': m['grade_distribution'], 'pen': m.get('avg_penalties', {})}\n"
            "print(json.dumps(fp, sort_keys=True, ensure_ascii=False))\n"
        )
        fps = []
        for hashseed in ("1", "2"):
            env = dict(os.environ, PYTHONHASHSEED=hashseed, PYTHONIOENCODING="utf-8")
            proc = subprocess.run(
                [sys.executable, "-c", script],
                cwd=str(_REPO_ROOT), env=env,
                capture_output=True, text=True, timeout=600,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])
            fps.append(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(fps[0], fps[1], "realistic 模式下跨 PYTHONHASHSEED 仍必须逐位确定")

    def test_self_iteration_controller_and_mini_loop(self) -> None:
        from cw_sim.self_iterate import (
            realism_from_intensity,
            run_self_iteration,
            update_difficulty_intensity,
        )

        # 惩罚强度单调性与软性敌人等效血量 (+50%~+100%) 锚点对齐
        p0 = realism_from_intensity(0.0)
        p5 = realism_from_intensity(0.5)
        p10 = realism_from_intensity(1.0)
        p15 = realism_from_intensity(1.5)
        self.assertEqual(p0["auto_affix_count"], 0)
        self.assertEqual(p5["auto_affix_count"], 4)
        self.assertAlmostEqual(p5["enemy_ehp_soft_mult"], 1.65, places=3)
        self.assertAlmostEqual(p10["enemy_ehp_soft_mult"], 1.85, places=3)
        self.assertAlmostEqual(p15["enemy_ehp_soft_mult"], 2.00, places=3)
        self.assertGreater(p10["shop_ocr_miss_prob"], p5["shop_ocr_miss_prob"])

        # 50% 目标控制器：高于 50% 升压，低于 50% 降压，死区内不动
        nxt_up, d_up = update_difficulty_intensity(0.50, 0.65, target_clear_rate=0.50)
        nxt_dn, d_dn = update_difficulty_intensity(0.50, 0.35, target_clear_rate=0.50)
        nxt_eq, d_eq = update_difficulty_intensity(0.50, 0.51, target_clear_rate=0.50)
        self.assertGreater(d_up, 0.0)
        self.assertGreater(nxt_up, 0.50)
        self.assertLess(d_dn, 0.0)
        self.assertLess(nxt_dn, 0.50)
        self.assertEqual(d_eq, 0.0)
        self.assertEqual(nxt_eq, 0.50)

        # 轻量闭环烟雾测试（2 轮 × 12 局，单进程免开销）
        with tempfile.TemporaryDirectory() as td:
            rep = run_self_iteration(
                iterations=2,
                episodes_per_iter=12,
                population_size=3,
                val_episodes=10,
                difficulty="A8_20",
                target_clear_rate=0.50,
                initial_intensity=0.48,
                seed=99,
                workers=1,
                out_dir=Path(td),
                export_final_pairs=True,
                bundle=self.bundle,
            )
            self.assertEqual(len(rep["history"]), 2)
            self.assertTrue((Path(td) / "report.json").is_file())
            self.assertTrue((Path(td) / "best_model.json").is_file())
            self.assertIn("heldout_test_comparison", rep)

    def test_specialist_support_cerydra_skill_carry_synergy_and_gating(self) -> None:
        from cw_sim.schemas import SimActiveModifiers, SimUnit

        cm = DualAxisCombatModel(self.bundle)
        mods = SimActiveModifiers()
        sp_c = self.bundle.characters["刻律德菈"]
        sp_n = self.bundle.characters["那刻夏"]
        sp_f = self.bundle.characters["风堇"]
        sp_k = self.bundle.characters["卡芙卡"]

        def _mk(uid: int, spec, star: int = 2, zone: str = "front") -> SimUnit:
            return SimUnit(
                uid=uid, role_name=spec.name, cost=spec.cost, star=star,
                bonds=spec.bonds, role_types=spec.role_types, preferred_row=spec.preferred_row, zone=zone,
            )

        # (1) 战斗模型：刻律德菈 + 那刻夏 触发专辅定向协同；无战技主C乱上则被降效
        ev_paired = cm.evaluate_team(
            [_mk(1, sp_n, 2, "front"), _mk(2, sp_c, 2, "back"), _mk(3, sp_f, 2, "back")],
            mods, stage_id="2-5", plane=2,
        )
        ev_solo_n = cm.evaluate_team(
            [_mk(1, sp_n, 2, "front"), _mk(3, sp_f, 2, "back")],
            mods, stage_id="2-5", plane=2,
        )
        ev_unmatched = cm.evaluate_team(
            [_mk(1, sp_k, 2, "front"), _mk(2, sp_c, 2, "back"), _mk(3, sp_f, 2, "back")],
            mods, stage_id="2-5", plane=2,
        )
        self.assertEqual(ev_paired["breakdown"]["specialist_synergy_hits"], 1.0)
        self.assertGreater(ev_paired["team_dps"], ev_solo_n["team_dps"] * 1.38)
        self.assertEqual(ev_unmatched["breakdown"]["specialist_synergy_hits"], 0.0)

        # (2) 智能体选牌门控：有那刻夏时高分抢刻律德菈，无战技主C时不乱买刻律德菈
        agent = HeuristicSelfPlayAgent()
        env_with = StandaloneCurrencyWarEnv(SimConfig(seed=10), bundle=self.bundle)
        env_with.add_hero_to_roster(sp_n)
        sc_with = agent._score_role("刻律德菈", env_with, plane=1)

        env_without = StandaloneCurrencyWarEnv(SimConfig(seed=10), bundle=self.bundle)
        env_without.add_hero_to_roster(sp_k)
        sc_without = agent._score_role("刻律德菈", env_without, plane=1)
        self.assertGreater(sc_with, sc_without + 50.0)

    def test_carry_mismatched_item_penalized_and_wrench_cleaned(self) -> None:
        from cw_sim.schemas import SimActiveModifiers, SimUnit

        cm = DualAxisCombatModel(self.bundle)
        sp_herta = self.bundle.characters["大黑塔"]
        sp_feng = self.bundle.characters["风堇"]

        # (1) 战斗模型：大黑塔穿 信心注入器（辅助装）输出显著低于穿 高周波电锯（主C装）
        u_bad = SimUnit(
            uid=1, role_name=sp_herta.name, cost=sp_herta.cost, star=2,
            bonds=sp_herta.bonds, role_types=sp_herta.role_types, preferred_row="front",
            zone="front", equipped_items=["高周波电锯", "信心注入器"],
        )
        u_good = SimUnit(
            uid=1, role_name=sp_herta.name, cost=sp_herta.cost, star=2,
            bonds=sp_herta.bonds, role_types=sp_herta.role_types, preferred_row="front",
            zone="front", equipped_items=["高周波电锯", "火力风暴潮"],
        )
        u_sup_empty = SimUnit(
            uid=2, role_name=sp_feng.name, cost=sp_feng.cost, star=2,
            bonds=sp_feng.bonds, role_types=sp_feng.role_types, preferred_row="back",
            zone="back", equipped_items=[],
        )
        ev_bad = cm.evaluate_team([u_bad, u_sup_empty], SimActiveModifiers(), stage_id="2-5", plane=2)
        ev_good = cm.evaluate_team([u_good, u_sup_empty], SimActiveModifiers(), stage_id="2-5", plane=2)
        self.assertGreater(ev_good["team_dps"], ev_bad["team_dps"] * 1.15)

        # (2) 智能体拆装扳手：大黑塔身上有 信心注入器 + 高周波电锯，背包有 火力风暴潮 + 拆装扳手
        #     应直接拆大黑塔，把 信心注入器 禁回穿并转给风堇，同时把 高周波电锯 + 火力风暴潮 穿回大黑塔！
        env = StandaloneCurrencyWarEnv(SimConfig(seed=88), bundle=self.bundle)
        env.add_hero_to_roster(sp_herta)
        env.add_hero_to_roster(sp_feng)
        herta_u, feng_u = env.bench_units[0], env.bench_units[1]
        env.deploy_unit(herta_u.uid, row="front")
        env.deploy_unit(feng_u.uid, row="back")
        herta_u.equipped_items = ["高周波电锯", "信心注入器"]
        env.bag_items = ["火力风暴潮"]
        env.wrench_count = 1

        agent = HeuristicSelfPlayAgent()
        acts = agent._manage_equipment(env, plane=2)
        self.assertTrue(any(a.startswith("wrench_clean:大黑塔") for a in acts), acts)
        self.assertNotIn("信心注入器", herta_u.equipped_items)
        self.assertIn("高周波电锯", herta_u.equipped_items)
        self.assertIn("火力风暴潮", herta_u.equipped_items)
        self.assertIn("信心注入器", feng_u.equipped_items)

    def test_unrelated_pure_carry_crowding_and_triad_compatibility(self) -> None:
        """黑盒物理测试：无关纯主 C（如大黑塔+波提欧）在中后期受资源拥挤惩罚，显著弱于「单主C+适配辅助/生存」。"""
        from cw_sim.schemas import SimActiveModifiers, SimUnit

        cm = DualAxisCombatModel(self.bundle)
        sp_herta = self.bundle.characters["大黑塔"]
        sp_boothill = self.bundle.characters["波提欧"]
        sp_lingsha = self.bundle.characters["灵砂"]
        sp_sunday = self.bundle.characters["星期日"]

        def _mk(uid: int, sp, zone: str, star: int = 2, items=None) -> SimUnit:
            return SimUnit(
                uid=uid, role_name=sp.name, cost=sp.cost, star=star,
                bonds=sp.bonds, role_types=sp.role_types, preferred_row=sp.preferred_row,
                zone=zone, equipped_items=list(items or []),
            )

        base_carry = _mk(1, sp_herta, "front", star=2, items=["高周波电锯", "火力风暴潮"])
        base_sus = _mk(2, sp_lingsha, "back", star=2)
        board_with_unrel = [base_carry, base_sus, _mk(3, sp_boothill, "front", star=2)]
        board_with_compat_sup = [base_carry, base_sus, _mk(3, sp_sunday, "back", star=2)]

        ev_unrel = cm.evaluate_team(board_with_unrel, SimActiveModifiers(), stage_id="3-4", plane=3)
        ev_compat = cm.evaluate_team(board_with_compat_sup, SimActiveModifiers(), stage_id="3-4", plane=3)
        self.assertEqual(ev_unrel["breakdown"]["unrelated_pure_carry_count"], 1.0)
        self.assertLess(ev_unrel["breakdown"]["carry_crowding_mult"], 0.85)
        self.assertGreater(ev_compat["team_power"], ev_unrel["team_power"])

    def test_agent_swaps_out_transitional_unrelated_pure_carry(self) -> None:
        """智能体测试：前期过渡留下的无关纯主 C（波提欧）在位面 2+ 应被立刻换下，且商店不再追买其他无关纯主 C（流萤）。"""
        env = StandaloneCurrencyWarEnv(SimConfig(seed=99), bundle=self.bundle)
        env.level = 2
        env.extra_pop_slots = 0
        sp_herta = self.bundle.characters["大黑塔"]
        sp_boothill = self.bundle.characters["波提欧"]
        sp_sunday = self.bundle.characters["星期日"]
        env.add_hero_to_roster(sp_herta)
        env.add_hero_to_roster(sp_boothill)
        env.add_hero_to_roster(sp_sunday)
        u_herta, u_boothill, u_sunday = env.bench_units[0], env.bench_units[1], env.bench_units[2]
        u_herta.star = 2
        u_herta.equipped_items = ["高周波电锯"]
        env.deploy_unit(u_herta.uid, row="front")
        env.deploy_unit(u_boothill.uid, row="front")

        agent = HeuristicSelfPlayAgent()
        agent.main_bond = "群攻"
        # 商店评分：无关纯主 C（流萤）应被压低到远低于适配辅助（星期日）
        sc_firefly = agent._score_role("流萤", env, plane=2)
        sc_sunday = agent._score_role("星期日", env, plane=2)
        self.assertLess(sc_firefly, agent.dna["buy_threshold"] - 20.0)
        self.assertGreater(sc_sunday, sc_firefly + 50.0)

        # 上阵优化：立即把过渡纯主 C 波提欧换下，换上备战席的星期日
        acts = agent._optimize_board(env, plane=2)
        field_names = {u.role_name for u in env.field_units}
        self.assertIn("大黑塔", field_names)
        self.assertIn("星期日", field_names)
        self.assertNotIn("波提欧", field_names, f"过渡纯主C波提欧应被换下，实际动作={acts}")

    def test_fit_model_eliminates_spurious_non_triad_pairs(self) -> None:
        """学习器测试：synergy_bias 严禁学习生存+生存（藿藿|风堇）或双纯主C（大黑塔|波提欧）的偶然共现。"""
        from cw_sim.schemas import SimMatchSummary
        from cw_sim.self_iterate import fit_model_from_episodes

        summaries = []
        for i in range(20):
            win = i < 12
            board = [
                {"role_name": "大黑塔", "star": 2, "cost": 2, "items": ["高周波电锯", "火力风暴潮"]},
                {"role_name": "风堇", "star": 2, "cost": 4, "items": []},
                {"role_name": "藿藿", "star": 2, "cost": 4, "items": []},
                {"role_name": "星期日", "star": 2, "cost": 2, "items": []},
            ]
            if not win:
                board.append({"role_name": "波提欧", "star": 1, "cost": 1, "items": []})
            summaries.append(
                SimMatchSummary(
                    seed=i,
                    difficulty="A8_20",
                    realism="realistic",
                    cleared=win,
                    rank_grade="SSS" if win else "B",
                    final_hp=80 if win else 0,
                    final_stage="3-7" if win else "2-6",
                    final_level=8,
                    rounds_played=23 if win else 14,
                    wins=15 if win else 6,
                    losses=2 if win else 8,
                    main_bond="群攻",
                    support_bonds=["治疗"],
                    final_board=board,
                    final_bonds={"群攻": 2, "治疗": 2},
                    three_star_units=[],
                    total_gold_earned=180,
                    total_refreshes=12,
                    total_exp_buys=10,
                    total_crystal_drops=4,
                    selected_env="",
                    selected_strategies=[],
                    selected_adventure="",
                    affixes=[],
                )
            )
        model = fit_model_from_episodes(summaries, bundle=self.bundle)
        syn = model["synergy_bias"]
        self.assertNotIn("藿藿|风堇", syn)
        self.assertNotIn("大黑塔|波提欧", syn)
        self.assertNotIn("星期日|风堇", syn)
        self.assertNotIn("星期日|藿藿", syn)
        # 所有学到的 synergy_bias 键必须严格包含「主C ↔ 辅助/生存」
        for k in syn:
            a, b = k.split("|")
            sa, sb = self.bundle.characters[a], self.bundle.characters[b]
            a_is_c = "主c" in sa.role_types or "输出" in sa.role_types
            b_is_c = "主c" in sb.role_types or "输出" in sb.role_types
            a_is_ally = ("辅助" in sa.role_types or "生存" in sa.role_types or bool({"治疗", "守护"} & set(sa.bonds)))
            b_is_ally = ("辅助" in sb.role_types or "生存" in sb.role_types or bool({"治疗", "守护"} & set(sb.bonds)))
            self.assertTrue((a_is_c and b_is_ally) or (b_is_c and a_is_ally), f"发现非法非跨职责对: {k}")

    def test_double_sustain_overstacking_diminishing_returns(self) -> None:
        """双奶/三奶叠堆边际递减测试：1 适配生存 + 1 适配辅助 优于 2 生存硬叠。"""
        from cw_sim.schemas import SimActiveModifiers, SimUnit

        cm = DualAxisCombatModel(self.bundle)
        sp_herta = self.bundle.characters["大黑塔"]
        sp_lingsha = self.bundle.characters["灵砂"]
        sp_huohuo = self.bundle.characters["藿藿"]
        sp_sunday = self.bundle.characters["星期日"]

        def _mk(uid: int, sp, zone: str, star: int = 2, items=None) -> SimUnit:
            return SimUnit(
                uid=uid, role_name=sp.name, cost=sp.cost, star=star,
                bonds=sp.bonds, role_types=sp.role_types, preferred_row=sp.preferred_row,
                zone=zone, equipped_items=list(items or []),
            )

        c = _mk(1, sp_herta, "front", star=2, items=["高周波电锯", "火力风暴潮"])
        s1 = _mk(2, sp_lingsha, "back", star=2)
        sp_bailu = self.bundle.characters["白露"]
        ev_double_sus = cm.evaluate_team([c, s1, _mk(3, sp_huohuo, "back", star=2)], SimActiveModifiers(), stage_id="3-4", plane=3)
        ev_triple_sus = cm.evaluate_team([c, s1, _mk(3, sp_huohuo, "back", star=2), _mk(4, sp_bailu, "back", star=2)], SimActiveModifiers(), stage_id="3-4", plane=3)
        ev_balanced = cm.evaluate_team([c, s1, _mk(3, sp_sunday, "back", star=2)], SimActiveModifiers(), stage_id="3-4", plane=3)
        # 客观审计 P1-1 修复：2 生存位不强扣全队 DPS，3+ 生存位才触发温和输出折损，且 1 生存+1 辅助输出仍高于 2 生存
        self.assertEqual(ev_double_sus["breakdown"]["sustain_count"], 2.0)
        self.assertEqual(ev_double_sus["breakdown"]["sustain_overstack_dps_mult"], 1.0)
        self.assertLess(ev_triple_sus["breakdown"]["sustain_overstack_dps_mult"], 1.0)
        self.assertGreater(ev_balanced["team_dps"], ev_double_sus["team_dps"])

    def test_p0_p1_audit_fixes_bonds_affixes_sell_pool_and_soft_ehp(self) -> None:
        """验证客观审计 P0/P1 修复：词缀方向、陷阱羁绊封顶、少女乐队/千星规则、卖卡折损、分费卡池、软性 +50%~+100% EHP。"""
        from cw_sim.effect_parser import parse_affix_effect, parse_modal_effect
        from cw_sim.environment import StandaloneCurrencyWarEnv
        from cw_sim.schemas import SimActiveModifiers, SimConfig, SimUnit

        # 1. 词缀方向 & 画饼王延迟兑现
        rust = parse_affix_effect({"name": "库藏生锈", "description": ""})
        self.assertGreater(rust["enemy_hp_mult"], 1.0)
        fight = parse_affix_effect({"name": "战个痛快", "description": ""})
        self.assertLess(fight["combat_countdown_delta_pct"], 0.0)
        self.assertGreater(fight["boss_countdown_delta_pct"], 0.0)
        pie = parse_modal_effect("画饼王", "进入15个节点后，获得99金币", kind="chimera")
        self.assertNotIn("instant_gold", pie)
        self.assertEqual(pie.get("delayed_gold_nodes"), 15)

        # 2. 2★ 2费卖卡折损 (=5G) & 分费卡池 (5费严格9张, 1费>9张)
        env = StandaloneCurrencyWarEnv(SimConfig(seed=7, realism="ideal"), bundle=self.bundle)
        sp1 = next(s for s in self.bundle.characters.values() if s.cost == 1)
        sp5 = next(s for s in self.bundle.characters.values() if s.cost == 5)
        self.assertGreater(env.pool.copies_for_role(sp1.name), 9)
        self.assertEqual(env.pool.copies_for_role(sp5.name), 9)
        u2 = SimUnit(uid=99, role_name="星期日", cost=2, star=2)
        self.assertEqual(env.get_sell_refund(u2), 5)

        # 3. 陷阱羁绊（云上五骁）与千星商会（1★不计阶）修复
        cm = DualAxisCombatModel(self.bundle)
        trap_units = [
            SimUnit(uid=i, role_name=sp.name, cost=sp.cost, star=1, bonds=sp.bonds, role_types=sp.role_types, preferred_row=sp.preferred_row, zone="front")
            for i, sp in enumerate(
                [s for s in self.bundle.characters.values() if "云上五骁" in s.bonds][:4], 1
            )
        ]
        if trap_units:
            ev_trap = cm.evaluate_team(trap_units, SimActiveModifiers(), stage_id="2-5", plane=2)
            self.assertLess(ev_trap["breakdown"]["bond_dps_mult"], 1.65)

        # 4. 软性自动战斗敌人等效血量 (+50%~+100%) 生效且位面 3 满额
        hp_base, _, _ = cm.get_enemy_profile(
            stage_id="3-7", plane=3, node_type="boss", difficulty="A8_20",
            modifiers=SimActiveModifiers(enemy_ehp_soft_mult=1.0),
        )
        hp_soft, _, _ = cm.get_enemy_profile(
            stage_id="3-7", plane=3, node_type="boss", difficulty="A8_20",
            modifiers=SimActiveModifiers(enemy_ehp_soft_mult=1.75),
        )
        self.assertAlmostEqual(hp_soft / hp_base, 1.75, places=3)

        # 5. 角色空职责已补齐
        self.assertTrue(len(self.bundle.characters["开拓者·欢愉"].role_types) > 0)
        self.assertTrue(len(self.bundle.characters["三月七·巡猎"].role_types) > 0)


if __name__ == "__main__":
    unittest.main()
