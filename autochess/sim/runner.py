# -*- coding: utf-8 -*-
"""
autochess/sim/runner.py - 蒙特卡洛批量仿真运行器 & 同种子 A/B 策略对照 CLI

用法示例（在 autochess/ 目录下）:
    python -m sim.runner --episodes 20 --seed 42 --difficulty A8_20
    python -m sim.runner --episodes 20 --compare-thresholds 100 120
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from sim.data_loader import SimDataBundle, load_sim_data
from sim.environment import CurrencyWarSimEnv
from sim.policy_adapter import RealPolicySimAgent
from sim.schemas import SimConfig, SimMatchSummary


def aggregate_summaries(summaries: Sequence[SimMatchSummary]) -> Dict[str, Any]:
    """将多局仿真结果汇总为关键运营与胜率指标。"""
    n = len(summaries)
    if n == 0:
        return {"episodes": 0}
    cleared = sum(1 for s in summaries if s.cleared)
    sss = sum(1 for s in summaries if s.rank_grade == "SSS")
    grades = Counter(s.rank_grade for s in summaries)
    main_bonds = Counter(s.main_bond or "未定型" for s in summaries)
    return {
        "episodes": n,
        "clear_rate": round(cleared / n, 4),
        "sss_rate": round(sss / n, 4),
        "avg_final_hp": round(sum(s.final_hp for s in summaries) / n, 2),
        "avg_final_level": round(sum(s.final_level for s in summaries) / n, 2),
        "avg_rounds_played": round(sum(s.rounds_played for s in summaries) / n, 2),
        "avg_wins": round(sum(s.wins for s in summaries) / n, 2),
        "avg_losses": round(sum(s.losses for s in summaries) / n, 2),
        "avg_three_stars": round(sum(len(s.three_star_units) for s in summaries) / n, 2),
        "avg_refreshes": round(sum(s.total_refreshes for s in summaries) / n, 2),
        "avg_exp_buys": round(sum(s.total_exp_buys for s in summaries) / n, 2),
        "grade_distribution": dict(grades),
        "top_main_bonds": dict(main_bonds.most_common(6)),
    }


def run_simulation_batch(
    config: Optional[SimConfig] = None,
    *,
    episodes: int = 20,
    base_seed: Optional[int] = None,
    bundle: Optional[SimDataBundle] = None,
    agent_factory: Optional[Any] = None,
) -> Dict[str, Any]:
    """顺序运行 N 局确定性同源仿真并返回汇总指标与局列表。"""
    cfg_template = copy.deepcopy(config or SimConfig())
    seed0 = int(cfg_template.seed if base_seed is None else base_seed)
    data_bundle = bundle or load_sim_data()

    # 复用同一个 Agent（内部每局自动 reset_for_new_match，避免反复重载 232 份攻略与 ONNX）
    agent = (
        agent_factory()
        if agent_factory is not None
        else RealPolicySimAgent(
            policy_overrides=cfg_template.policy_overrides,
            enable_lineup_model=cfg_template.enable_lineup_model,
        )
    )

    t0 = time.perf_counter()
    summaries: List[SimMatchSummary] = []
    import random as _py_random

    saved_global_rng = _py_random.getstate()
    try:
        for i in range(max(1, int(episodes))):
            ep_cfg = copy.deepcopy(cfg_template)
            ep_cfg.seed = seed0 + i
            # 锁定全局 random（供 CurrencyWarPolicyEngine 内部经济随机意愿/抽主羁绊复用），确保同种子 100% 可复现
            _py_random.seed(ep_cfg.seed)
            env = CurrencyWarSimEnv(config=ep_cfg, bundle=data_bundle)
            summaries.append(env.run_episode(agent))
    finally:
        _py_random.setstate(saved_global_rng)
    elapsed = time.perf_counter() - t0

    metrics = aggregate_summaries(summaries)
    metrics["elapsed_sec"] = round(elapsed, 3)
    metrics["episodes_per_sec"] = round(len(summaries) / max(1e-6, elapsed), 2)
    return {"metrics": metrics, "summaries": summaries}


def compare_configs(
    label_a: str,
    config_a: SimConfig,
    label_b: str,
    config_b: SimConfig,
    *,
    episodes: int = 20,
    base_seed: int = 42,
    bundle: Optional[SimDataBundle] = None,
) -> Dict[str, Any]:
    """配对同种子（Paired-Seed）A/B 对照实验，消除发牌随机方差。"""
    data_bundle = bundle or load_sim_data()
    res_a = run_simulation_batch(config_a, episodes=episodes, base_seed=base_seed, bundle=data_bundle)
    res_b = run_simulation_batch(config_b, episodes=episodes, base_seed=base_seed, bundle=data_bundle)
    ma, mb = res_a["metrics"], res_b["metrics"]
    delta = {
        "clear_rate_diff": round(mb["clear_rate"] - ma["clear_rate"], 4),
        "sss_rate_diff": round(mb["sss_rate"] - ma["sss_rate"], 4),
        "avg_final_hp_diff": round(mb["avg_final_hp"] - ma["avg_final_hp"], 2),
        "avg_final_level_diff": round(mb["avg_final_level"] - ma["avg_final_level"], 2),
        "avg_three_stars_diff": round(mb["avg_three_stars"] - ma["avg_three_stars"], 2),
    }
    return {
        "episodes": episodes,
        "base_seed": base_seed,
        label_a: ma,
        label_b: mb,
        f"delta({label_b} - {label_a})": delta,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="货币战争运营/宏观博弈无头仿真测试运行器")
    parser.add_argument("--episodes", type=int, default=10, help="仿真对局数量")
    parser.add_argument("--seed", type=int, default=42, help="起始随机种子")
    parser.add_argument("--difficulty", type=str, default="A8_20", help="难度档位: standard / A8_18 / A8_20")
    parser.add_argument("--adventure", type=str, default=None, help="奇遇: 绯绯狐 / 泡泡狼 / 周天鸽")
    parser.add_argument("--affix", action="append", default=[], help="追加词缀（可多次传入）")
    parser.add_argument("--no-ml", action="store_true", help="禁用 lineup_ranker ONNX 模型")
    parser.add_argument("--compare-thresholds", nargs=2, type=float, metavar=("T_A", "T_B"), help="配对同种子对比两个购买门槛分数")
    parser.add_argument("--out", type=str, default=None, help="可选：将汇总结果写入 JSON 文件")
    args = parser.parse_args(argv)

    base_cfg = SimConfig(
        difficulty=args.difficulty,
        adventure=args.adventure,
        affixes=list(args.affix or []),
        seed=args.seed,
        enable_lineup_model=not args.no_ml,
        record_traces=False,
    )

    if args.compare_thresholds:
        ta, tb = args.compare_thresholds
        cfg_a = copy.deepcopy(base_cfg)
        cfg_a.policy_overrides["buy_score_threshold"] = ta
        cfg_b = copy.deepcopy(base_cfg)
        cfg_b.policy_overrides["buy_score_threshold"] = tb
        report = compare_configs(
            f"threshold_{ta:g}", cfg_a, f"threshold_{tb:g}", cfg_b,
            episodes=args.episodes, base_seed=args.seed,
        )
    else:
        res = run_simulation_batch(base_cfg, episodes=args.episodes, base_seed=args.seed)
        report = res["metrics"]

    txt = json.dumps(report, ensure_ascii=False, indent=2)
    print(txt)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
