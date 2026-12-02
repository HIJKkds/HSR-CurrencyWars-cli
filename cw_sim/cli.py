# -*- coding: utf-8 -*-
"""
cw_sim/cli.py - 独立货币战争仿真框架命令行入口

用法示例（在仓库根目录 A:\StarRailAutoChess 下运行，零外部依赖）:
    python -m cw_sim.cli calibrate
    python -m cw_sim.cli bench --episodes 100 --difficulty A8_20
    python -m cw_sim.cli ab --episodes 100 --param buy_threshold --vals 100 120
    python -m cw_sim.cli evolve --generations 4 --pop 6 --episodes 30 --val-episodes 15
    python -m cw_sim.cli export --episodes 50 --out cw_sim/outputs/trajectories.jsonl
    python -m cw_sim.cli pairs --episodes 60 --out cw_sim/outputs/ranking_pairs.jsonl
    python -m cw_sim.cli pairs --episodes 60 --format listwise --out cw_sim/outputs/ranking_lists.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from cw_sim.agents import DEFAULT_POLICY_DNA
from cw_sim.calibrator import evaluate_calibration_suite, evaluate_concentration_sweep
from cw_sim.self_iterate import run_self_iteration
from cw_sim.self_play import (
    compare_dna,
    evolve_policy_dna,
    export_ranking_pairs,
    export_self_play_dataset,
    run_batch,
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="独立货币战争仿真框架 (cw_sim) CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("calibrate", help="使用社区 A8 SSS 满血样本与 5 类反例校准双轴战斗公式")
    sub.add_parser("sweep", help="装备集中度单调性扫描（主 C 满装集中 vs 散乱平摊）")

    p_bench = sub.add_parser("bench", help="批量运行高速蒙特卡洛自博弈评测")
    p_bench.add_argument("--episodes", type=int, default=100)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--difficulty", type=str, default="A8_20")
    p_bench.add_argument("--adventure", type=str, default=None)
    p_bench.add_argument("--affix", action="append", default=[])
    p_bench.add_argument("--realism", choices=["ideal", "realistic", "harsh"], default="ideal", help="真实对局失误与操作落后惩罚预设")
    p_bench.add_argument("--random", action="store_true", help="使用随机基线智能体")

    p_ab = sub.add_parser("ab", help="同种子配对 A/B 参数对照实验")
    p_ab.add_argument("--episodes", type=int, default=100)
    p_ab.add_argument("--seed", type=int, default=42)
    p_ab.add_argument("--difficulty", type=str, default="A8_20")
    p_ab.add_argument("--realism", choices=["ideal", "realistic", "harsh"], default="ideal")
    p_ab.add_argument("--param", type=str, default="buy_threshold")
    p_ab.add_argument("--vals", nargs=2, type=float, default=[100.0, 120.0])

    p_evo = sub.add_parser("evolve", help="运行策略 DNA 自我进化迭代（含 Train/Val 盲测防过拟合）")
    p_evo.add_argument("--generations", type=int, default=4)
    p_evo.add_argument("--pop", type=int, default=6)
    p_evo.add_argument("--episodes", type=int, default=30)
    p_evo.add_argument("--val-episodes", type=int, default=None, help="验证种子集盲测局数（默认 = episodes/2，最少 6）")
    p_evo.add_argument("--val-seed", type=int, default=None, help="独立验证种子基址（默认 = seed + 500000，自动避让训练种子）")
    p_evo.add_argument("--difficulty", type=str, default="A8_20")
    p_evo.add_argument("--realism", choices=["ideal", "realistic", "harsh"], default="ideal")
    p_evo.add_argument("--seed", type=int, default=2026)
    p_evo.add_argument("--out", type=str, default=None)

    p_exp = sub.add_parser("export", help="导出自博弈 JSONL 训练轨迹用于模型迭代")
    p_exp.add_argument("--episodes", type=int, default=50)
    p_exp.add_argument("--seed", type=int, default=1000)
    p_exp.add_argument("--difficulty", type=str, default="A8_20")
    p_exp.add_argument("--realism", choices=["ideal", "realistic", "harsh"], default="ideal")
    p_exp.add_argument("--min-hp", type=int, default=0)
    p_exp.add_argument("--out", type=str, default="cw_sim/outputs/self_play_trajectories.jsonl")

    p_pairs = sub.add_parser("pairs", help="导出同阶段棋盘 Pairwise/Listwise 排序样本 JSONL（供 lineup_ranker 重训）")
    p_pairs.add_argument("--episodes", type=int, default=60)
    p_pairs.add_argument("--seed", type=int, default=3000)
    p_pairs.add_argument("--difficulty", type=str, default="A8_20")
    p_pairs.add_argument("--realism", choices=["ideal", "realistic", "harsh"], default="ideal")
    p_pairs.add_argument("--format", dest="pair_format", choices=["pairwise", "listwise"], default="pairwise")
    p_pairs.add_argument("--winner-min-hp", type=int, default=80, help="强样本门槛：通关且剩余血量 >= 该值（SSS 级）")
    p_pairs.add_argument("--loser-max-hp", type=int, default=20, help="弱样本门槛：未通关或剩余血量 <= 该值（FAIL 级）")
    p_pairs.add_argument("--stage", action="append", default=[], help="只导出指定 stage_id（可重复）")
    p_pairs.add_argument("--max-per-stage", type=int, default=8)
    p_pairs.add_argument("--out", type=str, default="cw_sim/outputs/ranking_pairs.jsonl")

    p_iter = sub.add_parser("iterate", help="闭环模型自我迭代（每轮 N 局自博弈训练 + 目标胜率自适应惩罚调参）")
    p_iter.add_argument("--iterations", type=int, default=10, help="迭代轮数（默认 10）")
    p_iter.add_argument("--episodes", type=int, default=200, help="每轮训练数据局数（默认 200）")
    p_iter.add_argument("--val-episodes", type=int, default=200, help="独立盲测验证局数（默认 200）")
    p_iter.add_argument("--pop", type=int, default=6, help="每轮候选策略数（默认 6）")
    p_iter.add_argument("--difficulty", type=str, default="A8_20")
    p_iter.add_argument("--target-winrate", type=float, default=0.50, help="目标通关率锚点（默认 0.50）")
    p_iter.add_argument("--initial-intensity", type=float, default=0.48, help="初始惩罚强度（0=ideal, 0.5=realistic, 1.0=harsh）")
    p_iter.add_argument("--seed", type=int, default=2026)
    p_iter.add_argument("--workers", type=int, default=None, help="多进程并发核数")
    p_iter.add_argument("--out-dir", type=str, default="cw_sim/outputs/self_iter_10x200")

    args = parser.parse_args(argv)

    if args.cmd == "calibrate":
        report = evaluate_calibration_suite()
    elif args.cmd == "sweep":
        report = evaluate_concentration_sweep()
    elif args.cmd == "bench":
        report = run_batch(
            episodes=args.episodes,
            base_seed=args.seed,
            difficulty=args.difficulty,
            adventure=args.adventure,
            affixes=list(args.affix or []),
            realism=args.realism,
            use_random_baseline=args.random,
        )["metrics"]
    elif args.cmd == "ab":
        dna_a = dict(DEFAULT_POLICY_DNA)
        dna_b = dict(DEFAULT_POLICY_DNA)
        dna_a[args.param] = args.vals[0]
        dna_b[args.param] = args.vals[1]
        report = compare_dna(
            f"{args.param}_{args.vals[0]:g}", dna_a,
            f"{args.param}_{args.vals[1]:g}", dna_b,
            episodes=args.episodes,
            base_seed=args.seed,
            difficulty=args.difficulty,
            realism=args.realism,
        )
    elif args.cmd == "evolve":
        report = evolve_policy_dna(
            generations=args.generations,
            population_size=args.pop,
            episodes_per_eval=args.episodes,
            difficulty=args.difficulty,
            seed=args.seed,
            val_seed=args.val_seed,
            val_episodes=args.val_episodes,
            realism=args.realism,
        )
        if args.out:
            p = Path(args.out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    elif args.cmd == "export":
        report = export_self_play_dataset(
            Path(args.out),
            episodes=args.episodes,
            base_seed=args.seed,
            difficulty=args.difficulty,
            min_hp_filter=args.min_hp,
            realism=args.realism,
        )
    elif args.cmd == "pairs":
        report = export_ranking_pairs(
            Path(args.out),
            episodes=args.episodes,
            base_seed=args.seed,
            difficulty=args.difficulty,
            pair_format=args.pair_format,
            winner_min_hp=args.winner_min_hp,
            loser_max_hp=args.loser_max_hp,
            stages=list(args.stage or []),
            max_pairs_per_stage=args.max_per_stage,
            realism=args.realism,
        )
    elif args.cmd == "iterate":
        report = run_self_iteration(
            iterations=args.iterations,
            episodes_per_iter=args.episodes,
            population_size=args.pop,
            val_episodes=args.val_episodes,
            difficulty=args.difficulty,
            target_clear_rate=args.target_winrate,
            initial_intensity=args.initial_intensity,
            seed=args.seed,
            workers=args.workers,
            out_dir=Path(args.out_dir) if args.out_dir else None,
        )
    else:
        return 1

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
