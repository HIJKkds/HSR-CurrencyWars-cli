# -*- coding: utf-8 -*-
# cw_sim/cli.py - command line entry point of the standalone simulation framework.
# Usage (from repo root): python -m cw_sim.cli {bench,ab,evolve,export,pairs} ...
from __future__ import annotations

import argparse; import json; from pathlib import Path; from typing import Optional, Sequence

from cw_sim.agents import DEFAULT_POLICY_DNA
from cw_sim.self_play import compare_dna, evolve_policy_dna, export_ranking_pairs, export_self_play_dataset, run_batch

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="独立货币战争仿真框架 (cw_sim) CLI"); sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("bench", help="批量运行高速蒙特卡洛自博弈评测"); p.add_argument("--episodes", type=int, default=100); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--difficulty", type=str, default="A8_20"); p.add_argument("--adventure", type=str, default=None); p.add_argument("--affix", action="append", default=[])
    p.add_argument("--realism", choices=["ideal", "realistic", "harsh"], default="ideal", help="真实对局失误与操作落后惩罚预设"); p.add_argument("--random", action="store_true", help="使用随机基线智能体")

    p = sub.add_parser("ab", help="同种子配对 A/B 参数对照实验"); p.add_argument("--episodes", type=int, default=100); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--difficulty", type=str, default="A8_20"); p.add_argument("--realism", choices=["ideal", "realistic", "harsh"], default="ideal")
    p.add_argument("--param", type=str, default="buy_threshold"); p.add_argument("--vals", nargs=2, type=float, default=[100.0, 120.0])

    p = sub.add_parser("evolve", help="运行策略 DNA 自我进化迭代（含 Train/Val 盲测防过拟合）"); p.add_argument("--generations", type=int, default=4); p.add_argument("--pop", type=int, default=6)
    p.add_argument("--episodes", type=int, default=30); p.add_argument("--val-episodes", type=int, default=None, help="验证种子集盲测局数（默认 = episodes/2，最少 6）")
    p.add_argument("--val-seed", type=int, default=None, help="独立验证种子基址（默认 = seed + 500000，自动避让训练种子）"); p.add_argument("--difficulty", type=str, default="A8_20")
    p.add_argument("--realism", choices=["ideal", "realistic", "harsh"], default="ideal"); p.add_argument("--seed", type=int, default=2026); p.add_argument("--out", type=str, default=None)

    p = sub.add_parser("export", help="导出自博弈 JSONL 训练轨迹用于模型迭代"); p.add_argument("--episodes", type=int, default=50); p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--difficulty", type=str, default="A8_20"); p.add_argument("--realism", choices=["ideal", "realistic", "harsh"], default="ideal")
    p.add_argument("--min-hp", type=int, default=0); p.add_argument("--out", type=str, default="cw_sim/outputs/self_play_trajectories.jsonl")

    p = sub.add_parser("pairs", help="导出同阶段棋盘 Pairwise/Listwise 排序样本 JSONL（供 lineup_ranker 重训）"); p.add_argument("--episodes", type=int, default=60)
    p.add_argument("--seed", type=int, default=3000); p.add_argument("--difficulty", type=str, default="A8_20")
    p.add_argument("--realism", choices=["ideal", "realistic", "harsh"], default="ideal"); p.add_argument("--format", dest="pair_format", choices=["pairwise", "listwise"], default="pairwise")
    p.add_argument("--winner-min-hp", type=int, default=80, help="强样本门槛：通关且剩余血量 >= 该值（SSS 级）"); p.add_argument("--loser-max-hp", type=int, default=20, help="弱样本门槛：未通关或剩余血量 <= 该值（FAIL 级）")
    p.add_argument("--stage", action="append", default=[], help="只导出指定 stage_id（可重复）"); p.add_argument("--max-per-stage", type=int, default=8)
    p.add_argument("--out", type=str, default="cw_sim/outputs/ranking_pairs.jsonl")
    return parser

def _run(args: argparse.Namespace) -> Optional[dict]:
    if args.cmd == "bench":
        return run_batch(episodes=args.episodes, base_seed=args.seed, difficulty=args.difficulty, adventure=args.adventure, affixes=list(args.affix or []), realism=args.realism,
                         use_random_baseline=args.random)["metrics"]
    if args.cmd == "ab":
        dna_a, dna_b = dict(DEFAULT_POLICY_DNA), dict(DEFAULT_POLICY_DNA); dna_a[args.param] = args.vals[0]; dna_b[args.param] = args.vals[1]
        return compare_dna(f"{args.param}_{args.vals[0]:g}", dna_a, f"{args.param}_{args.vals[1]:g}", dna_b,
                           episodes=args.episodes, base_seed=args.seed, difficulty=args.difficulty, realism=args.realism)
    if args.cmd == "evolve":
        report = evolve_policy_dna(generations=args.generations, population_size=args.pop, episodes_per_eval=args.episodes, difficulty=args.difficulty, seed=args.seed,
                                   val_seed=args.val_seed, val_episodes=args.val_episodes, realism=args.realism)
        if args.out:
            path = Path(args.out); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
    if args.cmd == "export":
        return export_self_play_dataset(Path(args.out), episodes=args.episodes, base_seed=args.seed, difficulty=args.difficulty, min_hp_filter=args.min_hp, realism=args.realism)
    if args.cmd == "pairs":
        return export_ranking_pairs(Path(args.out), episodes=args.episodes, base_seed=args.seed, difficulty=args.difficulty, pair_format=args.pair_format,
                                    winner_min_hp=args.winner_min_hp, loser_max_hp=args.loser_max_hp, stages=list(args.stage or []), max_pairs_per_stage=args.max_per_stage, realism=args.realism)
    return None

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv); report = _run(args)
    if report is None:
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2)); return 0

if __name__ == "__main__":
    raise SystemExit(main())
