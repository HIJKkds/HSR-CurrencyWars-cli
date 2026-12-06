# -*- coding: utf-8 -*-
"""Stage-2 modal evidence: which environment / strategy / halo actually wins in A8_20 self-play.

The trained DNA + learned model are replayed for N episodes at the run's final curriculum.
For every environment card, strategy card and protagonist halo that appeared on a winning or
losing run we record n / clears / clear_rate / wilson_lb plus the lift over the batch mean.

Caveat written into the output: options are chosen by the agent, so this is an association
(with the same selection policy), not a forced causal A/B.

Usage (repo root):
  python scripts/stage2_modal_evidence.py --run-dir cw_sim/outputs/llm_stage2_run --episodes 900
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cw_sim.data_loader import load_sim_data  # noqa: E402
from cw_sim.self_play import run_batch  # noqa: E402


def wilson_lb(wins: int, total: int, z: float = 1.28) -> float:
    if total <= 0:
        return 0.0
    p = wins / float(total)
    center = p + z * z / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return round(max(0.0, (center - margin) / (1.0 + z * z / total)), 4)


def _agg(rows: Dict[str, List[int]], mean_rate: float, min_n: int) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for key, (wins, total) in rows.items():
        if total <= 0:
            continue
        rate = wins / float(total)
        out[key] = {"n": total, "clears": wins, "clear_rate": round(rate, 4), "wilson_lb": wilson_lb(wins, total),
                    "lift_vs_batch_mean": round(rate - mean_rate, 4)}
    out = {k: v for k, v in out.items() if v["n"] >= min_n}
    return dict(sorted(out.items(), key=lambda kv: (-kv[1]["clear_rate"], -kv[1]["n"])))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Env/strategy/halo empirical evidence from self-play rollouts")
    parser.add_argument("--run-dir", type=str, default=str(ROOT / "cw_sim" / "outputs" / "llm_stage2_run"))
    parser.add_argument("--episodes", type=int, default=900)
    parser.add_argument("--seed", type=int, default=2026999)
    parser.add_argument("--min-n", type=int, default=15)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    out_path = Path(args.out) if args.out else run_dir / "modal_evidence.json"
    best = json.loads((run_dir / "best_model.json").read_text(encoding="utf-8"))
    bundle = load_sim_data()
    t0 = time.perf_counter()
    res = run_batch(episodes=int(args.episodes), base_seed=int(args.seed), difficulty="A8_20",
                    dna=best.get("dna"), learned_model=best.get("learned_model"), realism="realistic",
                    realism_overrides=best.get("final_realism_params") or {}, workers=1, bundle=bundle)
    summaries = res.get("summaries") or []
    n = len(summaries)
    if n == 0:
        print("[FAIL] no summaries", flush=True)
        return 1
    mean_rate = sum(1 for s in summaries if s.cleared) / float(n)

    env_rows: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    strat_rows: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    halo_rows: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    pair_rows: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for s in summaries:
        cleared = 1 if s.cleared else 0
        env = str(getattr(s, "selected_env", "") or "").strip()
        if env:
            env_rows[env][0] += cleared
            env_rows[env][1] += 1
        strategies = [str(x) for x in (getattr(s, "selected_strategies", None) or ()) if str(x).strip()]
        for st in strategies:
            strat_rows[st][0] += cleared
            strat_rows[st][1] += 1
        halos = []
        for h in (getattr(s, "selected_halos", None) or ()):
            halo = str(h[0] if isinstance(h, (list, tuple)) and h else h or "").strip()
            if halo:
                halos.append(halo)
                halo_rows[halo][0] += cleared
                halo_rows[halo][1] += 1
        mb = str(getattr(s, "main_bond", "") or "").strip()
        if env and mb:
            key = f"{env}|{mb}"
            pair_rows[key][0] += cleared
            pair_rows[key][1] += 1

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_run": str(run_dir),
        "settings": {"difficulty": "A8_20", "realism": "realistic", "realism_overrides": best.get("final_realism_params") or {},
                     "episodes": n, "base_seed": int(args.seed), "min_n": int(args.min_n)},
        "batch": {"episodes": n, "clear_rate": round(mean_rate, 4), "sss_rate": round(sum(1 for s in summaries if str(s.rank_grade) == "SSS") / float(n), 4),
                  "avg_final_hp": round(sum(float(s.final_hp) for s in summaries) / n, 2),
                  "metrics": res.get("metrics") or {}},
        "caveat": ("按策略自身的选取分布统计的关联值（非强制 A/B）：选项被挑中本身就带有策略偏好，"
                   "因此 lift 用于排序参考，不构成单卡因果结论。"),
        "environments": _agg(env_rows, mean_rate, int(args.min_n)),
        "strategies": _agg(strat_rows, mean_rate, int(args.min_n)),
        "halos": _agg(halo_rows, mean_rate, int(args.min_n)),
        "env_bond_pairs": _agg(pair_rows, mean_rate, max(8, int(args.min_n) // 2)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[OK] wrote %s (%.1fs, %d eps, mean clear %.3f)" % (out_path, report["elapsed_sec"], n, mean_rate), flush=True)
    print("env top:", list(report["environments"].items())[:5], flush=True)
    print("halo top:", list(report["halos"].items())[:5], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
