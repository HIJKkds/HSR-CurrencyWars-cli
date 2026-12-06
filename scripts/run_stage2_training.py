# -*- coding: utf-8 -*-
"""Stage-2 full-library self-play training runner.

Runs the canonical ``cw_sim.self_iterate.run_self_iteration`` curriculum
(15 iters x 100 episodes x 80 val episodes, target clear-rate 0.25, initial intensity 3.2)
with the sandbox-safe file/process pool substituted for ``ProcessPoolExecutor``
(named pipes are blocked in this environment, cw_sim's own math is untouched).

Usage:
  python scripts/run_stage2_training.py [--iterations 15] [--episodes 100] [--val-episodes 80]
                                        [--target-winrate 0.25] [--initial-intensity 3.2]
                                        [--workers 12] [--out-dir cw_sim/outputs/llm_stage2_run]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=15)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--val-episodes", type=int, default=80)
    ap.add_argument("--pop", type=int, default=6)
    ap.add_argument("--difficulty", type=str, default="A8_20")
    ap.add_argument("--target-winrate", type=float, default=0.25)
    ap.add_argument("--initial-intensity", type=float, default=3.2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "cw_sim" / "outputs" / "llm_stage2_run"))
    args = ap.parse_args()

    import cw_sim.self_iterate as si
    from file_pool import FileProcessPool

    si.ProcessPoolExecutor = FileProcessPool  # type: ignore[assignment]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[STAGE2] start: iters={args.iterations} eps={args.episodes} val={args.val_episodes} "
          f"target={args.target_winrate} intensity0={args.initial_intensity} workers={args.workers}", flush=True)
    report = si.run_self_iteration(
        iterations=args.iterations, episodes_per_iter=args.episodes, population_size=args.pop,
        val_episodes=args.val_episodes, difficulty=args.difficulty, target_clear_rate=args.target_winrate,
        initial_intensity=args.initial_intensity, seed=args.seed, workers=args.workers,
        out_dir=out_dir, export_final_pairs=True,
    )
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[STAGE2] done in {time.perf_counter() - t0:.1f}s -> {out_dir / 'report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())