# -*- coding: utf-8 -*-
"""Stage-2 export: push self-play artefacts into autochess/data/ml/.

Calls both official entry points from cw_sim.run_discovery_benchmark:
  1. export_model_to_autochess(model_dir)  -> self_play_prior.json + modal_synergy_prior.json + self_play_ranking_pairs.jsonl
  2. sync_outputs_to_autochess(out_dir, report) -> self_play_prior.json (with guide prior/fusion config) +
     discovered_lineups.json + self_play_ranking_pairs.jsonl

Usage: python scripts/sync_stage2_outputs.py [--run-dir cw_sim/outputs/llm_stage2_run]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cw_sim.run_discovery_benchmark import export_model_to_autochess, sync_outputs_to_autochess  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(ROOT / "cw_sim" / "outputs" / "llm_stage2_run"))
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    rep_path = run_dir / "report.json"
    if not rep_path.is_file():
        print(f"[FAIL] report.json missing: {rep_path}")
        return 1
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    print(f"[SYNC] exporting from {run_dir}", flush=True)
    rc = export_model_to_autochess(run_dir)
    if rc != 0:
        print(f"[FAIL] export_model_to_autochess rc={rc}", flush=True)
        return rc
    sync_outputs_to_autochess(run_dir, rep)
    ml = ROOT / "autochess" / "data" / "ml"
    for rel in ("models/self_play_prior.json", "models/modal_synergy_prior.json", "discovered_lineups.json", "self_play_ranking_pairs.jsonl"):
        p = ml / rel
        print(f"  {'OK ' if p.is_file() else 'MISS'} {rel} ({p.stat().st_size if p.is_file() else 0} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())