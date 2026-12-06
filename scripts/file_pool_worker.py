# -*- coding: utf-8 -*-
"""One-shot rollout worker used by scripts/file_pool.py (sandbox-safe, pipe-free)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    payload_path, out_path = sys.argv[1], sys.argv[2]
    payload = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    from cw_sim.self_play import _run_batch_chunk_worker

    summaries = _run_batch_chunk_worker(payload)
    rows = [s.to_dict() for s in summaries]
    Path(out_path).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())