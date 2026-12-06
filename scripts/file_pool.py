# -*- coding: utf-8 -*-
"""Sandbox-safe multiprocessing shim for cw_sim self-iteration.

The DSH file sandbox forbids named-pipe creation, which breaks
``concurrent.futures.ProcessPoolExecutor`` (mp.Pipe -> WinError 5) and therefore the
multi-core rollout pool used by ``cw_sim.self_iterate``. This shim implements the same
``executor.map(fn, payloads)`` contract by spawning one short-lived child interpreter per
payload and exchanging results through files (stdin/stdout/devnull only, zero pipes), so the
rollout math is bit-for-bit identical to what a real ``ProcessPoolExecutor(max_workers=N)`` run
would produce.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "scripts" / "file_pool_worker.py"


class FileProcessPool:
    """Minimal ``ProcessPoolExecutor``-compatible file/process pool."""

    def __init__(self, max_workers: int = 1, *, poll_interval_s: float = 0.05) -> None:
        self.max_workers = max(1, int(max_workers))
        self.poll_interval_s = float(poll_interval_s)
        self._tmpdir = tempfile.mkdtemp(prefix="cw_sim_filepool_")
        self._closed = False

    # --- context manager parity -------------------------------------------------
    def __enter__(self) -> "FileProcessPool":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.shutdown(wait=True)

    # --- core API --------------------------------------------------------------
    def map(self, fn: Callable[[Dict[str, Any]], Any], payloads: Sequence[Dict[str, Any]]):
        payloads = list(payloads)
        if fn is not _run_batch_chunk_worker_identity():
            raise RuntimeError("FileProcessPool only supports cw_sim.self_play._run_batch_chunk_worker")
        results: List[Any] = [None] * len(payloads)
        pending: List[tuple] = []
        tmp = Path(self._tmpdir)
        queue = list(enumerate(payloads))
        running: List[tuple] = []

        def _spawn(idx: int, payload: Dict[str, Any]) -> tuple:
            p_in = tmp / f"payload_{idx}.json"
            p_out = tmp / f"result_{idx}.json"
            p_in.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            env.setdefault("PYTHONIOENCODING", "utf-8")
            proc = subprocess.Popen(
                [sys.executable, str(WORKER), str(p_in), str(p_out)],
                cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return idx, proc, p_out

        while queue or running:
            while queue and len(running) < self.max_workers:
                idx, payload = queue.pop(0)
                running.append(_spawn(idx, payload))
            still: List[tuple] = []
            for idx, proc, p_out in running:
                code = proc.poll()
                if code is None:
                    still.append((idx, proc, p_out))
                    continue
                if code != 0 or not p_out.is_file():
                    raise RuntimeError(f"file pool worker {idx} failed (exit={code})")
                results[idx] = _decode(json.loads(p_out.read_text(encoding="utf-8")))
                p_out.unlink(missing_ok=True)
            running = still
            if running:
                time.sleep(self.poll_interval_s)
        return results

    def shutdown(self, wait: bool = True) -> None:
        self._closed = True
        for f in Path(self._tmpdir).glob("*"):
            try:
                f.unlink()
            except OSError:
                pass
        try:
            Path(self._tmpdir).rmdir()
        except OSError:
            pass


def _run_batch_chunk_worker_identity() -> Callable[[Dict[str, Any]], Any]:
    from cw_sim.self_play import _run_batch_chunk_worker

    return _run_batch_chunk_worker


def _decode(rows: Sequence[Dict[str, Any]]):
    from cw_sim.schemas import SimMatchSummary

    out = []
    for row in rows:
        data = dict(row)
        if data.get("selected_halos"):
            data["selected_halos"] = [tuple(h) for h in data["selected_halos"]]
        out.append(SimMatchSummary(**data))
    return out