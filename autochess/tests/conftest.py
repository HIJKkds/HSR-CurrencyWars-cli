# -*- coding: utf-8 -*-
"""Compact pytest configuration preserving strict markers, repo import paths, and non-Windows ctypes stubs."""
from __future__ import annotations

import sys
from pathlib import Path

AUTOCHESS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AUTOCHESS_ROOT.parent
for _p in (str(AUTOCHESS_ROOT), str(REPO_ROOT), str(REPO_ROOT / "YOLO")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if sys.platform != "win32":
    import ctypes

    if not hasattr(ctypes, "windll"):
        class _DummyDll:
            def __getattr__(self, _name):
                return lambda *_a, **_k: 0

        class _DummyWindll:
            def __getattr__(self, _name):
                return _DummyDll()

        ctypes.windll = _DummyWindll()  # type: ignore[attr-defined]
    if not hasattr(ctypes, "WinDLL"):
        ctypes.WinDLL = lambda *_a, **_k: _DummyDll()  # type: ignore[attr-defined]


def pytest_configure(config):
    for m in (
        "contract: public API contract checks",
        "unit: fast unit checks",
        "integration: API/route smoke checks",
        "slow: heavy model tests",
    ):
        config.addinivalue_line("markers", m)
