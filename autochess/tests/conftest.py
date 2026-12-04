# -*- coding: utf-8 -*-
"""Compact pytest configuration preserving strict markers and repo import paths."""
from __future__ import annotations

import sys
from pathlib import Path

AUTOCHESS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AUTOCHESS_ROOT.parent
for p in (str(AUTOCHESS_ROOT), str(REPO_ROOT), str(REPO_ROOT / "YOLO")):
    if p not in sys.path:
        sys.path.insert(0, p)


def pytest_configure(config):
    for m in ("contract: public API contract checks", "unit: fast unit checks", "integration: API/route smoke checks", "slow: heavy model tests"):
        config.addinivalue_line("markers", m)
