# -*- coding: utf-8 -*-
"""
tools/season_harvester.py - 兼容薄转发入口，唯一规范实现位于 YOLO/tools/season_harvester.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_CANONICAL_PATH = Path(__file__).resolve().parents[2] / "YOLO" / "tools" / "season_harvester.py"
_MOD_NAME = "_yolo_tools_season_harvester"

if _MOD_NAME in sys.modules:
    _impl = sys.modules[_MOD_NAME]
else:
    _spec = importlib.util.spec_from_file_location(_MOD_NAME, _CANONICAL_PATH)
    if _spec is None or _spec.loader is None:
        raise ImportError(f"无法加载规范 season_harvester 模块: {_CANONICAL_PATH}")
    _impl = importlib.util.module_from_spec(_spec)
    sys.modules[_MOD_NAME] = _impl
    _spec.loader.exec_module(_impl)

SeasonHarvester = _impl.SeasonHarvester
_iter_frames = _impl._iter_frames
_match_candidate_name = _impl._match_candidate_name
_next_variant_path = _impl._next_variant_path
main = _impl.main

__all__ = [
    "SeasonHarvester",
    "_iter_frames",
    "_match_candidate_name",
    "_next_variant_path",
    "main",
]

if __name__ == "__main__":
    main()
