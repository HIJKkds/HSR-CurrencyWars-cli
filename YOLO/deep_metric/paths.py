# -*- coding: utf-8 -*-
"""
YOLO/deep_metric/paths.py - 仓库级共享路径单点解析常量

默认定位兄弟应用目录 `autochess/`，并向后兼容：
1. 环境变量 `CW_APP_DIR` / `CW_WORKING_DIR`；
2. 扫描仓库根目录下 `autochess/`、`working/` 或含 `api_server.py` 锚点的一级子目录。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

DEEP_METRIC_DIR: Path = Path(__file__).resolve().parent
YOLO_ROOT: Path = DEEP_METRIC_DIR.parent
PROJECT_ROOT: Path = YOLO_ROOT.parent
DEFAULT_APP_DIR_NAME: str = "autochess"


def _is_app_root(path: Path) -> bool:
    return (path / "api_server.py").is_file()


def get_app_dir(project_root: Optional[Path] = None) -> Path:
    """解析战术决策中枢目录（默认 `autochess/`，兼容 `CW_APP_DIR` / `CW_WORKING_DIR`）。"""
    if project_root is None:
        for env_key in ("CW_APP_DIR", "CW_WORKING_DIR"):
            raw = os.environ.get(env_key, "").strip()
            if raw:
                cand = Path(raw).expanduser().resolve()
                if cand.is_dir():
                    return cand
    base = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    for name in (DEFAULT_APP_DIR_NAME, "working"):
        cand = base / name
        if _is_app_root(cand) or cand.is_dir():
            return cand
    if base.is_dir():
        for child in sorted(base.iterdir()):
            if child.is_dir() and _is_app_root(child):
                return child
    return base / DEFAULT_APP_DIR_NAME


APP_DIR: Path = get_app_dir()
WORKING_DIR: Path = APP_DIR