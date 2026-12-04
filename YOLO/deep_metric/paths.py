# -*- coding: utf-8 -*-
"""YOLO/deep_metric/paths.py - 仓库级共享路径解析 (兼容 CW_APP_DIR / CW_WORKING_DIR)。"""
from __future__ import annotations

import os
from pathlib import Path; from typing import Optional

DEEP_METRIC_DIR: Path = Path(__file__).resolve().parent
YOLO_ROOT: Path = DEEP_METRIC_DIR.parent; PROJECT_ROOT: Path = YOLO_ROOT.parent; DEFAULT_APP_DIR_NAME: str = "autochess"

def get_app_dir(project_root: Optional[Path] = None) -> Path:
    """解析战术决策中枢目录：环境变量优先，其次固定名，最后按 api_server.py 锚点扫描。"""
    if project_root is None:
        for key in ("CW_APP_DIR", "CW_WORKING_DIR"):
            raw = os.environ.get(key, "").strip()
            if raw and (env_dir := Path(raw).expanduser().resolve()).is_dir(): return env_dir
    base = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    for name in (DEFAULT_APP_DIR_NAME, "working"):
        if (cand := base / name).is_dir(): return cand
    anchor = None
    if base.is_dir(): anchor = next((c for c in sorted(base.iterdir()) if (c / "api_server.py").is_file()), None)
    return anchor or base / DEFAULT_APP_DIR_NAME

APP_DIR: Path = get_app_dir()
WORKING_DIR: Path = APP_DIR
