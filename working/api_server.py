#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
api_server.py - 货币战争 Tauri 桌面端本地 FastAPI 服务入口

用法:
    A:\YOLO\.venv\Scripts\python.exe api_server.py --port 18765
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

WORKING_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = WORKING_DIR.parent
YOLO_DIR = WORKSPACE_ROOT / "YOLO"

if str(WORKING_DIR) not in sys.path:
    sys.path.insert(0, str(WORKING_DIR))
if YOLO_DIR.exists() and str(YOLO_DIR) not in sys.path:
    sys.path.append(str(YOLO_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(description="货币战争桌面端后端服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("CW_API_PORT", "18765")))
    args = parser.parse_args()

    import uvicorn
    from api.server import create_app

    app = create_app(project_root=WORKING_DIR, enable_watcher=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
