# -*- coding: utf-8 -*-
"""A:/StarRailAutoChess/cli_plugin/bridge.py - 独立 CLI 插件统一入口：按 CW_APP_DIR / CW_WORKING_DIR
或相对位置定位 autochess 引擎，复用 core.agent_bridge.cli 的 JSON 协议（临时标注截图写入
%TEMP%/currency_wars_cli_captures/，随守护进程关闭自动清理）。"""
from __future__ import annotations
import json, os, sys
from pathlib import Path

def resolve_app_dir() -> Path:
    env_dir = os.environ.get("CW_APP_DIR") or os.environ.get("CW_WORKING_DIR")
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [Path(env_dir).expanduser().resolve() if env_dir else None, repo_root / "autochess", repo_root / "working"]
    for cand in candidates:
        if cand and (cand / "core" / "agent_bridge" / "cli.py").is_file():
            return cand
    raise FileNotFoundError(
        "未找到货币战争核心目录 (autochess/core/agent_bridge/cli.py)。请设置环境变量 CW_APP_DIR 指向 autochess 根目录。")

def main() -> int:
    try:
        app_dir = resolve_app_dir()
    except FileNotFoundError as exc:
        try: sys.stdout.reconfigure(encoding="utf-8")
        except Exception: pass
        print(json.dumps({"ok": False, "error": str(exc), "reason": "app_dir_not_found"}, ensure_ascii=False))
        return 1
    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))
    from core.agent_bridge.cli import main as bridge_main
    return int(bridge_main())

if __name__ == "__main__":
    raise SystemExit(main())
