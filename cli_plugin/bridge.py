# -*- coding: utf-8 -*-
"""
A:/StarRailAutoChess/cli_plugin/bridge.py - 独立 CLI 插件统一入口

职责：
- 作为与 `autochess/` 解耦的独立插件壳层，支持通过环境变量 `CW_APP_DIR` 或相对位置自动定位核心视觉/操控引擎；
- 复用 `core.agent_bridge.cli` 的完整 JSON 协议，所有临时标注截图统一写入 `%TEMP%/currency_wars_cli_captures/` 并随守护进程关闭自动清理，零污染主仓。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def resolve_app_dir() -> Path:
    env_dir = os.environ.get("CW_APP_DIR") or os.environ.get("CW_WORKING_DIR")
    if env_dir:
        cand = Path(env_dir).expanduser().resolve()
        if (cand / "core" / "agent_bridge" / "cli.py").is_file():
            return cand
    plugin_root = Path(__file__).resolve().parent
    repo_root = plugin_root.parent
    for name in ("autochess", "working"):
        cand = repo_root / name
        if (cand / "core" / "agent_bridge" / "cli.py").is_file():
            return cand
    raise FileNotFoundError(
        f"未找到货币战争核心目录 (autochess/core/agent_bridge/cli.py)。"
        f"请设置环境变量 CW_APP_DIR 指向 autochess 根目录。"
    )


def main() -> int:
    try:
        app_dir = resolve_app_dir()
    except FileNotFoundError as exc:
        import json

        if hasattr(sys.stdout, "reconfigure"):
            try:
                sys.stdout.reconfigure(encoding="utf-8")
            except Exception:
                pass
        print(json.dumps({"ok": False, "error": str(exc), "reason": "app_dir_not_found"}, ensure_ascii=False))
        return 1
    app_str = str(app_dir)
    if app_str not in sys.path:
        sys.path.insert(0, app_str)
    from core.agent_bridge.cli import main as bridge_main

    return int(bridge_main())


if __name__ == "__main__":
    raise SystemExit(main())
