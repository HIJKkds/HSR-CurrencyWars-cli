#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
api_server.py - 货币战争 Tauri 桌面端本地 FastAPI 服务入口

特性：
- Windows 命名互斥量单实例保护 + 端口健康预检（避免重复启动引发端口占用冲突）
- 启动第一时间启用 Per-Monitor v2 高 DPI 意识
- 滚动文件日志落盘至 autochess/logs/api_server.log，便于维护排障
"""
from __future__ import annotations

import argparse
import ctypes
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
import urllib.request

WORKING_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = WORKING_DIR.parent
YOLO_DIR = WORKSPACE_ROOT / "YOLO"

if str(WORKING_DIR) not in sys.path:
    sys.path.insert(0, str(WORKING_DIR))
if YOLO_DIR.exists() and str(YOLO_DIR) not in sys.path:
    sys.path.append(str(YOLO_DIR))


def _setup_logging() -> logging.Logger:
    logs_dir = WORKING_DIR / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / "api_server.log"

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        file_handler = RotatingFileHandler(
            log_file, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(fmt)
        root_logger.setLevel(logging.INFO)
        root_logger.addHandler(file_handler)
    return logging.getLogger("CurrencyWarAPI.Main")


def _is_healthy_instance_running(host: str, port: int) -> bool:
    """直连探活本地服务（显式禁用系统代理，避免 WinINET 127.0.0.1:7890 代理劫持回环地址）。"""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://{host}:{port}/api/v1/system/health", timeout=0.6) as resp:
            return resp.status == 200
    except Exception:
        return False


def _acquire_single_instance_mutex(port: int):
    """在 Windows 下获取按端口隔离的 64 位安全命名互斥量，防止后端重复拉起。"""
    if sys.platform != "win32":
        return None
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    mutex_name = f"Local\\CurrencyWarApiServer_{port}_v1"
    handle = kernel32.CreateMutexW(None, False, mutex_name)
    err = ctypes.get_last_error()
    if handle and err == 183:  # ERROR_ALREADY_EXISTS
        kernel32.CloseHandle(handle)
        return False
    return handle


def main() -> None:
    parser = argparse.ArgumentParser(description="货币战争桌面端后端服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("CW_API_PORT", "18765")))
    args = parser.parse_args()

    logger = _setup_logging()

    if _is_healthy_instance_running(args.host, args.port):
        logger.info("检测到健康后端实例已在 %s:%d 运行，忽略重复启动。", args.host, args.port)
        return

    mutex_handle = _acquire_single_instance_mutex(args.port)
    if mutex_handle is False:
        logger.info("后端单实例互斥量已被占用 (%s:%d)，退出重复实例。", args.host, args.port)
        return

    import uvicorn
    from core.infra.elevation import ensure_system_context
    from api.server import create_app

    # 进程启动第一时间启用 Per-Monitor v2 高 DPI 意识，确保窗口几何与 SendInput 物理坐标一致
    ensure_system_context()
    logger.info("正在启动货币战争桌面端后端服务: http://%s:%d", args.host, args.port)
    app = create_app(project_root=WORKING_DIR, enable_watcher=True)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        if sys.platform == "win32" and mutex_handle:
            try:
                ctypes.windll.kernel32.CloseHandle(mutex_handle)
            except Exception:
                pass


if __name__ == "__main__":
    main()
