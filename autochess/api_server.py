#!/usr/bin/env python3
"""api_server.py - 货币战争 Tauri 桌面端本地 FastAPI 服务入口"""
from __future__ import annotations
import argparse, ctypes, json, logging, os, sys, time, urllib.request
from logging.handlers import RotatingFileHandler
from pathlib import Path

WORKING_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = WORKING_DIR.parent
YOLO_DIR = WORKSPACE_ROOT / "YOLO"

if str(WORKING_DIR) not in sys.path: sys.path.insert(0, str(WORKING_DIR))
if YOLO_DIR.exists() and str(YOLO_DIR) not in sys.path: sys.path.append(str(YOLO_DIR))


def _setup_logging() -> logging.Logger:
    logs_dir = WORKING_DIR / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        handler = RotatingFileHandler(logs_dir / "api_server.log", maxBytes=2 * 1024 * 1024,
                                      backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        root_logger.setLevel(logging.INFO)
        root_logger.addHandler(handler)
    return logging.getLogger("CurrencyWarAPI.Main")


def _is_healthy_instance_running(host: str, port: int) -> bool:
    """直连探活本地服务（显式禁用系统代理，避免 WinINET 代理劫持回环地址）。"""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://{host}:{port}/api/v1/system/health", timeout=0.6) as resp:
            return resp.status == 200
    except Exception: return False


def _write_unified_state_file(host: str, port: int, token: str) -> None:
    """原子写入统一后端状态发现文件（logs/cw_api_server.json）。"""
    from core.agent_bridge.protocol import get_unified_api_state_path
    from core.infra.atomic_io import atomic_write_json
    payload = {"host": str(host), "port": int(port), "pid": int(os.getpid()),
               "started_at": round(time.time(), 3), "unified_backend": True, "impl": "fastapi"}
    if token: payload["token"] = str(token)
    state_path = get_unified_api_state_path()
    try:
        atomic_write_json(state_path, payload)
        if sys.platform != "win32":
            os.chmod(state_path, 0o600)
    except Exception: pass


def _clear_unified_state_file(expected_pid: int = 0) -> None:
    """退出时清理状态文件（仅清理本进程写入的那份，避免误删新实例）。"""
    from core.agent_bridge.protocol import get_unified_api_state_path
    p = get_unified_api_state_path()
    try:
        if expected_pid and int(json.loads(p.read_text(encoding="utf-8")).get("pid") or 0) != int(expected_pid): return
        p.unlink(missing_ok=True)
    except Exception: pass


def _win32_kernel32():
    """返回声明了 64 位 HANDLE 原型的 kernel32 WinDLL 实例，避免默认 windll 截断 64 位句柄。"""
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _close_win32_handle(handle) -> None:
    if sys.platform != "win32" or not handle:
        return
    try:
        _win32_kernel32().CloseHandle(handle)
    except Exception:
        pass


def _acquire_single_instance_mutex(port: int):
    """在 Windows 下获取按端口隔离的 64 位安全命名互斥量，防止后端重复拉起。"""
    if sys.platform != "win32": return None
    kernel32 = _win32_kernel32()
    handle = kernel32.CreateMutexW(None, False, f"Local\\CurrencyWarApiServer_{port}_v1")
    if handle and ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        kernel32.CloseHandle(handle)
        return False
    return handle


def main() -> None:
    parser = argparse.ArgumentParser(description="货币战争桌面端后端服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("CW_API_PORT", "18765")))
    parser.add_argument("--token", default=None,
                        help="本地 API 会话令牌（默认读取环境变量 CW_API_TOKEN；未提供时自动生成 256-bit 随机令牌）")
    parser.add_argument("--no-auth", action="store_true",
                        help="仅限本地调试：显式关闭本地 API 会话令牌鉴权（也可设 CW_API_NO_AUTH=1）")
    args = parser.parse_args()
    no_auth = bool(args.no_auth) or str(os.environ.get("CW_API_NO_AUTH", "")).strip().lower() in ("1", "true", "yes")
    if no_auth:
        auth_token = None
    else:
        auth_token = str(args.token if args.token is not None else os.environ.get("CW_API_TOKEN", "")).strip()
        if not auth_token:
            from core.infra.local_auth import generate_session_token
            auth_token = generate_session_token()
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
    logger.info("正在启动货币战争桌面端后端服务: http://%s:%d (auth=%s)", args.host, args.port,
                "bearer" if auth_token else "disabled")
    app = create_app(project_root=WORKING_DIR, enable_watcher=True, auth_token=auth_token)
    # 统一状态发现文件必须在服务对外可用前落盘（CLI/插件轮询读取端口与令牌）
    _write_unified_state_file(args.host, args.port, auth_token or "")
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        _clear_unified_state_file(os.getpid())
        if sys.platform == "win32" and mutex_handle:
            _close_win32_handle(mutex_handle)


if __name__ == "__main__": main()
