# -*- coding: utf-8 -*-
"""
core/elevation.py - Windows 特权级别管理与系统上下文保障
参考 BetterGI (Better Genshin Impact) 的 UAC / UIPI 权限穿透设计：
1. 检查当前进程完整性级别 (IsUserAnAdmin)
2. 支持未提权时自动请求 UAC 管理员提权自启动 (runas)
3. 确保当前线程挂载至 Windows 激活交互桌面 (OpenInputDesktop / default)
4. 确保 Per-Monitor v2 高 DPI 意识生效，杜绝坐标缩放扭曲
"""

import os
import sys
import subprocess
import ctypes
from ctypes import wintypes
import logging
import threading

logger = logging.getLogger("Elevation")

user32 = ctypes.windll.user32
shell32 = ctypes.windll.shell32
kernel32 = ctypes.windll.kernel32

# 规范化 64 位 Windows 句柄类型签名，防止大于 32 位地址指针溢出
shell32.ShellExecuteW.restype = wintypes.HINSTANCE

_CONTEXT_LOCK = threading.Lock()
_SIG_LOCK = threading.Lock()
_SIGNATURES_INITIALIZED = False
_THREAD_LOCAL = threading.local()
_PROCESS_DPI_INITIALIZED = False


def _init_user32_signatures() -> None:
    """模块级一次性幂等初始化 user32 签名，避免每次调用重复设置"""
    global _SIGNATURES_INITIALIZED
    if not _SIGNATURES_INITIALIZED:
        with _SIG_LOCK:
            if not _SIGNATURES_INITIALIZED:
                try:
                    user32.OpenInputDesktop.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
                    user32.OpenInputDesktop.restype = wintypes.HANDLE
                    user32.OpenDesktopW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
                    user32.OpenDesktopW.restype = wintypes.HANDLE
                    user32.SetThreadDesktop.argtypes = [wintypes.HANDLE]
                    user32.SetThreadDesktop.restype = wintypes.BOOL
                    user32.CloseDesktop.argtypes = [wintypes.HANDLE]
                    user32.CloseDesktop.restype = wintypes.BOOL
                except Exception as e:
                    logger.debug(f"初始化 user32 签名失败: {e}")
                _SIGNATURES_INITIALIZED = True


_init_user32_signatures()


def is_admin() -> bool:
    """检查当前进程是否具备 Windows 管理员权限 (High Integrity Level)"""
    try:
        return bool(shell32.IsUserAnAdmin())
    except Exception:
        return False


def request_elevation(argv: list = None) -> bool:
    """
    通过 Windows UAC 提权重新拉起自身
    :param argv: 可选传递命令行参数，默认使用 sys.argv
    """
    if is_admin():
        return True

    args = argv if argv is not None else sys.argv
    script_path = os.path.abspath(args[0])
    cmd_args = [script_path] + list(args[1:])
    params = subprocess.list2cmdline(cmd_args)
    python_exe = sys.executable

    logger.warning("当前进程缺少管理员特权，正在请求 UAC 提权以穿透游戏反作弊 UIPI 隔离...")

    try:
        ret = shell32.ShellExecuteW(None, "runas", python_exe, params, None, 1)
        if ret > 32:
            logger.info("已成功唤起管理员权限子进程，当前普通进程安全退出。")
            sys.exit(0)
        logger.error(f"UAC 提权请求失败或被用户取消 (错误代码: {ret})")
        return False
    except Exception as e:
        logger.error(f"UAC 提权异常: {e}")
        return False


def ensure_system_context():
    """
    初始化并固化 Windows 运行上下文：
    1. 启用 Per-Monitor DPI Awareness (避免 1.25x / 1.5x 缩放导致像素坐标失真) - 进程级一次初始化
    2. 将当前线程挂载至激活交互桌面 'default' (保证捕获子线程与工作线程各自独立绑定)
    3. 绑定后安全调用 CloseDesktop(hdesk) 防止句柄泄漏
    """
    global _PROCESS_DPI_INITIALIZED

    if not _PROCESS_DPI_INITIALIZED:
        with _CONTEXT_LOCK:
            if not _PROCESS_DPI_INITIALIZED:
                try:
                    user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
                except Exception:
                    try:
                        ctypes.windll.shcore.SetProcessDpiAwareness(2)
                    except Exception:
                        pass
                _PROCESS_DPI_INITIALIZED = True

    if getattr(_THREAD_LOCAL, "desktop_initialized", False):
        return

    _init_user32_signatures()
    try:
        hdesk = user32.OpenInputDesktop(0, False, 0x01FF) or user32.OpenDesktopW("default", 0, False, 0x01FF)
        if hdesk:
            try:
                user32.SetThreadDesktop(hdesk)
            finally:
                user32.CloseDesktop(hdesk)
    except Exception as e:
        logger.debug(f"挂载交互桌面注意: {e}")

    _THREAD_LOCAL.desktop_initialized = True
