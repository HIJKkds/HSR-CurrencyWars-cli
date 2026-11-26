# -*- coding: utf-8 -*-
"""
core/infra/hotkey_manager.py - Windows 原生系统级全局热键拦截与极速熔断守护线程

支持热键列表（默认读取 GLOBAL_SETTINGS.hotkey）：
- F8: 系统级全局一键暂停 / 继续脚本执行；
- Shift + Esc: 全局紧急硬熔断（瞬间排空动作队列、释放鼠标锁定）；
- F9: 现场错误快照与高精度标注图保存。
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging
import threading
from typing import Callable, Dict, Optional, Tuple

from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("HotkeyManager")

try:
    user32 = ctypes.windll.user32
except Exception:
    user32 = None

# Windows 虚拟键码与修饰符
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

VK_F8 = 0x77
VK_F9 = 0x78
VK_ESCAPE = 0x1B
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012

_VK_TABLE: Dict[str, int] = {
    "F1": 0x70, "F2": 0x71, "F3": 0x72, "F4": 0x73,
    "F5": 0x74, "F6": 0x75, "F7": 0x76, "F8": 0x77,
    "F9": 0x78, "F10": 0x79, "F11": 0x7A, "F12": 0x7B,
    "ESC": 0x1B, "ESCAPE": 0x1B, "PAUSE": 0x13, "SPACE": 0x20,
}


def parse_hotkey_spec(spec: str, default_mod: int, default_vk: int) -> Tuple[int, int, str]:
    """将热键表达式（如 'F8'、'Shift+Esc'）解析为 (modifiers, vk_code, label)"""
    raw = str(spec or "").strip()
    if not raw:
        return default_mod | MOD_NOREPEAT, default_vk, ""
    parts = [p.strip() for p in raw.split("+") if p.strip()]
    mod = MOD_NOREPEAT
    vk: Optional[int] = None
    for part in parts:
        up = part.upper()
        if up in ("SHIFT", "LSHIFT", "RSHIFT"):
            mod |= MOD_SHIFT
        elif up in ("CTRL", "CONTROL", "LCTRL", "RCTRL"):
            mod |= MOD_CONTROL
        elif up in ("ALT", "MENU"):
            mod |= MOD_ALT
        elif up in ("WIN", "LWIN", "RWIN"):
            mod |= MOD_WIN
        elif up in _VK_TABLE:
            vk = _VK_TABLE[up]
        elif len(up) == 1 and ("A" <= up <= "Z" or "0" <= up <= "9"):
            vk = ord(up)
    if vk is None:
        return default_mod | MOD_NOREPEAT, default_vk, raw
    return mod, vk, raw


def is_target_window_foreground(target_hwnd: Optional[int] = None) -> bool:
    """检查目标游戏窗口（或 UnityWndClass）是否处于前台焦点"""
    if user32 is None:
        return False
    try:
        fg = user32.GetForegroundWindow()
        if not fg:
            return False
        if target_hwnd and user32.IsWindow(target_hwnd):
            return int(fg) == int(target_hwnd)
        cand = user32.FindWindowW("UnityWndClass", None)
        if cand and user32.IsWindow(cand):
            return int(fg) == int(cand)
    except Exception:
        return False
    return False


class SystemHotkeyManager:
    """
    Win32 RegisterHotKey 系统级原生全局热键消息泵守护服务
    """
    HOTKEY_ID_PAUSE = 101       # F8
    HOTKEY_ID_EMERGENCY = 102   # Shift + Esc
    HOTKEY_ID_SNAPSHOT = 103    # F9

    def __init__(self, target_hwnd: Optional[int] = None):
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._thread_id: int = 0
        self._thread_ready = threading.Event()
        self._registered_hotkeys: list[int] = []
        self._callbacks: Dict[int, Callable[[], None]] = {}
        self._fg_guards: Dict[int, bool] = {}
        self._target_hwnd: Optional[int] = target_hwnd
        self._lock = threading.Lock()

    def set_target_hwnd(self, hwnd: Optional[int]) -> None:
        with self._lock:
            self._target_hwnd = hwnd

    def register_callback(
        self,
        hotkey_id: int,
        callback: Callable[[], None],
        foreground_only: bool = False,
    ) -> None:
        with self._lock:
            self._callbacks[hotkey_id] = callback
            self._fg_guards[hotkey_id] = bool(foreground_only)

    def _build_hotkey_defs(self) -> Tuple[Tuple[int, int, int, str], ...]:
        hk_cfg = getattr(GLOBAL_SETTINGS, "hotkey", None)
        pause_spec = getattr(hk_cfg, "pause_key", "F8") if hk_cfg else "F8"
        emerg_spec = getattr(hk_cfg, "emergency_abort_key", "Shift+Esc") if hk_cfg else "Shift+Esc"
        snap_spec = getattr(hk_cfg, "snapshot_key", "F9") if hk_cfg else "F9"

        p_mod, p_vk, p_lbl = parse_hotkey_spec(pause_spec, 0, VK_F8)
        e_mod, e_vk, e_lbl = parse_hotkey_spec(emerg_spec, MOD_SHIFT, VK_ESCAPE)
        s_mod, s_vk, s_lbl = parse_hotkey_spec(snap_spec, 0, VK_F9)
        return (
            (self.HOTKEY_ID_PAUSE, p_mod, p_vk, p_lbl or "F8"),
            (self.HOTKEY_ID_EMERGENCY, e_mod, e_vk, e_lbl or "Shift+Esc"),
            (self.HOTKEY_ID_SNAPSHOT, s_mod, s_vk, s_lbl or "F9"),
        )

    def _dispatch_hotkey(self, hk_id: int) -> None:
        with self._lock:
            cb = self._callbacks.get(hk_id)
            fg_only = self._fg_guards.get(hk_id, False)
            target_hwnd = self._target_hwnd
        if cb is None:
            return
        if fg_only and not is_target_window_foreground(target_hwnd):
            logger.debug("热键 [ID=%d] 因目标窗口未在前台而被焦点校验拦截", hk_id)
            return
        try:
            cb()
        except Exception as e:
            logger.error(f"全局热键回调执行异常 [ID={hk_id}]: {e}", exc_info=True)

    def start(self) -> bool:
        """启动全局热键守护线程"""
        if user32 is None:
            logger.warning("非 Windows 环境或缺失 user32.dll，全局热键禁用")
            return False

        self._running = True
        self._thread_ready.clear()
        self._thread = threading.Thread(target=self._msg_loop, daemon=True, name="GlobalHotkeyLoop")
        self._thread.start()
        self._thread_ready.wait(timeout=0.5)
        return True

    def _msg_loop(self) -> None:
        if user32 is None:
            self._thread_ready.set()
            return

        kernel32 = ctypes.windll.kernel32
        self._thread_id = kernel32.GetCurrentThreadId()

        hotkey_defs = self._build_hotkey_defs()
        registered: list[int] = []
        for hk_id, mod, vk, label in hotkey_defs:
            ok = bool(user32.RegisterHotKey(None, hk_id, mod, vk))
            if ok:
                registered.append(hk_id)
            else:
                err_code = kernel32.GetLastError()
                logger.warning(f"全局热键 [{label}] (ID={hk_id}) 注册失败（可能已被其他程序占用，Win32 err={err_code}）")

        self._registered_hotkeys = registered
        self._thread_ready.set()

        logger.info("系统级全局原生热键消息循环已就绪 (成功注册 %d/%d 个热键)", len(registered), len(hotkey_defs))

        msg = wintypes.MSG()
        while self._running:
            ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if ret == 0 or ret == -1:
                break
            if msg.message == WM_HOTKEY:
                self._dispatch_hotkey(int(msg.wParam))
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

        for hk_id in registered:
            try:
                user32.UnregisterHotKey(None, hk_id)
            except Exception:
                pass
        self._registered_hotkeys = []
        self._thread_id = 0

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and not self._thread_ready.is_set():
            self._thread_ready.wait(timeout=0.5)
        tid = self._thread_id
        if user32 is not None and tid:
            try:
                user32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=0.5)


__all__ = [
    "SystemHotkeyManager",
    "parse_hotkey_spec",
    "is_target_window_foreground",
]
