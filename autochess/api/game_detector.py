"""api/game_detector.py - 《崩坏：星穹铁道》启动与窗口前置检测服务"""
from __future__ import annotations

import ctypes
import sys
import threading
import time
from ctypes import wintypes
from typing import Callable, FrozenSet, Optional, Set, Tuple

from api.event_bus import EventBus
from api.schemas import GameProcessStatus
from core.infra.elevation import ensure_system_context, is_admin
from core.infra.game_window import (
    TARGET_CLASS, TARGET_PROCESS, TARGET_PROCESSES, TARGET_TITLES, is_cloud_game_title, probe_game_window,
)

class GameProcessDetector:
    """游戏及云客户端进程与窗口状态检测器"""

    TARGET_PROCESS = TARGET_PROCESS
    TARGET_PROCESSES = TARGET_PROCESSES
    TARGET_TITLES = TARGET_TITLES
    TARGET_CLASS = TARGET_CLASS
    def __init__(self, event_bus: Optional[EventBus] = None, poll_interval_s: float = 0.6,
                 custom_probe: Optional[Callable[[], GameProcessStatus]] = None) -> None:
        self._event_bus = event_bus
        self._poll_interval = max(0.25, float(poll_interval_s))
        self._custom_probe = custom_probe
        self._lock = threading.RLock()
        self._latest = GameProcessStatus()
        self._had_seen_game = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
    @property
    def latest(self) -> GameProcessStatus:
        with self._lock:
            return self._latest
    def detect(self, emit_if_changed: bool = True) -> GameProcessStatus:
        """立即执行一次游戏进程与窗口检测"""
        status = self._custom_probe() if self._custom_probe is not None else self._probe_windows()
        changed = game_just_closed = False
        with self._lock:
            prev = self._latest
            if status.process_running or status.window_found or status.detected:
                self._had_seen_game = True
            elif self._had_seen_game and (prev.process_running or prev.window_found or prev.detected):
                game_just_closed = True
            changed = any(getattr(prev, f) != getattr(status, f) for f in (
                "detected", "process_running", "window_found", "window_minimized", "is_foreground",
                "is_admin", "hwnd", "client_x", "client_y", "width", "height",
            ))
            self._latest = status
        if emit_if_changed and self._event_bus is not None:
            if changed:
                self._event_bus.publish("game.status", status.model_dump())
            if game_just_closed:
                self._event_bus.publish("game.closed", {"checked_at": status.checked_at})
        return status
    def start_watching(self) -> None:
        """启动后台轻量轮询，游戏启动或退出时实时通知前端"""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._watch_loop, name="GameProcessWatcher", daemon=True)
            self._thread.start()
    def stop_watching(self) -> None:
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
    def _watch_loop(self) -> None:
        try:
            self.detect(emit_if_changed=True)
        except Exception:
            pass
        while not self._stop_event.wait(self._poll_interval):
            try:
                self.detect(emit_if_changed=True)
            except Exception:
                pass
    def _probe_windows(self) -> GameProcessStatus:
        now = time.time()
        if sys.platform != "win32":
            return GameProcessStatus(detected=False, message="当前非 Windows 环境，无法检测游戏进程", checked_at=now)
        ensure_system_context()
        admin_flag = is_admin()
        info = self._find_game_window_win32()
        hwnd, title, pid = info["hwnd"], info["title"], info["pid"]
        is_minimized, width, height, is_fg = info["minimized"], info["w"], info["h"], info["is_foreground"]
        process_running = pid is not None or self._is_process_running_win32()
        display_name = "云·星穹铁道" if is_cloud_game_title(title) else "崩坏：星穹铁道"
        if hwnd and not is_minimized and width > 0 and height > 0:
            fg_suffix = "" if is_fg else "（未置顶，暂停操作）"
            return GameProcessStatus(
                detected=True, process_running=True, window_found=True, window_minimized=False,
                is_foreground=is_fg, is_admin=admin_flag, pid=pid, hwnd=hwnd, window_title=title,
                width=width, height=height, client_x=info["client_x"], client_y=info["client_y"],
                win_x=info["win_x"], win_y=info["win_y"], win_width=info["win_w"], win_height=info["win_h"],
                message=f"已检测到《{display_name}》({width}×{height}){fg_suffix}", checked_at=now,
            )
        if hwnd and is_minimized:
            return GameProcessStatus(
                detected=False, process_running=True, window_found=True, window_minimized=True,
                is_foreground=False, is_admin=admin_flag, pid=pid, hwnd=hwnd, window_title=title,
                width=width, height=height, message=f"《{display_name}》窗口已最小化，请先还原游戏窗口", checked_at=now,
            )
        if process_running:
            return GameProcessStatus(
                detected=False, process_running=True, window_found=False, is_foreground=False,
                is_admin=admin_flag, pid=pid, message="检测到 StarRail.exe 正在启动，等待游戏窗口就绪", checked_at=now,
            )
        return GameProcessStatus(
            detected=False, process_running=False, window_found=False, is_foreground=False,
            is_admin=admin_flag, message="未检测到《崩坏：星穹铁道》，请先启动游戏", checked_at=now,
        )
    def _find_game_window_win32(self) -> dict:
        return probe_game_window(target_titles=self.TARGET_TITLES, target_class=self.TARGET_CLASS)
    def _is_process_running_win32(self) -> bool:
        """兜底检测原生进程是否存在（原生 Win32 枚举，零子进程）"""
        names = enum_process_names()
        if not names:
            return False
        targets = {str(n).strip().lower() for n in getattr(self, "TARGET_PROCESSES", (self.TARGET_PROCESS,)) if str(n).strip()}
        return bool(names & targets)

TH32CS_SNAPPROCESS = 0x00000002
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
_MAX_PATH_W = 260

class _PROCESSENTRY32W(ctypes.Structure):
    """Win32 PROCESSENTRY32W 结构体（Unicode 版）"""

    _fields_ = [
        ("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)), ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * _MAX_PATH_W),
    ]

_PROCESS_NAME_CACHE: Optional[Tuple[float, FrozenSet[str]]] = None
_PROCESS_NAME_CACHE_TTL_S = 0.25
_PROCESS_NAME_CACHE_LOCK = threading.RLock()

def enum_process_names(force: bool = False) -> Set[str]:
    """枚举当前系统全部进程可执行名（小写去重，250ms 短缓存，失败安全返回空集）。"""
    global _PROCESS_NAME_CACHE
    if sys.platform != "win32":
        return set()
    now = time.time()
    with _PROCESS_NAME_CACHE_LOCK:
        cached = _PROCESS_NAME_CACHE
        if cached is not None and not force and (now - cached[0]) < _PROCESS_NAME_CACHE_TTL_S:
            return set(cached[1])
    names: Set[str] = set()
    snapshot = kernel32 = None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        kernel32.Process32FirstW.restype = wintypes.BOOL
        kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        kernel32.Process32NextW.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        snapshot = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if snapshot and snapshot != _INVALID_HANDLE_VALUE:
            entry = _PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            ok = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
            while ok:
                exe = str(entry.szExeFile or "").strip().lower()
                if exe:
                    names.add(exe)
                ok = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    except Exception:
        names = set()
    finally:
        if snapshot and snapshot != _INVALID_HANDLE_VALUE and kernel32 is not None:
            try:
                kernel32.CloseHandle(snapshot)
            except Exception:
                pass
    with _PROCESS_NAME_CACHE_LOCK:
        _PROCESS_NAME_CACHE = (now, frozenset(names))
    return names

Dict_Holder = dict