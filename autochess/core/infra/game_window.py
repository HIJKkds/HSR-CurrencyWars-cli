# -*- coding: utf-8 -*-
"""
core/infra/game_window.py - 《崩坏：星穹铁道》Win32 窗口探测与客户区几何查询公共原语

收口全仓重复的窗口枚举、标题/类名常量与客户区矩形查询逻辑：
- capture.py / high_performance_capture.py / api/game_detector.py / agent_bridge/overlay.py
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

TARGET_PROCESS = "StarRail.exe"
TARGET_TITLES: Tuple[str, ...] = ("崩坏：星穹铁道", "崩坏: 星穹铁道", "Honkai: Star Rail")
TARGET_CLASS = "UnityWndClass"


def _get_user32() -> Any:
    if sys.platform != "win32":
        return None
    try:
        return ctypes.windll.user32
    except Exception:
        return None


def _read_window_text(user32: Any, hwnd: int) -> str:
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def _read_class_name(user32: Any, hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def _title_matches(
    title: str,
    target_title: Optional[str],
    target_titles: Sequence[str],
) -> bool:
    if target_title:
        return target_title in title
    return any(t in title for t in target_titles)


def find_game_window(
    *,
    target_title: Optional[str] = None,
    target_titles: Sequence[str] = TARGET_TITLES,
    target_class: Optional[str] = TARGET_CLASS,
    require_visible: bool = True,
    require_non_minimized: bool = False,
    min_width: int = 0,
    min_height: int = 0,
) -> Tuple[Optional[int], Optional[str]]:
    """枚举顶层窗口，返回匹配到的第一个 (hwnd, title)；未找到则返回 (None, None)。"""
    user32 = _get_user32()
    if user32 is None:
        return None, None

    found_hwnd: Optional[int] = None
    found_title: Optional[str] = None
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _enum_cb(hwnd: int, _lparam: int) -> bool:
        nonlocal found_hwnd, found_title
        if require_visible and not user32.IsWindowVisible(hwnd):
            return True
        if require_non_minimized and user32.IsIconic(hwnd):
            return True
        title = _read_window_text(user32, hwnd)
        if not title:
            return True
        if not _title_matches(title, target_title, target_titles):
            return True
        if target_class:
            cls_name = _read_class_name(user32, hwnd)
            if cls_name != target_class:
                return True
        if min_width > 0 or min_height > 0:
            rc = wintypes.RECT()
            if not user32.GetClientRect(hwnd, ctypes.byref(rc)):
                return True
            w = int(rc.right - rc.left)
            h = int(rc.bottom - rc.top)
            if w < min_width or h < min_height:
                return True
        found_hwnd = int(hwnd)
        found_title = title
        return False

    try:
        user32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
    except Exception:
        return None, None
    return found_hwnd, found_title


def client_rect(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    """返回指定窗口客户区的屏幕坐标矩形 (client_x, client_y, width, height)。"""
    user32 = _get_user32()
    if user32 is None or not hwnd:
        return None
    try:
        if not user32.IsWindow(hwnd):
            return None
        rc = wintypes.RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(rc)):
            return None
        pt = wintypes.POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(pt))
        w = max(0, int(rc.right - rc.left))
        h = max(0, int(rc.bottom - rc.top))
        return int(pt.x), int(pt.y), w, h
    except Exception:
        return None


def get_window_geometry(hwnd: int) -> Optional[Dict[str, Any]]:
    """查询指定窗口的基础 Win32 几何字典 (兼容 GeometryCache 格式)。"""
    user32 = _get_user32()
    if user32 is None or not hwnd:
        return None
    try:
        if not user32.IsWindow(hwnd):
            return None
        rc_win = wintypes.RECT()
        rc_cli = wintypes.RECT()
        pt_org = wintypes.POINT(0, 0)
        user32.GetWindowRect(hwnd, ctypes.byref(rc_win))
        user32.GetClientRect(hwnd, ctypes.byref(rc_cli))
        user32.ClientToScreen(hwnd, ctypes.byref(pt_org))
        w = max(1, int(rc_cli.right - rc_cli.left))
        h = max(1, int(rc_cli.bottom - rc_cli.top))
        return {
            "hwnd": int(hwnd),
            "client_origin": (int(pt_org.x), int(pt_org.y)),
            "client_size": (w, h),
            "window_rect": (int(rc_win.left), int(rc_win.top), int(rc_win.right), int(rc_win.bottom)),
        }
    except Exception:
        return None


def find_game_client_rect(
    *,
    target_title: Optional[str] = None,
    target_titles: Sequence[str] = TARGET_TITLES,
    target_class: Optional[str] = TARGET_CLASS,
    min_width: int = 300,
    min_height: int = 200,
) -> Optional[Tuple[int, int, int, int]]:
    """定位非最小化游戏主窗口并返回其客户区屏幕矩形 (left, top, width, height)。"""
    hwnd, _ = find_game_window(
        target_title=target_title,
        target_titles=target_titles,
        target_class=target_class,
        require_visible=True,
        require_non_minimized=True,
        min_width=min_width,
        min_height=min_height,
    )
    if not hwnd:
        return None
    rect = client_rect(hwnd)
    if rect is None:
        return None
    _, _, w, h = rect
    if w < min_width or h < min_height:
        return None
    return rect


def probe_game_window(
    *,
    target_title: Optional[str] = None,
    target_titles: Sequence[str] = TARGET_TITLES,
    target_class: Optional[str] = TARGET_CLASS,
) -> Dict[str, Any]:
    """探测游戏窗口完整状态（供 GameProcessDetector 使用）。"""
    found: Dict[str, Any] = {
        "hwnd": None,
        "title": None,
        "pid": None,
        "minimized": False,
        "is_foreground": False,
        "w": 0,
        "h": 0,
        "client_x": 0,
        "client_y": 0,
        "win_x": 0,
        "win_y": 0,
        "win_w": 0,
        "win_h": 0,
    }
    user32 = _get_user32()
    if user32 is None:
        return found

    hwnd, title = find_game_window(
        target_title=target_title,
        target_titles=target_titles,
        target_class=target_class,
        require_visible=True,
        require_non_minimized=False,
    )
    if not hwnd:
        return found

    try:
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        minimized = bool(user32.IsIconic(hwnd))
        rect = wintypes.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rect))
        w = max(0, int(rect.right - rect.left))
        h = max(0, int(rect.bottom - rect.top))

        pt_cli = wintypes.POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(pt_cli))

        rc_win = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rc_win))

        fg_hwnd = user32.GetForegroundWindow()
        is_fg = bool(fg_hwnd and int(fg_hwnd) == int(hwnd) and not minimized)

        found["hwnd"] = int(hwnd)
        found["title"] = title
        found["pid"] = int(pid.value) if pid.value else None
        found["minimized"] = minimized
        found["is_foreground"] = is_fg
        found["w"] = w
        found["h"] = h
        found["client_x"] = int(pt_cli.x)
        found["client_y"] = int(pt_cli.y)
        found["win_x"] = int(rc_win.left)
        found["win_y"] = int(rc_win.top)
        found["win_w"] = max(0, int(rc_win.right - rc_win.left))
        found["win_h"] = max(0, int(rc_win.bottom - rc_win.top))
    except Exception:
        pass
    return found


__all__ = [
    "TARGET_PROCESS",
    "TARGET_TITLES",
    "TARGET_CLASS",
    "find_game_window",
    "client_rect",
    "get_window_geometry",
    "find_game_client_rect",
    "probe_game_window",
]
