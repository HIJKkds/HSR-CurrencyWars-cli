# -*- coding: utf-8 -*-
"""
core/infra/game_window.py - 《崩坏：星穹铁道》Win32 窗口探测与客户区几何查询公共原语

收口全仓重复的窗口枚举、标题/类名常量与客户区矩形查询逻辑：
- capture.py / high_performance_capture.py / api/game_detector.py / agent_bridge/overlay.py
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

TARGET_PROCESS = "StarRail.exe"
TARGET_TITLES: Tuple[str, ...] = ("崩坏：星穹铁道", "崩坏: 星穹铁道", "Honkai: Star Rail")
TARGET_CLASS = "UnityWndClass"

# 《云·星穹铁道》PC 桌面客户端 / PWA / 浏览器独立窗口兼容配置
CLOUD_TARGET_TITLES: Tuple[str, ...] = (
    "云·星穹铁道",
    "云·崩坏：星穹铁道",
    "云·崩坏: 星穹铁道",
    "云崩坏：星穹铁道",
    "云星穹铁道",
    "Cloud Honkai: Star Rail",
    "Honkai: Star Rail Cloud",
)
CLOUD_TARGET_PROCESSES: Tuple[str, ...] = (
    "CloudStarRail.exe",
    "miHoYoCloudGame.exe",
    "StarRailCloud.exe",
    "云·星穹铁道.exe",
)
TARGET_PROCESSES: Tuple[str, ...] = (TARGET_PROCESS,) + CLOUD_TARGET_PROCESSES
CLOUD_ALLOWED_CLASS_PREFIXES: Tuple[str, ...] = (
    "Chrome_WidgetWin_",
    "CefBrowserWindow",
    "Qt5",
    "Qt6",
    "ApplicationFrameWindow",
    "UnityWndClass",
    "SDL_app",
    "Electron_WidgetWin_",
    "HwndWrapper",
)
_EXCLUDED_WINDOW_CLASSES: frozenset[str] = frozenset({
    "ConsoleWindowClass",
    "CASCADIA_HOSTING_WINDOW_CLASS",
    "Notepad",
    "CabinetWClass",
    "ExploreWClass",
    "Shell_TrayWnd",
    "WorkerW",
    "Progman",
    "TaskManagerWindow",
    "TkTopLevel",
})


def is_cloud_game_title(title: Optional[str]) -> bool:
    """判断窗口标题是否属于《云·星穹铁道》客户端/网页窗口。"""
    s = str(title or "").strip()
    if not s:
        return False
    return any(t in s for t in CLOUD_TARGET_TITLES)


def _is_cloud_class_acceptable(cls_name: str, w: int, h: int) -> bool:
    if cls_name in _EXCLUDED_WINDOW_CLASSES:
        return False
    if any(cls_name.startswith(pref) for pref in CLOUD_ALLOWED_CLASS_PREFIXES):
        return True
    # 兜底：若未来云客户端更换桌面框架类名，允许足够大的顶层非终端/非编辑器窗口匹配
    return w >= 640 and h >= 360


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
    allow_cloud: bool = True,
) -> Tuple[Optional[int], Optional[str]]:
    """枚举顶层窗口，按优先级定位《崩坏：星穹铁道》原生客户端或《云·星穹铁道》PC 桌面客户端。

    优先级：
    0. 环境变量 `SR_GAME_WINDOW_TITLE`（及可选 `SR_GAME_WINDOW_CLASS`）显式覆盖；
    1. 原生 PC 客户端（`TARGET_TITLES` + `UnityWndClass`）；
    2. 云·星穹铁道 PC 客户端 / 独立窗口（`CLOUD_TARGET_TITLES`，优先取面积最大的游戏主窗体）。
    """
    user32 = _get_user32()
    if user32 is None:
        return None, None

    env_title = str(os.environ.get("SR_GAME_WINDOW_TITLE") or "").strip()
    env_class = str(os.environ.get("SR_GAME_WINDOW_CLASS") or "").strip()
    use_default_cloud_fallback = (
        allow_cloud
        and not target_title
        and not env_title
        and target_class == TARGET_CLASS
    )

    native_match: Optional[Tuple[int, str]] = None
    env_match: Optional[Tuple[int, str, int]] = None  # (hwnd, title, area)
    cloud_candidates: List[Tuple[int, int, str]] = []  # (area, hwnd, title)
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _get_client_wh(hwnd: int) -> Tuple[int, int]:
        rc = wintypes.RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(rc)):
            return 0, 0
        return max(0, int(rc.right - rc.left)), max(0, int(rc.bottom - rc.top))

    def _enum_cb(hwnd: int, _lparam: int) -> bool:
        nonlocal native_match, env_match
        if require_visible and not user32.IsWindowVisible(hwnd):
            return True
        if require_non_minimized and user32.IsIconic(hwnd):
            return True
        title = _read_window_text(user32, hwnd)
        if not title:
            return True

        # 0. 环境变量显式覆盖
        if env_title and not target_title:
            if env_title in title:
                cls_name = _read_class_name(user32, hwnd)
                if env_class and cls_name != env_class:
                    return True
                if not env_class and cls_name in _EXCLUDED_WINDOW_CLASSES:
                    return True
                w, h = _get_client_wh(hwnd)
                if (min_width > 0 and w < min_width) or (min_height > 0 and h < min_height):
                    return True
                area = w * h
                if env_match is None or area > env_match[2]:
                    env_match = (int(hwnd), title, area)
            return True

        # 1. 原生客户端精确匹配（或调用方显式指定 target_title / target_class）
        if _title_matches(title, target_title, target_titles):
            cls_ok = True
            if target_class:
                cls_name = _read_class_name(user32, hwnd)
                cls_ok = (cls_name == target_class)
            if cls_ok:
                if min_width > 0 or min_height > 0:
                    w, h = _get_client_wh(hwnd)
                    if w < min_width or h < min_height:
                        return True
                native_match = (int(hwnd), title)
                return False

        # 2. 《云·星穹铁道》PC 桌面客户端 / 独立窗口匹配
        if use_default_cloud_fallback and is_cloud_game_title(title):
            cls_name = _read_class_name(user32, hwnd)
            w, h = _get_client_wh(hwnd)
            if not _is_cloud_class_acceptable(cls_name, w, h):
                return True
            if (min_width > 0 and w < min_width) or (min_height > 0 and h < min_height):
                return True
            # 排除极小托盘/气泡壳窗口（未最小化时宽高应正常）
            is_min = bool(user32.IsIconic(hwnd))
            if not is_min and (w < 300 or h < 200):
                return True
            cloud_candidates.append((w * h, int(hwnd), title))
        return True

    try:
        user32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
    except Exception:
        return None, None

    if env_match is not None:
        return env_match[0], env_match[1]
    if native_match is not None:
        return native_match
    if cloud_candidates:
        cloud_candidates.sort(key=lambda item: item[0], reverse=True)
        _, best_hwnd, best_title = cloud_candidates[0]
        return best_hwnd, best_title
    return None, None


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
    "TARGET_PROCESSES",
    "CLOUD_TARGET_PROCESSES",
    "TARGET_TITLES",
    "CLOUD_TARGET_TITLES",
    "TARGET_CLASS",
    "CLOUD_ALLOWED_CLASS_PREFIXES",
    "is_cloud_game_title",
    "find_game_window",
    "client_rect",
    "get_window_geometry",
    "find_game_client_rect",
    "probe_game_window",
]
