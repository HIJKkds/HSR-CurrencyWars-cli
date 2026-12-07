# -*- coding: utf-8 -*-
"""core/infra/geometry.py - 窗口几何属性与多维坐标系转换中枢

三套坐标空间：捕获帧空间 / 游戏客户区空间 / 物理桌面绝对空间（SendInput 用）。
"""

import random
import ctypes
from ctypes import wintypes
import logging
from dataclasses import dataclass
from typing import Tuple, List, Optional, Sequence

from core.infra.elevation import ensure_system_context
from core.infra.high_performance_capture import GeometryCache
from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("Geometry")
user32 = ctypes.windll.user32 if hasattr(ctypes, "windll") else None
dwmapi = getattr(ctypes, "windll", None) and getattr(ctypes.windll, "dwmapi", None)
_DWMWA_EXTENDED_FRAME_BOUNDS = 9


class WINDOWPLACEMENT(ctypes.Structure):
    _fields_ = [
        ("length", wintypes.UINT),
        ("flags", wintypes.UINT),
        ("showCmd", wintypes.UINT),
        ("ptMinPosition", wintypes.POINT),
        ("ptMaxPosition", wintypes.POINT),
        ("rcNormalPosition", wintypes.RECT),
    ]


if user32 is not None:
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.ClientToScreen.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetWindowPlacement.argtypes = [wintypes.HWND, ctypes.POINTER(WINDOWPLACEMENT)]
    user32.GetWindowPlacement.restype = wintypes.BOOL
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int


class WindowGeometry:
    """游戏窗口几何参数容器"""

    def __init__(
        self,
        hwnd: int,
        win_rect: Tuple[int, int, int, int],
        cli_rect: Tuple[int, int, int, int],
        client_origin: Tuple[int, int],
        desktop_size: Tuple[int, int],
        dwm_rect: Optional[Tuple[int, int, int, int]] = None,
    ):
        self.hwnd, self.win_rect, self.cli_rect = hwnd, win_rect, cli_rect
        self.client_origin, self.desktop_size = client_origin, desktop_size
        self.win_width, self.win_height = win_rect[2] - win_rect[0], win_rect[3] - win_rect[1]
        self.cli_width, self.cli_height = cli_rect[2] - cli_rect[0], cli_rect[3] - cli_rect[1]
        if dwm_rect is not None and (dwm_rect[2] - dwm_rect[0]) > 0 and (dwm_rect[3] - dwm_rect[1]) > 0:
            self.dwm_rect: Tuple[int, int, int, int] = (
                int(dwm_rect[0]), int(dwm_rect[1]), int(dwm_rect[2]), int(dwm_rect[3])
            )
        else:
            self.dwm_rect = self.win_rect
        self.dwm_width = self.dwm_rect[2] - self.dwm_rect[0]
        self.dwm_height = self.dwm_rect[3] - self.dwm_rect[1]
        self.border_left = max(0, client_origin[0] - win_rect[0])
        self.title_bar_height = max(0, client_origin[1] - win_rect[1])
        self.border_right = max(0, self.win_rect[2] - (self.client_origin[0] + self.cli_width))
        self.border_bottom = max(0, self.win_rect[3] - (self.client_origin[1] + self.cli_height))
        self.dwm_border_left = max(0, client_origin[0] - self.dwm_rect[0])
        self.dwm_title_bar_height = max(0, client_origin[1] - self.dwm_rect[1])
        self.dwm_border_right = max(0, self.dwm_rect[2] - (self.client_origin[0] + self.cli_width))
        self.dwm_border_bottom = max(0, self.dwm_rect[3] - (self.client_origin[1] + self.cli_height))

    def __repr__(self):
        return (
            f"<WindowGeometry HWND={self.hwnd} Window={self.win_width}x{self.win_height} "
            f"Client={self.cli_width}x{self.cli_height} Origin={self.client_origin} "
            f"TitleBar={self.title_bar_height}px Border={self.border_left}px>"
        )


class CoordinateTransformer:
    """统一坐标系变换器（集成微秒 TTL GeometryCache）"""

    _geom_cache: GeometryCache = GeometryCache()

    @classmethod
    def invalidate_geometry_cache(cls, hwnd: Optional[int] = None) -> None:
        """使指定窗口（或全部）的几何缓存失效"""
        cls._geom_cache.invalidate(hwnd)

    @staticmethod
    def _compute_geometry(hwnd: int) -> Optional[WindowGeometry]:
        """查询 Win32 窗口矩形、客户区与虚拟桌面尺寸（最小化时改用 WINDOWPLACEMENT 还原位置）"""
        ensure_system_context()
        if user32 is None or not hwnd or not user32.IsWindow(hwnd):
            return None
        rc_win = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rc_win))
        rc_cli = wintypes.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rc_cli))
        pt_origin = wintypes.POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(pt_origin))
        if user32.IsIconic(hwnd) or rc_win.left <= -30000:
            # 最小化窗口 GetWindowRect 返回哨兵坐标：用还原位置做窗口矩形，客户区仍以真实 GetClientRect 为准
            wp = WINDOWPLACEMENT()
            wp.length = ctypes.sizeof(WINDOWPLACEMENT)
            if user32.GetWindowPlacement(hwnd, ctypes.byref(wp)):
                rc_win = wp.rcNormalPosition
                win_w = int(rc_win.right - rc_win.left)
                win_h = int(rc_win.bottom - rc_win.top)
                cli_w = int(rc_cli.right - rc_cli.left)
                cli_h = int(rc_cli.bottom - rc_cli.top)
                if win_w > 0 and win_h > 0 and 0 < cli_w <= win_w and 0 < cli_h <= win_h:
                    pt_origin.x = int(rc_win.left) + (win_w - cli_w) // 2
                    pt_origin.y = int(rc_win.top) + (win_h - cli_h) // 2
        vw = user32.GetSystemMetrics(78)
        vh = user32.GetSystemMetrics(79)
        if vw <= 0 or vh <= 0:
            vw = user32.GetSystemMetrics(0)
            vh = user32.GetSystemMetrics(1)
        dwm_rect_tuple: Optional[Tuple[int, int, int, int]] = None
        if dwmapi is not None and not user32.IsIconic(hwnd) and rc_win.left > -30000:
            try:
                rc_dwm = wintypes.RECT()
                hr = dwmapi.DwmGetWindowAttribute(
                    wintypes.HWND(hwnd),
                    ctypes.c_uint(_DWMWA_EXTENDED_FRAME_BOUNDS),
                    ctypes.byref(rc_dwm),
                    ctypes.sizeof(rc_dwm),
                )
                if hr == 0 and (rc_dwm.right - rc_dwm.left) > 0 and (rc_dwm.bottom - rc_dwm.top) > 0:
                    dwm_rect_tuple = (int(rc_dwm.left), int(rc_dwm.top), int(rc_dwm.right), int(rc_dwm.bottom))
            except Exception:
                dwm_rect_tuple = None
        return WindowGeometry(
            hwnd=hwnd,
            win_rect=(rc_win.left, rc_win.top, rc_win.right, rc_win.bottom),
            cli_rect=(rc_cli.left, rc_cli.top, rc_cli.right, rc_cli.bottom),
            client_origin=(pt_origin.x, pt_origin.y),
            desktop_size=(vw, vh),
            dwm_rect=dwm_rect_tuple,
        )

    @classmethod
    def get_geometry(cls, hwnd: int, use_cache: bool = True) -> Optional[WindowGeometry]:
        """获取指定窗口几何结构（默认复用 TTL 缓存，窗口失效时立即淘汰）"""
        ensure_system_context()
        if user32 is None or not hwnd or not user32.IsWindow(hwnd):
            cls._geom_cache.invalidate(hwnd)
            return None
        if not use_cache:
            geom = cls._compute_geometry(hwnd)
            if geom is None:
                cls._geom_cache.invalidate(hwnd)
            return geom
        return cls._geom_cache.get_or_compute(hwnd, cls._compute_geometry)

    @classmethod
    def _to_screen(
        cls,
        geom: WindowGeometry,
        cap_x: float,
        cap_y: float,
        cap_w: Optional[int] = None,
        cap_h: Optional[int] = None,
    ) -> Tuple[int, int]:
        """在已取得的窗口几何上执行捕获帧→屏幕坐标换算（纯计算，不重复查询窗口）"""
        if cap_w is not None and cap_h is not None and cap_w > 0 and cap_h > 0:
            # WGC captures DWMWA_EXTENDED_FRAME_BOUNDS (no invisible Win10/11 shadow borders),
            # whereas BitBlt captures GetClientRect. Match against the closest surface height.
            dist_dwm = abs(cap_h - geom.dwm_height)
            dist_win = abs(cap_h - geom.win_height)
            dist_cli = abs(cap_h - geom.cli_height)
            if min(dist_dwm, dist_win) < dist_cli:
                if dist_dwm <= dist_win and geom.dwm_width > 0 and geom.dwm_height > 0:
                    scale_x = geom.dwm_width / float(cap_w)
                    scale_y = geom.dwm_height / float(cap_h)
                    screen_x = geom.dwm_rect[0] + int(round(cap_x * scale_x))
                    screen_y = geom.dwm_rect[1] + int(round(cap_y * scale_y))
                else:
                    scale_x = geom.win_width / float(cap_w)
                    scale_y = geom.win_height / float(cap_h)
                    screen_x = geom.win_rect[0] + int(round(cap_x * scale_x))
                    screen_y = geom.win_rect[1] + int(round(cap_y * scale_y))
            else:
                scale_x = geom.cli_width / float(cap_w)
                scale_y = geom.cli_height / float(cap_h)
                screen_x = geom.client_origin[0] + int(round(cap_x * scale_x))
                screen_y = geom.client_origin[1] + int(round(cap_y * scale_y))
        else:
            is_window_framed = geom.dwm_height > geom.cli_height + 10
            base_x, base_y = (geom.dwm_rect[0], geom.dwm_rect[1]) if is_window_framed else geom.client_origin
            screen_x = base_x + int(round(cap_x))
            screen_y = base_y + int(round(cap_y))
        return screen_x, screen_y

    @classmethod
    def capture_to_screen(
        cls,
        hwnd: int,
        cap_x: float,
        cap_y: float,
        cap_w: Optional[int] = None,
        cap_h: Optional[int] = None,
    ) -> Tuple[int, int]:
        """捕获帧像素坐标 → 物理桌面屏幕绝对坐标（自适应标题栏补偿与高 DPI 缩放）"""
        geom = cls.get_geometry(hwnd)
        if not geom:
            return int(round(cap_x)), int(round(cap_y))
        return cls._to_screen(geom, cap_x, cap_y, cap_w=cap_w, cap_h=cap_h)

    @classmethod
    def capture_box_to_screen(
        cls,
        hwnd: int,
        box: List[float],
        cap_w: Optional[int] = None,
        cap_h: Optional[int] = None,
    ) -> Tuple[int, int, int, int]:
        """捕获帧矩形 [x1, y1, x2, y2] → 物理屏幕绝对矩形 (left, top, right, bottom)"""
        geom = cls.get_geometry(hwnd)
        if not geom:
            x1, y1 = int(round(box[0])), int(round(box[1]))
            x2, y2 = int(round(box[2])), int(round(box[3]))
            return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        x1, y1 = cls._to_screen(geom, box[0], box[1], cap_w=cap_w, cap_h=cap_h)
        x2, y2 = cls._to_screen(geom, box[2], box[3], cap_w=cap_w, cap_h=cap_h)
        return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    @classmethod
    def capture_to_client(cls, *args, **kwargs) -> Tuple[int, int]:
        """捕获图像坐标 → 游戏窗口客户区坐标（含 DPI/分辨率缩放修正）；兼容多组位置参数形态"""
        geom: Optional[WindowGeometry] = None
        cap_w, cap_h = int(kwargs.get("cap_w", 0) or 0), int(kwargs.get("cap_h", 0) or 0)
        if len(args) >= 3:
            if isinstance(args[2], WindowGeometry):
                cap_x, cap_y, geom = args[0], args[1], args[2]
                cap_w = int(args[3] or 0) if len(args) > 3 else cap_w
                cap_h = int(args[4] or 0) if len(args) > 4 else cap_h
            elif isinstance(args[0], int):
                hwnd, cap_x, cap_y = args[0], args[1], args[2]
                geom = cls.get_geometry(hwnd)
                cap_w = int(args[3] or 0) if len(args) > 3 else cap_w
                cap_h = int(args[4] or 0) if len(args) > 4 else cap_h
            else:
                cap_x, cap_y = args[0], args[1]
        else:
            cap_x = kwargs.get("cap_x", args[0] if len(args) > 0 else 0)
            cap_y = kwargs.get("cap_y", args[1] if len(args) > 1 else 0)
            geom = kwargs.get("geom")
            if geom is None and "hwnd" in kwargs:
                geom = cls.get_geometry(kwargs["hwnd"])
        if not geom:
            return int(round(cap_x)), int(round(cap_y))
        if cap_w > 0 and cap_h > 0:
            dist_dwm = abs(cap_h - geom.dwm_height)
            dist_win = abs(cap_h - geom.win_height)
            dist_cli = abs(cap_h - geom.cli_height)
            is_window_framed = min(dist_dwm, dist_win) < dist_cli
            use_dwm = dist_dwm <= dist_win
        else:
            is_window_framed = geom.dwm_height > geom.cli_height + 10
            use_dwm = True
        if not is_window_framed:
            scale_x = (geom.cli_width / float(cap_w)) if cap_w > 0 else 1.0
            scale_y = (geom.cli_height / float(cap_h)) if cap_h > 0 else 1.0
            return int(round(cap_x * scale_x)), int(round(cap_y * scale_y))
        b_left = getattr(geom, "dwm_border_left", geom.border_left) if use_dwm else geom.border_left
        b_top = getattr(geom, "dwm_title_bar_height", geom.title_bar_height) if use_dwm else geom.title_bar_height
        b_right = getattr(geom, "dwm_border_right", getattr(geom, "border_right", 0)) if use_dwm else getattr(geom, "border_right", 0)
        b_bottom = getattr(geom, "dwm_border_bottom", getattr(geom, "border_bottom", 0)) if use_dwm else getattr(geom, "border_bottom", 0)
        if cap_w > 0 and cap_h > 0:
            win_w = float(getattr(geom, "dwm_width", geom.win_width) if use_dwm else geom.win_width)
            win_h = float(getattr(geom, "dwm_height", geom.win_height) if use_dwm else geom.win_height)
            wx = float(cap_x) * (win_w / float(cap_w)) if win_w > 0 else float(cap_x)
            wy = float(cap_y) * (win_h / float(cap_h)) if win_h > 0 else float(cap_y)
            cli_x = max(0.0, min(float(geom.cli_width), wx - float(b_left)))
            cli_y = max(0.0, min(float(geom.cli_height), wy - float(b_top)))
            return int(round(cli_x)), int(round(cli_y))
        rel_x = max(0.0, float(cap_x) - float(b_left))
        rel_y = max(0.0, float(cap_y) - float(b_top))
        valid_cap_w = max(1.0, float(geom.cli_width))
        valid_cap_h = max(1.0, float(geom.cli_height))
        scale_x = float(geom.cli_width) / valid_cap_w
        scale_y = float(geom.cli_height) / valid_cap_h
        return int(round(rel_x * scale_x)), int(round(rel_y * scale_y))

    @classmethod
    def client_to_screen(cls, hwnd: int, client_x: float, client_y: float) -> Tuple[int, int]:
        """客户区坐标 → 物理屏幕坐标"""
        geom = cls.get_geometry(hwnd)
        if not geom:
            return int(client_x), int(client_y)
        return geom.client_origin[0] + int(client_x), geom.client_origin[1] + int(client_y)

    @classmethod
    def get_gaussian_roi_point(
        cls,
        box: List[float],
        max_jitter_pixels: float = 3.5,
        inner_ratio: float = 0.08,
        sigma_ratio: float = 0.025,
    ) -> Tuple[int, int]:
        """定位标识框几何中心，并按 sigma_ratio 施加受 inner_ratio/max_jitter_pixels 约束的高斯微抖动"""
        x1, y1, x2, y2 = box[:4]
        w = max(1.0, float(x2 - x1))
        h = max(1.0, float(y2 - y1))
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        max_dx = min(float(max_jitter_pixels), (w * inner_ratio) / 2.0)
        max_dy = min(float(max_jitter_pixels), (h * inner_ratio) / 2.0)
        ratio = max(0.0, float(sigma_ratio))
        if ratio <= 0.0 or max_dx <= 0.0 or max_dy <= 0.0:
            return int(round(cx)), int(round(cy))
        sigma_x = min(max_dx, w * ratio)
        sigma_y = min(max_dy, h * ratio)
        dx = max(-max_dx, min(max_dx, random.gauss(0, sigma_x)))
        dy = max(-max_dy, min(max_dy, random.gauss(0, sigma_y)))
        return int(round(cx + dx)), int(round(cy + dy))

    @staticmethod
    def get_slot_foot_anchor(box: List[int]) -> Tuple[int, int]:
        """槽位底部中心吸附点"""
        return int(round((box[0] + box[2]) / 2.0)), int(round(box[3]))


@dataclass(frozen=True)
class UILayoutAnchors:
    """标准化归一化 UI 几何锚点坐标系统（16:9 视口归一化比例）"""

    bench_zone_sell_left: Tuple[float, float] = GLOBAL_SETTINGS.ui.bench_zone_sell_left
    bench_zone_sell_right: Tuple[float, float] = GLOBAL_SETTINGS.ui.bench_zone_sell_right

    @classmethod
    def get_content_viewport(
        cls,
        screen_w: int,
        screen_h: int,
        target_aspect: Optional[float] = None,
    ) -> Tuple[int, int, int, int]:
        """16:9 游戏内容有效区域 (offset_x, offset_y, vp_w, vp_h)，超宽/窄高屏做黑边补偿"""
        sw, sh = int(screen_w or 0), int(screen_h or 0)
        if sw <= 0 or sh <= 0:
            return 0, 0, 0, 0
        eff_aspect = float(target_aspect) if target_aspect is not None else float(GLOBAL_SETTINGS.ui.target_aspect_ratio)
        current_aspect = sw / float(sh)
        if abs(current_aspect - eff_aspect) < 0.01:
            return 0, 0, sw, sh
        if current_aspect > eff_aspect:
            vp_w = int(round(sh * eff_aspect))
            return (sw - vp_w) // 2, 0, vp_w, sh
        vp_h = int(round(sw / eff_aspect))
        return 0, (sh - vp_h) // 2, sw, vp_h

    @classmethod
    def get_anchor_pos(cls, anchor: Tuple[float, float], screen_w: int, screen_h: int) -> Tuple[int, int]:
        """归一化锚点 → 屏幕像素坐标（兼容 16:9 / 16:10 / 21:9 / 32:9）"""
        offset_x, offset_y, vp_w, vp_h = cls.get_content_viewport(screen_w, screen_h)
        if vp_w <= 0 or vp_h <= 0:
            return 0, 0
        return offset_x + int(round(float(anchor[0]) * vp_w)), offset_y + int(round(float(anchor[1]) * vp_h))

    @classmethod
    def normalized_box_to_pixels(
        cls,
        norm_box: Sequence[float],
        screen_w: int,
        screen_h: int,
    ) -> List[int]:
        """16:9 内容区归一化矩形 → 帧像素矩形"""
        if not isinstance(norm_box, (list, tuple)) or len(norm_box) < 4:
            return [0, 0, 0, 0]
        x1, y1 = cls.get_anchor_pos((float(norm_box[0]), float(norm_box[1])), screen_w, screen_h)
        x2, y2 = cls.get_anchor_pos((float(norm_box[2]), float(norm_box[3])), screen_w, screen_h)
        return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def get_anchor_pos(anchor: Tuple[float, float], screen_w: int, screen_h: int) -> Tuple[int, int]:
    """归一化锚点 → 屏幕像素坐标"""
    return UILayoutAnchors.get_anchor_pos(anchor, screen_w, screen_h)


def get_content_viewport(
    screen_w: int,
    screen_h: int,
    target_aspect: Optional[float] = None,
) -> Tuple[int, int, int, int]:
    """16:9 内容有效区域 (offset_x, offset_y, vp_w, vp_h)"""
    return UILayoutAnchors.get_content_viewport(screen_w, screen_h, target_aspect=target_aspect)


def normalized_box_to_pixels(
    norm_box: Sequence[float],
    screen_w: int,
    screen_h: int,
) -> List[int]:
    """16:9 内容区归一化矩形 → 像素矩形"""
    return UILayoutAnchors.normalized_box_to_pixels(norm_box, screen_w, screen_h)


__all__ = [
    "WindowGeometry",
    "CoordinateTransformer",
    "UILayoutAnchors",
    "get_anchor_pos",
    "get_content_viewport",
    "normalized_box_to_pixels",
]