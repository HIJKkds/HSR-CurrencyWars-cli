# -*- coding: utf-8 -*-
"""core/infra/_native_hook.py - `CW_USE_NATIVE_DATAPLANE=1` 时启用的原生数据面可选委托层

纯性能加速：开关关闭或原生数据面不可用时一律返回 None/False，调用方零成本回退纯 Python 路径；
本模块绝不抛出异常、绝不把 native_client 变成硬依赖。
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any, Dict, Optional

logger = logging.getLogger("NativeHook")

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_LOCK = threading.Lock()
_CLIENT: Optional[Any] = None
_PROBED = False


def native_enabled() -> bool:
    """是否显式开启原生数据面委托（CW_USE_NATIVE_DATAPLANE=1）。"""
    return str(os.environ.get("CW_USE_NATIVE_DATAPLANE") or "").strip().lower() in _TRUTHY


def get_native_client() -> Optional[Any]:
    """返回可用的原生数据面客户端；未开启/不可用时返回 None（绝不抛异常）。"""
    global _CLIENT, _PROBED
    if not native_enabled():
        return None
    if _PROBED:
        return _CLIENT
    with _LOCK:
        if _PROBED:
            return _CLIENT
        try:
            from core.infra.native_client import get_client

            _CLIENT = get_client()
        except Exception as exc:  # native_client 缺失/管道不可用
            logger.debug("原生数据面不可用，回退纯 Python 路径: %s", exc)
            _CLIENT = None
        _PROBED = True
    return _CLIENT


def reset_native_client() -> None:
    """清除探活缓存（管道重建或测试注入后重新探活）。"""
    global _CLIENT, _PROBED
    with _LOCK:
        _CLIENT = None
        _PROBED = False


def native_click(x: int, y: int, normalized: bool = False) -> bool:
    """尝试由原生数据面派发点击；成功 True，未开启/失败 False。"""
    client = get_native_client()
    if client is None:
        return False
    try:
        client.mouse_click(int(x), int(y), bool(normalized))
        return True
    except Exception as exc:
        logger.debug("原生点击失败，回退 SendInput: %s", exc)
        return False


def native_drag(x1: int, y1: int, x2: int, y2: int) -> bool:
    """尝试由原生数据面派发拖拽；成功 True，未开启/失败 False。"""
    client = get_native_client()
    if client is None:
        return False
    try:
        client.mouse_drag(int(x1), int(y1), int(x2), int(y2))
        return True
    except Exception as exc:
        logger.debug("原生拖拽失败，回退 WindMouse: %s", exc)
        return False


def native_bgra_frame() -> Optional[Any]:
    """返回原生抓取的 (h, w, 4) BGRA uint8 数组；不可用返回 None。"""
    client = get_native_client()
    if client is None:
        return None
    try:
        import numpy as np

        img = client.capture_frame()
        width, height = int(img.width), int(img.height)
        stride = int(img.stride) or width * 4
        if width <= 0 or height <= 0 or stride < width * 4:
            return None
        buf = np.frombuffer(img.bgra, dtype=np.uint8)
        if buf.size < height * stride:
            return None
        return buf[: height * stride].reshape(height, stride // 4, 4)[:, :width, :].copy()
    except Exception as exc:
        logger.debug("原生抓帧失败，回退本地采集: %s", exc)
        return None


def native_window_geometry(hwnd: int) -> Optional[Dict[str, Any]]:
    """返回与 game_window.get_window_geometry 同构的几何字典；不可用/句柄不符返回 None。"""
    client = get_native_client()
    if client is None:
        return None
    try:
        info = client.window_info()
        if int(info.get("hwnd") or 0) != int(hwnd):
            return None
        origin = info.get("client_origin") or info.get("client_pos") or info.get("origin")
        size = info.get("client_size") or info.get("client")
        rect = info.get("window_rect") or info.get("rect")
        if not origin or not size or not rect:
            return None
        return {
            "hwnd": int(hwnd),
            "client_origin": (int(origin[0]), int(origin[1])),
            "client_size": (max(1, int(size[0])), max(1, int(size[1]))),
            "window_rect": (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])),
        }
    except Exception as exc:
        logger.debug("原生窗口几何不可用，回退 Win32: %s", exc)
        return None


__all__ = [
    "native_enabled",
    "get_native_client",
    "reset_native_client",
    "native_click",
    "native_drag",
    "native_bgra_frame",
    "native_window_geometry",
]