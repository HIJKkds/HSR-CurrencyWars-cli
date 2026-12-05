# -*- coding: utf-8 -*-
"""core/infra/_native_hook.py - `CW_USE_NATIVE_DATAPLANE=1` 时启用的原生数据面可选委托层

纯性能加速：开关关闭或原生数据面不可用时一律返回 None/False，调用方零成本回退纯 Python 路径；
本模块绝不抛出异常、绝不把 native_client 变成硬依赖。
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("NativeHook")

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_LOCK = threading.Lock()
_CLIENT: Optional[Any] = None
_PROBED = False
# 冷却重探：原生数据面探活失败后不永久缓存 None，而是等待冷却期后重新探活
_PROBE_COOLDOWN_S = 5.0
_NEXT_PROBE_TS = 0.0


def native_enabled() -> bool:
    """是否显式开启原生数据面委托（CW_USE_NATIVE_DATAPLANE=1）。"""
    return str(os.environ.get("CW_USE_NATIVE_DATAPLANE") or "").strip().lower() in _TRUTHY


def get_native_client() -> Optional[Any]:
    """返回可用的原生数据面客户端；未开启/不可用/冷却中时返回 None（绝不抛异常）。"""
    global _CLIENT, _PROBED, _NEXT_PROBE_TS
    if not native_enabled():
        return None
    client = _CLIENT
    if client is not None:
        return client
    if _PROBED and time.monotonic() < _NEXT_PROBE_TS:
        return None
    with _LOCK:
        if _CLIENT is not None:
            return _CLIENT
        if _PROBED and time.monotonic() < _NEXT_PROBE_TS:
            return None
        try:
            from core.infra.native_client import get_client

            _CLIENT = get_client()
        except Exception as exc:  # native_client 缺失/管道不可用
            logger.debug("原生数据面不可用，回退纯 Python 路径: %s", exc)
            _CLIENT = None
        _PROBED = True
        # 探活失败：进入冷却窗口，到期后允许重新探活（管道重建后可自动恢复）
        _NEXT_PROBE_TS = 0.0 if _CLIENT is not None else time.monotonic() + _PROBE_COOLDOWN_S
    return _CLIENT


def _drop_client(reason: str = "") -> None:
    """摘除失效客户端并启动冷却重探（仅用于非 FUSED 的可用性故障）。"""
    global _CLIENT, _PROBED, _NEXT_PROBE_TS
    with _LOCK:
        _CLIENT = None
        _PROBED = True
        _NEXT_PROBE_TS = time.monotonic() + _PROBE_COOLDOWN_S
    logger.debug("原生数据面连接失效，已清理缓存并进入 %.1fs 冷却重探: %s", _PROBE_COOLDOWN_S, reason)


def _is_unavailable_error(exc: BaseException) -> bool:
    """是否为「数据面不可用」类故障（非 FUSED）：这类故障应清理客户端并冷却重探。"""
    try:
        from core.infra.native_client import NativeDataPlaneUnavailable
    except Exception:  # pragma: no cover - 原生客户端缺失
        return False
    return isinstance(exc, NativeDataPlaneUnavailable)


def reset_native_client() -> None:
    """清除探活缓存（管道重建或测试注入后重新探活）。"""
    global _CLIENT, _PROBED, _NEXT_PROBE_TS
    with _LOCK:
        _CLIENT = None
        _PROBED = False
        _NEXT_PROBE_TS = 0.0


_FUSED_REASON = "fused"


def _is_fused_error(exc: BaseException) -> bool:
    """FUSED 急停判定：兼容原生客户端的 reason 字段与 fused 布尔标记。"""
    if str(getattr(exc, "reason", "") or "") == _FUSED_REASON:
        return True
    return bool(getattr(exc, "fused", False))


def _as_fused_error(exc: BaseException) -> BaseException:
    """把 FUSED 异常规整为带 reason="fused" 的 NativeDataPlaneError，供 action.py 统一识别并熔断。"""
    if str(getattr(exc, "reason", "") or "") == _FUSED_REASON:
        return exc
    try:
        from core.infra.native_client import NativeDataPlaneError
    except Exception:  # pragma: no cover - 原生客户端缺失时保持原异常
        return exc
    try:
        return NativeDataPlaneError(str(exc) or _FUSED_REASON, reason=_FUSED_REASON)
    except Exception:  # pragma: no cover - 构造失败时保持原异常
        return exc


def native_click(x: float, y: float, normalized: bool = False) -> bool:
    """尝试由原生数据面派发点击；成功 True，未开启/连接失败 False；FUSED 急停时禁止回退并直接抛出。"""
    client = get_native_client()
    if client is None:
        return False
    try:
        px = float(x) if normalized else int(round(x))
        py = float(y) if normalized else int(round(y))
        client.mouse_click(px, py, bool(normalized))
        return True
    except Exception as exc:
        if _is_fused_error(exc):
            logger.warning("原生数据面处于 FUSED 急停状态，拒绝回退本地点击: %s", exc)
            raise _as_fused_error(exc) from exc
        if _is_unavailable_error(exc):
            _drop_client(str(exc))
        logger.debug("原生点击失败，回退 SendInput: %s", exc)
        return False


def native_drag(x1: float, y1: float, x2: float, y2: float) -> bool:
    """尝试由原生数据面派发拖拽；成功 True，未开启/连接失败 False；FUSED 急停时禁止回退并直接抛出。"""
    client = get_native_client()
    if client is None:
        return False
    try:
        client.mouse_drag(float(x1), float(y1), float(x2), float(y2))
        return True
    except Exception as exc:
        if _is_fused_error(exc):
            logger.warning("原生数据面处于 FUSED 急停状态，拒绝回退本地拖拽: %s", exc)
            raise _as_fused_error(exc) from exc
        if _is_unavailable_error(exc):
            _drop_client(str(exc))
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
        if _is_unavailable_error(exc):
            _drop_client(str(exc))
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
        if not origin and "client_x" in info and "client_y" in info:
            origin = (info["client_x"], info["client_y"])
        if not size and "w" in info and "h" in info:
            size = (info["w"], info["h"])
        if not rect and all(k in info for k in ("win_x", "win_y", "win_w", "win_h")):
            wx, wy = int(info["win_x"]), int(info["win_y"])
            rect = (wx, wy, wx + int(info["win_w"]), wy + int(info["win_h"]))
        if not origin or not size or not rect:
            return None
        w, h = int(size[0]), int(size[1])
        if w <= 0 or h <= 0:
            return None
        return {
            "hwnd": int(hwnd),
            "client_origin": (int(origin[0]), int(origin[1])),
            "client_size": (w, h),
            "window_rect": (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])),
        }
    except Exception as exc:
        if _is_unavailable_error(exc):
            _drop_client(str(exc))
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