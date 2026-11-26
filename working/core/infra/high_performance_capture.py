# -*- coding: utf-8 -*-
"""
core/infra/high_performance_capture.py - 高性能三缓冲与窗口几何缓存原语

核心原语：
1. LockFreeTripleBuffer: 高吞吐三缓冲原子指针轮转环 (具备读钉住 Pinning 机制与零覆写保证)；
2. GeometryCache: 微秒 TTL (0.15s) 窗口几何参数与客户区坐标缓存，消除冗余 Win32 探测开销。
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple, TypeVar
import numpy as np

logger = logging.getLogger("HighPerformanceCapture")

_T = TypeVar("_T")

try:
    user32 = ctypes.windll.user32
except Exception:
    user32 = None


class LockFreeTripleBuffer:
    """
    高吞吐三缓冲原子指针轮转环 (具备读钉住 Pinning 机制、跨线程安全等待与零覆写保证)
    """

    def __init__(self, buffer_shapes: Tuple[int, int, int] = (1080, 1920, 3), dtype=np.uint8):
        self._shape = buffer_shapes
        self._dtype = dtype
        self._buffers = [np.zeros(buffer_shapes, dtype=dtype) for _ in range(3)]
        self._timestamps = [0.0, 0.0, 0.0]
        self._producer_idx, self._ready_idx, self._consumer_idx = 0, 1, 2
        self._swap_lock = threading.Lock()
        self._pin_cond = threading.Condition(self._swap_lock)
        self._new_frame_event = threading.Event()
        self._consumer_pinned = False
        self._pin_owner_tid: Optional[int] = None

    def get_producer_buffer(self) -> np.ndarray:
        """获取生产者写入缓冲区（严格隔离于当前 consumer 缓冲区）"""
        with self._swap_lock:
            if self._producer_idx == self._consumer_idx:
                for cand in (0, 1, 2):
                    if cand not in (self._consumer_idx, self._ready_idx):
                        self._producer_idx = cand
                        break
            return self._buffers[self._producer_idx]

    def publish_producer_buffer(self, timestamp: Optional[float] = None) -> None:
        """发布生产者缓冲区，将其原子轮换至就绪槽 (不干扰被钉住的 consumer 槽)"""
        ts = timestamp if timestamp is not None else time.perf_counter()
        with self._swap_lock:
            if self._consumer_pinned and self._ready_idx == self._consumer_idx:
                for cand in (0, 1, 2):
                    if cand not in (self._consumer_idx, self._producer_idx):
                        self._ready_idx = cand
                        break
            self._timestamps[self._producer_idx] = ts
            self._producer_idx, self._ready_idx = self._ready_idx, self._producer_idx
        self._new_frame_event.set()

    def acquire_latest_consumer_frame(
        self,
        timeout: float = 0.5,
        pin: bool = True,
    ) -> Tuple[Optional[np.ndarray], float]:
        """
        消费者获取最新就绪帧并按需施加读取钉住 (Pinning)。
        若其他消费者线程正持有钉住状态，等待释放后再交换，防止在读缓冲区被换出后遭生产者覆写。
        """
        cur_tid = threading.get_ident()
        with self._pin_cond:
            if self._consumer_pinned and self._pin_owner_tid != cur_tid:
                deadline = time.perf_counter() + max(0.0, float(timeout))
                while self._consumer_pinned and self._pin_owner_tid != cur_tid:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        if self._timestamps[self._consumer_idx] > 0:
                            return self._buffers[self._consumer_idx], self._timestamps[self._consumer_idx]
                        return None, 0.0
                    self._pin_cond.wait(timeout=rem)

        if not self._new_frame_event.is_set():
            if not self._new_frame_event.wait(timeout=timeout):
                with self._pin_cond:
                    if self._timestamps[self._consumer_idx] > 0:
                        if pin:
                            self._consumer_pinned = True
                            self._pin_owner_tid = cur_tid
                        return self._buffers[self._consumer_idx], self._timestamps[self._consumer_idx]
                return None, 0.0

        with self._pin_cond:
            self._new_frame_event.clear()
            self._consumer_idx, self._ready_idx = self._ready_idx, self._consumer_idx
            self._consumer_pinned = bool(pin)
            self._pin_owner_tid = cur_tid if pin else None
            return self._buffers[self._consumer_idx], self._timestamps[self._consumer_idx]

    def release_consumer_pin(self) -> None:
        """释放消费者钉住状态并唤醒等待方"""
        with self._pin_cond:
            self._consumer_pinned = False
            self._pin_owner_tid = None
            self._pin_cond.notify_all()


class GeometryCache:
    """微秒级 TTL 窗口几何矩形与客户区坐标缓存（支持通用对象缓存与即时失效）"""

    def __init__(self, ttl_sec: Optional[float] = None):
        self._explicit_ttl = ttl_sec is not None
        if ttl_sec is None:
            ttl_sec = self._read_global_ttl()
        self.ttl = max(0.01, float(ttl_sec))
        self._last_query_ts = 0.0
        self._cached_hwnd: Optional[int] = None
        self._cached_geom: Optional[Any] = None
        self._lock = threading.RLock()

    @staticmethod
    def _read_global_ttl() -> float:
        try:
            from core.settings import GLOBAL_SETTINGS
            return max(0.01, float(GLOBAL_SETTINGS.capture.geometry_cache_ttl_s))
        except Exception:
            return 0.15

    def _effective_ttl(self) -> float:
        if self._explicit_ttl:
            return max(0.01, float(self.ttl))
        return self._read_global_ttl()

    def invalidate(self, hwnd: Optional[int] = None) -> None:
        """使指定窗口（或全部）缓存立即失效"""
        with self._lock:
            if hwnd is None or self._cached_hwnd == hwnd:
                self._cached_hwnd = None
                self._cached_geom = None
                self._last_query_ts = 0.0

    def get_or_compute(self, hwnd: int, builder: Callable[[int], Optional[_T]]) -> Optional[_T]:
        """按 hwnd + TTL 缓存任意几何对象，窗口无效或过期时自动重算"""
        if not hwnd:
            return None
        ttl = self._effective_ttl()
        with self._lock:
            now = time.perf_counter()
            if (
                self._cached_geom is not None
                and self._cached_hwnd == hwnd
                and (now - self._last_query_ts) < ttl
            ):
                return self._cached_geom

            val = builder(hwnd)
            if val is None:
                self._cached_hwnd = None
                self._cached_geom = None
                self._last_query_ts = 0.0
                return None

            self._cached_geom = val
            self._cached_hwnd = hwnd
            self._last_query_ts = time.perf_counter()
            return val

    def get_geometry(self, hwnd: int) -> Optional[Dict[str, Any]]:
        """获取并缓存基础 Win32 窗口几何字典"""
        def _query(target_hwnd: int) -> Optional[Dict[str, Any]]:
            if not target_hwnd or user32 is None or not user32.IsWindow(target_hwnd):
                return None
            rc_win = wintypes.RECT()
            rc_cli = wintypes.RECT()
            pt_org = wintypes.POINT(0, 0)

            user32.GetWindowRect(target_hwnd, ctypes.byref(rc_win))
            user32.GetClientRect(target_hwnd, ctypes.byref(rc_cli))
            user32.ClientToScreen(target_hwnd, ctypes.byref(pt_org))

            w = max(1, rc_cli.right - rc_cli.left)
            h = max(1, rc_cli.bottom - rc_cli.top)
            return {
                "hwnd": target_hwnd,
                "client_origin": (pt_org.x, pt_org.y),
                "client_size": (w, h),
                "window_rect": (rc_win.left, rc_win.top, rc_win.right, rc_win.bottom),
            }

        return self.get_or_compute(hwnd, _query)


__all__ = [
    "LockFreeTripleBuffer",
    "GeometryCache",
]
