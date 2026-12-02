# -*- coding: utf-8 -*-
"""
core/infra/capture.py - 《崩坏：星穹铁道》独立窗口内存屏幕捕捉模块

核心技术：
- 基于 Windows Graphics Capture (WGC) API，直接从系统/显存的 DWM 合成表面捕获独占窗口纹理。
- 非侵入性：零注入、零内存钩子、不修改游戏进程虚拟内存，安全合规。
- 遮挡免疫：即使游戏窗口被浏览器、IDE、聊天工具遮挡，捕获到的画面依然是纯净的游戏渲染内容。
"""

import ctypes
from ctypes import wintypes
import logging
import os
import re
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from core.infra.elevation import ensure_system_context
from core.infra.game_window import (
    TARGET_CLASS as _GAME_WINDOW_CLASS,
    TARGET_PROCESS as _GAME_WINDOW_PROCESS,
    TARGET_TITLES as _GAME_WINDOW_TITLES,
    client_rect as _get_window_client_rect,
    find_game_window as _find_game_window,
)
from core.infra.high_performance_capture import GeometryCache, LockFreeTripleBuffer
from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("StarRailCapture")

try:
    from windows_capture import Frame, InternalCaptureControl, WindowsCapture
except ImportError:
    logger.error("未找到 windows-capture 库，请使用 'pip install windows-capture' 进行安装。")
    WindowsCapture = None
    Frame = object
    InternalCaptureControl = object


_CAPTURE_INIT_LOCK = threading.Lock()
_CAPTURE_CONTEXT_INITIALIZED = False

CAPTURE_BACKEND_WGC = "wgc"
CAPTURE_BACKEND_BITBLT = "bitblt"
_BI_RGB = 0
_SRCCOPY = 0x00CC0020


def normalize_capture_backend(backend: Optional[str]) -> str:
    """规范化截屏后端名称，仅支持 'wgc' 与 'bitblt'。"""
    token = str(backend or CAPTURE_BACKEND_WGC).strip().lower()
    if token in ("bitblt", "gdi", "gdi_bitblt", "win32_bitblt"):
        return CAPTURE_BACKEND_BITBLT
    return CAPTURE_BACKEND_WGC


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


class _BitBltSurface:
    """复用同一分辨率的 GDI CompatibleDC + CreateDIBSection，避免每帧分配/泄漏 GDI 句柄。"""

    def __init__(self) -> None:
        self.width: int = 0
        self.height: int = 0
        self.hdc_mem: Optional[int] = None
        self.hbmp: Optional[int] = None
        self.old_obj: Optional[int] = None
        self.bits_ptr: ctypes.c_void_p = ctypes.c_void_p()

    def ensure(self, hdc_src: int, width: int, height: int) -> bool:
        if (
            self.width == width
            and self.height == height
            and self.hdc_mem
            and self.hbmp
            and self.bits_ptr.value
        ):
            return True

        self.close()
        if width <= 0 or height <= 0 or not hdc_src:
            return False

        gdi32 = ctypes.windll.gdi32
        hdc_mem = gdi32.CreateCompatibleDC(hdc_src)
        if not hdc_mem:
            return False

        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = width
        bmi.bmiHeader.biHeight = -height  # 自顶向下存储，直接对齐 OpenCV 行序
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = _BI_RGB

        bits_ptr = ctypes.c_void_p()
        hbmp = gdi32.CreateDIBSection(
            hdc_mem,
            ctypes.byref(bmi),
            0,  # DIB_RGB_COLORS
            ctypes.byref(bits_ptr),
            None,
            0,
        )
        if not hbmp or not bits_ptr.value:
            if hbmp:
                gdi32.DeleteObject(hbmp)
            gdi32.DeleteDC(hdc_mem)
            return False

        old_obj = gdi32.SelectObject(hdc_mem, hbmp)
        self.width = width
        self.height = height
        self.hdc_mem = hdc_mem
        self.hbmp = hbmp
        self.old_obj = old_obj
        self.bits_ptr = bits_ptr
        return True

    def read_bgra(self) -> np.ndarray:
        buf_ptr = ctypes.cast(self.bits_ptr, ctypes.POINTER(ctypes.c_uint8))
        arr = np.ctypeslib.as_array(buf_ptr, shape=(self.height, self.width, 4))
        return arr.copy()

    def close(self) -> None:
        gdi32 = getattr(ctypes, "windll", None)
        gdi32 = gdi32.gdi32 if gdi32 is not None else None
        try:
            if gdi32 is not None and self.hdc_mem:
                if self.old_obj:
                    try:
                        gdi32.SelectObject(self.hdc_mem, self.old_obj)
                    except Exception:
                        pass
                if self.hbmp:
                    try:
                        gdi32.DeleteObject(self.hbmp)
                    except Exception:
                        pass
                try:
                    gdi32.DeleteDC(self.hdc_mem)
                except Exception:
                    pass
            elif gdi32 is not None and self.hbmp:
                try:
                    gdi32.DeleteObject(self.hbmp)
                except Exception:
                    pass
        finally:
            self.width = 0
            self.height = 0
            self.hdc_mem = None
            self.hbmp = None
            self.old_obj = None
            self.bits_ptr = ctypes.c_void_p()


class StarRailCapture:
    """针对《崩坏：星穹铁道》的独立窗口内存捕获器（支持 WGC 主引擎与 Win32 BitBlt 备选）。"""
    TARGET_TITLES = _GAME_WINDOW_TITLES
    TARGET_CLASS = _GAME_WINDOW_CLASS
    TARGET_PROCESS = _GAME_WINDOW_PROCESS

    def __init__(
        self,
        target_title: Optional[str] = None,
        backend: Optional[str] = None,
        max_fps_override: Optional[float] = None,
    ):
        self.user_target_title = target_title
        self._explicit_backend: Optional[str] = (
            normalize_capture_backend(backend) if backend is not None else None
        )
        self._active_backend: str = self.get_capture_backend()
        self._max_fps_override: Optional[float] = (
            max(0.2, float(max_fps_override)) if max_fps_override is not None else None
        )
        self._last_publish_mono: float = 0.0
        self.matched_title: Optional[str] = None
        self.hwnd: Optional[int] = None
        self.is_running: bool = False

        self._latest_frame: Optional[np.ndarray] = None
        self._deferred_raw_frame: Optional[np.ndarray] = None
        self._reusable_frame: Optional[np.ndarray] = None
        self._last_frame_ts: float = 0.0
        self._frame_lock = threading.Lock()
        self._frame_event = threading.Event()
        self._capture_thread: Optional[threading.Thread] = None
        self._capture_control: Optional[InternalCaptureControl] = None
        self._capture_obj: Optional[object] = None
        self._capture_ready = threading.Event()
        self._last_consumed_ts: float = 0.0
        self._bitblt_surface: Optional[_BitBltSurface] = None
        self._bitblt_lock = threading.Lock()

        self._triple_buffer: Optional[LockFreeTripleBuffer] = None
        self._geom_cache = GeometryCache(
            ttl_sec=float(GLOBAL_SETTINGS.capture.geometry_cache_ttl_s)
        )
        self._fps_count: int = 0
        self._fps_start_time: float = time.time()
        self.current_fps: float = 0.0

        self._init_windows_context()

    def set_max_fps_override(self, max_fps: Optional[float]) -> Optional[float]:
        """设置或清除捕获帧率上限（None 表示跟随全局配置，CLI 场景可设为 1~3 FPS 降载）。"""
        self._max_fps_override = max(0.2, float(max_fps)) if max_fps is not None else None
        return self._max_fps_override

    def get_capture_backend(self) -> str:
        """返回当前生效的截屏方式 ('wgc' 或 'bitblt')。"""
        if self._explicit_backend is not None:
            return self._explicit_backend
        return normalize_capture_backend(getattr(GLOBAL_SETTINGS.capture, "capture_backend", CAPTURE_BACKEND_WGC))

    def set_capture_backend(self, backend: Optional[str], restart_if_running: bool = True) -> str:
        """切换截屏方式；若后台捕获正在运行且方式发生变化，则安全重启以立即生效。"""
        self._explicit_backend = normalize_capture_backend(backend) if backend is not None else None
        target = self.get_capture_backend()
        if restart_if_running and self.is_running and self._active_backend != target:
            logger.info(f"截屏方式切换: {self._active_backend} -> {target}，正在重启捕获会话...")
            self.stop()
            self.start()
        return target

    def get_cached_geometry(self) -> Optional[dict]:
        """使用 TTL 缓存获取当前窗口几何参数，避免高频 Win32 句柄查询。"""
        if not self.hwnd:
            return None
        self._geom_cache.ttl = max(0.01, float(GLOBAL_SETTINGS.capture.geometry_cache_ttl_s))
        return self._geom_cache.get_geometry(self.hwnd)

    @staticmethod
    def _init_windows_context():
        """初始化 Windows 上下文与声明 64 位 Win32 API 参数类型"""
        ensure_system_context()

        global _CAPTURE_CONTEXT_INITIALIZED
        with _CAPTURE_INIT_LOCK:
            if _CAPTURE_CONTEXT_INITIALIZED:
                return
            u32 = ctypes.windll.user32
            g32 = ctypes.windll.gdi32
            specs = [
                (u32.IsWindow, [wintypes.HWND], wintypes.BOOL),
                (u32.IsIconic, [wintypes.HWND], wintypes.BOOL),
                (u32.IsWindowVisible, [wintypes.HWND], wintypes.BOOL),
                (u32.GetClientRect, [wintypes.HWND, ctypes.POINTER(wintypes.RECT)], wintypes.BOOL),
                (u32.GetWindowTextLengthW, [wintypes.HWND], ctypes.c_int),
                (u32.GetWindowTextW, [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
                (u32.GetClassNameW, [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
                (u32.OpenDesktopW, [wintypes.LPCWSTR, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], ctypes.c_void_p),
                (u32.SetThreadDesktop, [ctypes.c_void_p], wintypes.BOOL),
                (u32.CloseDesktop, [ctypes.c_void_p], wintypes.BOOL),
                (u32.GetDC, [wintypes.HWND], wintypes.HDC),
                (u32.ReleaseDC, [wintypes.HWND, wintypes.HDC], ctypes.c_int),
                (g32.CreateCompatibleDC, [wintypes.HDC], wintypes.HDC),
                (g32.DeleteDC, [wintypes.HDC], wintypes.BOOL),
                (
                    g32.CreateDIBSection,
                    [wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD],
                    wintypes.HBITMAP,
                ),
                (g32.SelectObject, [wintypes.HDC, wintypes.HGDIOBJ], wintypes.HGDIOBJ),
                (g32.DeleteObject, [wintypes.HGDIOBJ], wintypes.BOOL),
                (
                    g32.BitBlt,
                    [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD],
                    wintypes.BOOL,
                ),
            ]
            for fn, argtypes, restype in specs:
                fn.argtypes, fn.restype = argtypes, restype

            _CAPTURE_CONTEXT_INITIALIZED = True

    def find_game_window(self) -> Tuple[Optional[int], Optional[str]]:
        """枚举系统顶层窗口，结合窗口标题与类名精确定位游戏主窗口。"""
        self._init_windows_context()
        found_hwnd, found_title = _find_game_window(
            target_title=self.user_target_title,
            target_titles=self.TARGET_TITLES,
            target_class=self.TARGET_CLASS,
            require_visible=True,
            require_non_minimized=False,
        )
        self.hwnd, self.matched_title = found_hwnd, found_title
        return found_hwnd, found_title

    def check_window_status(self, hwnd: Optional[int] = None) -> Tuple[bool, str]:
        """检查游戏窗口当前状态（是否存在、是否最小化、尺寸是否合法）。"""
        target_hwnd = hwnd or self.hwnd
        if not target_hwnd or not ctypes.windll.user32.IsWindow(target_hwnd):
            return False, "窗口句柄无效或窗口已关闭"
        if ctypes.windll.user32.IsIconic(target_hwnd):
            return False, "游戏窗口处于最小化状态 (DWM 停止表面渲染)"

        rect = _get_window_client_rect(target_hwnd)
        if rect is None:
            return False, "窗口客户区尺寸异常 (0x0)"
        _, _, w, h = rect
        if w <= 0 or h <= 0:
            return False, f"窗口客户区尺寸异常 ({w}x{h})"
        return True, f"窗口正常 ({w}x{h})"

    def start(self) -> bool:
        """启动后台高帧率内存捕捉线程（根据配置选择 WGC 或 Win32 BitBlt）。"""
        if self.is_running:
            logger.warning("捕获器已处于运行状态。")
            return True
        # 若上次停止超时遗留的线程现已结束，清理引用允许正常重启；若仍在存活则拒绝重入
        if self._capture_thread is not None:
            if self._capture_thread.is_alive():
                logger.error("上一次捕获线程尚未退出，拒绝重复启动。")
                return False
            self._capture_thread = None

        backend = self.get_capture_backend()
        self._active_backend = backend
        if backend == CAPTURE_BACKEND_WGC and WindowsCapture is None:
            raise RuntimeError("windows-capture 依赖缺失，无法启动 WGC 捕获服务（可切换为 BitBlt 备选方式）。")

        self.hwnd, self.matched_title = self.find_game_window()
        if not self.hwnd or not self.matched_title:
            logger.error("未找到《崩坏：星穹铁道》游戏窗口！请确认游戏已运行且非完全最小化。")
            return False

        ok, msg = self.check_window_status()
        if not ok:
            logger.warning(f"窗口状态校验提示: {msg}")
            # 最小化时 DWM/GDI 停止渲染表面，拒绝启动以避免首帧超时失败
            if "最小化" in (msg or ""):
                return False

        self.is_running = True
        self._frame_event.clear()
        self._capture_ready.clear()
        worker = self._capture_worker_bitblt if backend == CAPTURE_BACKEND_BITBLT else self._capture_worker
        self._capture_thread = threading.Thread(target=worker, daemon=True)
        self._capture_thread.start()

        # 等控制句柄/轮询线程就绪（通常 <100ms）；失败则回滚，避免残留异常运行状态
        if not self._capture_ready.wait(timeout=3.0):
            logger.error("捕获会话初始化超时，回滚。")
            self.stop()
            return False
        logger.info(
            f"已启动独立窗口内存捕获 [方式: {backend.upper()}]，目标窗口: [{self.matched_title}] (HWND: {self.hwnd})"
        )
        return True

    def _publish_bgra_frame(self, bgra_buf: np.ndarray) -> None:
        """统一处理 BGRA 原始帧：按需转换 BGRA->BGR，写入三缓冲/复用缓冲并唤醒消费者。"""
        if bgra_buf is None or bgra_buf.size == 0:
            return
        now_mono = time.monotonic()
        if (
            self._max_fps_override is not None
            and self._latest_frame is not None
            and (now_mono - self._last_publish_mono) < (1.0 / self._max_fps_override)
        ):
            return
        self._last_publish_mono = now_mono
        now = time.time()
        h, w = bgra_buf.shape[:2]
        cap_cfg = GLOBAL_SETTINGS.capture
        need_convert = (self._latest_frame is None) or (now - self._last_consumed_ts < 0.50)
        if need_convert:
            if cap_cfg.triple_buffer_enabled:
                with self._frame_lock:
                    if self._triple_buffer is None or self._triple_buffer._shape != (h, w, 3):
                        self._triple_buffer = LockFreeTripleBuffer((h, w, 3))
                    tb = self._triple_buffer
                p_buf = tb.get_producer_buffer()
                cv2.cvtColor(bgra_buf, cv2.COLOR_BGRA2BGR, dst=p_buf)
                tb.publish_producer_buffer(now)
                with self._frame_lock:
                    self._deferred_raw_frame = None
                    self._last_frame_ts = now
                    self._latest_frame = p_buf
            else:
                with self._frame_lock:
                    if self._reusable_frame is None or self._reusable_frame.shape != (h, w, 3):
                        self._reusable_frame = np.empty((h, w, 3), dtype=np.uint8)
                    cv2.cvtColor(bgra_buf, cv2.COLOR_BGRA2BGR, dst=self._reusable_frame)
                    self._latest_frame = self._reusable_frame
                    self._deferred_raw_frame = None
                    self._last_frame_ts = now
            self._frame_event.set()
        else:
            with self._frame_lock:
                self._deferred_raw_frame = bgra_buf
            self._frame_event.set()

        self._fps_count += 1
        if now - self._fps_start_time >= 1.0:
            self.current_fps = self._fps_count / (now - self._fps_start_time)
            self._fps_count = 0
            self._fps_start_time = now

    def _grab_bitblt_bgra(self, hwnd: int) -> Optional[np.ndarray]:
        """使用 Win32 GDI BitBlt 抓取指定窗口客户区的 BGRA 图像。"""
        if not hwnd:
            return None
        self._init_windows_context()
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32

        rect = wintypes.RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
            return None
        w = rect.right - rect.left
        h = rect.bottom - rect.top
        if w <= 0 or h <= 0:
            return None

        hdc_win = user32.GetDC(hwnd)
        if not hdc_win:
            return None
        try:
            with self._bitblt_lock:
                if self._bitblt_surface is None:
                    self._bitblt_surface = _BitBltSurface()
                if not self._bitblt_surface.ensure(hdc_win, w, h):
                    return None
                ok = gdi32.BitBlt(
                    self._bitblt_surface.hdc_mem,
                    0,
                    0,
                    w,
                    h,
                    hdc_win,
                    0,
                    0,
                    _SRCCOPY,
                )
                if not ok:
                    return None
                return self._bitblt_surface.read_bgra()
        finally:
            user32.ReleaseDC(hwnd, hdc_win)

    def _capture_worker_bitblt(self):
        """备选后台捕获线程：基于 Win32 GDI BitBlt 按目标帧率轮询抓取窗口客户区。"""
        self._init_windows_context()
        self._capture_ready.set()
        try:
            while self.is_running:
                t_start = time.perf_counter()
                ok, msg = self.check_window_status(self.hwnd)
                if not ok:
                    if "最小化" in (msg or ""):
                        time.sleep(0.05)
                        continue
                    logger.warning(f"BitBlt 目标窗口失效 ({msg})，停止捕获。")
                    self.is_running = False
                    with self._frame_lock:
                        self._latest_frame = None
                        self._deferred_raw_frame = None
                        self._last_frame_ts = 0.0
                    self._frame_event.set()
                    break

                bgra_buf = self._grab_bitblt_bgra(self.hwnd)
                if bgra_buf is not None:
                    self._publish_bgra_frame(bgra_buf)

                cap_cfg = GLOBAL_SETTINGS.capture
                target_fps = max(1.0, min(120.0, float(getattr(cap_cfg, "max_fps", 60) or 60)))
                if self._max_fps_override is not None:
                    target_fps = min(target_fps, self._max_fps_override)
                frame_interval = 1.0 / target_fps
                # 长时间无消费者时降频休眠，降低 GDI 轮询开销
                if self._latest_frame is not None and (time.time() - self._last_consumed_ts >= 0.50):
                    frame_interval = max(frame_interval, 0.05)
                elapsed = time.perf_counter() - t_start
                sleep_sec = frame_interval - elapsed
                if sleep_sec > 0:
                    time.sleep(sleep_sec)
        except Exception as e:
            logger.error(f"BitBlt 捕获引擎运行错误: {e}")
            self.is_running = False
            with self._frame_lock:
                self._latest_frame = None
                self._deferred_raw_frame = None
                self._last_frame_ts = 0.0
            self._frame_event.set()
        finally:
            with self._bitblt_lock:
                if self._bitblt_surface is not None:
                    self._bitblt_surface.close()
            self._capture_ready.set()

    def _capture_worker(self):
        """后台捕获线程（WGC）：start_free_threaded 同步取得控制句柄 + 监督循环。"""
        self._init_windows_context()
        try:
            capture = WindowsCapture(window_hwnd=self.hwnd) if self.hwnd else WindowsCapture(window_name=self.matched_title)

            @capture.event
            def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
                if not self.is_running:
                    capture_control.stop()
                    return
                self._capture_control = capture_control
                try:
                    bgra_buf = frame.frame_buffer
                    if bgra_buf is not None and bgra_buf.size > 0:
                        self._publish_bgra_frame(bgra_buf)
                except Exception as frame_err:
                    logger.error(f"处理渲染帧异常: {frame_err}")

            @capture.event
            def on_closed():
                logger.warning("目标窗口已关闭或捕获会话结束。")
                self.is_running = False
                with self._frame_lock:
                    self._latest_frame = None
                    self._deferred_raw_frame = None
                    self._last_frame_ts = 0.0
                self._frame_event.set()

            self._capture_obj = capture
            # start_free_threaded 同步返回可由外部安全 stop 的控制句柄
            self._capture_control = capture.start_free_threaded()
            self._capture_ready.set()

            # 监督循环：仅维持 _capture_thread 的存活语义，停止逻辑全部交给 control
            while self.is_running:
                time.sleep(0.05)
        except Exception as e:
            logger.error(f"捕获引擎运行错误: {e}")
            self.is_running = False
            with self._frame_lock:
                self._latest_frame = None
                self._deferred_raw_frame = None
                self._last_frame_ts = 0.0
            self._frame_event.set()
        finally:
            self._capture_ready.set()   # 防止 start() 永久等待

    def get_latest_frame(self, timeout: float = 2.0) -> Optional[np.ndarray]:
        """安全获取最新捕获到的游戏画面（BGR 格式 numpy 数组）。"""
        if not self.is_running and self._latest_frame is None and self._deferred_raw_frame is None:
            return None
        if self._latest_frame is None and self._deferred_raw_frame is None:
            if not self._frame_event.wait(timeout=timeout):
                logger.warning(f"获取首帧超时 ({timeout}s)。")
                return None
        with self._frame_lock:
            self._last_consumed_ts = time.time()
            tb = self._triple_buffer
            if self._deferred_raw_frame is not None:
                raw = self._deferred_raw_frame
                h, w = raw.shape[:2]
                if self._reusable_frame is None or self._reusable_frame.shape != (h, w, 3):
                    self._reusable_frame = np.empty((h, w, 3), dtype=np.uint8)
                cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR, dst=self._reusable_frame)
                self._latest_frame = self._reusable_frame
                self._last_frame_ts = self._last_consumed_ts
                self._deferred_raw_frame = None
                return self._latest_frame.copy()

        cap_cfg = GLOBAL_SETTINGS.capture
        if tb is not None and cap_cfg.triple_buffer_enabled:
            pin_flag = bool(cap_cfg.pin_consumer)
            buf, _ = tb.acquire_latest_consumer_frame(timeout=0.05, pin=pin_flag)
            if buf is not None:
                try:
                    return buf.copy()
                finally:
                    if pin_flag:
                        tb.release_consumer_pin()

        with self._frame_lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    def get_or_start_frame(
        self,
        max_wait_sec: float = 1.5,
        max_stale_sec: float = 0.25,
    ) -> Optional[np.ndarray]:
        """获取当前最新画面；若后台未启动则自动拉起，超时平滑回退 capture_single_frame。"""

        try:
            now = time.time()
            self._last_consumed_ts = now

            if not self.is_running or not self.hwnd or not self.check_window_status(self.hwnd)[0]:
                if self.is_running:
                    self.stop()
                if not self.start():
                    return self.capture_single_frame(timeout=max_wait_sec)

            now = time.time()
            self._last_consumed_ts = now
            with self._frame_lock:
                if self._latest_frame is not None and (now - self._last_frame_ts <= max_stale_sec):
                    return self._latest_frame.copy()

            deadline = time.time() + max_wait_sec
            while time.time() < deadline and self.is_running:
                remaining = max(0.001, deadline - time.time())
                self._frame_event.clear()
                self._last_consumed_ts = time.time()
                if self._frame_event.wait(timeout=min(0.05, remaining)):
                    with self._frame_lock:
                        self._last_consumed_ts = time.time()
                        if self._latest_frame is not None and (time.time() - self._last_frame_ts <= max_stale_sec):
                            return self._latest_frame.copy()

            if self.is_running:
                self.stop()
            return self.capture_single_frame(timeout=max_wait_sec)
        except Exception:
            try:
                if self.is_running:
                    self.stop()
                return self.capture_single_frame(timeout=max_wait_sec)
            except Exception:
                return None

    def stop(self):
        """安全停止捕获会话并释放相关系统资源。"""
        if not self.is_running and not self._capture_thread:
            return
        logger.info("正在停止捕获服务...")
        self.is_running = False

        ctl = self._capture_control
        self._capture_control = None
        if ctl is not None:
            try:
                ctl.stop()
            except Exception:
                pass
            # 等待原生会话真正结束（最多 1s），避免帧池/会话滞留
            is_fin = getattr(ctl, "is_finished", None)
            t_end = time.time() + 1.0
            while is_fin is not None and time.time() < t_end:
                try:
                    if (is_fin() if callable(is_fin) else is_fin):
                        break
                except Exception:
                    break
                time.sleep(0.01)

        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=2.0)
            if self._capture_thread.is_alive():
                # 不丢弃引用：保留线程对象，等待其自然结束，并阻止 start() 重入
                logger.error("捕获线程 2s 内未退出（保留引用，等待其自然结束）")
            else:
                self._capture_thread = None
        else:
            self._capture_thread = None

        self._capture_obj = None
        self._capture_ready.clear()
        with self._bitblt_lock:
            if self._bitblt_surface is not None:
                self._bitblt_surface.close()
        with self._frame_lock:
            self._latest_frame = None
            self._deferred_raw_frame = None
            self._last_frame_ts = 0.0
        self._frame_event.clear()
        logger.info("捕获服务已安全退出。")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    def capture_single_frame_bitblt(self, hwnd: Optional[int] = None) -> Optional[np.ndarray]:
        """使用 Win32 GDI BitBlt 同步截取单帧游戏画面（BGR 格式 numpy 数组）。"""
        target_hwnd = hwnd
        if not target_hwnd:
            target_hwnd, _ = self.find_game_window()
        if not target_hwnd or not self.check_window_status(target_hwnd)[0]:
            return None
        try:
            bgra_buf = self._grab_bitblt_bgra(target_hwnd)
            if bgra_buf is None or bgra_buf.size == 0:
                return None
            return cv2.cvtColor(bgra_buf, cv2.COLOR_BGRA2BGR)
        except Exception as e:
            logger.error(f"BitBlt 单帧捕获异常: {e}")
            return None

    def capture_single_frame(self, timeout: float = 2.5) -> Optional[np.ndarray]:
        """按需单次捕获：根据当前截屏方式使用 WGC 或 Win32 BitBlt 获取一帧。"""
        backend = self.get_capture_backend()
        if self.is_running and self._active_backend == backend:
            return self.get_latest_frame(timeout=timeout)

        if backend == CAPTURE_BACKEND_BITBLT:
            return self.capture_single_frame_bitblt()

        if WindowsCapture is None:
            return None

        hwnd, _ = self.find_game_window()
        if not hwnd or not self.check_window_status(hwnd)[0]:
            return None

        captured_frame = None
        frame_event = threading.Event()

        try:
            capture = WindowsCapture(window_hwnd=hwnd)

            @capture.event
            def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
                nonlocal captured_frame
                try:
                    bgra_buf = frame.frame_buffer
                    if bgra_buf is not None and bgra_buf.size > 0:
                        captured_frame = bgra_buf[:, :, :3].copy()
                        frame_event.set()
                except Exception as e:
                    logger.error(f"单帧提取处理异常: {e}")
                    frame_event.set()
                capture_control.stop()

            @capture.event
            def on_closed():
                frame_event.set()

            control = capture.start_free_threaded()
            frame_event.wait(timeout=timeout)
            try:
                control.stop()
                is_fin = getattr(control, "is_finished", None)
                if is_fin is not None:
                    t_end = time.time() + 0.5
                    while not (is_fin() if callable(is_fin) else is_fin) and time.time() < t_end:
                        time.sleep(0.01)
                elif hasattr(control, "wait"):
                    control.wait()
            except Exception:
                pass
            return captured_frame
        except Exception as e:
            logger.error(f"单帧捕获异常: {e}")
            return None

    def run_interval_capture(
        self,
        output_dir: str = "captures",
        interval: float = 5.0,
        max_shots: Optional[int] = None,
        start_index: int = 1,
        auto_continue_seq: bool = False,
    ):
        """每隔 interval 秒执行一次屏幕内存捕捉并保存到指定目录。"""
        os.makedirs(output_dir, exist_ok=True)
        current_seq = start_index

        if auto_continue_seq and os.path.exists(output_dir):
            max_found = 0
            for f in os.listdir(output_dir):
                m = re.search(r"^\d+x\d+_(\d{4,})\.png$", f)
                if m:
                    max_found = max(max_found, int(m.group(1)))
            if max_found > 0:
                current_seq = max_found + 1

        shot_count = 0
        next_time = time.time()

        try:
            while max_shots is None or shot_count < max_shots:
                t0 = time.time()
                frame = self.capture_single_frame(timeout=3.0)
                capture_cost = (time.time() - t0) * 1000

                if frame is not None:
                    h, w = frame.shape[:2]
                    filename = f"{w}x{h}_{current_seq:04d}.png"
                    filepath = os.path.join(output_dir, filename)

                    t_write_start = time.time()
                    try:
                        encode_ok, encoded = cv2.imencode(".png", frame)
                        if encode_ok and encoded is not None:
                            with open(filepath, "wb") as fp:
                                fp.write(encoded.tobytes())
                            write_cost = (time.time() - t_write_start) * 1000
                            file_size_mb = os.path.getsize(filepath) / (1024 * 1024) if os.path.exists(filepath) else 0.0
                            shot_count += 1
                            logger.info(
                                f"[截图 #{shot_count:03d}] 存盘: {filename} | 大小: {file_size_mb:.2f}MB | "
                                f"捕获耗时: {capture_cost:.1f}ms, 写入耗时: {write_cost:.1f}ms"
                            )
                            current_seq += 1
                    except Exception as write_err:
                        logger.error(f"截图写盘异常 ({filepath}): {write_err}")
                        if os.path.exists(filepath):
                            try:
                                os.remove(filepath)
                            except Exception:
                                pass

                next_time += interval
                sleep_duration = next_time - time.time()
                if sleep_duration > 0:
                    time.sleep(sleep_duration)
                else:
                    next_time = time.time()
        except KeyboardInterrupt:
            logger.info("用户触发中止信号 (Ctrl+C)，安全停止定时截图。")
        finally:
            self.stop()


_SHARED_CAPTURE_INSTANCE: Optional[StarRailCapture] = None
_SHARED_CAPTURE_LOCK = threading.Lock()


def get_shared_capture(**kwargs) -> StarRailCapture:
    """获取全局共享的 StarRailCapture 单例"""
    global _SHARED_CAPTURE_INSTANCE
    with _SHARED_CAPTURE_LOCK:
        if _SHARED_CAPTURE_INSTANCE is None:
            _SHARED_CAPTURE_INSTANCE = StarRailCapture(**kwargs)
        return _SHARED_CAPTURE_INSTANCE
