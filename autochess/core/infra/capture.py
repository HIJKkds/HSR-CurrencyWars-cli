# -*- coding: utf-8 -*-
"""core/infra/capture.py - 《崩坏：星穹铁道》独立窗口内存屏幕捕捉模块

基于 Windows Graphics Capture (WGC) 从 DWM 合成表面捕获独占窗口纹理（遮挡免疫、零注入），
并提供 Win32 GDI BitBlt 备选；`CW_USE_NATIVE_DATAPLANE=1` 时可选用 Rust 原生数据面抓帧。
"""

import ctypes
from ctypes import wintypes
import logging
import math
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from core.infra._native_hook import native_bgra_frame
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
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


class _BitBltSurface:
    """复用同一分辨率的 GDI CompatibleDC + CreateDIBSection，避免每帧分配/泄漏 GDI 句柄。"""

    def __init__(self) -> None:
        self.width = 0
        self.height = 0
        self.hdc_mem: Optional[int] = None
        self.hbmp: Optional[int] = None
        self.old_obj: Optional[int] = None
        self.bits_ptr = ctypes.c_void_p()

    def ensure(self, hdc_src: int, width: int, height: int) -> bool:
        if self.width == width and self.height == height and self.hdc_mem and self.hbmp and self.bits_ptr.value:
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
        hbmp = gdi32.CreateDIBSection(hdc_mem, ctypes.byref(bmi), 0, ctypes.byref(bits_ptr), None, 0)
        if not hbmp or not bits_ptr.value:
            if hbmp:
                gdi32.DeleteObject(hbmp)
            gdi32.DeleteDC(hdc_mem)
            return False
        self.width, self.height = width, height
        self.hdc_mem, self.hbmp, self.old_obj, self.bits_ptr = hdc_mem, hbmp, gdi32.SelectObject(hdc_mem, hbmp), bits_ptr
        return True

    def read_bgra(self) -> np.ndarray:
        buf_ptr = ctypes.cast(self.bits_ptr, ctypes.POINTER(ctypes.c_uint8))
        return np.ctypeslib.as_array(buf_ptr, shape=(self.height, self.width, 4)).copy()

    def close(self) -> None:
        windll = getattr(ctypes, "windll", None)
        gdi32 = windll.gdi32 if windll is not None else None
        if gdi32 is not None:
            try:
                if self.hdc_mem:
                    if self.old_obj:
                        gdi32.SelectObject(self.hdc_mem, self.old_obj)
                    if self.hbmp:
                        gdi32.DeleteObject(self.hbmp)
                    gdi32.DeleteDC(self.hdc_mem)
                elif self.hbmp:
                    gdi32.DeleteObject(self.hbmp)
            except Exception:
                pass
        self.width = self.height = 0
        self.hdc_mem = self.hbmp = self.old_obj = None
        self.bits_ptr = ctypes.c_void_p()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_WIN32_SPECS = (
    ("IsWindow", [wintypes.HWND], wintypes.BOOL),
    ("IsIconic", [wintypes.HWND], wintypes.BOOL),
    ("IsWindowVisible", [wintypes.HWND], wintypes.BOOL),
    ("GetClientRect", [wintypes.HWND, ctypes.POINTER(wintypes.RECT)], wintypes.BOOL),
    ("GetWindowTextLengthW", [wintypes.HWND], ctypes.c_int),
    ("GetWindowTextW", [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
    ("GetClassNameW", [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
    ("OpenDesktopW", [wintypes.LPCWSTR, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], ctypes.c_void_p),
    ("SetThreadDesktop", [ctypes.c_void_p], wintypes.BOOL),
    ("CloseDesktop", [ctypes.c_void_p], wintypes.BOOL),
    ("GetDC", [wintypes.HWND], wintypes.HDC),
    ("ReleaseDC", [wintypes.HWND, wintypes.HDC], ctypes.c_int),
)
_GDI32_SPECS = (
    ("CreateCompatibleDC", [wintypes.HDC], wintypes.HDC),
    ("DeleteDC", [wintypes.HDC], wintypes.BOOL),
    ("CreateDIBSection", [wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD], wintypes.HBITMAP),
    ("SelectObject", [wintypes.HDC, wintypes.HGDIOBJ], wintypes.HGDIOBJ),
    ("DeleteObject", [wintypes.HGDIOBJ], wintypes.BOOL),
    ("BitBlt", [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD], wintypes.BOOL),
)


class StarRailCapture:
    """《崩坏：星穹铁道》独立窗口内存捕获器（WGC 主引擎 + Win32 BitBlt 备选）。"""

    TARGET_TITLES = _GAME_WINDOW_TITLES
    TARGET_CLASS = _GAME_WINDOW_CLASS
    TARGET_PROCESS = _GAME_WINDOW_PROCESS

    def __init__(self, target_title: Optional[str] = None, backend: Optional[str] = None, max_fps_override: Optional[float] = None):
        self.user_target_title = target_title
        self._explicit_backend: Optional[str] = normalize_capture_backend(backend) if backend is not None else None
        self._active_backend = self.get_capture_backend()
        self._max_fps_override = max(0.2, float(max_fps_override)) if max_fps_override is not None else None
        self._last_publish_mono = 0.0
        self.matched_title: Optional[str] = None
        self.hwnd: Optional[int] = None
        self.is_running = False
        # 生命周期互斥：start()/stop() 串行化（RLock 允许 start 回滚时自重入 stop）
        self._state_lock = threading.RLock()
        self._latest_frame: Optional[np.ndarray] = None
        self._deferred_raw_frame: Optional[np.ndarray] = None
        self._deferred_converted_frame: Optional[np.ndarray] = None
        self._last_frame_ts = 0.0
        self._frame_lock = threading.Lock()
        self._frame_event = threading.Event()
        self._capture_thread: Optional[threading.Thread] = None
        self._capture_control = None
        self._capture_obj: Optional[object] = None
        self._capture_ready = threading.Event()
        self._last_consumed_ts = 0.0
        self._bitblt_surface: Optional[_BitBltSurface] = None
        self._bitblt_lock = threading.Lock()
        self._triple_buffer: Optional[LockFreeTripleBuffer] = None
        self._geom_cache = GeometryCache(ttl_sec=float(GLOBAL_SETTINGS.capture.geometry_cache_ttl_s))
        self._fps_count = 0
        self._fps_start_time = time.time()
        self.current_fps = 0.0
        self._last_wgc_frame_mono = 0.0
        self._session_reused_for_single = False
        # 黑屏帧诊断（仅生产者线程写入；消费者经 get_frame_diagnostics() 取副本）
        self.last_frame_diagnostics: dict = {}
        self.black_frame_count = 0
        self._black_frame_warn_ts = 0.0
        self._black_frame_warn_interval_s = 5.0
        self._init_windows_context()

    def set_max_fps_override(self, max_fps: Optional[float]) -> Optional[float]:
        """设置或清除捕获帧率上限（None 跟随全局配置）。"""
        self._max_fps_override = max(0.2, float(max_fps)) if max_fps is not None else None
        return self._max_fps_override

    def get_capture_backend(self) -> str:
        """返回当前生效的截屏方式 ('wgc' 或 'bitblt')。"""
        if self._explicit_backend is not None:
            return self._explicit_backend
        return normalize_capture_backend(getattr(GLOBAL_SETTINGS.capture, "capture_backend", CAPTURE_BACKEND_WGC))

    def set_capture_backend(self, backend: Optional[str], restart_if_running: bool = True) -> str:
        """切换截屏方式；后台捕获运行中且方式变化时安全重启。"""
        self._explicit_backend = normalize_capture_backend(backend) if backend is not None else None
        target = self.get_capture_backend()
        if restart_if_running and self.is_running and self._active_backend != target:
            logger.info(f"截屏方式切换: {self._active_backend} -> {target}，正在重启捕获会话...")
            self.stop()
            self.start()
        return target

    @staticmethod
    def _init_windows_context():
        """初始化 Windows 上下文并声明 64 位 Win32 API 参数类型（模块级幂等）。"""
        ensure_system_context()
        global _CAPTURE_CONTEXT_INITIALIZED
        with _CAPTURE_INIT_LOCK:
            if _CAPTURE_CONTEXT_INITIALIZED:
                return
            for lib, specs in ((ctypes.windll.user32, _WIN32_SPECS), (ctypes.windll.gdi32, _GDI32_SPECS)):
                for fn_name, argtypes, restype in specs:
                    fn = getattr(lib, fn_name)
                    fn.argtypes, fn.restype = argtypes, restype
            _CAPTURE_CONTEXT_INITIALIZED = True

    def find_game_window(self) -> Tuple[Optional[int], Optional[str]]:
        """枚举系统顶层窗口，结合标题与类名精确定位游戏主窗口。"""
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
        """检查游戏窗口状态（存在、非最小化、尺寸合法）。"""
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
        """启动后台高帧率内存捕捉线程（按配置选择 WGC 或 Win32 BitBlt）。"""
        with self._state_lock:
            if self.is_running:
                self._session_reused_for_single = False
                logger.warning("捕获器已处于运行状态。")
                return True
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
            self._last_wgc_frame_mono = 0.0
            self._last_publish_mono = 0.0
            self._frame_event.clear()
            self._capture_ready.clear()
            worker = self._capture_worker_bitblt if backend == CAPTURE_BACKEND_BITBLT else self._capture_worker
            self._capture_thread = threading.Thread(target=worker, daemon=True)
            self._capture_thread.start()
            if not self._capture_ready.wait(timeout=3.0):
                logger.error("捕获会话初始化超时，回滚。")
                self.stop()
                return False
            logger.info(f"已启动独立窗口内存捕获 [方式: {backend.upper()}]，目标窗口: [{self.matched_title}] (HWND: {self.hwnd})")
            return True

    def _has_published_frame(self, cap_cfg=None) -> bool:
        cfg = cap_cfg if cap_cfg is not None else GLOBAL_SETTINGS.capture
        return (self._triple_buffer is not None) if cfg.triple_buffer_enabled else (self._latest_frame is not None)

    def _ensure_latest_frame_buffer(self, height: int, width: int) -> np.ndarray:
        """在 _frame_lock 保护下取得自持有的 (h, w, 3) uint8 最新帧缓冲（按需重建）。"""
        buf = self._latest_frame
        if buf is None or buf.shape != (height, width, 3) or buf.dtype != np.uint8:
            buf = np.empty((height, width, 3), dtype=np.uint8)
            self._latest_frame = buf
        return buf

    def _update_fps(self, now: float) -> None:
        """按秒滚动统计实际发布帧率。"""
        self._fps_count += 1
        if now - self._fps_start_time >= 1.0:
            self.current_fps = self._fps_count / (now - self._fps_start_time)
            self._fps_count = 0
            self._fps_start_time = now

    def _effective_max_fps(self) -> float:
        """当前生效帧率上限：全局 max_fps 与实例覆盖值取较小者。"""
        try:
            base = float(getattr(GLOBAL_SETTINGS.capture, "max_fps", 60) or 60)
        except Exception:
            base = 60.0
        if self._max_fps_override is not None:
            base = min(base, float(self._max_fps_override))
        return max(0.2, min(240.0, base))

    def is_black_frame(self, frame: np.ndarray, *, max_mean: float = 8.0, max_peak: int = 32) -> bool:
        """采样判定黑屏帧并写入 last_frame_diagnostics；黑屏帧仍正常发布。"""
        if frame is None or getattr(frame, "size", 0) == 0:
            return False
        try:
            height, width = int(frame.shape[0]), int(frame.shape[1])
            # 约 6000 个采样像素为基准（最小步长 8），1080p/4K 单帧开销稳定 <0.1ms
            step = max(8, int(round(math.sqrt((height * width) / 6000.0))))
            sample = frame[::step, ::step]
            if sample.size == 0:
                return False
            brightness = float(sample.mean())
            peak = int(sample.max())
        except Exception as exc:
            logger.debug(f"黑屏帧采样失败: {exc}")
            return False
        black = bool(brightness <= float(max_mean) and peak <= int(max_peak))
        self.last_frame_diagnostics = {
            "brightness": round(brightness, 3), "peak": peak, "black": black, "width": width, "height": height, "ts": time.time(),
        }
        if black:
            self.black_frame_count += 1
            now_mono = time.monotonic()
            if (now_mono - self._black_frame_warn_ts) >= self._black_frame_warn_interval_s:
                self._black_frame_warn_ts = now_mono
                logger.warning(
                    f"捕获到黑屏帧 (brightness={brightness:.2f}, peak={peak}, "
                    f"size={width}x{height}, 累计={self.black_frame_count})，"
                    "请检查游戏窗口是否最小化/被遮挡或显卡驱动异常。"
                )
        return black

    def get_frame_diagnostics(self) -> dict:
        """返回最近一次发布帧的诊断快照副本。"""
        diag = self.last_frame_diagnostics
        return dict(diag) if diag else {}

    def _publish_bgra_frame(self, bgra_buf: np.ndarray) -> None:
        """统一处理 BGRA 原始帧：转换至自持有缓冲，写入三缓冲并唤醒消费者。"""
        if bgra_buf is None or bgra_buf.size == 0:
            return
        now_mono = time.monotonic()
        if (
            self._max_fps_override is not None
            and self._has_published_frame()
            and (now_mono - self._last_publish_mono) < (1.0 / self._max_fps_override)
        ):
            return
        self._last_publish_mono = now_mono
        now = time.time()
        h, w = bgra_buf.shape[:2]
        cap_cfg = GLOBAL_SETTINGS.capture
        # 单次截图复用的常驻 WGC 会话：连续空闲超时后异步自动停机，避免长期占住 DWM 与多份整帧内存
        if getattr(self, "_session_reused_for_single", False):
            idle_limit = float(getattr(self, "_single_idle_timeout_s", 45.0))
            if self._last_consumed_ts > 0.0 and (now - self._last_consumed_ts) >= idle_limit:
                self._session_reused_for_single = False
                threading.Thread(target=self.stop, name="CaptureIdleStop", daemon=True).start()
                return
        has_frame = self._has_published_frame(cap_cfg)
        need_convert = (not has_frame) or (now - self._last_consumed_ts < 0.50)
        if not need_convert:
            # 长时间无消费者：仅暂存原始帧，跳过整帧 cvtColor
            raw_copy = bgra_buf.copy()
            with self._frame_lock:
                self._deferred_raw_frame = raw_copy
            self._frame_event.set()
            self._update_fps(now)
            return
        if cap_cfg.triple_buffer_enabled:
            with self._frame_lock:
                tb = self._triple_buffer
                if tb is None or tb.shape != (h, w, 3):
                    tb = LockFreeTripleBuffer((h, w, 3))
                    self._triple_buffer = tb
                self._deferred_raw_frame = None
                self._last_frame_ts = now
            producer_buf = tb.get_producer_buffer()
            # 直接在独占生产者槽完成 BGRA->BGR 转换，省去 _latest_frame + np.copyto 的二次整帧拷贝
            cv2.cvtColor(bgra_buf, cv2.COLOR_BGRA2BGR, dst=producer_buf)
            self.is_black_frame(producer_buf)
            tb.publish_producer_buffer(now)
        else:
            with self._frame_lock:
                latest = self._ensure_latest_frame_buffer(h, w)
                cv2.cvtColor(bgra_buf, cv2.COLOR_BGRA2BGR, dst=latest)
                self._deferred_raw_frame = None
                self._last_frame_ts = now
            self.is_black_frame(latest)
        self._frame_event.set()
        self._update_fps(now)

    def _grab_bitblt_bgra(self, hwnd: int) -> Optional[np.ndarray]:
        """抓取指定窗口客户区的 BGRA 图像（原生数据面可用时优先委托）。"""
        if not hwnd:
            return None
        native = native_bgra_frame()
        if native is not None:
            return native
        self._init_windows_context()
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        rect = wintypes.RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
            return None
        w, h = rect.right - rect.left, rect.bottom - rect.top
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
                if not gdi32.BitBlt(self._bitblt_surface.hdc_mem, 0, 0, w, h, hdc_win, 0, 0, _SRCCOPY):
                    return None
                return self._bitblt_surface.read_bgra()
        finally:
            user32.ReleaseDC(hwnd, hdc_win)

    def _reset_frames(self) -> None:
        """清空帧缓冲并唤醒等待方（停止/窗口失效时使用）。"""
        with self._frame_lock:
            self._latest_frame = None
            self._triple_buffer = None
            self._deferred_raw_frame = None
            self._last_frame_ts = 0.0
        self._frame_event.set()

    def _sleep_until_next_frame(self, t_start: float) -> None:
        """按目标帧率休眠到下一帧；长时间无消费者时降频到 20FPS 以下。"""
        cap_cfg = GLOBAL_SETTINGS.capture
        target_fps = max(1.0, min(120.0, float(getattr(cap_cfg, "max_fps", 60) or 60)))
        if self._max_fps_override is not None:
            target_fps = min(target_fps, self._max_fps_override)
        frame_interval = 1.0 / target_fps
        if self._has_published_frame(cap_cfg) and (time.time() - self._last_consumed_ts >= 0.50):
            frame_interval = max(frame_interval, 0.05)
        sleep_sec = frame_interval - (time.perf_counter() - t_start)
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    def _capture_worker_bitblt(self):
        """备选后台捕获线程：Win32 GDI BitBlt 按目标帧率轮询抓取客户区。"""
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
                    self._reset_frames()
                    break
                bgra_buf = self._grab_bitblt_bgra(self.hwnd)
                if bgra_buf is not None:
                    self._publish_bgra_frame(bgra_buf)
                self._sleep_until_next_frame(t_start)
        except Exception as e:
            logger.error(f"BitBlt 捕获引擎运行错误: {e}")
            self.is_running = False
            self._reset_frames()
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
                # WGC 以显示器刷新率回调：按 min(全局 max_fps, 实例覆盖值) 节流，首帧始终放行
                now_mono = time.monotonic()
                last_mono = self._last_wgc_frame_mono
                if last_mono > 0.0 and (now_mono - last_mono) < (1.0 / self._effective_max_fps()):
                    return
                self._last_wgc_frame_mono = now_mono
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
                self._reset_frames()

            self._capture_obj = capture
            self._capture_control = capture.start_free_threaded()
            self._capture_ready.set()
            while self.is_running:
                time.sleep(0.05)
        except Exception as e:
            logger.error(f"捕获引擎运行错误: {e}")
            self.is_running = False
            self._reset_frames()
        finally:
            self._capture_ready.set()  # 防止 start() 永久等待

    def get_latest_frame(self, timeout: float = 2.0) -> Optional[np.ndarray]:
        """安全获取最新捕获画面（BGR numpy 数组，永远是独立副本）。"""
        if not self.is_running and (not self._has_published_frame()) and self._deferred_raw_frame is None:
            return None
        if (not self._has_published_frame()) and self._deferred_raw_frame is None:
            if not self._frame_event.wait(timeout=timeout):
                logger.warning(f"获取首帧超时 ({timeout}s)。")
                return None
        with self._frame_lock:
            self._last_consumed_ts = time.time()
            tb = self._triple_buffer
            raw = self._deferred_raw_frame
            if raw is not None:
                # 延迟帧在消费者侧转换到独立缓冲，绝不覆写生产者持有的 _latest_frame
                h, w = raw.shape[:2]
                buf = self._deferred_converted_frame
                if buf is None or buf.shape != (h, w, 3):
                    buf = np.empty((h, w, 3), dtype=np.uint8)
                    self._deferred_converted_frame = buf
                cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR, dst=buf)
                self._deferred_raw_frame = None
                self._last_frame_ts = self._last_consumed_ts
                return buf.copy()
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

    def _close_bitblt_surface(self) -> None:
        """原子摘下并释放 BitBlt GDI 表面（可在任意生命周期状态下重复调用）。"""
        lock = getattr(self, "_bitblt_lock", None)
        if lock is None:
            surface, self._bitblt_surface = getattr(self, "_bitblt_surface", None), None
        else:
            with lock:
                surface, self._bitblt_surface = getattr(self, "_bitblt_surface", None), None
        if surface is not None:
            try: surface.close()
            except Exception as exc: logger.debug("释放 BitBlt 表面失败: %s", exc)

    def stop(self):
        """安全停止捕获会话并释放系统资源（幂等，可并发调用）。"""
        with self._state_lock:
            # 无论是否处于运行态都清理 BitBlt GDI 表面，避免停止后残留 DC/位图句柄
            self._close_bitblt_surface()
            if not self.is_running and not self._capture_thread:
                return
            logger.info("正在停止捕获服务...")
            self.is_running = False
            ctl, self._capture_control = self._capture_control, None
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
                    # 不丢弃引用：等待线程自然结束，并阻止 start() 重入
                    logger.error("捕获线程 2s 内未退出（保留引用，等待其自然结束）")
                else:
                    self._capture_thread = None
            else:
                self._capture_thread = None
            self._capture_obj = None
            self._capture_ready.clear()
            self._close_bitblt_surface()
            with self._frame_lock:
                self._latest_frame = None
                self._deferred_raw_frame = None
                self._deferred_converted_frame = None
                self._triple_buffer = None
                self._last_frame_ts = 0.0
            self._last_wgc_frame_mono = 0.0
            self._last_publish_mono = 0.0
            self._session_reused_for_single = False
            self._frame_event.clear()
            logger.info("捕获服务已安全退出。")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    def capture_single_frame_bitblt(self, hwnd: Optional[int] = None) -> Optional[np.ndarray]:
        """Win32 GDI BitBlt 同步截取单帧（BGR numpy 数组）。"""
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
        finally:
            if not self.is_running:
                self._close_bitblt_surface()

    def capture_single_frame(self, timeout: float = 2.5) -> Optional[np.ndarray]:
        """按需单次捕获：优先原生数据面，其次复用常驻会话，最后退一次性瞬时会话。"""
        native = native_bgra_frame()
        if native is not None:
            hwnd = self.hwnd
            if not hwnd:
                hwnd, _ = self.find_game_window()
            if not hwnd or self.check_window_status(hwnd)[0]:
                self._publish_bgra_frame(native)
                return cv2.cvtColor(native, cv2.COLOR_BGRA2BGR)
            return None
        backend = self.get_capture_backend()
        if self.is_running and self._active_backend == backend:
            return self.get_latest_frame(timeout=timeout)
        if backend == CAPTURE_BACKEND_BITBLT:
            return self.capture_single_frame_bitblt()
        if WindowsCapture is None:
            return None
        # WGC: 复用常驻会话（on_demand 单帧开销从 ~会话重建降到取帧）
        if self.start():
            if self._active_backend == CAPTURE_BACKEND_WGC:
                self._session_reused_for_single = True
            self._last_consumed_ts = time.time()
            return self.get_latest_frame(timeout=timeout)
        return self._capture_single_frame_transient(timeout=timeout)

    def _capture_single_frame_transient(self, timeout: float = 2.5) -> Optional[np.ndarray]:
        """一次性 WGC 瞬时会话单帧抓取（常驻会话无法建立时的兜底路径）。"""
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


_SHARED_CAPTURE_INSTANCE: Optional[StarRailCapture] = None
_SHARED_CAPTURE_LOCK = threading.Lock()


def get_shared_capture(**kwargs) -> StarRailCapture:
    """获取全局共享的 StarRailCapture 单例"""
    global _SHARED_CAPTURE_INSTANCE
    with _SHARED_CAPTURE_LOCK:
        if _SHARED_CAPTURE_INSTANCE is None:
            _SHARED_CAPTURE_INSTANCE = StarRailCapture(**kwargs)
        return _SHARED_CAPTURE_INSTANCE


__all__ = ["CAPTURE_BACKEND_WGC", "CAPTURE_BACKEND_BITBLT", "normalize_capture_backend", "StarRailCapture", "get_shared_capture"]