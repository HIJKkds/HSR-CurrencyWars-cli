# -*- coding: utf-8 -*-
"""
core/infra/action.py - 现代化拟人输入执行引擎

核心特性：
1. 全面基于 Windows 原生 SendInput API
2. 键盘硬件扫描码 (ScanCode) 自动转换与注入
3. 2D 高斯随机落点扰动 (Gaussian Jitter)
4. 三种点击工作模式：PHYSICAL / FAST_RESTORE / BACKGROUND_MSG
5. 自动 DPI 上下文保障、ClipCursor 物理防抖与 Kill-Switch 应急熔断
"""

from collections import deque
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from enum import Enum, IntEnum
import logging
import random
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

from core.infra.async_action_executor import AdaptiveWindMouse, MicrosecondTimer
from core.infra.elevation import ensure_system_context, is_admin
from core.infra.geometry import CoordinateTransformer
from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("ActionExecutor")

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

# 显式声明 ClipCursor 签名，确保 64 位下传入 None（解除限制）安全
user32.ClipCursor.argtypes = [ctypes.POINTER(wintypes.RECT)]
user32.ClipCursor.restype = wintypes.BOOL


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
    ]


class EmergencyAbortException(BaseException):
    """
    失控应急熔断顶级异常 (继承 BaseException，免疫业务层 except Exception 吞没)
    当检测到物理中断键 (Shift+ESC / Pause/Break) 或光标处于屏幕极左上角 (x<=2, y<=2) 时抛出
    """
    pass


class ActionID(IntEnum):
    ACTION_0_DRAG = 0     # 动作 0: 贝塞尔平滑拖动
    ACTION_1_CLICK = 1    # 动作 1: 点击
    ACTION_2_PRESS_V = 2  # 动作 2: 点按按键


class ClickMode(Enum):
    PHYSICAL = "physical"              # 标准物理点击 (移动光标 + 悬停 + 按压)
    FAST_RESTORE = "fast_restore"      # 快照瞬时还原 (15ms 闪击 + 立即复位原处)
    BACKGROUND_MSG = "background_msg"  # Win32 PostMessage 后台消息投递


INPUT_MOUSE    = 0
INPUT_KEYBOARD = 1
INPUT_HARDWARE = 2

MOUSEEVENTF_MOVE        = 0x0001
MOUSEEVENTF_LEFTDOWN    = 0x0002
MOUSEEVENTF_LEFTUP      = 0x0004
MOUSEEVENTF_RIGHTDOWN   = 0x0008
MOUSEEVENTF_RIGHTUP     = 0x0010
MOUSEEVENTF_MIDDLEDOWN  = 0x0020
MOUSEEVENTF_MIDDLEUP    = 0x0040
MOUSEEVENTF_ABSOLUTE    = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000

KEYEVENTF_EXTENDEDKEY   = 0x0001
KEYEVENTF_KEYUP         = 0x0002
KEYEVENTF_UNICODE       = 0x0004
KEYEVENTF_SCANCODE      = 0x0008

VK_V = 0x56
VK_ESCAPE = 0x1B
VK_SPACE = 0x20
VK_RETURN = 0x0D

MAPVK_VK_TO_VSC = 0


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", INPUT_UNION),
    ]


# 显式声明 SendInput 签名，确保 64 位下参数与返回值类型安全
user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.SendInput.restype = wintypes.UINT


def _mouse_input(dx: int, dy: int, flags: int) -> INPUT:
    inp = INPUT(type=INPUT_MOUSE)
    inp.u.mi.dx = dx
    inp.u.mi.dy = dy
    inp.u.mi.dwFlags = flags
    return inp


def _key_input(vk: int, scan: int, flags: int) -> INPUT:
    inp = INPUT(type=INPUT_KEYBOARD)
    inp.u.ki.wVk = vk
    inp.u.ki.wScan = scan
    inp.u.ki.dwFlags = flags
    return inp


class ActionExecutor:
    """工业级全功能拟人操作执行器 (集成 user32.ClipCursor 物理防抖与光标独占保护)"""

    def __init__(
        self,
        dry_run: bool = False,
        default_mode: ClickMode = ClickMode.PHYSICAL,
        use_clip_cursor: bool = False,
        clip_radius: int = 15,
        target_hwnd: Optional[int] = None,
        require_foreground: bool = True,
        **kwargs: Any,
    ):
        self.dry_run = dry_run
        self.default_mode = default_mode
        self.use_clip_cursor = use_clip_cursor
        self.clip_radius = clip_radius
        self.target_hwnd = target_hwnd
        self.require_foreground = bool(require_foreground)
        self.action_history: Deque[Dict[str, Any]] = deque(maxlen=2000)
        self._action_lock = threading.RLock()
        self._abort_event = threading.Event()
        self._last_fg_warn_ts: float = 0.0
        self._last_uipi_warn_ts: float = 0.0

        ensure_system_context()
        if not is_admin():
            logger.warning("【权限提示】当前运行未获取管理员特权，模拟键鼠可能被《崩坏：星穹铁道》UIPI 拦截，请以管理员身份运行。")

    def abort_all(self) -> None:
        """强制中断当前动作执行队列并释放光标区域锁。"""
        self._abort_event.set()
        try:
            user32.ClipCursor(None)
        except Exception:
            pass

    def reset_abort(self) -> None:
        """复位实例级中止标记，供后续恢复运行使用。"""
        self._abort_event.clear()

    def _sleep(self, duration_sec: float) -> None:
        if getattr(GLOBAL_SETTINGS.mouse, "winmm_hybrid_timer", True):
            MicrosecondTimer.sleep_precise(duration_sec)
        elif duration_sec > 0:
            time.sleep(duration_sec)

    def _check_abort(self) -> None:
        if self._abort_event.is_set():
            user32.ClipCursor(None)
            raise EmergencyAbortException("ActionExecutor 收到 abort_all 紧急中断信号")
        self.check_kill_switch()

    def get_game_hwnd(self, hwnd: Optional[int] = None) -> Optional[int]:
        """获取并验证游戏窗口 HWND"""
        if hwnd and user32.IsWindow(hwnd):
            self.target_hwnd = hwnd
            return hwnd
        if self.target_hwnd and user32.IsWindow(self.target_hwnd):
            return self.target_hwnd
        try:
            from core.infra.capture import get_shared_capture
            cap = get_shared_capture()
            cap_hwnd = getattr(cap, "hwnd", None)
            if cap_hwnd and user32.IsWindow(cap_hwnd):
                self.target_hwnd = cap_hwnd
                return cap_hwnd
        except Exception:
            pass
        try:
            from core.infra.game_window import find_game_window

            cand, _title = find_game_window(require_visible=True, require_non_minimized=False)
            if cand and user32.IsWindow(cand):
                self.target_hwnd = cand
                return cand
        except Exception:
            pass
        return None

    def is_game_foreground(self, hwnd: Optional[int] = None) -> bool:
        """纯被动检测游戏窗口是否位于最上方激活焦点（绝不主动抢占焦点）。"""
        h = self.get_game_hwnd(hwnd)
        if not h or not user32.IsWindow(h):
            return False
        if user32.IsIconic(h):
            return False
        try:
            fg = user32.GetForegroundWindow()
            return bool(fg and int(fg) == int(h))
        except Exception:
            return False

    def focus_window(self, hwnd: Optional[int] = None) -> bool:
        """显式置前游戏窗口（仅在调用方明确请求时使用，默认被动守护绝不抢焦点）。"""
        h = self.get_game_hwnd(hwnd)
        if h and user32.IsWindow(h):
            try:
                if user32.IsIconic(h):
                    user32.ShowWindow(h, 9)  # SW_RESTORE
                if int(user32.GetForegroundWindow()) == int(h):
                    return True
                user32.BringWindowToTop(h)
                user32.SetForegroundWindow(h)
                time.sleep(0.04)
                return int(user32.GetForegroundWindow()) == int(h)
            except Exception:
                pass
        return False

    @contextmanager
    def cursor_clip_guard(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        radius: Optional[int] = None,
        rect: Optional[RECT] = None,
        box: Optional[Tuple[int, int, int, int]] = None,
    ):
        """Windows ClipCursor 物理光标约束上下文管理器"""
        if self.dry_run or not self.use_clip_cursor:
            yield
            return

        target_rect = None
        try:
            if rect is not None:
                target_rect = rect
            elif box is not None and len(box) >= 4:
                pad = 4
                target_rect = RECT(int(box[0] - pad), int(box[1] - pad), int(box[2] + pad), int(box[3] + pad))
            elif x is not None and y is not None:
                r = radius if radius is not None else self.clip_radius
                target_rect = RECT(int(x - r), int(y - r), int(x + r + 1), int(y + r + 1))

            if target_rect:
                user32.ClipCursor(ctypes.byref(target_rect))
            yield
        finally:
            try:
                user32.ClipCursor(None)
            except Exception as e:
                logger.debug(f"ClipCursor 解锁异常: {e}")

    @staticmethod
    def check_kill_switch():
        """失控应急熔断检测 (Pause/Break, Shift+ESC, 或光标极左上角 <=2, <=2)"""
        try:
            pause_pressed = bool(user32.GetAsyncKeyState(0x13) & 0x8000)
            shift_esc_pressed = bool((user32.GetAsyncKeyState(0x10) & 0x8000) and (user32.GetAsyncKeyState(0x1B) & 0x8000))
            if pause_pressed or shift_esc_pressed:
                user32.ClipCursor(None)
                trigger_key = "Pause/Break" if pause_pressed else "Shift+ESC"
                logger.critical(f"【应急熔断】检测到物理按键 [{trigger_key}] 被按下，立即硬中断！")
                raise EmergencyAbortException(f"Kill Switch 触发: 检测到按键 [{trigger_key}] 被按下，强制终止自动化执行！")

            vx, vy, _vw, _vh = ActionExecutor._get_screen_metrics()
            pt = wintypes.POINT()
            if user32.GetCursorPos(ctypes.byref(pt)) and pt.x <= (vx + 2) and pt.y <= (vy + 2):
                user32.ClipCursor(None)
                logger.critical(f"【应急熔断】Fail-Safe 触发: 光标处于极左上角 ({pt.x}, {pt.y})，立即硬中断！")
                raise EmergencyAbortException(f"Fail-Safe 触发: 光标处于屏幕极左上角 ({pt.x}, {pt.y})，强制终止自动化执行！")
        except EmergencyAbortException:
            raise
        except Exception as exc:
            logger.debug(f"Kill switch 检查异常: {exc}")

    @staticmethod
    def _send_inputs(inputs: List[INPUT]) -> int:
        ensure_system_context()
        n = len(inputs)
        if n == 0:
            return 0
        arr = (INPUT * n)(*inputs)
        sent = int(user32.SendInput(n, arr, ctypes.sizeof(INPUT)))
        if sent == 0:
            ensure_system_context()
            sent = int(user32.SendInput(n, arr, ctypes.sizeof(INPUT)))
        if sent == 0:
            err_code = 0
            try:
                err_code = int(kernel32.GetLastError())
            except Exception:
                pass
            if err_code == 5 or not is_admin():
                logger.warning(
                    "SendInput 被系统拦截 (GetLastError=%d, admin=%s)，请以管理员身份运行本程序以穿透星铁 UIPI 权限隔离。",
                    err_code,
                    is_admin(),
                )
            fallback_sent = 0
            for inp in inputs:
                itype = getattr(inp, "type", None)
                if itype == INPUT_MOUSE:
                    user32.mouse_event(
                        inp.u.mi.dwFlags,
                        inp.u.mi.dx,
                        inp.u.mi.dy,
                        inp.u.mi.mouseData,
                        0,
                    )
                    fallback_sent += 1
                elif itype == INPUT_KEYBOARD:
                    vk = inp.u.ki.wVk
                    scan = inp.u.ki.wScan
                    if vk == 0 and scan:
                        vk = user32.MapVirtualKeyW(scan, 1)  # MAPVK_VSC_TO_VK
                    user32.keybd_event(vk, scan, inp.u.ki.dwFlags & ~KEYEVENTF_SCANCODE, 0)
                    fallback_sent += 1
            if fallback_sent > 0:
                logger.debug("SendInput 返回 0，已降级使用 Win32 兼容事件发送 %d 个输入事件", fallback_sent)
            return fallback_sent
        return sent

    @staticmethod
    def _get_screen_metrics() -> Tuple[int, int, int, int]:
        """一次性读取虚拟桌面度量 (vx, vy, vw, vh)，供同一操作内多次坐标归一化复用"""
        vx, vy = user32.GetSystemMetrics(76), user32.GetSystemMetrics(77)
        vw, vh = user32.GetSystemMetrics(78), user32.GetSystemMetrics(79)
        if vw <= 0 or vh <= 0:
            vw, vh = max(1, user32.GetSystemMetrics(0)), max(1, user32.GetSystemMetrics(1))
            vx, vy = 0, 0
        return vx, vy, vw, vh

    @staticmethod
    def _to_normalized_coords(
        screen_x: int,
        screen_y: int,
        metrics: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[int, int]:
        if metrics is None:
            metrics = ActionExecutor._get_screen_metrics()
        vx, vy, vw, vh = metrics
        norm_x = int((screen_x - vx) * 65535 / (vw - 1)) if vw > 1 else 0
        norm_y = int((screen_y - vy) * 65535 / (vh - 1)) if vh > 1 else 0
        return max(0, min(65535, norm_x)), max(0, min(65535, norm_y))

    def click(
        self,
        x: int,
        y: int,
        mode: Optional[ClickMode] = None,
        min_delay_ms: int = GLOBAL_SETTINGS.timing.click_min_delay_ms,
        max_delay_ms: int = GLOBAL_SETTINGS.timing.click_max_delay_ms,
        hwnd: Optional[int] = None,
        force: bool = False,
        clip_box: Optional[Tuple[int, int, int, int]] = None,
        clip_radius: Optional[int] = None,
        is_capture_coords: bool = False,
        cap_w: Optional[int] = None,
        cap_h: Optional[int] = None,
        park_cursor: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """高拟人化鼠标点击统一分发入口"""
        with self._action_lock:
            chosen_mode = mode or self.default_mode
            mean_delay = (min_delay_ms + max_delay_ms) / 2.0
            delay_ms = max(float(min_delay_ms), min(float(max_delay_ms), random.gauss(mean_delay, GLOBAL_SETTINGS.timing.click_delay_sigma)))
            delay_s = delay_ms / 1000.0

            record = {
                "action_id": ActionID.ACTION_1_CLICK,
                "action": "CLICK",
                "pos": (int(x), int(y)),
                "mode": chosen_mode.value,
                "delay_ms": round(delay_ms, 2),
                "timestamp": time.time(),
            }
            self.action_history.append(record)

            if self.dry_run and not force:
                logger.info(f"[Dry-Run 模拟] 点击 ({x}, {y}) | 模式: {chosen_mode.value} | 模拟按压: {delay_ms:.1f}ms")
                return record

            h = hwnd
            if (not self.dry_run) or force:
                h = self.get_game_hwnd(hwnd)
                if h is None:
                    # 空句柄裸点防护：窗口未找到时一律安全跳过，绝不拿原始 capture 像素当屏幕坐标点击
                    record["skipped"] = True
                    record["reason"] = "window_not_found"
                    return record
                if chosen_mode != ClickMode.BACKGROUND_MSG and self.require_foreground and (h is not None or is_capture_coords):
                    if not self.ensure_foreground_focus(hwnd=h):
                        now = time.monotonic()
                        if now - self._last_fg_warn_ts >= 3.0:
                            self._last_fg_warn_ts = now
                            logger.info("【前台守护】当前最上方窗口不是《崩坏：星穹铁道》，已跳过点击操作。")
                        record["skipped"] = True
                        record["reason"] = "foreground_mismatch"
                        return record
                if is_capture_coords and h and chosen_mode != ClickMode.BACKGROUND_MSG:
                    x, y = CoordinateTransformer.capture_to_screen(h, x, y, cap_w=cap_w, cap_h=cap_h)
                    record["pos"] = (int(x), int(y))

            flags_base = MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK

            if chosen_mode == ClickMode.PHYSICAL:
                self.check_kill_switch()
                screen_metrics = self._get_screen_metrics()
                nx, ny = self._to_normalized_coords(int(x), int(y), metrics=screen_metrics)
                self._send_inputs([_mouse_input(nx, ny, MOUSEEVENTF_MOVE | flags_base)])
                self._sleep(0.03)

                with self.cursor_clip_guard(x=int(x), y=int(y), radius=clip_radius, box=clip_box):
                    self._sleep(0.02)
                    self.check_kill_switch()
                    if self.require_foreground and h is not None and not self.ensure_foreground_focus(hwnd=h):
                        record["skipped"] = True
                        record["reason"] = "foreground_mismatch"
                        return record
                    try:
                        self._send_inputs([_mouse_input(nx, ny, MOUSEEVENTF_MOVE | MOUSEEVENTF_LEFTDOWN | flags_base)])
                        self._sleep(delay_s)
                        self.check_kill_switch()
                    finally:
                        self._send_inputs([_mouse_input(nx, ny, MOUSEEVENTF_MOVE | MOUSEEVENTF_LEFTUP | flags_base)])
                        self._sleep(0.03)

            elif chosen_mode == ClickMode.FAST_RESTORE:
                old_pt = wintypes.POINT()
                user32.GetCursorPos(ctypes.byref(old_pt))
                screen_metrics = self._get_screen_metrics()
                nx, ny = self._to_normalized_coords(int(x), int(y), metrics=screen_metrics)
                old_nx, old_ny = self._to_normalized_coords(old_pt.x, old_pt.y, metrics=screen_metrics)

                # 先移动至目标点再施加 ClipCursor，避免光标被夹在旧位置边界
                self._send_inputs([_mouse_input(nx, ny, MOUSEEVENTF_MOVE | flags_base)])
                with self.cursor_clip_guard(x=int(x), y=int(y), radius=clip_radius, box=clip_box):
                    inp_down = _mouse_input(nx, ny, MOUSEEVENTF_MOVE | MOUSEEVENTF_LEFTDOWN | flags_base)
                    inp_up = _mouse_input(nx, ny, MOUSEEVENTF_MOVE | MOUSEEVENTF_LEFTUP | flags_base)
                    try:
                        self._send_inputs([inp_down])
                        self._sleep(GLOBAL_SETTINGS.timing.fast_restore_delay_s)
                        self.check_kill_switch()
                    finally:
                        self._send_inputs([inp_up])

                self._send_inputs([_mouse_input(old_nx, old_ny, MOUSEEVENTF_MOVE | flags_base)])

            elif chosen_mode == ClickMode.BACKGROUND_MSG:
                if not hwnd:
                    raise ValueError("BACKGROUND_MSG 模式必须传入目标窗口句柄 hwnd")
                is_cap = bool(is_capture_coords or kwargs.get("is_capture_coords", False))
                if not is_cap:
                    pt = wintypes.POINT(int(x), int(y))
                    user32.ScreenToClient(hwnd, ctypes.byref(pt))
                    cx, cy = pt.x, pt.y
                else:
                    geom = CoordinateTransformer.get_geometry(hwnd)
                    cx, cy = (
                        CoordinateTransformer.capture_to_client(int(x), int(y), geom, cap_w=cap_w, cap_h=cap_h)
                        if geom
                        else (int(x), int(y))
                    )
                lParam = (int(cy) << 16) | (int(cx) & 0xFFFF)
                user32.PostMessageW(hwnd, 0x0200, 0, lParam)
                self._sleep(0.02)
                user32.PostMessageW(hwnd, 0x0201, 1, lParam)
                try:
                    self._sleep(delay_s)
                    self.check_kill_switch()
                finally:
                    user32.PostMessageW(hwnd, 0x0202, 0, lParam)

            if not self.dry_run and chosen_mode == ClickMode.PHYSICAL and (park_cursor or kwargs.get("park_cursor", False)):
                self._sleep(0.06)
                self.park_cursor_safely(hwnd=h)

            self.check_kill_switch()
            return record

    def park_cursor_safely(self, hwnd: Optional[int] = None) -> None:
        """将鼠标指针移至客户区左侧中间无 UI 响应的安全停靠点（非前台时不移动光标）"""
        if self.dry_run:
            return
        h = self.get_game_hwnd(hwnd)
        if self.require_foreground and not self.ensure_foreground_focus(hwnd=h):
            return
        geom = CoordinateTransformer.get_geometry(h) if h else None
        park_norm_x, park_norm_y = GLOBAL_SETTINGS.ui.park_cursor_safe_pos
        if geom:
            park_screen_x = int(geom.client_origin[0] + park_norm_x * geom.cli_width)
            park_screen_y = int(geom.client_origin[1] + park_norm_y * geom.cli_height)
        else:
            park_screen_x, park_screen_y = 50, 500

        nx, ny = self._to_normalized_coords(park_screen_x, park_screen_y)
        self._send_inputs([_mouse_input(nx, ny, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)])

    def click_box(
        self,
        box: List[float],
        hwnd: Optional[int] = None,
        mode: Optional[ClickMode] = None,
        use_gaussian_jitter: bool = True,
        cap_w: Optional[int] = None,
        cap_h: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """基于 BoundingBox 范围的二维高斯拟人点击"""
        with self._action_lock:
            if use_gaussian_jitter:
                cap_x, cap_y = CoordinateTransformer.get_gaussian_roi_point(box)
            else:
                cap_x = int(round((box[0] + box[2]) / 2.0))
                cap_y = int(round((box[1] + box[3]) / 2.0))

            h = self.get_game_hwnd(hwnd)
            chosen_mode = mode or self.default_mode
            if not self.dry_run and chosen_mode != ClickMode.BACKGROUND_MSG and self.require_foreground:
                if not self.ensure_foreground_focus(hwnd=h):
                    now = time.monotonic()
                    if now - self._last_fg_warn_ts >= 3.0:
                        self._last_fg_warn_ts = now
                        logger.info("【前台守护】当前最上方窗口不是《崩坏：星穹铁道》，已跳过区域点击。")
                    return {
                        "action_id": ActionID.ACTION_1_CLICK,
                        "action": "CLICK",
                        "pos": (int(cap_x), int(cap_y)),
                        "mode": chosen_mode.value,
                        "timestamp": time.time(),
                        "skipped": True,
                        "reason": "foreground_mismatch",
                    }
            if h:
                screen_x, screen_y = CoordinateTransformer.capture_to_screen(h, cap_x, cap_y, cap_w=cap_w, cap_h=cap_h)
                screen_box = CoordinateTransformer.capture_box_to_screen(h, box, cap_w=cap_w, cap_h=cap_h)
                kwargs.setdefault("_skip_focus", True)
            else:
                screen_x, screen_y = int(cap_x), int(cap_y)
                screen_box = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))

            return self.click(screen_x, screen_y, mode=mode, hwnd=h, clip_box=screen_box, **kwargs)

    def ensure_foreground_focus(self, hwnd: Optional[int] = None, *, auto_focus: bool = False) -> bool:
        """校验目标游戏窗口是否处于最上方前台焦点；默认纯被动校验（绝不抢焦点）。"""
        if self.is_game_foreground(hwnd=hwnd):
            return True
        if auto_focus:
            return self.focus_window(hwnd=hwnd)
        return False

    def press_key(
        self,
        vk_code: int,
        hold_time_s: float = GLOBAL_SETTINGS.timing.key_press_hold_s,
        hwnd: Optional[int] = None,
        require_foreground: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """通过硬件扫描码 (ScanCode) 下发键盘按键（严格遵循 Win32 KEYEVENTF_SCANCODE 规范与前台守护）"""
        with self._action_lock:
            if not self.dry_run:
                self.check_kill_switch()
            scan_code = int(user32.MapVirtualKeyW(vk_code, MAPVK_VK_TO_VSC) or 0)

            record: Dict[str, Any] = {
                "action_id": ActionID.ACTION_2_PRESS_V,
                "action": "PRESS_KEY",
                "vk_code": vk_code,
                "scan_code": scan_code,
                "hold_time_s": hold_time_s,
                "timestamp": time.time(),
                "skipped": False,
            }

            if not self.dry_run:
                req_fg = (
                    bool(self.require_foreground and getattr(getattr(GLOBAL_SETTINGS, "hotkey", None), "require_foreground_for_keys", True))
                    if require_foreground is None
                    else bool(require_foreground)
                )
                if req_fg and not self.ensure_foreground_focus(hwnd=hwnd):
                    logger.warning(
                        "【焦点安全拦截】游戏窗口未处于最上方激活状态或句柄缺失，已拦截按键 (vk=0x%X)。",
                        vk_code,
                    )
                    record["skipped"] = True
                    record["reason"] = "foreground_mismatch"
                    self.action_history.append(record)
                    return record

                self.action_history.append(record)
                # Win32 KEYBDINPUT 规范：启用 KEYEVENTF_SCANCODE 时 wVk 必须置 0
                if scan_code > 0:
                    ext_flag = KEYEVENTF_EXTENDEDKEY if vk_code in (0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E) else 0
                    inp_down = _key_input(0, scan_code, KEYEVENTF_SCANCODE | ext_flag)
                    inp_up = _key_input(0, scan_code, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP | ext_flag)
                else:
                    inp_down = _key_input(vk_code, 0, 0)
                    inp_up = _key_input(vk_code, 0, KEYEVENTF_KEYUP)
                try:
                    self._send_inputs([inp_down])
                    self._sleep(hold_time_s)
                    self.check_kill_switch()
                finally:
                    self._send_inputs([inp_up])
            else:
                self.action_history.append(record)

            self.check_kill_switch()
            return record

    def press_v(self, hold_time_s: float = 0.05) -> Dict[str, Any]:
        return self.press_key(VK_V, hold_time_s=hold_time_s)

    def press_esc(self, hold_time_s: float = 0.05) -> Dict[str, Any]:
        return self.press_key(VK_ESCAPE, hold_time_s=hold_time_s)

    @staticmethod
    def generate_bezier_trajectory(
        start_x: int, start_y: int, end_x: int, end_y: int, steps: int = 20
    ) -> List[Tuple[int, int]]:
        """三阶贝塞尔曲线轨迹生成器"""
        dx = end_x - start_x
        dy = end_y - start_y
        dist = (dx ** 2 + dy ** 2) ** 0.5

        ctrl1_x = start_x + dx * random.uniform(0.2, 0.4) + random.uniform(-0.1, 0.1) * dist
        ctrl1_y = start_y + dy * random.uniform(0.1, 0.3) + random.uniform(-0.1, 0.1) * dist
        ctrl2_x = start_x + dx * random.uniform(0.6, 0.8) + random.uniform(-0.1, 0.1) * dist
        ctrl2_y = start_y + dy * random.uniform(0.7, 0.9) + random.uniform(-0.1, 0.1) * dist

        points = []
        for i in range(1, steps + 1):
            t_smooth = 3 * ((i / steps) ** 2) - 2 * ((i / steps) ** 3)
            u = 1 - t_smooth
            px = (u ** 3) * start_x + 3 * (u ** 2) * t_smooth * ctrl1_x + 3 * u * (t_smooth ** 2) * ctrl2_x + (t_smooth ** 3) * end_x
            py = (u ** 3) * start_y + 3 * (u ** 2) * t_smooth * ctrl1_y + 3 * u * (t_smooth ** 2) * ctrl2_y + (t_smooth ** 3) * end_y
            points.append((int(round(px)), int(round(py))))
        return points

    def drag(
        self,
        *args,
        start_x: Optional[int] = None,
        start_y: Optional[int] = None,
        end_x: Optional[int] = None,
        end_y: Optional[int] = None,
        duration: float = GLOBAL_SETTINGS.timing.drag_duration_s,
        steps: int = GLOBAL_SETTINGS.timing.drag_steps,
        clip_margin: int = GLOBAL_SETTINGS.timing.drag_clip_margin,
        hwnd: Optional[int] = None,
        is_capture_coords: bool = True,
        cap_w: Optional[int] = None,
        cap_h: Optional[int] = None,
    ) -> Dict[str, Any]:
        """动作 0: 拟人贝塞尔曲线按住平滑拖拽"""
        with self._action_lock:
            if len(args) == 4:
                start_x, start_y, end_x, end_y = args
            elif len(args) == 2:
                start_x, start_y = int(args[0][0]), int(args[0][1])
                end_x, end_y = int(args[1][0]), int(args[1][1])
            elif len(args) == 0 and all(v is not None for v in (start_x, start_y, end_x, end_y)):
                pass
            else:
                raise TypeError(f"ActionExecutor.drag() accepts 2 points or 4 coordinates, got args={args}")

            start_x, start_y = int(start_x), int(start_y)
            end_x, end_y = int(end_x), int(end_y)

            h = self.get_game_hwnd(hwnd)
            if not self.dry_run:
                if h is None and is_capture_coords:
                    # 空句柄裸拖防护：捕获坐标模式下窗口未找到时一律安全跳过，绝不拿原始 capture 像素在桌面上执行物理拖拽
                    rec = {
                        "action_id": ActionID.ACTION_0_DRAG,
                        "action": "DRAG",
                        "start": (start_x, start_y),
                        "end": (end_x, end_y),
                        "duration": duration,
                        "steps": steps,
                        "timestamp": time.time(),
                        "skipped": True,
                        "reason": "window_not_found",
                    }
                    self.action_history.append(rec)
                    return rec
                if self.require_foreground and (h is not None or is_capture_coords):
                    if not self.ensure_foreground_focus(hwnd=h):
                        now = time.monotonic()
                        if now - self._last_fg_warn_ts >= 3.0:
                            self._last_fg_warn_ts = now
                            logger.info("【前台守护】当前最上方窗口不是《崩坏：星穹铁道》，已跳过拖拽操作。")
                        rec = {
                            "action_id": ActionID.ACTION_0_DRAG,
                            "action": "DRAG",
                            "start": (start_x, start_y),
                            "end": (end_x, end_y),
                            "duration": duration,
                            "steps": steps,
                            "timestamp": time.time(),
                            "skipped": True,
                            "reason": "foreground_mismatch",
                        }
                        self.action_history.append(rec)
                        return rec

            if is_capture_coords and h:
                start_x, start_y = CoordinateTransformer.capture_to_screen(h, start_x, start_y, cap_w=cap_w, cap_h=cap_h)
                end_x, end_y = CoordinateTransformer.capture_to_screen(h, end_x, end_y, cap_w=cap_w, cap_h=cap_h)

            record = {
                "action_id": ActionID.ACTION_0_DRAG,
                "action": "DRAG",
                "start": (start_x, start_y),
                "end": (end_x, end_y),
                "duration": duration,
                "steps": steps,
                "timestamp": time.time(),
            }
            self.action_history.append(record)
            if not self.dry_run:
                self.check_kill_switch()

            flags_base = MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK

            if not self.dry_run:
                self._check_abort()
                screen_metrics = self._get_screen_metrics()
                if getattr(GLOBAL_SETTINGS.mouse, "wind_mouse_enabled", True):
                    path = AdaptiveWindMouse.generate_path(start_x, start_y, end_x, end_y)
                else:
                    path = self.generate_bezier_trajectory(start_x, start_y, end_x, end_y, steps=steps)

                # 按实际生成的曲线轨迹外接矩形计算 ClipCursor 范围，避免弯弧轨迹被直线包围盒裁切
                all_xs = [start_x, end_x] + [int(p[0]) for p in path]
                all_ys = [start_y, end_y] + [int(p[1]) for p in path]
                drag_box = (
                    min(all_xs) - clip_margin,
                    min(all_ys) - clip_margin,
                    max(all_xs) + clip_margin,
                    max(all_ys) + clip_margin,
                )
                exc_occurred = True
                fg_lost_mid_drag = False
                with self.cursor_clip_guard(box=drag_box):
                    sn_x, sn_y = self._to_normalized_coords(start_x, start_y, metrics=screen_metrics)
                    en_x, en_y = self._to_normalized_coords(end_x, end_y, metrics=screen_metrics)
                    interval = duration / max(len(path), 1)
                    last_nx, last_ny = sn_x, sn_y

                    try:
                        self._send_inputs([_mouse_input(sn_x, sn_y, MOUSEEVENTF_MOVE | flags_base)])
                        self._sleep(0.05)
                        self._send_inputs([_mouse_input(sn_x, sn_y, MOUSEEVENTF_MOVE | MOUSEEVENTF_LEFTDOWN | flags_base)])
                        self._sleep(0.03)

                        dir_x = 1 if end_x >= start_x else -1
                        dir_y = 1 if end_y >= start_y else -1
                        micro_nx, micro_ny = self._to_normalized_coords(start_x + 8 * dir_x, start_y + 8 * dir_y, metrics=screen_metrics)
                        self._send_inputs([_mouse_input(micro_nx, micro_ny, MOUSEEVENTF_MOVE | flags_base)])
                        last_nx, last_ny = micro_nx, micro_ny
                        self._sleep(0.02)

                        for cur_x, cur_y in path:
                            self._check_abort()
                            if self.require_foreground and h is not None and not self.ensure_foreground_focus(hwnd=h):
                                fg_lost_mid_drag = True
                                break
                            last_nx, last_ny = self._to_normalized_coords(cur_x, cur_y, metrics=screen_metrics)
                            self._send_inputs([_mouse_input(last_nx, last_ny, MOUSEEVENTF_MOVE | flags_base)])
                            self._sleep(interval)

                        if not fg_lost_mid_drag:
                            self._send_inputs([_mouse_input(en_x, en_y, MOUSEEVENTF_MOVE | flags_base)])
                            last_nx, last_ny = en_x, en_y
                            self._sleep(0.12)
                            exc_occurred = False
                    finally:
                        release_nx, release_ny = (last_nx, last_ny) if exc_occurred else (en_x, en_y)
                        self._send_inputs([_mouse_input(release_nx, release_ny, MOUSEEVENTF_MOVE | MOUSEEVENTF_LEFTUP | flags_base)])
                        if not exc_occurred:
                            self._sleep(0.15)

                if fg_lost_mid_drag:
                    record["skipped"] = True
                    record["reason"] = "foreground_mismatch"
                elif not exc_occurred:
                    self.park_cursor_safely(hwnd=h)
                self._check_abort()

            return record
