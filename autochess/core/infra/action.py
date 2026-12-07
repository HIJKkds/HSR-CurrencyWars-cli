# -*- coding: utf-8 -*-
"""core/infra/action.py - 现代化拟人输入执行引擎

1. 全面基于 Windows 原生 SendInput API，键盘硬件扫描码 (ScanCode) 自动转换与注入；
2. 2D 高斯随机落点扰动 (Gaussian Jitter) + 自适应 WindMouse 贝塞尔拖拽轨迹；
3. 两种点击工作模式：PHYSICAL / FAST_RESTORE（BACKGROUND_MSG 已废弃，仅保留取值）；
4. 自动 DPI 上下文保障、ClipCursor 物理防抖与 Kill-Switch 应急熔断锁存；
5. 原生数据面 (CW_USE_NATIVE_DATAPLANE) 可用时点击/拖拽优先委托，失败即时回退纯 Python。
"""
from collections import deque
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from enum import Enum, IntEnum
import logging
import math
import random
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from core.infra.async_action_executor import AdaptiveWindMouse, MicrosecondTimer
from core.infra.elevation import dpi_awareness_state, ensure_system_context, get_process_integrity_level, is_admin
from core.infra.geometry import CoordinateTransformer
from core.settings import GLOBAL_SETTINGS

try:  # 可选原生数据面接缝：缺失/异常时仅退化为纯 Python 路径
    from core.infra._native_hook import get_native_client, native_click, native_drag, native_enabled
except Exception:  # pragma: no cover - 接缝缺失不是错误
    def native_enabled() -> bool:
        return False

    def get_native_client() -> Any:
        return None

    def native_click(*_a: Any, **_k: Any) -> bool:
        return False

    def native_drag(*_a: Any, **_k: Any) -> bool:
        return False


try:  # 原生数据面异常类型：仅用于识别 FUSED 急停并触发熔断（缺失时退化为本地占位类型）
    from core.infra.native_client import REASON_FUSED, NativeDataPlaneError
except Exception:  # pragma: no cover - 原生客户端缺失时永不触发
    REASON_FUSED = "fused"

    class NativeDataPlaneError(Exception):  # type: ignore[no-redef]
        """原生数据面异常占位类型（native_client 不可用时仅用于 isinstance 判定）。"""

        def __init__(self, message: str = "", *, reason: str = REASON_FUSED) -> None:
            super().__init__(message)
            self.reason = str(reason or REASON_FUSED)


logger = logging.getLogger("ActionExecutor")
if hasattr(ctypes, "WinDLL"):
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # 显式声明 64 位安全的 Win32 句柄与键鼠 API 签名（配合 use_last_error=True 捕获真实错误码）
    for _fn, _argtypes, _restype in (
        (user32.ClipCursor, [ctypes.POINTER(wintypes.RECT)], wintypes.BOOL),
        (user32.GetCursorPos, [ctypes.POINTER(wintypes.POINT)], wintypes.BOOL),
        (user32.SetCursorPos, [ctypes.c_int, ctypes.c_int], wintypes.BOOL),
        (user32.GetForegroundWindow, [], wintypes.HWND),
        (user32.IsWindow, [wintypes.HWND], wintypes.BOOL),
        (user32.IsIconic, [wintypes.HWND], wintypes.BOOL),
        (user32.ShowWindow, [wintypes.HWND, ctypes.c_int], wintypes.BOOL),
        (user32.BringWindowToTop, [wintypes.HWND], wintypes.BOOL),
        (user32.SetForegroundWindow, [wintypes.HWND], wintypes.BOOL),
        (user32.GetWindowThreadProcessId, [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)], wintypes.DWORD),
        (user32.AttachThreadInput, [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL], wintypes.BOOL),
        (user32.ScreenToClient, [wintypes.HWND, ctypes.POINTER(wintypes.POINT)], wintypes.BOOL),
        (user32.ClientToScreen, [wintypes.HWND, ctypes.POINTER(wintypes.POINT)], wintypes.BOOL),
        (user32.PostMessageW, [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM], wintypes.BOOL),
        (user32.MapVirtualKeyW, [wintypes.UINT, wintypes.UINT], wintypes.UINT),
        (user32.GetSystemMetrics, [ctypes.c_int], ctypes.c_int),
        (kernel32.GetCurrentThreadId, [], wintypes.DWORD),
    ):
        _fn.argtypes, _fn.restype = _argtypes, _restype
else:
    user32 = None  # type: ignore[assignment]
    kernel32 = None  # type: ignore[assignment]

_SEND_SEQ: int = 0
_LAST_SEND_DIAG: Dict[str, Any] = {}
INPUT_MOUSE, INPUT_KEYBOARD, INPUT_HARDWARE = 0, 1, 2
MOUSEEVENTF_MOVE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x0001, 0x0002, 0x0004
MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_MIDDLEDOWN = 0x0008, 0x0010, 0x0020
MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_VIRTUALDESK = 0x0040, 0x8000, 0x4000
MOUSEEVENTF_WHEEL, WHEEL_DELTA = 0x0800, 120
KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE = 0x0001, 0x0002, 0x0008
VK_V, VK_ESCAPE, VK_SPACE, VK_RETURN, MAPVK_VK_TO_VSC = 0x56, 0x1B, 0x20, 0x0D, 0
_EXTENDED_VKS = frozenset((0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E))


class RECT(ctypes.Structure):
    _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG), ("right", wintypes.LONG), ("bottom", wintypes.LONG)]


class EmergencyAbortException(BaseException):
    """失控应急熔断异常 (继承 BaseException 免疫业务层 except Exception 吞没)：物理中断键或光标极左上角触发。"""


class ActionID(IntEnum):
    ACTION_0_DRAG = 0; ACTION_1_CLICK = 1; ACTION_2_PRESS_V = 2; ACTION_3_MOVE = 3; ACTION_4_SCROLL = 4


class ClickMode(Enum):
    PHYSICAL = "physical"; FAST_RESTORE = "fast_restore"
    BACKGROUND_MSG = "background_msg"  # 已废弃：PostMessage 分支已移除，仅保留取值供上层拒绝判定


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", INPUT_UNION)]


if user32 is not None:
    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT


def _mouse_input(dx: int, dy: int, flags: int) -> INPUT:
    inp = INPUT(type=INPUT_MOUSE); inp.u.mi.dx, inp.u.mi.dy, inp.u.mi.dwFlags = dx, dy, flags
    return inp


def _mouse_wheel_input(delta: int) -> INPUT:
    """滚轮事件（mouseData 为 DWORD，负值按 32 位无符号位模式传参）。"""
    inp = INPUT(type=INPUT_MOUSE); inp.u.mi.dx = inp.u.mi.dy = 0
    inp.u.mi.mouseData = int(delta) & 0xFFFFFFFF; inp.u.mi.dwFlags = MOUSEEVENTF_WHEEL
    return inp


def _key_input(vk: int, scan: int, flags: int) -> INPUT:
    inp = INPUT(type=INPUT_KEYBOARD); inp.u.ki.wVk, inp.u.ki.wScan, inp.u.ki.dwFlags = vk, scan, flags
    return inp


class ActionExecutor:
    """工业级全功能拟人操作执行器 (集成 user32.ClipCursor 物理防抖与光标独占保护)"""

    def __init__(self, dry_run: bool = False, default_mode: ClickMode = ClickMode.PHYSICAL,
                 use_clip_cursor: bool = False, clip_radius: int = 15, target_hwnd: Optional[int] = None,
                 require_foreground: bool = True, **kwargs: Any):
        self.dry_run, self.default_mode = dry_run, default_mode
        self.use_clip_cursor, self.clip_radius, self.target_hwnd = use_clip_cursor, clip_radius, target_hwnd
        self.require_foreground = bool(require_foreground)
        self.action_history: Deque[Dict[str, Any]] = deque(maxlen=2000)
        self._action_lock, self._abort_event = threading.RLock(), threading.Event()
        # 物理急停熔断锁存态：一旦触发，后续一切键鼠输入一律拒绝，仅 reset_abort() 显式解除
        self._fused, self._fused_reason, self._last_fg_warn_ts = False, "", 0.0
        self._last_input_diag: Dict[str, Any] = {}
        ensure_system_context()
        if not is_admin():
            logger.warning("【权限提示】当前运行未获取管理员特权，模拟键鼠可能被《崩坏：星穹铁道》UIPI 拦截，请以管理员身份运行。")

    @property
    def last_input_diag(self) -> Dict[str, Any]:
        """最近一次实机键鼠输入诊断快照（SendInput 送达数、Win32 错误码、光标实测落点）。"""
        return dict(self._last_input_diag)

    @property
    def is_fused(self) -> bool:
        """是否处于物理急停熔断锁存态（锁存后拒绝一切键鼠输入，仅 reset_abort 解除）。"""
        return bool(self._fused)

    @property
    def clicks(self) -> List[Tuple[int, int]]:
        """历史点击落点列表（按发生顺序，供自检/测试断言真实输入行为）。"""
        return [(int(rec["pos"][0]), int(rec["pos"][1])) for rec in list(self.action_history)
                if isinstance(rec, dict) and str(rec.get("action") or "") == "CLICK" and rec.get("pos")]

    @property
    def fused_reason(self) -> str:
        """熔断锁存原因（用于日志与浮层诊断）。"""
        return str(self._fused_reason or "")

    @staticmethod
    def _mark(record: Dict[str, Any], reason: str, diag: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """把记录标记为已跳过（附可选诊断），返回同一记录供调用方 return。"""
        record["skipped"] = True; record["reason"] = str(reason or "")
        if diag is not None:
            record["input_diag"] = diag
        return record

    @staticmethod
    def _is_fused_error(exc: BaseException) -> bool:
        """FUSED 急停判定：兼容原生客户端的 reason 字段与 fused 布尔标记。"""
        if str(getattr(exc, "reason", "") or "") == REASON_FUSED:
            return True
        return bool(getattr(exc, "fused", False))

    def _raise_native_fused(self, exc: BaseException, op: str = "") -> None:
        """原生数据面 FUSED：立即锁存熔断并抛 EmergencyAbortException，让 runner 立刻停机（不再 0.5s 空转）。"""
        reason = f"native_fused:{exc}"
        self.abort_all(reason = reason)
        logger.critical("【熔断锁存】原生数据面 FUSED 急停 (op=%s)：%s", op or "-", exc)
        raise EmergencyAbortException(
            f"原生数据面处于 FUSED 急停锁存态 (op={op or '-'})：{exc}；已熔断停机，需显式 reset_abort() 解除")

    def _dispatch_native(self, op: str, call: Callable[[], bool]) -> bool:
        """执行一次原生委托：FUSED 立即熔断抛出，其余异常一律回退 False（绝不静默绕过急停）。"""
        try:
            return bool(call())
        except NativeDataPlaneError as exc:
            if self._is_fused_error(exc):
                self._raise_native_fused(exc, op)
            return False
        except Exception:
            return False

    def _native_try(self, op: str, params: Dict[str, Any]) -> bool:
        """原生数据面可选加速：不可用/不支持/任何异常一律 False（调用方回退纯 Python）。"""
        if not native_enabled():
            return False
        try:
            client = get_native_client()
            if client is None:
                return False
            return bool(client.call(op, params) is not None)
        except NativeDataPlaneError as exc:
            if self._is_fused_error(exc):
                self._raise_native_fused(exc, op)
            return False
        except Exception:
            return False

    def _latch_fuse(self, reason: str) -> None:
        """锁存熔断态：置位 _fused 并同时置位 abort 事件，永不自动恢复。"""
        first_time = not self._fused
        self._fused, self._fused_reason = True, str(reason or "emergency_abort")
        self._abort_event.set()
        try:
            user32.ClipCursor(None)
        except Exception:
            pass
        if first_time:
            logger.critical("【熔断锁存】ActionExecutor 已进入物理急停锁存态: %s（仅 reset_abort() 可显式解除）", self._fused_reason)
    def _ensure_not_fused(self) -> None:
        """熔断锁存态下拒绝任何键鼠输入动作。"""
        if self._fused:
            raise EmergencyAbortException(
                f"ActionExecutor 处于物理急停熔断锁存态({self._fused_reason})，拒绝一切键鼠输入，需显式 reset_abort() 解除")
    def guard_kill_switch(self) -> None:
        """实例级急停检测：探测物理熔断键，命中即锁存 _fused 并抛出 EmergencyAbortException。"""
        self._ensure_not_fused()
        try:
            # 显式走类级静态探测，兼容测试用 mock.patch.object 替换静态方法
            ActionExecutor.check_kill_switch()
        except EmergencyAbortException as exc:
            self._latch_fuse(str(exc)); raise

    def abort_all(self, reason: str = "abort_all") -> None:
        """强制中断当前动作执行队列并释放光标区域锁；同时锁存熔断态。"""
        self._latch_fuse(str(reason or "abort_all"))
        try:
            user32.ClipCursor(None)
        except Exception:
            pass

    def reset_abort(self) -> None:
        """复位实例级中止标记与熔断锁存态，供后续恢复运行使用（唯一合法解除入口）。"""
        self._abort_event.clear()
        if self._fused:
            logger.warning("【熔断解除】用户显式调用 reset_abort()，解除锁存原因: %s", self._fused_reason)
        self._fused, self._fused_reason = False, ""

    def _sleep(self, duration_sec: float) -> None:
        if getattr(GLOBAL_SETTINGS.mouse, "winmm_hybrid_timer", True):
            MicrosecondTimer.sleep_precise(duration_sec)
        elif duration_sec > 0:
            time.sleep(duration_sec)
    def _check_abort(self) -> None:
        self._ensure_not_fused()
        if self._abort_event.is_set():
            user32.ClipCursor(None)
            raise EmergencyAbortException("ActionExecutor 收到 abort_all 紧急中断信号")
        self.guard_kill_switch()
    def _fg_ok(self, h: Optional[int], label: str, check_missing_hwnd: bool = False) -> bool:
        """前台焦点守护：通过返回 True，被拦截返回 False（同一提示 3s 限频）。"""
        if not self.require_foreground or (h is None and not check_missing_hwnd):
            return True
        if self.ensure_foreground_focus(hwnd=h):
            return True
        now = time.monotonic()
        if now - self._last_fg_warn_ts >= 3.0:
            self._last_fg_warn_ts = now
            logger.info("【前台守护】当前最上方窗口不是《崩坏：星穹铁道》，已跳过%s。", label)
        return False

    # ------------------------------------------------------------- 窗口探测 / 焦点
    def get_game_hwnd(self, hwnd: Optional[int] = None) -> Optional[int]:
        """获取并验证游戏窗口 HWND"""
        if hwnd and user32.IsWindow(hwnd):
            self.target_hwnd = hwnd; return hwnd
        if self.target_hwnd and user32.IsWindow(self.target_hwnd):
            return self.target_hwnd
        try:
            from core.infra.capture import get_shared_capture
            cap_hwnd = getattr(get_shared_capture(), "hwnd", None)
            if cap_hwnd and user32.IsWindow(cap_hwnd):
                self.target_hwnd = cap_hwnd; return cap_hwnd
        except Exception:
            pass
        try:
            from core.infra.game_window import find_game_window
            cand, _title = find_game_window(require_visible=True, require_non_minimized=False)
            if cand and user32.IsWindow(cand):
                self.target_hwnd = cand; return cand
        except Exception:
            pass
        return None

    def is_game_foreground(self, hwnd: Optional[int] = None) -> bool:
        """纯被动检测游戏窗口是否位于最上方激活焦点（绝不主动抢占焦点）。"""
        h = self.get_game_hwnd(hwnd)
        if not h or not user32.IsWindow(h) or user32.IsIconic(h):
            return False
        try:
            fg = user32.GetForegroundWindow()
            return bool(fg and int(fg) == int(h))
        except Exception:
            return False

    def focus_window(self, hwnd: Optional[int] = None) -> bool:
        """显式置前游戏窗口（仅调用方明确请求时使用，默认被动守护绝不抢焦点）。

        若 SetForegroundWindow 被 Windows 前台焦点锁拦截，则使用标准 Win32 AttachThreadInput
        附着当前前台线程一次并立即解绑，避免 `cw act focus` 恒失败。
        """
        h = self.get_game_hwnd(hwnd)
        if not (h and user32.IsWindow(h)):
            return False
        try:
            if user32.IsIconic(h):
                user32.ShowWindow(h, 9)  # SW_RESTORE
            fg = user32.GetForegroundWindow()
            if fg and int(fg) == int(h):
                return True
            user32.BringWindowToTop(h); user32.SetForegroundWindow(h); time.sleep(0.04)
            fg2 = user32.GetForegroundWindow()
            if fg2 and int(fg2) == int(h):
                return True
            # 前台焦点锁兜底：短时 AttachThreadInput 到当前前台线程与目标线程，完成后立即解绑
            cur_tid = int(kernel32.GetCurrentThreadId() or 0)
            fg_tid = int(user32.GetWindowThreadProcessId(fg2, None) or 0) if fg2 else 0
            tgt_tid = int(user32.GetWindowThreadProcessId(h, None) or 0)
            attached_fg = attached_tgt = False
            try:
                if fg_tid and cur_tid and fg_tid != cur_tid:
                    attached_fg = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
                if tgt_tid and cur_tid and tgt_tid != cur_tid and tgt_tid != fg_tid:
                    attached_tgt = bool(user32.AttachThreadInput(cur_tid, tgt_tid, True))
                user32.ShowWindow(h, 5)  # SW_SHOW
                user32.BringWindowToTop(h); user32.SetForegroundWindow(h)
            finally:
                if attached_tgt:
                    user32.AttachThreadInput(cur_tid, tgt_tid, False)
                if attached_fg:
                    user32.AttachThreadInput(cur_tid, fg_tid, False)
            time.sleep(0.04)
            fg3 = user32.GetForegroundWindow()
            return bool(fg3 and int(fg3) == int(h))
        except Exception:
            return False

    def ensure_foreground_focus(self, hwnd: Optional[int] = None, *, auto_focus: bool = False) -> bool:
        """校验目标游戏窗口是否处于最上方前台焦点；默认纯被动校验（绝不抢焦点）。"""
        if self.is_game_foreground(hwnd=hwnd):
            return True
        return self.focus_window(hwnd=hwnd) if auto_focus else False

    @contextmanager
    def cursor_clip_guard(self, x: Optional[int] = None, y: Optional[int] = None, radius: Optional[int] = None,
                          rect: Optional[RECT] = None, box: Optional[Tuple[int, int, int, int]] = None):
        """Windows ClipCursor 物理光标约束上下文管理器"""
        if self.dry_run or not self.use_clip_cursor:
            yield; return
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

    # ------------------------------------------------------------- 熔断键 / 输入底层
    @staticmethod
    def is_cursor_in_failsafe_corner() -> bool:
        """检测当前物理光标是否位于屏幕极左上角 Fail-Safe 触发区 (<=vx+2, <=vy+2)。"""
        try:
            if user32 is None:
                return False
            vx, vy, _vw, _vh = ActionExecutor._get_screen_metrics()
            pt = wintypes.POINT()
            return bool(user32.GetCursorPos(ctypes.byref(pt)) and pt.x <= (vx + 2) and pt.y <= (vy + 2))
        except Exception:
            return False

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
    def _is_send_failed(sent_val: Any, expected: int) -> bool:
        """仅当 _send_inputs 明确返回整型送达数且小于 expected 时判失败（兼容测试 MagicMock）。"""
        if expected <= 0:
            return False
        if isinstance(sent_val, bool):
            return not sent_val
        return sent_val < expected if isinstance(sent_val, int) else False

    @staticmethod
    def _read_cursor_pos() -> Optional[Tuple[int, int]]:
        """读取当前物理光标坐标；无法读取（无桌面权限/非 Windows）时返回 None。"""
        try:
            pt = wintypes.POINT(); ctypes.set_last_error(0)
            if user32.GetCursorPos(ctypes.byref(pt)):
                return (int(pt.x), int(pt.y))
        except Exception:
            pass
        return None

    @staticmethod
    def _send_inputs(inputs: List[INPUT]) -> int:
        global _SEND_SEQ, _LAST_SEND_DIAG
        ensure_system_context()
        n = len(inputs)
        if n == 0:
            return 0
        _SEND_SEQ += 1
        arr = (INPUT * n)(*inputs)
        ctypes.set_last_error(0)
        sent = int(user32.SendInput(n, arr, ctypes.sizeof(INPUT)))
        err_code = int(ctypes.get_last_error()) if sent < n else 0
        if sent == 0:
            ensure_system_context(); ctypes.set_last_error(0)
            sent = int(user32.SendInput(n, arr, ctypes.sizeof(INPUT)))
            err_code = int(ctypes.get_last_error()) if sent < n else 0
        _LAST_SEND_DIAG = {"seq": _SEND_SEQ, "expected": n, "sent": sent, "win32_error": err_code,
                           "admin": bool(is_admin()), "ts": round(time.time(), 3)}
        if sent < n:
            # 绝不再用 mouse_event 伪造 fallback_sent 掩盖真实拦截：直接记录清晰告警并返回真实送达数
            logger.warning(
                "SendInput 发送被拦截或未完全送达 (sent=%d/%d, GetLastError=%d, admin=%s, dpi=%s)；"
                "若 GetLastError=5 请确认后端与《崩坏：星穹铁道》同为管理员权限且处于同一交互桌面。",
                sent, n, err_code, is_admin(), dpi_awareness_state().get("awareness"))
        return sent

    @staticmethod
    def _get_screen_metrics() -> Tuple[int, int, int, int]:
        """一次性读取虚拟桌面度量 (vx, vy, vw, vh)，供同一操作内多次坐标归一化复用"""
        vx, vy = user32.GetSystemMetrics(76), user32.GetSystemMetrics(77)
        vw, vh = user32.GetSystemMetrics(78), user32.GetSystemMetrics(79)
        if vw <= 0 or vh <= 0:
            vw, vh = max(1, user32.GetSystemMetrics(0)), max(1, user32.GetSystemMetrics(1)); vx, vy = 0, 0
        return vx, vy, vw, vh

    @staticmethod
    def _to_normalized_coords(screen_x: int, screen_y: int,
                              metrics: Optional[Tuple[int, int, int, int]] = None) -> Tuple[int, int]:
        if metrics is None:
            metrics = ActionExecutor._get_screen_metrics()
        vx, vy, vw, vh = metrics
        norm_x = int((screen_x - vx) * 65535 / (vw - 1)) if vw > 1 else 0
        norm_y = int((screen_y - vy) * 65535 / (vh - 1)) if vh > 1 else 0
        return max(0, min(65535, norm_x)), max(0, min(65535, norm_y))
    def _build_send_failure_reason(self, stage: str, expected: int, sent: Any) -> Tuple[str, Dict[str, Any]]:
        err_code = int(_LAST_SEND_DIAG.get("win32_error") or 0)
        reason = "uipi_access_denied" if err_code == 5 else "send_input_blocked"
        diag = {"ok": False, "stage": stage, "reason": reason, "expected": int(expected),
                "sent": int(sent) if isinstance(sent, int) else 0, "win32_error": err_code,
                "admin": bool(is_admin()), "integrity": get_process_integrity_level().get("label"),
                "dpi_awareness": dpi_awareness_state(), "ts": round(time.time(), 3)}
        self._last_input_diag = diag
        return reason, diag

    def _move_cursor_and_verify(self, screen_x: int, screen_y: int, metrics: Tuple[int, int, int, int],
                                flags_base: int) -> Tuple[bool, str, Dict[str, Any]]:
        """发送绝对坐标移动并实测验证光标是否真正抵达目标点（绝不静默假成功）。

        - SendInput 返回 0：立刻上报 uipi_access_denied / send_input_blocked，不继续点击；
        - 返回 >=1 但实测未移动至目标 40px 内：补发一次 SetCursorPos 并二次回读；仍未抵达则
          判定系统/反作弊拦截并上报 input_blocked_cursor_unmoved，杜绝盲点与假 ok。
        """
        nx, ny = self._to_normalized_coords(int(screen_x), int(screen_y), metrics=metrics)
        cursor_before, seq_before = self._read_cursor_pos(), _SEND_SEQ
        # 原生数据面优先委托移动；未开启/未实现该 op 时即时回退 SendInput
        used_native = bool(self._native_try("mouse_move", {"x": int(screen_x), "y": int(screen_y), "normalized": False}))
        sent = 1 if used_native else self._send_inputs([_mouse_input(nx, ny, MOUSEEVENTF_MOVE | flags_base)])
        if self._is_send_failed(sent, 1):
            reason, diag = self._build_send_failure_reason("move", 1, sent)
            diag.update(target_screen=[int(screen_x), int(screen_y)],
                        cursor_before=list(cursor_before) if cursor_before else None,
                        cursor_after=list(self._read_cursor_pos() or ()) or None, screen_metrics=list(metrics))
            self._last_input_diag = diag
            return False, reason, diag
        self._sleep(0.03)
        real_win32_ran = used_native or (_SEND_SEQ != seq_before)
        cursor_after = self._read_cursor_pos() if real_win32_ran else None
        set_cursor_used, set_cursor_err = False, 0
        if real_win32_ran and cursor_after is not None:
            dist = math.hypot(cursor_after[0] - int(screen_x), cursor_after[1] - int(screen_y))
            if dist > 40.0:
                set_cursor_used = True
                try:
                    ctypes.set_last_error(0)
                    if not bool(user32.SetCursorPos(int(screen_x), int(screen_y))):
                        set_cursor_err = int(ctypes.get_last_error())
                except Exception:
                    pass
                self._sleep(0.02)
                cursor_after = self._read_cursor_pos()
                dist = (math.hypot(cursor_after[0] - int(screen_x), cursor_after[1] - int(screen_y))
                        if cursor_after is not None else dist)
                if dist > 40.0:
                    err_code = int(_LAST_SEND_DIAG.get("win32_error") or set_cursor_err or 0)
                    diag = {"ok": False, "stage": "verify_cursor", "reason": "input_blocked_cursor_unmoved",
                            "target_screen": [int(screen_x), int(screen_y)],
                            "cursor_before": list(cursor_before) if cursor_before else None,
                            "cursor_after": list(cursor_after) if cursor_after else None,
                            "distance_px": round(dist, 1), "set_cursor_pos_tried": True,
                            "set_cursor_pos_err": set_cursor_err, "win32_error": err_code,
                            "screen_metrics": list(metrics), "admin": bool(is_admin()),
                            "integrity": get_process_integrity_level().get("label"),
                            "dpi_awareness": dpi_awareness_state(), "ts": round(time.time(), 3)}
                    self._last_input_diag = diag
                    logger.warning(
                        "【输入校验拦截】光标未移动到目标点: target=(%d,%d), before=%s, after=%s (dist=%.1fpx, "
                        "set_cursor_err=%d, admin=%s, integrity=%s, metrics=%s)",
                        int(screen_x), int(screen_y), cursor_before, cursor_after, dist, set_cursor_err,
                        diag["admin"], diag["integrity"], metrics)
                    return False, "input_blocked_cursor_unmoved", diag
        diag = {"ok": True, "stage": "move", "target_screen": [int(screen_x), int(screen_y)],
                "cursor_before": list(cursor_before) if cursor_before else None,
                "cursor_after": list(cursor_after) if cursor_after else None,
                "set_cursor_pos_used": set_cursor_used, "win32_error": 0,
                "admin": bool(is_admin()), "ts": round(time.time(), 3)}
        self._last_input_diag = diag
        return True, "", diag

    # ------------------------------------------------------------- 点击
    def click(self, x: int, y: int, mode: Optional[ClickMode] = None,
              min_delay_ms: int = GLOBAL_SETTINGS.timing.click_min_delay_ms,
              max_delay_ms: int = GLOBAL_SETTINGS.timing.click_max_delay_ms, hwnd: Optional[int] = None,
              force: bool = False, clip_box: Optional[Tuple[int, int, int, int]] = None,
              clip_radius: Optional[int] = None, is_capture_coords: bool = False, cap_w: Optional[int] = None,
              cap_h: Optional[int] = None, park_cursor: bool = False, **kwargs) -> Dict[str, Any]:
        """高拟人化鼠标点击统一分发入口"""
        with self._action_lock:
            self._ensure_not_fused()
            chosen_mode = mode or self.default_mode
            mean_delay = (min_delay_ms + max_delay_ms) / 2.0
            delay_ms = max(float(min_delay_ms), min(float(max_delay_ms),
                           random.gauss(mean_delay, GLOBAL_SETTINGS.timing.click_delay_sigma)))
            delay_s = delay_ms / 1000.0
            record = {"action_id": ActionID.ACTION_1_CLICK, "action": "CLICK", "pos": (int(x), int(y)),
                      "mode": chosen_mode.value, "delay_ms": round(delay_ms, 2), "timestamp": time.time()}
            self.action_history.append(record)
            if chosen_mode == ClickMode.BACKGROUND_MSG:
                logger.warning("【安全拒绝】ClickMode.BACKGROUND_MSG 已废弃（禁止绕过前台校验与急停门禁），已拦截点击。")
                return self._mark(record, "background_msg_deprecated")
            if self.dry_run and not force:
                logger.info(f"[Dry-Run 模拟] 点击 ({x}, {y}) | 模式: {chosen_mode.value} | 模拟按压: {delay_ms:.1f}ms")
                return record
            h = hwnd
            if (not self.dry_run) or force:
                h = self.get_game_hwnd(hwnd)
                if h is None:
                    # 空句柄裸点防护：窗口未找到时一律安全跳过，绝不拿原始 capture 像素当屏幕坐标点击
                    return self._mark(record, "window_not_found")
                if not self._fg_ok(h, "点击操作"):
                    return self._mark(record, "foreground_mismatch")
                if is_capture_coords and h:
                    x, y = CoordinateTransformer.capture_to_screen(h, x, y, cap_w=cap_w, cap_h=cap_h)
                    record["pos"] = (int(x), int(y))
            flags_base = MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
            if not self.dry_run and chosen_mode == ClickMode.PHYSICAL:
                self.guard_kill_switch()
                # 原生数据面加速：仅 PHYSICAL 模式且非 dry_run 才委托；FUSED 立即熔断，其余失败即时回退纯 Python
                if self._dispatch_native("mouse_click", lambda: native_click(int(x), int(y))):
                    if park_cursor or kwargs.get("park_cursor", False):
                        self._sleep(0.06); self.park_cursor_safely(hwnd=h)
                    self.guard_kill_switch()
                    return record
            if chosen_mode == ClickMode.FAST_RESTORE:
                self.guard_kill_switch()
                old_pt = wintypes.POINT(); user32.GetCursorPos(ctypes.byref(old_pt))
                screen_metrics = self._get_screen_metrics()
                nx, ny = self._to_normalized_coords(int(x), int(y), metrics=screen_metrics)
                old_nx, old_ny = self._to_normalized_coords(old_pt.x, old_pt.y, metrics=screen_metrics)
                # 先移动至目标点再施加 ClipCursor，避免光标被夹在旧位置边界
                move_sent = self._send_inputs([_mouse_input(nx, ny, MOUSEEVENTF_MOVE | flags_base)])
                if self._is_send_failed(move_sent, 1):
                    reason, diag = self._build_send_failure_reason("fast_restore_move", 1, move_sent)
                    return self._mark(record, reason, diag)
                fail_reason = ""
                fail_diag: Optional[Dict[str, Any]] = None
                with self.cursor_clip_guard(x=int(x), y=int(y), radius=clip_radius, box=clip_box):
                    inp_down = _mouse_input(nx, ny, MOUSEEVENTF_MOVE | MOUSEEVENTF_LEFTDOWN | flags_base)
                    inp_up = _mouse_input(nx, ny, MOUSEEVENTF_MOVE | MOUSEEVENTF_LEFTUP | flags_base)
                    down_sent = up_sent = None
                    try:
                        down_sent = self._send_inputs([inp_down])
                        if self._is_send_failed(down_sent, 1):
                            fail_reason, fail_diag = self._build_send_failure_reason("left_down", 1, down_sent)
                        else:
                            self._sleep(GLOBAL_SETTINGS.timing.fast_restore_delay_s)
                            self.guard_kill_switch()
                    finally:
                        # 仅在 LEFT DOWN 确认送达后才补发 LEFTUP；发送异常/未按下时绝不误发抬起
                        if down_sent is not None and not self._is_send_failed(down_sent, 1):
                            up_sent = self._send_inputs([inp_up])
                    if not fail_reason and self._is_send_failed(up_sent, 1):
                        fail_reason, fail_diag = self._build_send_failure_reason("left_up", 1, up_sent)
                self._send_inputs([_mouse_input(old_nx, old_ny, MOUSEEVENTF_MOVE | flags_base)])
                if fail_reason:
                    return self._mark(record, fail_reason, fail_diag)
            else:
                self.guard_kill_switch()
                screen_metrics = self._get_screen_metrics()
                nx, ny = self._to_normalized_coords(int(x), int(y), metrics=screen_metrics)
                move_ok, move_reason, move_diag = self._move_cursor_and_verify(int(x), int(y), screen_metrics, flags_base)
                if not move_ok:
                    return self._mark(record, move_reason, move_diag)
                with self.cursor_clip_guard(x=int(x), y=int(y), radius=clip_radius, box=clip_box):
                    self._sleep(0.02); self.guard_kill_switch()
                    if self.require_foreground and h is not None and not self.ensure_foreground_focus(hwnd=h):
                        return self._mark(record, "foreground_mismatch")
                    down_sent = up_sent = None
                    try:
                        down_sent = self._send_inputs(
                            [_mouse_input(nx, ny, MOUSEEVENTF_MOVE | MOUSEEVENTF_LEFTDOWN | flags_base)])
                        if self._is_send_failed(down_sent, 1):
                            reason, diag = self._build_send_failure_reason("left_down", 1, down_sent)
                            return self._mark(record, reason, diag)
                        self._sleep(delay_s); self.guard_kill_switch()
                    finally:
                        # 未确认 LEFT DOWN 送达（异常/0 送达）时绝不补发 LEFTUP
                        if down_sent is not None and not self._is_send_failed(down_sent, 1):
                            up_sent = self._send_inputs(
                                [_mouse_input(nx, ny, MOUSEEVENTF_MOVE | MOUSEEVENTF_LEFTUP | flags_base)])
                            self._sleep(0.03)
                    if self._is_send_failed(up_sent, 1):
                        reason, diag = self._build_send_failure_reason("left_up", 1, up_sent)
                        return self._mark(record, reason, diag)
            if not self.dry_run and chosen_mode == ClickMode.PHYSICAL and (park_cursor or kwargs.get("park_cursor", False)):
                self._sleep(0.06); self.park_cursor_safely(hwnd=h)
            self.guard_kill_switch()
            return record

    def park_cursor_safely(self, hwnd: Optional[int] = None) -> None:
        """将鼠标指针移至客户区左侧中间无 UI 响应的安全停靠点（非前台时不移动光标）"""
        self._ensure_not_fused()
        if self.dry_run:
            return
        self.guard_kill_switch()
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
        self.guard_kill_switch()
        nx, ny = self._to_normalized_coords(park_screen_x, park_screen_y)
        self._send_inputs([_mouse_input(nx, ny, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)])
    def click_box(self, box: List[float], hwnd: Optional[int] = None, mode: Optional[ClickMode] = None,
                  use_gaussian_jitter: bool = True, cap_w: Optional[int] = None, cap_h: Optional[int] = None,
                  **kwargs) -> Dict[str, Any]:
        """基于 BoundingBox 范围的二维高斯拟人点击"""
        with self._action_lock:
            self._ensure_not_fused()
            if use_gaussian_jitter:
                cap_x, cap_y = CoordinateTransformer.get_gaussian_roi_point(box)
            else:
                cap_x = int(round((box[0] + box[2]) / 2.0)); cap_y = int(round((box[1] + box[3]) / 2.0))
            h = hwnd if hwnd is not None else (self.target_hwnd if self.dry_run else self.get_game_hwnd(hwnd))
            chosen_mode = mode or self.default_mode
            if not self.dry_run and chosen_mode != ClickMode.BACKGROUND_MSG and not self._fg_ok(h, "区域点击", check_missing_hwnd=True):
                return self._mark({"action_id": ActionID.ACTION_1_CLICK, "action": "CLICK",
                                   "pos": (int(cap_x), int(cap_y)), "mode": chosen_mode.value,
                                   "timestamp": time.time()}, "foreground_mismatch")
            if h:
                screen_x, screen_y = CoordinateTransformer.capture_to_screen(h, cap_x, cap_y, cap_w=cap_w, cap_h=cap_h)
                screen_box = CoordinateTransformer.capture_box_to_screen(h, box, cap_w=cap_w, cap_h=cap_h)
                kwargs.setdefault("_skip_focus", True)
            else:
                screen_x, screen_y = int(cap_x), int(cap_y)
                screen_box = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
            kwargs.pop("is_capture_coords", None)
            return self.click(screen_x, screen_y, mode=mode, hwnd=h, clip_box=screen_box, is_capture_coords=False, **kwargs)

    # ------------------------------------------------------------- 悬停 / 滚轮
    def move_to(self, x: int, y: int, *, hold_s: float = 0.0, hwnd: Optional[int] = None,
                is_capture_coords: bool = True, cap_w: Optional[int] = None,
                cap_h: Optional[int] = None) -> Dict[str, Any]:
        """纯光标移动 / 悬停原语：移动到指定点但不点击，`hold_s` > 0 时保持悬停。

        严格复用与 `click` 同源的安全闭环：熔断锁存态拒绝、空句柄裸移防护、前台焦点守护、
        捕获帧坐标 -> 屏幕坐标映射，以及 `dry_run` 演练短路。
        """
        with self._action_lock:
            self._ensure_not_fused()
            hold = max(0.0, float(hold_s or 0.0))
            record: Dict[str, Any] = {"action_id": ActionID.ACTION_3_MOVE, "action": "MOVE",
                                      "pos": (int(x), int(y)), "hold_s": hold,
                                      "timestamp": time.time(), "skipped": False}
            if self.dry_run:
                logger.info(f"[Dry-Run 模拟] 移动光标至 ({int(x)}, {int(y)}) | 悬停 {hold:.2f}s")
                self.action_history.append(record); return record
            h = self.get_game_hwnd(hwnd)
            if h is None and is_capture_coords:
                # 空句柄裸移防护：窗口未找到时一律安全跳过，绝不拿 capture 像素当屏幕坐标
                self.action_history.append(self._mark(record, "window_not_found")); return record
            if not self._fg_ok(h, "光标移动"):
                self.action_history.append(self._mark(record, "foreground_mismatch")); return record
            if is_capture_coords and h:
                x, y = CoordinateTransformer.capture_to_screen(h, x, y, cap_w=cap_w, cap_h=cap_h)
                record["pos"] = (int(x), int(y))
            self._check_abort()
            move_ok, move_reason, move_diag = self._move_cursor_and_verify(
                int(x), int(y), self._get_screen_metrics(), MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)
            if not move_ok:
                self.action_history.append(self._mark(record, move_reason, move_diag)); return record
            # 悬停按 0.25s 小步长分段休眠，每步校验熔断/急停，保证可被及时打断
            remaining = hold
            while remaining > 0.0:
                step = min(0.25, remaining); self._sleep(step); remaining -= step; self._check_abort()
            self.action_history.append(record)
            return record

    def scroll(self, *, clicks: int = 0, delta: Optional[int] = None, x: Optional[int] = None,
               y: Optional[int] = None, hwnd: Optional[int] = None, is_capture_coords: bool = True,
               cap_w: Optional[int] = None, cap_h: Optional[int] = None) -> Dict[str, Any]:
        """滚轮原语：可在指定点先移入光标再滚动；`delta` 为滚轮单位（正上负下）。

        `clicks` 为正表示向上滚 `clicks` 格，负表示向下（等价 `delta = clicks * WHEEL_DELTA`）。
        """
        with self._action_lock:
            self._ensure_not_fused()
            wheel_delta = int(delta) if delta is not None else int(clicks) * WHEEL_DELTA
            record: Dict[str, Any] = {"action_id": ActionID.ACTION_4_SCROLL, "action": "SCROLL",
                                      "delta": int(wheel_delta),
                                      "pos": (None if x is None or y is None else (int(x), int(y))),
                                      "timestamp": time.time(), "skipped": False}
            if self.dry_run:
                logger.info(f"[Dry-Run 模拟] 滚轮滚动 delta={wheel_delta} @ {record['pos']}")
                self.action_history.append(record); return record
            if wheel_delta == 0:
                self.action_history.append(self._mark(record, "zero_delta")); return record
            h = self.get_game_hwnd(hwnd)
            if h is None and is_capture_coords:
                self.action_history.append(self._mark(record, "window_not_found")); return record
            if not self._fg_ok(h, "滚轮滚动"):
                self.action_history.append(self._mark(record, "foreground_mismatch")); return record
            self._check_abort()
            if x is not None and y is not None:
                sx, sy = int(x), int(y)
                if is_capture_coords and h:
                    sx, sy = CoordinateTransformer.capture_to_screen(h, sx, sy, cap_w=cap_w, cap_h=cap_h)
                    record["pos"] = (int(sx), int(sy))
                move_ok, move_reason, move_diag = self._move_cursor_and_verify(
                    sx, sy, self._get_screen_metrics(), MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)
                if not move_ok:
                    self.action_history.append(self._mark(record, move_reason, move_diag)); return record
            wheel_sent = self._send_inputs([_mouse_wheel_input(wheel_delta)])
            if self._is_send_failed(wheel_sent, 1):
                reason, diag = self._build_send_failure_reason("wheel", 1, wheel_sent)
                self.action_history.append(self._mark(record, reason, diag)); return record
            self._sleep(0.03); self._check_abort()
            self.action_history.append(record)
            return record

    # ------------------------------------------------------------- 键盘
    def press_key(self, vk_code: int, hold_time_s: float = GLOBAL_SETTINGS.timing.key_press_hold_s,
                  hwnd: Optional[int] = None, require_foreground: Optional[bool] = None) -> Dict[str, Any]:
        """通过硬件扫描码 (ScanCode) 下发键盘按键（遵循 Win32 KEYEVENTF_SCANCODE 规范与前台守护）"""
        with self._action_lock:
            self._ensure_not_fused()
            if not self.dry_run:
                self.guard_kill_switch()
            scan_code = int(user32.MapVirtualKeyW(vk_code, MAPVK_VK_TO_VSC) or 0)
            record: Dict[str, Any] = {"action_id": ActionID.ACTION_2_PRESS_V, "action": "PRESS_KEY",
                                      "vk_code": vk_code, "scan_code": scan_code, "hold_time_s": hold_time_s,
                                      "timestamp": time.time(), "skipped": False}
            if not self.dry_run:
                req_fg = (bool(self.require_foreground and getattr(
                    getattr(GLOBAL_SETTINGS, "hotkey", None), "require_foreground_for_keys", True))
                    if require_foreground is None else bool(require_foreground))
                if req_fg and not self.ensure_foreground_focus(hwnd=hwnd):
                    logger.warning("【焦点安全拦截】游戏窗口未处于最上方激活状态或句柄缺失，已拦截按键 (vk=0x%X)。", vk_code)
                    self.action_history.append(self._mark(record, "foreground_mismatch")); return record
                self.action_history.append(record)
                # 原生数据面可用时优先委托按键；服务端未实现该 op 时静默回退 SendInput
                if self._native_try("key_press", {"vk": int(vk_code), "hold_s": float(hold_time_s)}):
                    self.guard_kill_switch(); return record
                # Win32 KEYBDINPUT 规范：启用 KEYEVENTF_SCANCODE 时 wVk 必须置 0
                if scan_code > 0:
                    ext_flag = KEYEVENTF_EXTENDEDKEY if vk_code in _EXTENDED_VKS else 0
                    inp_down = _key_input(0, scan_code, KEYEVENTF_SCANCODE | ext_flag)
                    inp_up = _key_input(0, scan_code, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP | ext_flag)
                else:
                    inp_down = _key_input(vk_code, 0, 0)
                    inp_up = _key_input(vk_code, 0, KEYEVENTF_KEYUP)
                key_down_sent = None
                try:
                    key_down_sent = self._send_inputs([inp_down])
                    if self._is_send_failed(key_down_sent, 1):
                        reason, diag = self._build_send_failure_reason("key_down", 1, key_down_sent)
                        return self._mark(record, reason, diag)
                    self._sleep(hold_time_s); self.guard_kill_switch()
                finally:
                    # 仅在 KEY DOWN 确认送达后才补发 KEYUP；发送异常/未送达时绝不误发抬起
                    if key_down_sent is not None and not self._is_send_failed(key_down_sent, 1):
                        self._send_inputs([inp_up])
            else:
                self.action_history.append(record)
            self.guard_kill_switch()
            return record

    def press_v(self, hold_time_s: float = 0.05) -> Dict[str, Any]:
        return self.press_key(VK_V, hold_time_s=hold_time_s)
    def press_esc(self, hold_time_s: float = 0.05) -> Dict[str, Any]:
        return self.press_key(VK_ESCAPE, hold_time_s=hold_time_s)

    # ------------------------------------------------------------- 拖拽
    @staticmethod
    def generate_bezier_trajectory(start_x: int, start_y: int, end_x: int, end_y: int,
                                   steps: int = 20) -> List[Tuple[int, int]]:
        """三阶贝塞尔曲线轨迹生成器"""
        dx, dy = end_x - start_x, end_y - start_y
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

    def drag(self, *args, start_x: Optional[int] = None, start_y: Optional[int] = None,
             end_x: Optional[int] = None, end_y: Optional[int] = None,
             duration: float = GLOBAL_SETTINGS.timing.drag_duration_s,
             steps: int = GLOBAL_SETTINGS.timing.drag_steps,
             clip_margin: int = GLOBAL_SETTINGS.timing.drag_clip_margin, hwnd: Optional[int] = None,
             is_capture_coords: bool = True, cap_w: Optional[int] = None,
             cap_h: Optional[int] = None) -> Dict[str, Any]:
        """动作 0: 拟人贝塞尔曲线按住平滑拖拽"""
        with self._action_lock:
            self._ensure_not_fused()
            if len(args) == 4:
                start_x, start_y, end_x, end_y = args
            elif len(args) == 2:
                start_x, start_y = int(args[0][0]), int(args[0][1])
                end_x, end_y = int(args[1][0]), int(args[1][1])
            elif len(args) == 0 and all(v is not None for v in (start_x, start_y, end_x, end_y)):
                pass
            else:
                raise TypeError(f"ActionExecutor.drag() accepts 2 points or 4 coordinates, got args={args}")
            start_x, start_y, end_x, end_y = int(start_x), int(start_y), int(end_x), int(end_y)
            record: Dict[str, Any] = {"action_id": ActionID.ACTION_0_DRAG, "action": "DRAG",
                                      "start": (start_x, start_y), "end": (end_x, end_y),
                                      "duration": duration, "steps": steps, "timestamp": time.time()}
            h = self.get_game_hwnd(hwnd)
            if not self.dry_run:
                if h is None and is_capture_coords:
                    # 空句柄裸拖防护：捕获坐标模式下窗口未找到时一律安全跳过
                    self.action_history.append(self._mark(record, "window_not_found")); return record
                if not self._fg_ok(h, "拖拽操作"):
                    self.action_history.append(self._mark(record, "foreground_mismatch")); return record
            if is_capture_coords and h:
                start_x, start_y = CoordinateTransformer.capture_to_screen(h, start_x, start_y, cap_w=cap_w, cap_h=cap_h)
                end_x, end_y = CoordinateTransformer.capture_to_screen(h, end_x, end_y, cap_w=cap_w, cap_h=cap_h)
                record["start"], record["end"] = (start_x, start_y), (end_x, end_y)
            self.action_history.append(record)
            if self.dry_run:
                return record
            flags_base = MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
            self.guard_kill_switch(); self._check_abort()
            # 原生数据面加速：FUSED 立即熔断，其余未开启/失败即时回退纯 Python 贝塞尔/WindMouse 路径
            if self._dispatch_native("mouse_drag", lambda: native_drag(start_x, start_y, end_x, end_y)):
                self.park_cursor_safely(hwnd=h); return record
            screen_metrics = self._get_screen_metrics()
            if getattr(GLOBAL_SETTINGS.mouse, "wind_mouse_enabled", True):
                path = AdaptiveWindMouse.generate_path(start_x, start_y, end_x, end_y)
            else:
                path = self.generate_bezier_trajectory(start_x, start_y, end_x, end_y, steps=steps)
            # 按实际生成的曲线轨迹外接矩形计算 ClipCursor 范围，避免弯弧轨迹被直线包围盒裁切
            all_xs = [start_x, end_x] + [int(p[0]) for p in path]
            all_ys = [start_y, end_y] + [int(p[1]) for p in path]
            drag_box = (min(all_xs) - clip_margin, min(all_ys) - clip_margin,
                        max(all_xs) + clip_margin, max(all_ys) + clip_margin)
            exc_occurred, fg_lost_mid_drag = True, False
            with self.cursor_clip_guard(box=drag_box):
                sn_x, sn_y = self._to_normalized_coords(start_x, start_y, metrics=screen_metrics)
                en_x, en_y = self._to_normalized_coords(end_x, end_y, metrics=screen_metrics)
                interval = duration / max(len(path), 1)
                last_nx, last_ny = sn_x, sn_y
                drag_blocked_reason, drag_blocked_diag = "", None
                left_pressed = False
                try:
                    move_ok, move_reason, move_diag = self._move_cursor_and_verify(
                        start_x, start_y, screen_metrics, flags_base)
                    if not move_ok:
                        drag_blocked_reason, drag_blocked_diag = move_reason, move_diag
                        exc_occurred = False
                    else:
                        self._sleep(0.02)
                        down_sent = self._send_inputs(
                            [_mouse_input(sn_x, sn_y, MOUSEEVENTF_MOVE | MOUSEEVENTF_LEFTDOWN | flags_base)])
                        if self._is_send_failed(down_sent, 1):
                            drag_blocked_reason, drag_blocked_diag = self._build_send_failure_reason(
                                "drag_down", 1, down_sent)
                            exc_occurred = False
                        else:
                            left_pressed = True
                            self._sleep(0.03)
                            dir_x = 1 if end_x >= start_x else -1
                            dir_y = 1 if end_y >= start_y else -1
                            micro_nx, micro_ny = self._to_normalized_coords(
                                start_x + 8 * dir_x, start_y + 8 * dir_y, metrics=screen_metrics)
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
                    if left_pressed:
                        release_nx, release_ny = (last_nx, last_ny) if exc_occurred else (en_x, en_y)
                        self._send_inputs([_mouse_input(release_nx, release_ny,
                                                        MOUSEEVENTF_MOVE | MOUSEEVENTF_LEFTUP | flags_base)])
                        if not exc_occurred:
                            self._sleep(0.15)
            if drag_blocked_reason:
                self._mark(record, drag_blocked_reason, drag_blocked_diag)
            elif fg_lost_mid_drag:
                self._mark(record, "foreground_mismatch")
            elif not exc_occurred:
                self.park_cursor_safely(hwnd=h)
            self._check_abort()
            return record


__all__ = ["ActionID", "ActionExecutor", "ClickMode", "EmergencyAbortException"]