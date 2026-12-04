# -*- coding: utf-8 -*-
"""core/infra/elevation.py - Windows 特权级别、交互桌面与 DPI 意识上下文保障

1. 检查进程完整性级别 (IsUserAnAdmin + TokenIntegrityLevel)；
2. 未提权时通过 runas 请求 UAC 提权自启动；
3. 当前线程挂载至激活交互桌面；
4. 请求 Per-Monitor v2 DPI 意识并回读校验。
"""

import os
import sys
import subprocess
import ctypes
from ctypes import wintypes
import logging
import threading
from typing import Any, Dict, Optional

logger = logging.getLogger("Elevation")

try:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    shell32.ShellExecuteW.restype = wintypes.HINSTANCE
except Exception:  # pragma: no cover - 非 Windows 环境
    user32 = None
    shell32 = None
    kernel32 = None
    advapi32 = None

_CONTEXT_LOCK = threading.Lock()
_SIG_LOCK = threading.Lock()
_SIGNATURES_INITIALIZED = False
_THREAD_LOCAL = threading.local()
_PROCESS_DPI_INITIALIZED = False

_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)
_DPI_AWARENESS_INVALID = -1
_DPI_AWARENESS_UNAWARE = 0
_DPI_AWARENESS_SYSTEM_AWARE = 1
_DPI_AWARENESS_PER_MONITOR_AWARE = 2
_DPI_AWARENESS_LABELS = {
    _DPI_AWARENESS_UNAWARE: "unaware(0)",
    _DPI_AWARENESS_SYSTEM_AWARE: "system_aware(1)",
    _DPI_AWARENESS_PER_MONITOR_AWARE: "per_monitor_aware(2)",
}
_DPI_ATTEMPTS = 0
_DPI_MAX_ATTEMPTS = 2

DPI_AWARENESS_VERIFIED: Optional[bool] = None
DPI_AWARENESS_SNAPSHOT: dict = {
    "requested": "per_monitor_v2",
    "awareness": None,
    "verified": None,
    "method": None,
    "reason": "not_attempted",
}


def _init_user32_signatures() -> None:
    """模块级一次性幂等初始化 user32 签名"""
    global _SIGNATURES_INITIALIZED
    if _SIGNATURES_INITIALIZED:
        return
    with _SIG_LOCK:
        if _SIGNATURES_INITIALIZED:
            return
        if user32 is not None:
            try:
                user32.OpenInputDesktop.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
                user32.OpenInputDesktop.restype = wintypes.HANDLE
                user32.OpenDesktopW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
                user32.OpenDesktopW.restype = wintypes.HANDLE
                user32.SetThreadDesktop.argtypes = [wintypes.HANDLE]
                user32.SetThreadDesktop.restype = wintypes.BOOL
                user32.CloseDesktop.argtypes = [wintypes.HANDLE]
                user32.CloseDesktop.restype = wintypes.BOOL
            except Exception as e:
                logger.debug(f"初始化 user32 签名失败: {e}")
        _SIGNATURES_INITIALIZED = True


_init_user32_signatures()


def is_admin() -> bool:
    """检查当前进程是否具备 High Integrity (>=0x3000)；受限令牌下 IsUserAnAdmin 会假阳性。"""
    if shell32 is None:
        return False
    try:
        if not bool(shell32.IsUserAnAdmin()):
            return False
    except Exception:
        return False
    if os.name == "nt":
        rid = get_process_integrity_level(None).get("rid")
        if isinstance(rid, int) and rid < 0x3000:
            return False
    return True


def request_elevation(argv: list = None) -> bool:
    """通过 UAC 提权重新拉起自身（成功唤起子进程后父进程 sys.exit(0)）。"""
    if is_admin():
        return True
    if shell32 is None:
        logger.error("当前平台不支持 Windows UAC 提权。")
        return False
    args = argv if argv is not None else sys.argv
    params = subprocess.list2cmdline([os.path.abspath(args[0])] + list(args[1:]))
    logger.warning("当前进程缺少管理员特权，正在请求 UAC 提权以穿透游戏反作弊 UIPI 隔离...")
    try:
        ret = shell32.ShellExecuteW(None, "runas", sys.executable, params, None, 1)
        if ret > 32:
            logger.info("已成功唤起管理员权限子进程，当前普通进程安全退出。")
            sys.exit(0)
        logger.error(f"UAC 提权请求失败或被用户取消 (错误代码: {ret})")
        return False
    except Exception as e:
        logger.error(f"UAC 提权异常: {e}")
        return False


def _dpi_awareness_label(awareness: Optional[int]) -> Optional[str]:
    """DPI 意识枚举值转可读标签"""
    if awareness is None:
        return None
    return _DPI_AWARENESS_LABELS.get(int(awareness), f"unknown({int(awareness)})")


def _update_dpi_snapshot(**fields) -> None:
    """原地更新模块级 DPI 诊断快照（保持对象标识稳定）"""
    DPI_AWARENESS_SNAPSHOT.update(fields)


def dpi_awareness_state() -> dict:
    """返回最近一次 DPI 意识请求/校验快照副本"""
    try:
        return dict(DPI_AWARENESS_SNAPSHOT)
    except Exception:  # pragma: no cover
        return {}


def _read_thread_dpi_awareness() -> Optional[int]:
    """GetAwarenessFromDpiAwarenessContext 回读当前线程 DPI 意识"""
    try:
        if user32 is None:
            return None
        get_ctx = getattr(user32, "GetThreadDpiAwarenessContext", None)
        get_awareness = getattr(user32, "GetAwarenessFromDpiAwarenessContext", None)
        if get_ctx is None or get_awareness is None:
            return None
        get_ctx.argtypes = []
        get_ctx.restype = ctypes.c_void_p
        get_awareness.argtypes = [ctypes.c_void_p]
        get_awareness.restype = ctypes.c_int
        ctx = get_ctx()
        if not ctx:
            return None
        value = int(get_awareness(ctypes.c_void_p(ctx)))
        return value if value != _DPI_AWARENESS_INVALID else None
    except Exception:
        return None


def _read_process_dpi_awareness() -> Optional[int]:
    """shcore.GetProcessDpiAwareness 回读当前进程 DPI 意识"""
    try:
        shcore = getattr(getattr(ctypes, "windll", None), "shcore", None)
        if shcore is None:
            return None
        get_process_awareness = getattr(shcore, "GetProcessDpiAwareness", None)
        if get_process_awareness is None:
            return None
        get_process_awareness.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_int)]
        get_process_awareness.restype = ctypes.c_long
        owner = kernel32.GetCurrentProcess() if kernel32 is not None else None
        value = ctypes.c_int(_DPI_AWARENESS_INVALID)
        if int(get_process_awareness(wintypes.HANDLE(owner), ctypes.byref(value))) != 0:
            return None
        awareness = int(value.value)
        return awareness if awareness != _DPI_AWARENESS_INVALID else None
    except Exception:
        return None


def _apply_dpi_awareness_context() -> Optional[str]:
    """请求 Per-Monitor v2 DPI 意识（Win10 1703+），成功返回方法名"""
    try:
        if user32 is None:
            return None
        setter = getattr(user32, "SetProcessDpiAwarenessContext", None)
        if setter is None:
            return None
        setter.argtypes = [ctypes.c_void_p]
        setter.restype = wintypes.BOOL
        if setter(_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2):
            return "SetProcessDpiAwarenessContext"
    except Exception as e:
        logger.debug(f"SetProcessDpiAwarenessContext 调用失败: {e}")
    return None


def _apply_shcore_awareness() -> Optional[str]:
    """回退方案：shcore.SetProcessDpiAwareness(2)"""
    try:
        shcore = getattr(getattr(ctypes, "windll", None), "shcore", None)
        if shcore is None:
            return None
        setter = getattr(shcore, "SetProcessDpiAwareness", None)
        if setter is None:
            return None
        setter.argtypes = [ctypes.c_int]
        setter.restype = ctypes.c_long
        hr = int(setter(_DPI_AWARENESS_PER_MONITOR_AWARE))
        if hr == 0:
            return "shcore.SetProcessDpiAwareness"
        logger.debug(f"shcore.SetProcessDpiAwareness(2) 返回 HRESULT=0x{hr & 0xFFFFFFFF:08X}")
    except Exception as e:
        logger.debug(f"shcore.SetProcessDpiAwareness 调用失败: {e}")
    return None


def _ensure_dpi_awareness() -> None:
    """请求 Per-Monitor v2 DPI 意识并回读校验；失败仅限次告警，绝不抛异常。"""
    global _PROCESS_DPI_INITIALIZED, _DPI_ATTEMPTS, DPI_AWARENESS_VERIFIED
    if _PROCESS_DPI_INITIALIZED:
        return
    with _CONTEXT_LOCK:
        if _PROCESS_DPI_INITIALIZED or _DPI_ATTEMPTS >= _DPI_MAX_ATTEMPTS:
            return
        _DPI_ATTEMPTS += 1
        observed = _read_thread_dpi_awareness()
        if observed is None:
            observed = _read_process_dpi_awareness()
        method: Optional[str] = None
        if observed == _DPI_AWARENESS_PER_MONITOR_AWARE:
            method = "already_per_monitor_aware"
        elif os.name == "nt":
            method = _apply_dpi_awareness_context() or _apply_shcore_awareness()
        verified_awareness = _read_thread_dpi_awareness()
        if verified_awareness is None:
            verified_awareness = _read_process_dpi_awareness()
        verified = verified_awareness == _DPI_AWARENESS_PER_MONITOR_AWARE
        DPI_AWARENESS_VERIFIED = bool(verified)
        if os.name != "nt":
            _update_dpi_snapshot(awareness=_dpi_awareness_label(verified_awareness), verified=False, method=None, reason="non_windows")
            logger.debug("非 Windows 平台，跳过 DPI 意识设置与校验。")
            return
        if verified:
            _update_dpi_snapshot(awareness=_dpi_awareness_label(verified_awareness), verified=True, method=method or "pre_configured", reason="ok")
            _PROCESS_DPI_INITIALIZED = True
            logger.debug(f"DPI 意识校验通过: per_monitor_v2 (method={method})")
            return
        _update_dpi_snapshot(
            awareness=_dpi_awareness_label(verified_awareness),
            verified=False,
            method=method,
            reason="awareness_mismatch" if verified_awareness is not None else "api_unavailable",
        )
        logger.warning(
            "Per-Monitor v2 DPI 意识校验失败："
            f"期望 per_monitor_aware(2)，实测 {_dpi_awareness_label(verified_awareness) or '未知'}；"
            f"method={method}，第 {_DPI_ATTEMPTS}/{_DPI_MAX_ATTEMPTS} 次尝试。"
            "坐标换算可能受系统缩放比例影响，但不影响程序继续运行。"
        )


def ensure_system_context():
    """固化 Windows 运行上下文：DPI 意识 + 线程挂载激活交互桌面（按线程幂等）。"""
    _ensure_dpi_awareness()
    if getattr(_THREAD_LOCAL, "desktop_initialized", False):
        return
    if user32 is None:
        return
    _init_user32_signatures()
    try:
        hdesk = user32.OpenInputDesktop(0, False, 0x01FF) or user32.OpenDesktopW("default", 0, False, 0x01FF)
        if hdesk:
            try:
                user32.SetThreadDesktop(hdesk)
            finally:
                user32.CloseDesktop(hdesk)
    except Exception as e:  # 桌面切换失败不影响继续运行
        logger.debug(f"挂载交互桌面注意: {e}")
    _THREAD_LOCAL.desktop_initialized = True


_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_TOKEN_QUERY = 0x0008
_TOKEN_ELEVATION = 20
_TOKEN_INTEGRITY_LEVEL = 25
_TOKEN_UI_ACCESS = 26


class _SID_AND_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wintypes.DWORD)]


class _TOKEN_MANDATORY_LABEL(ctypes.Structure):
    _fields_ = [("Label", _SID_AND_ATTRIBUTES)]


def _integrity_rid_to_name(rid: Optional[int]) -> str:
    if rid is None:
        return "unknown"
    v = int(rid)
    if v >= 0x5000:
        return "protected"
    if v >= 0x4000:
        return "system"
    if v >= 0x3000:
        return "high"
    if v >= 0x2100:
        return "medium_plus"
    if v >= 0x2000:
        return "medium"
    if v >= 0x1000:
        return "low"
    return "untrusted"


def _token_error_result(target_pid: int, level: str, err: int, api: str) -> Dict[str, Any]:
    return {
        "pid": target_pid,
        "rid": None,
        "level": level,
        "label": f"{level}(err={err})",
        "elevated": None,
        "ui_access": None,
        "error": f"{api} failed: win32_err={err}",
    }


def get_process_integrity_level(pid: Optional[int] = None) -> Dict[str, Any]:
    """读取本进程或指定 PID 的完整性级别 / 提权 / UIAccess 诊断快照（纯只读）。

    权限低于目标进程时 OpenProcessToken 返回 ERROR_ACCESS_DENIED(5)，标记 level="access_denied"。
    """
    if os.name != "nt" or kernel32 is None or advapi32 is None:
        return {
            "pid": int(pid or os.getpid()),
            "rid": None,
            "level": "unknown",
            "label": "unknown",
            "elevated": False,
            "ui_access": False,
            "error": "non_windows",
        }
    target_pid = int(pid) if pid is not None else int(os.getpid())
    own_handle = False
    h_proc = None
    h_tok = wintypes.HANDLE()
    try:
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
        advapi32.OpenProcessToken.restype = wintypes.BOOL
        advapi32.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
        advapi32.GetTokenInformation.restype = wintypes.BOOL
        advapi32.GetSidSubAuthorityCount.argtypes = [ctypes.c_void_p]
        advapi32.GetSidSubAuthorityCount.restype = ctypes.POINTER(ctypes.c_ubyte)
        advapi32.GetSidSubAuthority.argtypes = [ctypes.c_void_p, wintypes.DWORD]
        advapi32.GetSidSubAuthority.restype = ctypes.POINTER(wintypes.DWORD)
        if pid is None or target_pid == int(os.getpid()):
            h_proc = kernel32.GetCurrentProcess()
        else:
            ctypes.set_last_error(0)
            h_proc = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, target_pid)
            if not h_proc:
                err = int(ctypes.get_last_error())
                return _token_error_result(target_pid, "access_denied" if err == 5 else "open_failed", err, "OpenProcess")
            own_handle = True
        ctypes.set_last_error(0)
        if not advapi32.OpenProcessToken(h_proc, _TOKEN_QUERY, ctypes.byref(h_tok)):
            err = int(ctypes.get_last_error())
            return _token_error_result(target_pid, "access_denied" if err == 5 else "token_failed", err, "OpenProcessToken")
        ret_len, elev_val, ui_val = wintypes.DWORD(0), wintypes.DWORD(0), wintypes.DWORD(0)
        elevated = bool(elev_val.value) if advapi32.GetTokenInformation(h_tok, _TOKEN_ELEVATION, ctypes.byref(elev_val), ctypes.sizeof(elev_val), ctypes.byref(ret_len)) else None
        ui_access = bool(ui_val.value) if advapi32.GetTokenInformation(h_tok, _TOKEN_UI_ACCESS, ctypes.byref(ui_val), ctypes.sizeof(ui_val), ctypes.byref(ret_len)) else None
        need = wintypes.DWORD(0)
        advapi32.GetTokenInformation(h_tok, _TOKEN_INTEGRITY_LEVEL, None, 0, ctypes.byref(need))
        rid: Optional[int] = None
        if need.value > 0:
            buf = ctypes.create_string_buffer(int(need.value))
            if advapi32.GetTokenInformation(h_tok, _TOKEN_INTEGRITY_LEVEL, buf, need, ctypes.byref(need)):
                tml = ctypes.cast(buf, ctypes.POINTER(_TOKEN_MANDATORY_LABEL)).contents
                if tml.Label.Sid:
                    cnt_ptr = advapi32.GetSidSubAuthorityCount(tml.Label.Sid)
                    if cnt_ptr and cnt_ptr.contents.value > 0:
                        rid_ptr = advapi32.GetSidSubAuthority(tml.Label.Sid, int(cnt_ptr.contents.value) - 1)
                        if rid_ptr:
                            rid = int(rid_ptr.contents.value)
        level = _integrity_rid_to_name(rid)
        return {
            "pid": target_pid,
            "rid": rid,
            "level": level,
            "label": f"{level}(0x{rid:x})" if rid is not None else level,
            "elevated": elevated,
            "ui_access": ui_access,
            "error": None,
        }
    except Exception as exc:
        return {
            "pid": target_pid,
            "rid": None,
            "level": "unknown",
            "label": "unknown",
            "elevated": None,
            "ui_access": None,
            "error": str(exc),
        }
    finally:
        if h_tok.value:
            try:
                kernel32.CloseHandle(h_tok)
            except Exception:
                pass
        if own_handle and h_proc:
            try:
                kernel32.CloseHandle(h_proc)
            except Exception:
                pass


def _unknown_integrity(error: str, pid: Any = None) -> Dict[str, Any]:
    return {"pid": pid, "rid": None, "level": "unknown", "label": "unknown", "elevated": None, "ui_access": None, "error": error}


def get_window_integrity_level(hwnd: Optional[int]) -> Dict[str, Any]:
    """查询目标窗口所属进程的完整性级别（用于判断 UIPI 拦截风险）。"""
    if not hwnd or user32 is None or os.name != "nt":
        return _unknown_integrity("no_window")
    try:
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(wintypes.HWND(int(hwnd)), ctypes.byref(pid))
        if not pid.value:
            return _unknown_integrity("pid_not_found")
        return get_process_integrity_level(int(pid.value))
    except Exception as exc:
        return _unknown_integrity(str(exc))


def check_uipi_compatibility(hwnd: Optional[int] = None) -> Dict[str, Any]:
    """对比本进程与目标窗口进程完整性级别，给出 UIPI 兼容性诊断。"""
    self_info = get_process_integrity_level(None)
    target_info = get_window_integrity_level(hwnd) if hwnd else None
    uipi_ok: Optional[bool] = None
    reason = ""
    if target_info is not None:
        if target_info.get("level") == "access_denied":
            uipi_ok = False
            reason = "target_higher_integrity_or_protected"
        elif self_info.get("rid") is not None and target_info.get("rid") is not None:
            if int(self_info["rid"]) < int(target_info["rid"]):
                uipi_ok = False
                reason = f"self({self_info['label']}) < target({target_info['label']})"
            else:
                uipi_ok = True
    return {"self": self_info, "target": target_info, "uipi_ok": uipi_ok, "reason": reason}


__all__ = [
    "DPI_AWARENESS_VERIFIED",
    "DPI_AWARENESS_SNAPSHOT",
    "is_admin",
    "request_elevation",
    "dpi_awareness_state",
    "ensure_system_context",
    "get_process_integrity_level",
    "get_window_integrity_level",
    "check_uipi_compatibility",
]