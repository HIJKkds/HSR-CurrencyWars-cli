# -*- coding: utf-8 -*-
"""Python client for the Rust native data plane (Windows named pipe, NDJSON frames).
Wire: {"id": u64, "op": str, "v": 1, "params": {}} -> {"id", "op", "ok", "result"?, "reason"?,
"message"?, "dry_run", "fused"}. Ops: ping / health / window_info / capture_frame / mouse_click /
mouse_drag / vision_infer / emergency_stop / reset_abort.
State machine mirrors Rust: dry_run only tightens (False -> True); after emergency_stop every
mutating op is refused locally with reason="fused" until reset_abort succeeds. The plane is an
accelerator, never a correctness dependency: get_client()/probe() degrade to None and never raise."""
from __future__ import annotations
import base64, ctypes, errno, itertools, json, logging, mmap, struct, sys, threading, time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional
try:  # pragma: no cover - wintypes exists on Windows only
    from ctypes import wintypes as _wt
except Exception:  # pragma: no cover
    _wt = None  # type: ignore[assignment]
logger = logging.getLogger("NativeDataPlane")
__all__ = ["DEFAULT_PIPE_NAME", "PROTOCOL_VERSION", "MAX_LINE_BYTES", "PROBE_TIMEOUT_S",
           "NativeDataPlaneError", "NativeDataPlaneUnavailable", "NativeResponse", "FrameImage",
           "NativeDataPlaneClient", "encode_request", "decode_request", "decode_response",
           "next_request_id", "get_client", "probe"]
DEFAULT_PIPE_NAME = r"\\.\pipe\StarRailAutoChessNativeDataPlane"
PROTOCOL_VERSION = 1
MAX_LINE_BYTES = 32 * 1024 * 1024
PROBE_TIMEOUT_S = 0.5
REASON_PROTOCOL, REASON_UNAVAILABLE, REASON_TIMEOUT = "protocol", "unavailable", "timeout"
REASON_FUSED, REASON_IO_ERROR, REASON_INVALID_PARAMS = "fused", "io_error", "invalid_params"
_FUSED_ALLOWED_OPS = frozenset({"ping", "health", "emergency_stop", "reset_abort"})
_DRY_RUN_EXEMPT_OPS = _FUSED_ALLOWED_OPS
_POLL_INTERVAL_S = 0.004
_CONNECT_GRACE_S = 0.25  # the server holds one pipe instance at a time
_GENERIC_READ, _GENERIC_WRITE, _OPEN_EXISTING = 0x80000000, 0x40000000, 3
_PIPE_READMODE_BYTE = _PIPE_WAIT = 0x00000000
_ERROR_FILE_NOT_FOUND, _ERROR_ACCESS_DENIED, _ERROR_BROKEN_PIPE = 2, 5, 109
_ERROR_SEM_TIMEOUT, _ERROR_PIPE_BUSY, _ERROR_NO_DATA, _ERROR_PIPE_NOT_CONNECTED = 121, 231, 232, 233
_PIPE_UNAVAILABLE_CODES = frozenset({_ERROR_FILE_NOT_FOUND, _ERROR_ACCESS_DENIED, _ERROR_BROKEN_PIPE,
                                     _ERROR_SEM_TIMEOUT, _ERROR_PIPE_BUSY, _ERROR_NO_DATA,
                                     _ERROR_PIPE_NOT_CONNECTED})
class NativeDataPlaneError(Exception):
    """Protocol/execution error carrying the wire `reason` code."""
    def __init__(self, message: str = "", *, reason: str = REASON_PROTOCOL) -> None:
        super().__init__(message or reason)
        self.reason = str(reason or REASON_PROTOCOL)
    def __str__(self) -> str:
        return "[%s] %s" % (self.reason, super().__str__())
class NativeDataPlaneUnavailable(NativeDataPlaneError):
    """Plane unavailable: not running / not elevated / timeout / not Windows."""
    def __init__(self, message: str = "", *, reason: str = REASON_UNAVAILABLE) -> None:
        super().__init__(message, reason=reason)
@dataclass(frozen=True)
class NativeResponse:
    id: int = 0
    op: str = ""
    ok: bool = False
    result: Any = None
    reason: str = ""
    message: str = ""
    dry_run: bool = False
    fused: bool = False

_SHM_MAGIC = 0x4357_5348_4D46_524D
_SHM_HEADER_STRUCT = struct.Struct("<QQIIII")
_SHM_HEADER_BYTES = _SHM_HEADER_STRUCT.size  # 32 bytes
_SHM_CACHE_LOCK = threading.Lock()
_SHM_CACHE_MAX_SLOTS = 8       # 覆盖服务端 4 槽环形共享内存（含短暂代际切换）
_SHM_SLOTS: "OrderedDict[tuple, Any]" = OrderedDict()
_SHM_CACHE: Dict[str, Any] = {"name": "", "size": 0, "mm": None}
_SHM_TEAR_RETRIES = 2          # seqlock 撕裂时的本地重读次数（不含首次读取）
_SHM_TEAR_RETRY_SLEEP_S = 0.004


class _ShmTornFrame(Exception):
    """内部信号：seqlock 撕裂（写者正在更新帧），可安全重读。"""


def _invalidate_shm_cache(label: str = "") -> None:
    """关闭并清空全部共享内存映射缓存：映射损坏/几何不一致/IO 异常后必须彻底失效再重建。"""
    with _SHM_CACHE_LOCK:
        to_close = []
        seen_ids = set()
        for mm in _SHM_SLOTS.values():
            if mm is not None and id(mm) not in seen_ids:
                seen_ids.add(id(mm))
                to_close.append(mm)
        _SHM_SLOTS.clear()
        mm_cur = _SHM_CACHE.get("mm")
        if mm_cur is not None and id(mm_cur) not in seen_ids:
            to_close.append(mm_cur)
        _SHM_CACHE["mm"], _SHM_CACHE["name"], _SHM_CACHE["size"] = None, "", 0
    for mm in to_close:
        try:
            mm.close()
        except Exception as exc:
            logger.debug("关闭共享内存映射失败 (%s): %s", label, exc)


def _open_shm_cached(shm_name: str, shm_size: int) -> Any:
    """按 (shm_name, shm_size) LRU 复用多槽共享内存映射（适配服务端 4 槽环形写）；必须在 _SHM_CACHE_LOCK 内调用。"""
    key = (shm_name, int(shm_size))
    mm = _SHM_SLOTS.get(key)
    if mm is not None:
        _SHM_SLOTS.move_to_end(key)
        _SHM_CACHE["mm"], _SHM_CACHE["name"], _SHM_CACHE["size"] = mm, shm_name, int(shm_size)
        return mm
    mm = mmap.mmap(-1, int(shm_size), tagname=shm_name, access=mmap.ACCESS_READ)
    _SHM_SLOTS[key] = mm
    _SHM_CACHE["mm"], _SHM_CACHE["name"], _SHM_CACHE["size"] = mm, shm_name, int(shm_size)
    while len(_SHM_SLOTS) > _SHM_CACHE_MAX_SLOTS:
        _old_key, stale = _SHM_SLOTS.popitem(last=False)
        if stale is not None and stale is not mm:
            try:
                stale.close()
            except Exception as exc:
                logger.debug("淘汰旧共享内存槽位映射失败: %s", exc)
    return mm


def _decode_shm_frame(view: Any, *, expected_seq: int, byte_len: int,
                      expected_geometry: Optional[tuple] = None) -> bytes:
    """按 seqlock 协议解出一帧：撕裂抛 _ShmTornFrame，结构/IO 异常统一包装为 NativeDataPlaneError。"""
    try:
        magic, seq1, width, height, stride, blen = _SHM_HEADER_STRUCT.unpack_from(view, 0)
    except (struct.error, ValueError, OSError, TypeError) as exc:
        raise NativeDataPlaneError("共享内存帧头不可读: %s" % (exc,), reason=REASON_IO_ERROR) from exc
    if magic != _SHM_MAGIC:
        raise NativeDataPlaneError("共享内存帧头魔数不匹配")
    if (seq1 & 1) != 0 or seq1 != expected_seq:
        raise _ShmTornFrame("共享内存帧写入撕裂（seq=%s, expected=%s）" % (seq1, expected_seq))
    if blen != byte_len:
        raise NativeDataPlaneError("共享内存帧长度不匹配（header=%s, expect=%s）" % (blen, byte_len))
    if expected_geometry is not None and (width, height, stride) != tuple(expected_geometry):
        raise NativeDataPlaneError(
            "共享内存帧几何与协议元数据不一致（header=%dx%d/stride=%d, meta=%dx%d/stride=%d）"
            % (width, height, stride, *tuple(expected_geometry)))
    try:
        data = bytes(view[_SHM_HEADER_BYTES: _SHM_HEADER_BYTES + byte_len])
        seq2 = struct.unpack_from("<Q", view, 8)[0]
    except (struct.error, ValueError, OSError, TypeError) as exc:
        raise NativeDataPlaneError("共享内存帧读取失败: %s" % (exc,), reason=REASON_IO_ERROR) from exc
    if seq2 != seq1:
        raise _ShmTornFrame("共享内存帧写入撕裂（seq1=%s != seq2=%s）" % (seq1, seq2))
    return data


def _read_shm_frame_bytes(shm_name: str, shm_size: int, expected_seq: int, byte_len: int,
                          *, raw_buffer: Optional[bytes] = None,
                          expected_geometry: Optional[tuple] = None) -> bytes:
    """Read a tear-free BGRA frame from Windows shared memory (or an injected buffer in tests).

    撕裂（seqlock 竞争）属正常现象：先做至多 _SHM_TEAR_RETRIES 次短暂本地重读，仍撕裂才报错；
    mmap / struct 层的 OSError / ValueError / struct.error 一律先失效映射缓存，再包装成
    NativeDataPlaneError(reason=REASON_IO_ERROR)，严守「不漏异常」契约。
    """
    if byte_len <= 0 or shm_size < _SHM_HEADER_BYTES + byte_len:
        raise NativeDataPlaneError("共享内存帧尺寸非法")
    attempts = max(0, int(_SHM_TEAR_RETRIES)) + 1
    last_torn: Optional[_ShmTornFrame] = None

    if raw_buffer is not None:
        view = memoryview(raw_buffer)
        for attempt in range(attempts):
            if attempt:
                time.sleep(_SHM_TEAR_RETRY_SLEEP_S)
            try:
                return _decode_shm_frame(view, expected_seq=expected_seq, byte_len=byte_len,
                                         expected_geometry=expected_geometry)
            except _ShmTornFrame as exc:
                last_torn = exc
        raise NativeDataPlaneError(str(last_torn) if last_torn is not None else "共享内存帧写入撕裂")

    if sys.platform != "win32":
        raise NativeDataPlaneError("当前平台不支持 Windows 共享内存帧读取")
    for attempt in range(attempts):
        if attempt:
            time.sleep(_SHM_TEAR_RETRY_SLEEP_S)
        try:
            with _SHM_CACHE_LOCK:
                mm = _open_shm_cached(shm_name, shm_size)
                return _decode_shm_frame(mm, expected_seq=expected_seq, byte_len=byte_len,
                                         expected_geometry=expected_geometry)
        except _ShmTornFrame as exc:
            last_torn = exc
        except NativeDataPlaneError:
            _invalidate_shm_cache(shm_name)
            raise
        except (OSError, ValueError, struct.error) as exc:
            _invalidate_shm_cache(shm_name)
            raise NativeDataPlaneError("共享内存帧读取失败: %s" % (exc,), reason=REASON_IO_ERROR) from exc
    raise NativeDataPlaneError(str(last_torn) if last_torn is not None else "共享内存帧写入撕裂")

@dataclass(frozen=True)
class FrameImage:
    """One BGRA8 frame decoded from a capture_frame payload."""
    width: int
    height: int
    stride: int
    frame_id: int
    timestamp_ms: float
    bgra: bytes
    @classmethod
    def from_result(cls, result: Mapping[str, Any], *, _shm_test_buf: Optional[bytes] = None) -> "FrameImage":
        encoding = str(result.get("encoding") or "bgra8_base64")
        try:
            width, height = int(result.get("width") or 0), int(result.get("height") or 0)
            stride = int(result.get("stride") or (width * 4))
            frame_id = int(result.get("frame_id") or 0)
            timestamp_ms = float(result.get("timestamp_ms") or 0.0)
        except Exception as exc:
            raise NativeDataPlaneError("帧元数据非法: %s" % (exc,)) from exc
        if width <= 0 or height <= 0 or stride < width * 4:
            raise NativeDataPlaneError("帧尺寸非法")
        if encoding == "bgra8_shm":
            shm_name = str(result.get("shm_name") or "").strip()
            shm_size = int(result.get("shm_size") or 0)
            shm_seq = int(result.get("shm_seq") or 0)
            byte_len = int(result.get("byte_len") or (height * stride))
            if not shm_name:
                raise NativeDataPlaneError("共享内存帧缺少 shm_name")
            data = _read_shm_frame_bytes(shm_name, shm_size, shm_seq, byte_len,
                                         raw_buffer=_shm_test_buf,
                                         expected_geometry=(width, height, stride))
        elif encoding == "bgra8_base64":
            blob = result.get("bgra_b64")
            if not isinstance(blob, str) or not blob:
                raise NativeDataPlaneError("帧载荷缺少 bgra_b64")
            try:
                data = base64.b64decode(blob, validate=True)
            except Exception as exc:
                raise NativeDataPlaneError("帧载荷非法: %s" % (exc,)) from exc
        else:
            raise NativeDataPlaneError("未知的帧编码: %r" % (encoding,))
        if len(data) < height * stride:
            raise NativeDataPlaneError("帧缓冲区长度不匹配")
        return cls(width, height, stride, frame_id, timestamp_ms, data)
    def to_rgb(self) -> bytes:
        """Compact RGB bytes (alpha dropped, stride padding handled)."""
        width, height, stride, bgra = self.width, self.height, self.stride, self.bgra
        row_bytes, out = width * 4, bytearray(width * height * 3)
        for y in range(height):
            row, offset = bgra[y * stride:y * stride + row_bytes], y * width * 3
            out[offset:offset + width * 3:3] = row[2::4]
            out[offset + 1:offset + width * 3:3] = row[1::4]
            out[offset + 2:offset + width * 3:3] = row[0::4]
        return bytes(out)
_REQUEST_ID_LOCK = threading.Lock()
_REQUEST_ID_COUNTER = itertools.count(1)
def next_request_id() -> int:
    """Thread-safe, strictly increasing request id."""
    with _REQUEST_ID_LOCK: return next(_REQUEST_ID_COUNTER)
def _as_int(value: Any, default: int = 0) -> int:
    try: return int(value)
    except (TypeError, ValueError): return default
def encode_request(op: str, params: Optional[Mapping[str, Any]] = None,
                   request_id: Optional[int] = None) -> bytes:
    """Encodes one request frame including the trailing newline."""
    name = str(op or "").strip()
    if not name: raise NativeDataPlaneError("请求帧缺少非空 op")
    body = {"id": next_request_id() if request_id is None else max(0, _as_int(request_id)),
            "op": name, "v": PROTOCOL_VERSION, "params": dict(params or {})}
    try:
        text = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise NativeDataPlaneError("请求参数无法序列化为 JSON: %s" % (exc,),
                                   reason=REASON_INVALID_PARAMS) from exc
    return (text + "\n").encode("utf-8")
def _loads_frame(line: Any) -> Dict[str, Any]:
    if isinstance(line, (bytes, bytearray, memoryview)):
        try:
            text = bytes(line).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise NativeDataPlaneError("协议帧不是合法 UTF-8: %s" % (exc,)) from exc
    else:
        text = str(line or "")
    text = text.strip()
    if not text: raise NativeDataPlaneError("空协议帧")
    if len(text) > MAX_LINE_BYTES: raise NativeDataPlaneError("协议帧超长")
    try:
        payload = json.loads(text)
    except ValueError as exc:
        raise NativeDataPlaneError("协议帧不是合法 JSON: %s" % (exc,)) from exc
    if not isinstance(payload, dict): raise NativeDataPlaneError("协议帧根节点不是对象")
    return payload
def decode_request(line: Any) -> Dict[str, Any]:
    """Parses and validates one request frame."""
    payload, raw_op = _loads_frame(line), None
    raw_op = payload.get("op")
    if not isinstance(raw_op, str) or not raw_op.strip():
        raise NativeDataPlaneError("请求帧缺少 op 字段")
    version = _as_int(payload.get("v", PROTOCOL_VERSION), PROTOCOL_VERSION)
    if version != PROTOCOL_VERSION:
        raise NativeDataPlaneError("协议版本不匹配: got %d, want %d" % (version, PROTOCOL_VERSION))
    params = payload.get("params")
    return {"id": max(0, _as_int(payload.get("id"), 0)), "op": raw_op.strip(), "v": version,
            "params": params if isinstance(params, dict) else {}}
def decode_response(line: Any) -> NativeResponse:
    """Parses one response frame (missing fields fall back like serde defaults)."""
    payload = _loads_frame(line)
    return NativeResponse(id=max(0, _as_int(payload.get("id"), 0)), op=str(payload.get("op") or ""),
                          ok=bool(payload.get("ok")), result=payload.get("result"),
                          reason=str(payload.get("reason") or ""),
                          message=str(payload.get("message") or ""),
                          dry_run=bool(payload.get("dry_run")), fused=bool(payload.get("fused")))
_KERNEL32_LOCK, _KERNEL32, _KERNEL32_READY = threading.Lock(), None, False
# (name, restype, argtypes) with 64-bit-safe HANDLE declarations.
_K32_PROTOTYPES = (
    ("CreateFileW", "HANDLE", ["LPCWSTR", "DWORD", "DWORD", "LPVOID", "DWORD", "DWORD", "HANDLE"]),
    ("WaitNamedPipeW", "BOOL", ["LPCWSTR", "DWORD"]),
    ("SetNamedPipeHandleState", "BOOL", ["HANDLE", "PDWORD", "PDWORD", "PDWORD"]),
    ("WriteFile", "BOOL", ["HANDLE", "LPVOID", "DWORD", "PDWORD", "LPVOID"]),
    ("ReadFile", "BOOL", ["HANDLE", "PCCHAR", "DWORD", "PDWORD", "LPVOID"]),
    ("PeekNamedPipe", "BOOL", ["HANDLE", "PCCHAR", "DWORD", "PDWORD", "PDWORD", "PDWORD"]),
    ("CloseHandle", "BOOL", ["HANDLE"]),
)
def _declare_kernel32(lib: Any) -> None:
    types = {"LPCWSTR": _wt.LPCWSTR, "DWORD": _wt.DWORD, "LPVOID": _wt.LPVOID, "HANDLE": _wt.HANDLE,
             "BOOL": _wt.BOOL, "PDWORD": ctypes.POINTER(_wt.DWORD),
             "PCCHAR": ctypes.POINTER(ctypes.c_char)}
    for name, restype, argtypes in _K32_PROTOTYPES:
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = types[restype], [types[a] for a in argtypes]
def _kernel32() -> Any:
    global _KERNEL32, _KERNEL32_READY
    if sys.platform != "win32" or _wt is None:
        return None
    with _KERNEL32_LOCK:
        if not _KERNEL32_READY:
            _KERNEL32_READY = True
            try:
                lib = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
                _declare_kernel32(lib)
            except Exception as exc:  # pragma: no cover
                logger.debug("加载 kernel32 失败: %s", exc)
                lib = None
            _KERNEL32 = lib
        return _KERNEL32
def _win32_failure(api: str, code: int) -> NativeDataPlaneError:
    message = "Win32 %s 失败（错误码 %d）" % (api, code)
    if code in _PIPE_UNAVAILABLE_CODES:
        return NativeDataPlaneUnavailable(message, reason=REASON_UNAVAILABLE)
    return NativeDataPlaneError(message, reason=REASON_IO_ERROR)
class _Win32PipeTransport:
    """Connect, write one frame, read one line, close. One handle per exchange."""
    def __init__(self, pipe_name: str = DEFAULT_PIPE_NAME, timeout_s: float = 2.5) -> None:
        self.pipe_name = str(pipe_name or DEFAULT_PIPE_NAME)
        self.timeout_s = max(0.05, float(timeout_s))
    def exchange(self, payload: bytes) -> bytes:
        kernel32 = _kernel32()
        if kernel32 is None: raise NativeDataPlaneUnavailable("当前平台不提供 Windows 命名管道")
        if not payload: raise NativeDataPlaneError("请求帧不能为空")
        handle = self._connect(kernel32)
        try:
            mode = _wt.DWORD(_PIPE_READMODE_BYTE | _PIPE_WAIT)
            kernel32.SetNamedPipeHandleState(handle, ctypes.byref(mode), None, None)
            total, offset = len(payload), 0
            buffer = ctypes.create_string_buffer(payload, total)
            base_addr = ctypes.addressof(buffer)
            while offset < total:
                written = _wt.DWORD(0)
                if not kernel32.WriteFile(handle, ctypes.c_void_p(base_addr + offset), total - offset, ctypes.byref(written), None):
                    raise _win32_failure("WriteFile", ctypes.get_last_error())
                if written.value == 0:
                    raise NativeDataPlaneError("Win32 WriteFile 写入 0 字节，管道已断开", reason=REASON_IO_ERROR)
                offset += int(written.value)
            return self._read_line(kernel32, handle)
        finally:
            kernel32.CloseHandle(handle)
    def _connect(self, kernel32: Any) -> Any:
        deadline = time.monotonic() + min(self.timeout_s, _CONNECT_GRACE_S)
        timeout_ms, invalid_handle = max(1, int(round(self.timeout_s * 1000.0))), ctypes.c_void_p(-1).value
        while True:
            kernel32.WaitNamedPipeW(self.pipe_name, timeout_ms)
            handle = kernel32.CreateFileW(self.pipe_name, _GENERIC_READ | _GENERIC_WRITE, 0, None,
                                         _OPEN_EXISTING, 0, None)
            if handle and int(handle) != invalid_handle:
                return handle
            code = ctypes.get_last_error()
            if code not in (_ERROR_FILE_NOT_FOUND, _ERROR_PIPE_BUSY) or time.monotonic() >= deadline:
                raise _win32_failure("CreateFileW", code)
            time.sleep(_POLL_INTERVAL_S)
    def _read_line(self, kernel32: Any, handle: Any) -> bytes:
        """Deadline-bounded whole-line read via PeekNamedPipe polling."""
        deadline, received = time.monotonic() + self.timeout_s, bytearray()
        while True:
            if b"\n" in received:
                return bytes(received)
            if time.monotonic() >= deadline:
                raise TimeoutError("等待命名管道响应超时（%.2fs）" % (self.timeout_s,))
            available = _wt.DWORD(0)
            if not kernel32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(available), None):
                raise _win32_failure("PeekNamedPipe", ctypes.get_last_error())
            if not available.value:
                time.sleep(_POLL_INTERVAL_S)
                continue
            chunk, read = ctypes.create_string_buffer(available.value), _wt.DWORD(0)
            if not kernel32.ReadFile(handle, chunk, available.value, ctypes.byref(read), None):
                raise _win32_failure("ReadFile", ctypes.get_last_error())
            if read.value == 0:
                raise NativeDataPlaneUnavailable("命名管道连接已被对端关闭")
            received.extend(chunk.raw[: read.value])
            if len(received) > MAX_LINE_BYTES:
                raise NativeDataPlaneError("响应帧超长")
def _make_default_transport(pipe_name: str, timeout_s: float) -> _Win32PipeTransport:
    return _Win32PipeTransport(pipe_name, timeout_s)
def _as_dict(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}
def _finite_float(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise NativeDataPlaneError("参数 %s 必须是数字: %r" % (field, value),
                                   reason=REASON_INVALID_PARAMS) from exc
    if number != number or number in (float("inf"), float("-inf")):
        raise NativeDataPlaneError("参数 %s 必须是有限数字: %r" % (field, value),
                                   reason=REASON_INVALID_PARAMS)
    return number
class NativeDataPlaneClient:
    """Thread-safe client mirroring the server FUSED / dry_run state machine."""
    def __init__(self, pipe_name: str = DEFAULT_PIPE_NAME, timeout_s: float = 2.5,
                 transport: Optional[Any] = None) -> None:
        self.pipe_name = str(pipe_name or DEFAULT_PIPE_NAME)
        self.timeout_s = max(0.05, float(timeout_s))
        self.server_dry_run, self._fused, self._dry_run_latch = False, False, False
        self._lock, self._transport_factory = threading.RLock(), None
        if transport is None:
            self._transport_factory = _make_default_transport
            self._transport = _make_default_transport(self.pipe_name, self.timeout_s)
        else:
            self._transport = transport
    @property
    def dry_run(self) -> bool: return bool(self._dry_run_latch or self.server_dry_run)
    @property
    def fused(self) -> bool: return bool(self._fused)
    def tighten_dry_run(self, desired: bool) -> bool:
        """Only False -> True is accepted; a relax request is ignored (returns False)."""
        with self._lock:
            if not desired:
                if self._dry_run_latch:
                    logger.warning("dry_run 只能单调收紧，忽略本地放宽请求")
                return False
            self._dry_run_latch = True
            return True
    def is_available(self) -> bool:
        """Cheap ping probe; swallows everything and returns False."""
        try:
            probe_client = NativeDataPlaneClient(
                self.pipe_name, min(self.timeout_s, PROBE_TIMEOUT_S),
                transport=None if self._transport_factory is not None else self._transport)
            probe_client.ping()
            return True
        except Exception as exc:
            logger.debug("原生数据面探活失败 (%s): %s", self.pipe_name, exc)
            return False
    def _guard_fused(self, op: str) -> None:
        if self._fused and op not in _FUSED_ALLOWED_OPS:
            raise NativeDataPlaneError(
                "急停已锁存（FUSED），本地拒绝操作 %r；需先 reset_abort" % (op,), reason=REASON_FUSED)
    def _exchange(self, payload: bytes) -> bytes:
        try:
            return self._transport.exchange(payload)
        except NativeDataPlaneError:
            raise
        except TimeoutError as exc:
            raise NativeDataPlaneUnavailable("原生数据面响应超时: %s" % (exc,),
                                             reason=REASON_TIMEOUT) from exc
        except OSError as exc:
            timed_out = exc.errno == errno.ETIMEDOUT or "timed out" in str(exc).lower()
            raise NativeDataPlaneUnavailable("原生数据面传输失败: %s" % (exc,),
                                             reason=REASON_TIMEOUT if timed_out else REASON_UNAVAILABLE) from exc
        except Exception as exc:  # pragma: no cover
            raise NativeDataPlaneError("原生数据面传输异常: %s" % (exc,), reason=REASON_IO_ERROR) from exc
    def call(self, op: str, params: Optional[Mapping[str, Any]] = None) -> Any:
        """Sends one op and returns its result; raises NativeDataPlaneError on failure."""
        name = str(op or "").strip().lower()
        if not name: raise NativeDataPlaneError("操作名不能为空")
        with self._lock:
            self._guard_fused(name)
            merged: Dict[str, Any] = dict(params or {})
            if self.dry_run and name not in _DRY_RUN_EXEMPT_OPS:
                merged.setdefault("dry_run", True)
            request_id = next_request_id()
            response = decode_response(self._exchange(encode_request(name, merged, request_id=request_id)))
            if response.id and response.id != request_id:
                logger.debug("响应 id 与请求不匹配（%s != %s）", response.id, request_id)
            self.server_dry_run = bool(response.dry_run)
            if response.fused:
                self._fused = True
            if not response.ok:
                reason = response.reason or "op_failed"
                if reason == REASON_FUSED:
                    self._fused = True
                raise NativeDataPlaneError(response.message or reason, reason=reason)
            if name == "emergency_stop":
                self._fused = True
            elif name == "reset_abort":
                self._fused = bool(response.fused)
                if not response.fused and bool(merged.get("relax_dry_run")):
                    self._dry_run_latch = False
            return response.result
    def ping(self) -> Dict[str, Any]: return _as_dict(self.call("ping"))
    def health(self) -> Dict[str, Any]: return _as_dict(self.call("health"))
    def window_info(self) -> Dict[str, Any]: return _as_dict(self.call("window_info"))
    def capture_frame(self, *, prefer_shm: Optional[bool] = None) -> FrameImage:
        use_shm = (sys.platform == "win32") if prefer_shm is None else bool(prefer_shm)
        if use_shm:
            try:
                return FrameImage.from_result(_as_dict(self.call("capture_frame", {"prefer_shm": True})))
            except (NativeDataPlaneError, OSError, ValueError) as exc:
                # FUSED 急停必须原样上抛（调用方据此熔断停机），其余映射/协议故障静默回退 Base64 管道
                if getattr(exc, "reason", None) == REASON_FUSED:
                    raise
                logger.debug("共享内存取帧失败，回退 Base64 管道: %s", exc)
        return FrameImage.from_result(_as_dict(self.call("capture_frame")))
    def mouse_click(self, x: float, y: float, normalized: bool = False) -> Dict[str, Any]:
        return _as_dict(self.call("mouse_click", {"x": _finite_float(x, "x"),
                                                    "y": _finite_float(y, "y"),
                                                    "normalized": bool(normalized)}))
    def mouse_drag(self, x1: float, y1: float, x2: float, y2: float) -> Dict[str, Any]:
        return _as_dict(self.call("mouse_drag", {"x1_x": _finite_float(x1, "x1"),
                                                  "x1_y": _finite_float(y1, "y1"),
                                                  "x2_x": _finite_float(x2, "x2"),
                                                  "x2_y": _finite_float(y2, "y2")}))
    def vision_infer(self, model_path: str) -> Dict[str, Any]:
        path = str(model_path or "").strip()
        if not path:
            raise NativeDataPlaneError("vision_infer 需要 model_path", reason=REASON_INVALID_PARAMS)
        return _as_dict(self.call("vision_infer", {"model_path": path}))
    def emergency_stop(self) -> Dict[str, Any]:
        result = _as_dict(self.call("emergency_stop"))
        self._fused = True
        return result
    def reset_abort(self, relax: bool = False) -> Dict[str, Any]:
        result = _as_dict(self.call("reset_abort", {"relax_dry_run": bool(relax)}))
        if not result.get("fused", False):
            self._fused = False
            if relax:
                self._dry_run_latch = False
        return result
def get_client(pipe_name: str = DEFAULT_PIPE_NAME,
               timeout_s: float = 2.5) -> Optional[NativeDataPlaneClient]:
    """Returns a live client, or None when the plane is absent (never raises)."""
    try:
        client = NativeDataPlaneClient(pipe_name, timeout_s=timeout_s)
        if client.is_available():
            return client
    except Exception as exc:  # pragma: no cover
        logger.debug("创建原生数据面客户端失败 (%s): %s", pipe_name, exc)
    logger.debug("原生数据面不可用，回退本地采集/输入: %s", pipe_name)
    return None
def probe(pipe_name: str = DEFAULT_PIPE_NAME,
          timeout_s: float = PROBE_TIMEOUT_S) -> Optional[Dict[str, Any]]:
    """Short-timeout health snapshot, or None when unavailable (never raises)."""
    try:
        return NativeDataPlaneClient(pipe_name, timeout_s=timeout_s).health()
    except Exception as exc:
        logger.debug("原生数据面探活失败 (%s): %s", pipe_name, exc)
        return None
