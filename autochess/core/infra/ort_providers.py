# -*- coding: utf-8 -*-
"""core/infra/ort_providers.py - 通用跨平台 ONNX Runtime 执行后端自动路由器

优先级：CUDA（仅运行库真实可加载时）> DirectML > OpenVINO > CPU；每次降级按 (device, decision) 去重记日志。
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Dict, Any, List, Optional, Sequence, Tuple

logger = logging.getLogger("OrtProviders")

_PROBE_LOCK = threading.Lock()
_CUDA_ORT_USABLE: Optional[bool] = None
_CUDA_DLL_DIRS_REGISTERED: bool = False
_CUDA_DLL_HANDLES: List[Any] = []
_DECISION_LOG_LOCK = threading.Lock()
_LOGGED_DECISIONS: set = set()
_CUDA_PROVIDER = "CUDAExecutionProvider"
_DML_PROVIDER = "DmlExecutionProvider"
_OPENVINO_PROVIDER = "OpenVINOExecutionProvider"
_CPU_PROVIDER = "CPUExecutionProvider"
_GPU_PROVIDERS = frozenset({_CUDA_PROVIDER, _DML_PROVIDER})


def _register_bundled_cuda_dll_dirs() -> None:
    """通用 Windows CUDA/cuDNN 运行库发现：自动将当前 Python 环境内的 torch/lib、nvidia/*/bin 与 CUDA_PATH/bin 加入 DLL 搜索路径（零硬编码路径）。"""
    global _CUDA_DLL_DIRS_REGISTERED
    if _CUDA_DLL_DIRS_REGISTERED or os.name != "nt":
        return
    _CUDA_DLL_DIRS_REGISTERED = True
    try:
        import site
        from pathlib import Path

        cand_dirs: List[Path] = []
        seen: set = set()

        def _add_dir(p: Path) -> None:
            try:
                rp = p.resolve()
            except Exception:
                rp = p
            key = str(rp).lower()
            if key in seen or not rp.is_dir():
                return
            seen.add(key)
            cand_dirs.append(rp)

        sp_roots: List[Path] = []
        try:
            for sp in site.getsitepackages():
                sp_roots.append(Path(sp))
        except Exception:
            pass
        try:
            usp = site.getusersitepackages()
            if usp:
                sp_roots.append(Path(usp))
        except Exception:
            pass
        for root in sp_roots:
            if not root.is_dir():
                continue
            _add_dir(root / "torch" / "lib")
            nv_root = root / "nvidia"
            if nv_root.is_dir():
                for sub in sorted(nv_root.iterdir()):
                    if sub.is_dir():
                        _add_dir(sub / "bin")
                        _add_dir(sub / "lib")
        for env_key in ("CUDA_PATH", "CUDA_HOME", "CUDNN_PATH"):
            val = str(os.environ.get(env_key, "") or "").strip()
            if val:
                base = Path(val)
                _add_dir(base / "bin")
                _add_dir(base / "bin" / "x64")
        cur_path = os.environ.get("PATH", "")
        cur_parts = {p.strip().lower() for p in cur_path.split(os.pathsep) if p.strip()}
        prepend: List[str] = []
        add_dll_dir = getattr(os, "add_dll_directory", None)
        for d in cand_dirs:
            ds = str(d)
            if callable(add_dll_dir):
                try:
                    _CUDA_DLL_HANDLES.append(add_dll_dir(ds))
                except OSError:
                    pass
            if ds.lower() not in cur_parts:
                prepend.append(ds)
                cur_parts.add(ds.lower())
        if prepend:
            os.environ["PATH"] = os.pathsep.join(prepend) + (os.pathsep + cur_path if cur_path else "")
    except Exception:
        pass


def _provider_name(provider: Any) -> str:
    """统一解包 ORT provider 条目（str 或 (name, options) 元组）为名称。"""
    if isinstance(provider, tuple) and provider:
        return str(provider[0])
    return str(provider)


class _ProviderEntry(tuple):
    """ORT provider 条目 (name, options)，仅用于显式 CUDA 设备号；与纯名称字符串比较相等。"""

    __slots__ = ()

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, str):
            return bool(self[0] == other)
        return tuple.__eq__(self, other)

    def __ne__(self, other: Any) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __hash__(self) -> int:
        return hash(self[0])


def _log_decision(device: Any, decision: str, message: str, *, level: int = logging.INFO) -> None:
    """按 (device, decision) 去重记录后端决策/降级原因，避免重复刷屏。"""
    key = (str(device or "auto").strip().lower(), str(decision))
    with _DECISION_LOG_LOCK:
        if key in _LOGGED_DECISIONS:
            return
        _LOGGED_DECISIONS.add(key)
    try:
        logger.log(level, message)
    except Exception:
        pass


def _probe_cuda_dlls() -> bool:
    if os.name != "nt":
        return True
    _register_bundled_cuda_dll_dirs()
    import ctypes
    try:
        import onnxruntime as ort
        ort_ver = tuple(int(x) for x in ort.__version__.split(".")[:2] if x.isdigit())
    except Exception:
        ort_ver = (1, 24)
    # ORT >= 1.24 (CUDA 13 构建) 依赖 cublasLt64_13.dll；旧版依赖 12/11
    dll_candidates = ("cublasLt64_13.dll",) if ort_ver >= (1, 24) else ("cublasLt64_12.dll", "cublasLt64_11.dll")
    for dll in dll_candidates:
        try:
            ctypes.WinDLL(dll)
            return True
        except OSError:
            continue
    return False


def _is_cuda_ort_usable(available_providers: Optional[Sequence[str]] = None) -> bool:
    """一次性安全探测 CUDAExecutionProvider 是否真实可用（缺 DLL 时不报错）。"""
    if available_providers is not None:
        if _CUDA_PROVIDER not in set(available_providers):
            return False
        try:
            return _probe_cuda_dlls()
        except Exception:
            return False
    global _CUDA_ORT_USABLE
    with _PROBE_LOCK:
        if _CUDA_ORT_USABLE is not None:
            return _CUDA_ORT_USABLE
        try:
            import onnxruntime as ort
            usable = _CUDA_PROVIDER in ort.get_available_providers() and _probe_cuda_dlls()
        except Exception:
            usable = False
        _CUDA_ORT_USABLE = usable
        return usable


is_cuda_ort_usable = _is_cuda_ort_usable


def get_optimal_cpu_threads(requested: Optional[int] = None) -> int:
    """为 CPU 推理选取高吞吐线程数（避开超线程争抢，默认 4~8 核）。"""
    if requested is not None and int(requested) > 0:
        return max(1, min(16, int(requested)))
    cores = os.cpu_count() or 4
    return max(4, min(8, cores // 2 if cores >= 8 else cores))


def _resolve_cuda_device_id(dev: str) -> Optional[int]:
    """解析 "cuda:N"（N>0）的显式设备号；cuda / cuda:0 返回 None 以保持纯字符串 provider。"""
    if not dev.startswith("cuda"):
        return None
    parts = dev.split(":", 1)
    if len(parts) != 2:
        return None
    try:
        device_id = int(parts[1])
    except (TypeError, ValueError):
        return None
    return device_id if device_id > 0 else None


def _clamp_chosen_device(device: Any, use_cuda: Optional[bool]) -> str:
    """把 use_cuda 覆盖语义合并进 device 字符串。"""
    dev = str(device or "auto").strip().lower()
    if use_cuda is False and (dev.startswith("cuda") or dev in ("", "auto", "gpu")):
        return "cpu"
    if use_cuda is True and dev in ("", "cpu"):
        return "cuda"
    return dev


def select_ort_providers(
    device: str = "auto", *, use_cuda: Optional[bool] = None, available_providers: Optional[Sequence[str]] = None
) -> List[Any]:
    """根据目标设备与本机后端返回最优且不报错的 ORT ExecutionProvider 列表。"""
    if available_providers is not None:
        avail = set(available_providers)
    else:
        try:
            import onnxruntime as ort
            avail = set(ort.get_available_providers())
        except Exception:
            _log_decision(device, "ort_import_failed", "onnxruntime 不可用 -> falling back to CPUExecutionProvider", level=logging.DEBUG)
            return [_CPU_PROVIDER]
    dev = _clamp_chosen_device(device, use_cuda)
    providers: List[Any] = []
    if dev in ("dml", "directml"):
        if _DML_PROVIDER in avail:
            providers.append(_DML_PROVIDER)
            _log_decision(device, "dml", f"device={dev}: DML selected (DmlExecutionProvider)")
        else:
            _log_decision(device, "dml_unavailable", f"device={dev}: DmlExecutionProvider not in ORT providers -> falling back to CPUExecutionProvider")
        providers.append(_CPU_PROVIDER)
        return providers
    if dev in ("cpu", "openvino"):
        if _OPENVINO_PROVIDER in avail:
            providers.append(_OPENVINO_PROVIDER)
            _log_decision(device, "openvino", f"device={dev}: OpenVINO selected (OpenVINOExecutionProvider)")
        else:
            _log_decision(device, "cpu", f"device={dev}: OpenVINOExecutionProvider not in ORT providers -> falling back to CPUExecutionProvider")
        providers.append(_CPU_PROVIDER)
        return providers
    cuda_requested = dev.startswith("cuda") or dev in ("auto", "gpu")
    cuda_available = _CUDA_PROVIDER in avail
    cuda_usable = cuda_available and _is_cuda_ort_usable(available_providers=available_providers)
    if cuda_requested and cuda_usable:
        device_id = _resolve_cuda_device_id(dev)
        cuda_opts: Dict[str, Any] = {
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
        }
        if device_id is not None:
            cuda_opts["device_id"] = int(device_id)
            providers.append(_ProviderEntry((_CUDA_PROVIDER, cuda_opts)))
            _log_decision(device, "cuda", f"device={dev}: CUDA selected (CUDAExecutionProvider, device_id={device_id})")
        else:
            providers.append(_ProviderEntry((_CUDA_PROVIDER, cuda_opts)))
            _log_decision(device, "cuda", f"device={dev}: CUDA selected (CUDAExecutionProvider)")
    if _DML_PROVIDER in avail:
        providers.append(_DML_PROVIDER)
        if _provider_name(providers[0]) != _CUDA_PROVIDER:
            _log_decision(device, "dml", f"device={dev}: DML selected (DmlExecutionProvider)")
    if _OPENVINO_PROVIDER in avail:
        providers.append(_OPENVINO_PROVIDER)
        if _provider_name(providers[0]) not in (_CUDA_PROVIDER, _DML_PROVIDER):
            _log_decision(device, "openvino", f"device={dev}: OpenVINO selected (OpenVINOExecutionProvider)")
    providers.append(_CPU_PROVIDER)
    if cuda_requested and not cuda_usable:
        reason = "not in ORT providers" if not cuda_available else "CUDA runtime DLLs missing"
        _log_decision(device, "cuda_downgrade", f"device={dev}: CUDAExecutionProvider requested but {reason} -> falling back to {_provider_name(providers[0])}")
    if _provider_name(providers[0]) == _CPU_PROVIDER:
        _log_decision(device, "cpu", f"device={dev}: falling back to CPUExecutionProvider")
    return providers


def _resolve_intra_op_threads(explicit: Optional[int], primary_provider: str) -> int:
    """显式请求优先；否则 CPU 后端取多核吞吐值，GPU 后端取小值（<=4）避免线程争抢。"""
    if explicit is not None:
        try:
            requested = int(explicit)
        except (TypeError, ValueError):
            requested = 0
        if requested > 0:
            return max(1, min(16, requested))
    cores = int(os.cpu_count() or 4)
    base = max(1, min(16, min(int(get_optimal_cpu_threads(None)), cores)))
    if primary_provider in _GPU_PROVIDERS:
        return max(1, min(4, base))
    return base


def create_ort_session(model_path: str, *, device: str = "auto", cpu_threads: Optional[int] = None) -> Tuple[Any, str]:
    """创建配置好图优化、线程数与通用后端的 InferenceSession，返回 (session, active_provider)。"""
    import onnxruntime as ort

    providers = select_ort_providers(device)
    primary = _provider_name(providers[0]) if providers else _CPU_PROVIDER
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = _resolve_intra_op_threads(cpu_threads, primary)
    so.inter_op_num_threads = 1
    if primary == _DML_PROVIDER:
        # DML EP 限制：仅最终生效后端为 DML 时关闭内存复用并切顺序执行（保留 CUDA 首选机器的吞吐）
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        _log_decision(
            device,
            "session_opts_dml",
            f"device={device}: DML final provider -> mem_pattern=off, execution_mode=sequential, intra_op={so.intra_op_num_threads}",
        )
    else:
        _log_decision(device, "session_opts", f"device={device}: provider={primary}, intra_op={so.intra_op_num_threads}, inter_op=1")
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
    active = sess.get_providers()[0] if sess.get_providers() else _CPU_PROVIDER
    return sess, active


__all__ = ["create_ort_session", "get_optimal_cpu_threads", "is_cuda_ort_usable", "select_ort_providers"]