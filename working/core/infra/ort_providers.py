# -*- coding: utf-8 -*-
"""
core/infra/ort_providers.py - 通用跨平台 ONNX Runtime 执行后端自动路由器

优先级（零硬编码特定厂商，面向公开发布）：
- device="auto" / "gpu" / "cuda":
  1. CUDAExecutionProvider（仅在 CUDA 运行库真实可加载时启用，避免缺 DLL 刷屏）
  2. DmlExecutionProvider（Windows DirectX 12，Intel 核显 / AMD / NVIDIA 通吃，零 CUDA 依赖）
  3. OpenVINOExecutionProvider（x86 CPU/核显 2~4x 加速）
  4. CPUExecutionProvider（多核 SIMD 兜底）
- device="cpu":
  1. OpenVINOExecutionProvider（如已安装）
  2. CPUExecutionProvider
- device="dml" / "directml":
  1. DmlExecutionProvider -> CPUExecutionProvider
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any, List, Optional, Sequence, Tuple

logger = logging.getLogger("OrtProviders")

_PROBE_LOCK = threading.Lock()
_CUDA_ORT_USABLE: Optional[bool] = None


def _probe_cuda_dlls() -> bool:
    if os.name != "nt":
        return True
    import ctypes
    try:
        import onnxruntime as ort
        ort_ver = tuple(int(x) for x in ort.__version__.split(".")[:2] if x.isdigit())
    except Exception:
        ort_ver = (1, 24)
    # ORT >= 1.24 (含 1.30) CUDA 13 构建依赖 cublasLt64_13.dll；旧版 CUDA 12 依赖 cublasLt64_12.dll
    dll_candidates = ("cublasLt64_13.dll",) if ort_ver >= (1, 24) else ("cublasLt64_12.dll", "cublasLt64_11.dll")
    for dll in dll_candidates:
        try:
            ctypes.WinDLL(dll)
            return True
        except OSError:
            continue
    return False


def _is_cuda_ort_usable(available_providers: Optional[Sequence[str]] = None) -> bool:
    """一次性安全探测 CUDAExecutionProvider 是否真实可用（防止缺 cublasLt64_xx.dll 时每次建会话报错）。"""
    if available_providers is not None:
        if "CUDAExecutionProvider" not in set(available_providers):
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

            if "CUDAExecutionProvider" not in ort.get_available_providers():
                _CUDA_ORT_USABLE = False
                return False
            if not _probe_cuda_dlls():
                _CUDA_ORT_USABLE = False
                return False
            _CUDA_ORT_USABLE = True
            return True
        except Exception:
            _CUDA_ORT_USABLE = False
            return False


is_cuda_ort_usable = _is_cuda_ort_usable


def get_optimal_cpu_threads(requested: Optional[int] = None) -> int:
    """为 ONNX Runtime CPU 推理选取高吞吐线程数（避开超线程过度争抢，默认 4~8 核）。"""
    if requested is not None and int(requested) > 0:
        return max(1, min(16, int(requested)))
    cores = os.cpu_count() or 4
    return max(4, min(8, cores // 2 if cores >= 8 else cores))


def select_ort_providers(
    device: str = "auto",
    *,
    use_cuda: Optional[bool] = None,
    available_providers: Optional[Sequence[str]] = None,
) -> List[Any]:
    """根据目标设备与本机已安装后端，返回最优且确保不报错的 ORT ExecutionProvider 列表。"""
    if available_providers is not None:
        avail = set(available_providers)
    else:
        try:
            import onnxruntime as ort

            avail = set(ort.get_available_providers())
        except Exception:
            return ["CPUExecutionProvider"]

    dev = str(device or "auto").strip().lower()
    if use_cuda is False and (dev.startswith("cuda") or dev in ("", "auto", "gpu")):
        dev = "cpu"
    elif use_cuda is True and dev in ("", "cpu"):
        dev = "cuda"

    providers: List[Any] = []

    if dev in ("dml", "directml"):
        if "DmlExecutionProvider" in avail:
            providers.append("DmlExecutionProvider")
        providers.append("CPUExecutionProvider")
        return providers

    if dev == "cpu":
        if "OpenVINOExecutionProvider" in avail:
            providers.append("OpenVINOExecutionProvider")
        providers.append("CPUExecutionProvider")
        return providers

    if dev == "openvino":
        if "OpenVINOExecutionProvider" in avail:
            providers.append("OpenVINOExecutionProvider")
        providers.append("CPUExecutionProvider")
        return providers

    # auto / gpu / cuda / cuda:0
    if (
        (dev.startswith("cuda") or dev in ("auto", "gpu"))
        and "CUDAExecutionProvider" in avail
        and _is_cuda_ort_usable(available_providers=available_providers)
    ):
        providers.append("CUDAExecutionProvider")
    if "DmlExecutionProvider" in avail:
        providers.append("DmlExecutionProvider")
    if "OpenVINOExecutionProvider" in avail:
        providers.append("OpenVINOExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def create_ort_session(
    model_path: str,
    *,
    device: str = "auto",
    cpu_threads: Optional[int] = None,
) -> Tuple[Any, str]:
    """创建配置好图优化、线程数与通用后端的 ONNX Runtime InferenceSession，返回 (session, active_provider)。"""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = get_optimal_cpu_threads(cpu_threads)
    so.inter_op_num_threads = 1
    providers = select_ort_providers(device)
    if any((p == "DmlExecutionProvider" or (isinstance(p, tuple) and p[0] == "DmlExecutionProvider")) for p in providers):
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
    active = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
    return sess, active


__all__ = [
    "create_ort_session",
    "get_optimal_cpu_threads",
    "is_cuda_ort_usable",
    "select_ort_providers",
]
