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
from typing import Any, List, Optional, Tuple

logger = logging.getLogger("OrtProviders")

_PROBE_LOCK = threading.Lock()
_CUDA_ORT_USABLE: Optional[bool] = None


def _is_cuda_ort_usable() -> bool:
    """一次性安全探测 CUDAExecutionProvider 是否真实可用（防止缺 cublasLt64_xx.dll 时每次建会话报错）。"""
    global _CUDA_ORT_USABLE
    with _PROBE_LOCK:
        if _CUDA_ORT_USABLE is not None:
            return _CUDA_ORT_USABLE
        try:
            import onnxruntime as ort

            if "CUDAExecutionProvider" not in ort.get_available_providers():
                _CUDA_ORT_USABLE = False
                return False
            # 在 Windows 下检查依赖的 cublasLt DLL 是否真实可加载，避免 ORT 打印冗长 C++ 错误
            if os.name == "nt":
                import ctypes

                ort_ver = tuple(int(x) for x in ort.__version__.split(".")[:2] if x.isdigit())
                # ORT >= 1.24 (含 1.30) CUDA 13 构建依赖 cublasLt64_13.dll；旧版 CUDA 12 依赖 cublasLt64_12.dll
                dll_candidates = ("cublasLt64_13.dll",) if ort_ver >= (1, 24) else ("cublasLt64_12.dll", "cublasLt64_11.dll")
                loaded_any = False
                for dll in dll_candidates:
                    try:
                        ctypes.WinDLL(dll)
                        loaded_any = True
                        break
                    except OSError:
                        continue
                if not loaded_any:
                    _CUDA_ORT_USABLE = False
                    return False
            _CUDA_ORT_USABLE = True
            return True
        except Exception:
            _CUDA_ORT_USABLE = False
            return False


def get_optimal_cpu_threads(requested: Optional[int] = None) -> int:
    """为 ONNX Runtime CPU 推理选取高吞吐线程数（避开超线程过度争抢，默认 4~8 核）。"""
    if requested is not None and int(requested) > 0:
        return max(1, min(16, int(requested)))
    cores = os.cpu_count() or 4
    # 常见 8~20 逻辑核笔记本/台式机上，取物理核心数近似值 (6~8) 吞吐最佳
    return max(4, min(8, cores // 2 if cores >= 8 else cores))


def select_ort_providers(device: str = "auto") -> List[Any]:
    """根据目标设备与本机已安装后端，返回最优且确保不报错的 ORT ExecutionProvider 列表。"""
    try:
        import onnxruntime as ort

        avail = set(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]

    dev = str(device or "auto").strip().lower()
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
    if (dev.startswith("cuda") or dev in ("auto", "gpu")) and _is_cuda_ort_usable():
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
    # DirectML 不支持 mem_pattern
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
    "select_ort_providers",
]
