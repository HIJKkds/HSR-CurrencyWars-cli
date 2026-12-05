# -*- coding: utf-8 -*-
"""core/infra/timing_calibrator.py - 首次运行 / 切换推理内核（CPU/GPU/ONNX）后的定量截屏与轮询间隔校准。

核心目标：
1. 防止高配 GPU 推理过快导致在游戏 UI 逐层加载完毕前「抢跑」（强制保留 UI 稳定下限）；
2. 防止 CPU / 集显推理偏慢时主循环背靠背空转占满资源、读到半过渡帧（按实测 p90 延迟留足余量，并下调后台抓帧 FPS）；
3. 结果按环境签名持久化到 `data/runtime_timing_profile.json`：环境不变时零耗时复用，用户切换 CPU/GPU/ONNX/权重后自动重测。
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

logger = logging.getLogger("TimingCalibrator")

PROFILE_SCHEMA_VERSION = 1


def _default_profile_path() -> Path:
    try:
        from core.infra.config import get_project_root
        return Path(get_project_root()) / "data" / "runtime_timing_profile.json"
    except Exception:
        return Path(__file__).resolve().parents[2] / "data" / "runtime_timing_profile.json"


def build_env_signature(recognizer: Any) -> str:
    """构造当前推理环境签名：设备/ONNX开关/执行提供器/权重/CPU核数任一变化即触发重新校准。"""
    device = str(getattr(recognizer, "device", "unknown") or "unknown").strip().lower()
    prefer_onnx = bool(getattr(recognizer, "prefer_onnx", False))
    model = getattr(recognizer, "yolo_model", None)
    model_cls = type(model).__name__ if model is not None else "None"
    providers: List[str] = []
    sess = getattr(model, "session", None) or getattr(model, "_session", None)
    if sess is not None and hasattr(sess, "get_providers"):
        try:
            providers = [str(p) for p in (sess.get_providers() or ())]
        except Exception:
            providers = []
    weights_raw = getattr(recognizer, "yolo_weights", "") or ""
    weights_name = Path(str(weights_raw)).name if weights_raw else "default"
    cpu_cnt = int(os.cpu_count() or 1)
    return "|".join([
        f"v{PROFILE_SCHEMA_VERSION}",
        f"dev={device}",
        f"onnx={int(prefer_onnx)}",
        f"cls={model_cls}",
        f"ep={','.join(providers) or 'none'}",
        f"w={weights_name}",
        f"cpu={cpu_cnt}",
    ])


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def compute_calibrated_timing(yolo_p90_ms: float, full_p90_ms: float) -> Dict[str, Any]:
    """根据实测 YOLO 与全链路 p90 延迟（ms）定量计算安全、不抢跑的轮询与抓帧间隔。"""
    yolo_s = max(0.005, float(yolo_p90_ms) / 1000.0)
    full_s = max(yolo_s, float(full_p90_ms) / 1000.0)

    # 下限防抢跑（确保游戏商店/弹窗 UI 逐层渲染完成），上限防响应迟钝
    tick_target_s = round(min(0.65, max(0.18, full_s * 1.45 + 0.06)), 3)
    combat_poll_s = round(min(0.60, max(0.22, yolo_s * 1.60 + 0.12)), 3)
    trans_poll_s = round(min(0.12, max(0.04, yolo_s * 0.60)), 3)
    trans_timeout_s = round(min(0.90, max(0.26, full_s * 1.80 + 0.18)), 3)

    if yolo_p90_ms <= 35.0:
        capture_max_fps = 60
        tier = "high_gpu"
    elif yolo_p90_ms <= 90.0:
        capture_max_fps = 30
        tier = "mid_gpu_or_fast_cpu"
    else:
        capture_max_fps = 15
        tier = "cpu_conservative"

    return {
        "tier": tier,
        "runner_loop_tick_target_s": tick_target_s,
        "combat_poll_sleep_s": combat_poll_s,
        "visual_transition_poll_interval_s": trans_poll_s,
        "visual_transition_timeout_s": trans_timeout_s,
        "capture_max_fps": capture_max_fps,
    }


def _benchmark_recognizer(recognizer: Any, *, warmup_runs: int = 1, timed_runs: int = 4) -> Dict[str, float]:
    """在 1920x1080 合成测试帧上量化 YOLO 与全链路推理耗时（不依赖游戏当前界面）。"""
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[120:960, 180:1740] = (32, 40, 48)

    for _ in range(max(1, int(warmup_runs))):
        recognizer.recognize(frame, run_ocr=False, run_metric=False, skip_if_static=False)

    yolo_times: List[float] = []
    full_times: List[float] = []
    for _ in range(max(1, int(timed_runs))):
        t0 = time.perf_counter()
        recognizer.recognize(frame, run_ocr=False, run_metric=False, skip_if_static=False)
        yolo_times.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        recognizer.recognize(frame, run_ocr=True, run_metric=True, skip_if_static=False)
        full_times.append((time.perf_counter() - t1) * 1000.0)

    # 清理合成帧留下的静态帧缓存，绝不污染后续真实游戏帧
    try:
        from core.perception._recognizer.yolo_runtime import YoloRuntime
        YoloRuntime.invalidate_static_frame_cache(recognizer)
    except Exception:
        pass

    return {
        "yolo_p50_ms": round(_percentile(yolo_times, 50.0), 2),
        "yolo_p90_ms": round(_percentile(yolo_times, 90.0), 2),
        "full_p50_ms": round(_percentile(full_times, 50.0), 2),
        "full_p90_ms": round(_percentile(full_times, 90.0), 2),
    }


def apply_calibrated_timing(timing_values: Dict[str, Any], settings_obj: Optional[Any] = None) -> None:
    """将校准结果写入运行期 GLOBAL_SETTINGS.timing 与 capture.max_fps。"""
    if settings_obj is None:
        from core.settings import GLOBAL_SETTINGS
        settings_obj = GLOBAL_SETTINGS
    timing = getattr(settings_obj, "timing", None)
    if timing is not None:
        for key in (
            "runner_loop_tick_target_s",
            "combat_poll_sleep_s",
            "visual_transition_poll_interval_s",
            "visual_transition_timeout_s",
        ):
            if key in timing_values and hasattr(timing, key):
                try:
                    setattr(timing, key, float(timing_values[key]))
                except Exception:
                    pass
    capture = getattr(settings_obj, "capture", None)
    if capture is not None and "capture_max_fps" in timing_values and hasattr(capture, "max_fps"):
        try:
            setattr(capture, "max_fps", int(timing_values["capture_max_fps"]))
        except Exception:
            pass


def _load_profile(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _save_profile(path: Path, payload: Dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
    except Exception as exc:
        logger.debug("写入截屏间隔校准缓存失败: %s", exc)


def calibrate_and_apply_timing(
    recognizer: Any,
    *,
    profile_path: Optional[Path] = None,
    force: bool = False,
    settings_obj: Optional[Any] = None,
    logger_cb: Optional[Callable[[str], None]] = None,
) -> Optional[Dict[str, Any]]:
    """首次启动或推理内核/设备变更时自动测速并定量应用截屏与轮询间隔。"""
    if recognizer is None or not hasattr(recognizer, "recognize"):
        return None
    path = Path(profile_path) if profile_path is not None else _default_profile_path()
    sig = build_env_signature(recognizer)
    cached = None if force else _load_profile(path)
    if (
        cached is not None
        and cached.get("env_signature") == sig
        and isinstance(cached.get("timing"), dict)
    ):
        apply_calibrated_timing(cached["timing"], settings_obj=settings_obj)
        t = cached["timing"]
        b = cached.get("benchmark") or {}
        msg = (
            f"[TimingCalibrator] 复用已校准节奏 ({t.get('tier', '-')}, "
            f"YOLO p90={b.get('yolo_p90_ms', '?')}ms / 全链路 p90={b.get('full_p90_ms', '?')}ms): "
            f"tick={t.get('runner_loop_tick_target_s')}s, combat={t.get('combat_poll_sleep_s')}s, "
            f"max_fps={t.get('capture_max_fps')}"
        )
        if callable(logger_cb):
            logger_cb(msg)
        else:
            logger.info(msg)
        return cached

    if callable(logger_cb):
        logger_cb("[TimingCalibrator] 检测到首次运行或推理设备变更，正在定量校准截屏与轮询间隔...")
    bench = _benchmark_recognizer(recognizer)
    timing = compute_calibrated_timing(bench["yolo_p90_ms"], bench["full_p90_ms"])
    payload = {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "env_signature": sig,
        "calibrated_at": round(time.time(), 1),
        "benchmark": bench,
        "timing": timing,
    }
    _save_profile(path, payload)
    apply_calibrated_timing(timing, settings_obj=settings_obj)
    msg = (
        f"[TimingCalibrator] 校准完成 ({timing['tier']}, "
        f"YOLO p90={bench['yolo_p90_ms']}ms / 全链路 p90={bench['full_p90_ms']}ms): "
        f"tick={timing['runner_loop_tick_target_s']}s, combat={timing['combat_poll_sleep_s']}s, "
        f"transition={timing['visual_transition_poll_interval_s']}s/{timing['visual_transition_timeout_s']}s, "
        f"max_fps={timing['capture_max_fps']}"
    )
    if callable(logger_cb):
        logger_cb(msg)
    else:
        logger.info(msg)
    return payload


__all__ = [
    "build_env_signature",
    "compute_calibrated_timing",
    "apply_calibrated_timing",
    "calibrate_and_apply_timing",
]
