# -*- coding: utf-8 -*-
"""core/infra/timing_calibrator.py - 首次运行 / 切换推理内核（CPU/GPU/ONNX）后的定量截屏与轮询间隔校准。

核心目标：
1. 防止高配 GPU 推理过快导致在游戏 UI 逐层加载完毕前「抢跑」（强制保留 UI 稳定下限）；
2. 防止 CPU / 集显推理偏慢时主循环背靠背空转占满资源、读到半过渡帧（按实测 p90 延迟留足余量，并下调后台抓帧 FPS）；
3. 结果按环境签名持久化到 `data/runtime_timing_profile.json`：环境不变时零耗时复用，用户切换 CPU/GPU/ONNX/权重后自动重测。
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("TimingCalibrator")

# v3: 提高切屏防抢跑安全下限（tick>=0.35s, visual_transition_timeout>=0.85s）
PROFILE_SCHEMA_VERSION = 3

# 允许校准回写的 timing 字段（frozen dataclass 需整体 replace 后重绑）
_TIMING_FIELDS: Tuple[str, ...] = (
    "runner_loop_tick_target_s",
    "combat_poll_sleep_s",
    "visual_transition_poll_interval_s",
    "visual_transition_timeout_s",
)


def _default_profile_path() -> Path:
    try:
        from core.infra.config import get_project_root
        return Path(get_project_root()) / "data" / "runtime_timing_profile.json"
    except Exception:
        return Path(__file__).resolve().parents[2] / "data" / "runtime_timing_profile.json"


def _weights_fingerprint(recognizer: Any) -> str:
    """权重文件指纹 (mtime:size)：换同名模型（文件被覆盖）时也会触发重新校准，而不是误复用旧缓存。"""
    for attr in ("yolo_weights", "model_path", "onnx_path"):
        raw = getattr(recognizer, attr, None)
        if not raw:
            continue
        try:
            stat = Path(str(raw)).stat()
        except (OSError, ValueError):
            continue
        try:
            return "%d:%d" % (int(stat.st_mtime), int(stat.st_size))
        except (OverflowError, ValueError):
            continue
    return "na"


def build_env_signature(recognizer: Any) -> str:
    """构造当前推理环境签名：设备/ONNX开关/执行提供器/权重文件指纹/CPU核数任一变化即触发重新校准。"""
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
        f"wm={_weights_fingerprint(recognizer)}",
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

    # 下限防抢跑（确保游戏商店/弹窗/切屏动画渲染稳定），上限防响应迟钝
    tick_target_s = round(min(0.75, max(0.35, full_s * 1.60 + 0.12)), 3)
    combat_poll_s = round(min(0.65, max(0.30, yolo_s * 1.80 + 0.16)), 3)
    trans_poll_s = round(min(0.12, max(0.06, yolo_s * 0.80)), 3)
    trans_timeout_s = round(min(1.40, max(0.85, full_s * 2.20 + 0.45)), 3)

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


def _robust_p90(values: Sequence[float]) -> float:
    """小样本稳健上界：样本 >= 4 时先去掉最冷启动的一次与最抖的一次，再取剩余样本的 p90。

    避免「冷启动单次尖峰」把轮询间隔永久钉死在最慢档（历史上 n=4 时 p90 恒等于最大值）。
    """
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    if len(ordered) < 4:
        return _percentile(ordered, 90.0)
    return _percentile(ordered[1:-1], 90.0)


def _benchmark_recognizer(recognizer: Any, *, warmup_runs: int = 1, timed_runs: int = 4,
                          stop_event: Optional[Any] = None) -> Dict[str, Any]:
    """在 1920x1080 合成测试帧上量化 YOLO 与全链路推理耗时（不依赖游戏当前界面）。

    `stop_event`（由 runner 传入 self._stop_event）一旦置位立即中止测量，保证
    「用户停止 -> 主控线程退出」不被一次完整基准拖住，绝不阻塞 stop().join(2s)。
    """

    def _stop_requested() -> bool:
        try:
            return bool(stop_event is not None and stop_event.is_set())
        except Exception:
            return False

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[120:960, 180:1740] = (32, 40, 48)

    yolo_times: List[float] = []
    full_times: List[float] = []
    aborted = False
    try:
        for _ in range(max(1, int(warmup_runs))):
            if _stop_requested():
                aborted = True
                break
            recognizer.recognize(frame, run_ocr=False, run_metric=False, skip_if_static=False)

        if not aborted:
            for _ in range(max(1, int(timed_runs))):
                if _stop_requested():
                    aborted = True
                    break
                t0 = time.perf_counter()
                recognizer.recognize(frame, run_ocr=False, run_metric=False, skip_if_static=False)
                yolo_times.append((time.perf_counter() - t0) * 1000.0)

                if _stop_requested():
                    aborted = True
                    break
                t1 = time.perf_counter()
                recognizer.recognize(frame, run_ocr=True, run_metric=True, skip_if_static=False)
                full_times.append((time.perf_counter() - t1) * 1000.0)
    finally:
        # 清理合成帧留下的静态帧缓存，绝不污染后续真实游戏帧
        try:
            from core.perception._recognizer.yolo_runtime import YoloRuntime
            YoloRuntime.invalidate_static_frame_cache(recognizer)
        except Exception:
            pass

    if aborted or not yolo_times or not full_times:
        return {"aborted": True, "samples": len(yolo_times),
                "yolo_p50_ms": 0.0, "yolo_p90_ms": 0.0, "full_p50_ms": 0.0, "full_p90_ms": 0.0}

    return {
        "samples": len(yolo_times),
        "yolo_p50_ms": round(_percentile(yolo_times, 50.0), 2),
        "yolo_p90_ms": round(_robust_p90(yolo_times), 2),
        "full_p50_ms": round(_percentile(full_times, 50.0), 2),
        "full_p90_ms": round(_robust_p90(full_times), 2),
    }


def _rebind_group(settings_obj: Any, group_name: str, updates: Dict[str, Any]) -> bool:
    """把 updates 写入 settings_obj.<group_name> 并返回是否成功。

    分组是 dataclass(frozen=True)：原地 setattr 会抛 FrozenInstanceError（历史 P0 被吞后 100% 空转），
    因此用 dataclasses.replace(...) 构造新实例，再用 object.__setattr__ 重绑回归属对象。
    """
    group = getattr(settings_obj, group_name, None)
    if group is None or not updates:
        return False
    try:
        rebound = dataclasses.replace(group, **updates)
    except Exception as exc:
        logger.debug("%s 分组不支持 dataclasses.replace（非 dataclass？），回退原地赋值: %s", group_name, exc)
        changed = False
        for key, value in updates.items():
            try:
                object.__setattr__(group, key, value)
                changed = True
            except Exception:
                pass
        return changed
    try:
        object.__setattr__(settings_obj, group_name, rebound)
    except Exception as exc:
        logger.warning("回写 %s 校准参数失败: %s", group_name, exc)
        return False
    return True


def _coerce_group_updates(group_name: str, group: Any, timing_values: Dict[str, Any]) -> Dict[str, Any]:
    """按分组挑选可回写字段并做类型收敛（timing 为 float，capture.max_fps 为 int）。"""
    updates: Dict[str, Any] = {}
    if group_name == "capture":
        if "capture_max_fps" in timing_values and hasattr(group, "max_fps"):
            try:
                updates["max_fps"] = int(timing_values["capture_max_fps"])
            except (TypeError, ValueError):
                pass
        return updates
    for key in _TIMING_FIELDS:
        if key not in timing_values or not hasattr(group, key):
            continue
        try:
            updates[key] = float(timing_values[key])
        except (TypeError, ValueError):
            continue
    return updates


def apply_calibrated_timing(timing_values: Dict[str, Any], settings_obj: Optional[Any] = None) -> bool:
    """将校准结果写入运行期 GLOBAL_SETTINGS.timing 与 capture.max_fps（frozen 安全的整体重绑）。

    返回是否至少有一项生效；回写后立即回读校验，frozen 实例静默失败会被暴露为 WARNING。
    """
    if not isinstance(timing_values, dict) or not timing_values:
        return False
    if settings_obj is None:
        from core.settings import GLOBAL_SETTINGS
        settings_obj = GLOBAL_SETTINGS
    applied = False
    timing = getattr(settings_obj, "timing", None)
    if timing is not None:
        updates = _coerce_group_updates("timing", timing, timing_values)
        if updates:
            applied = _rebind_group(settings_obj, "timing", updates) or applied
            # 回写校验：确认新实例真的被挂回（而不是被静默吞掉的 FrozenInstanceError）
            rebound = getattr(settings_obj, "timing", None)
            for key, want in updates.items():
                got = getattr(rebound, key, None)
                try:
                    ok = got is not None and abs(float(got) - float(want)) <= 1e-9
                except (TypeError, ValueError):
                    ok = False
                if not ok:
                    logger.warning("timing.%s 回写校验失败: want=%r got=%r", key, want, got)
                    applied = False
                    break
    capture = getattr(settings_obj, "capture", None)
    if capture is not None:
        updates = _coerce_group_updates("capture", capture, timing_values)
        if updates:
            applied = _rebind_group(settings_obj, "capture", updates) or applied
    return applied


def _load_profile(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _save_profile(path: Path, payload: Dict[str, Any]) -> None:
    """原子写入校准缓存：进程/线程唯一临时名 + os.replace，避免并发写互相截断或留下半文件。"""
    tmp: Optional[Path] = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name("%s.%d.%d.tmp" % (path.name, os.getpid(), threading.get_ident()))
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except Exception as exc:
        logger.debug("写入截屏间隔校准缓存失败: %s", exc)
        try:
            if tmp is not None and tmp.is_file():
                tmp.unlink()
        except Exception:
            pass


def calibrate_and_apply_timing(
    recognizer: Any,
    *,
    profile_path: Optional[Path] = None,
    force: bool = False,
    settings_obj: Optional[Any] = None,
    logger_cb: Optional[Callable[[str], None]] = None,
    stop_event: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """首次启动或推理内核/设备变更时自动测速并定量应用截屏与轮询间隔。

    `stop_event` 由 runner 传入 self._stop_event：停止对局时立刻放弃基准测量并跳过写缓存，
    保证主控线程不会被一次完整基准拖住（stop().join(2s) 绝不被阻塞）。
    """
    if recognizer is None or not hasattr(recognizer, "recognize"):
        return None

    def _stop_requested() -> bool:
        try:
            return bool(stop_event is not None and stop_event.is_set())
        except Exception:
            return False

    def _emit(message: str) -> None:
        if callable(logger_cb):
            logger_cb(message)
        else:
            logger.info(message)

    if _stop_requested():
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
        _emit(msg)
        return cached

    _emit("[TimingCalibrator] 检测到首次运行或推理设备变更，正在定量校准截屏与轮询间隔...")
    bench = _benchmark_recognizer(recognizer, stop_event=stop_event)
    if bench.get("aborted"):
        _emit("[TimingCalibrator] 校准被中止（采集期间收到停止信号或有效样本不足），保留当前节奏且不写缓存。")
        return None
    timing = compute_calibrated_timing(bench["yolo_p90_ms"], bench["full_p90_ms"])
    payload = {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "env_signature": sig,
        "calibrated_at": round(time.time(), 1),
        "benchmark": bench,
        "timing": timing,
    }
    if _stop_requested():
        return None
    _save_profile(path, payload)
    apply_calibrated_timing(timing, settings_obj=settings_obj)
    msg = (
        f"[TimingCalibrator] 校准完成 ({timing['tier']}, "
        f"YOLO p90={bench['yolo_p90_ms']}ms / 全链路 p90={bench['full_p90_ms']}ms): "
        f"tick={timing['runner_loop_tick_target_s']}s, combat={timing['combat_poll_sleep_s']}s, "
        f"transition={timing['visual_transition_poll_interval_s']}s/{timing['visual_transition_timeout_s']}s, "
        f"max_fps={timing['capture_max_fps']}"
    )
    _emit(msg)
    return payload


__all__ = [
    "build_env_signature",
    "compute_calibrated_timing",
    "apply_calibrated_timing",
    "calibrate_and_apply_timing",
]
