# -*- coding: utf-8 -*-
"""core/perception/recognizer.py - 视觉感知全要素识别中枢门面 (Facade)

内部实现拆分于 `core/perception/_recognizer/`：yolo_runtime（模型/设备/取框/静态帧）、
slot_ocr_pipeline（局部与批量 Det-skip OCR）、slot_metric_matcher（DeepMetric/ArcFace 检索）、
debug_dump（帧标注渲染、内存编码、分段耗时统计与会话报告导出）。
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import logging
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import weakref

import numpy as np

from core.infra.config import get_captures_dir, get_gallery_dir, get_yolo_weights
from core.perception.debug_dump import (
    COLOR_PALETTE, ChineseLabelDrawer, FrameReporter, encode_frame_to_bytes_io, generate_html_report,
    print_terminal_summary,
)
from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher
from core.perception._recognizer.slot_ocr_pipeline import (
    SlotOcrPipeline, _clean_numeric_tokens, _is_single_line_flat_box, parse_ocr_decision, parse_population_text,
)
from core.perception._recognizer.yolo_runtime import (
    BOARD_UNIT_CLASSES, CHARACTER_SLOT_CLASSES, CLASS_CN_NAMES, CLASS_NAMES, ITEM_SLOT_CLASSES,
    OCR_ENABLED_CLASSES, SHOP_CARD_CLASSES, YoloRuntime,
)
from core.perception.types import DetPatch, StageOutcome, merge_det_patches
from core.season.manager import get_season_manager
from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("LiveGameRecognizer")

#: 需要靠度量/OCR 填名字的槽位类别（用于阶段失败时的降级标记）
_SLOT_CLASSES_FOR_DEGRADE = frozenset(CHARACTER_SLOT_CLASSES) | frozenset(ITEM_SLOT_CLASSES)


def _snapshot_detections(detections: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """生成检测框的只读快照：每个子线程各自持有一份浅拷贝，绝不共享可变 dict。"""
    return [dict(det) for det in detections]


def _diff_det_patches(before: Sequence[Dict[str, Any]], after: Sequence[Dict[str, Any]], source: str) -> List[DetPatch]:
    """对比子线程私有快照与基线快照，产出只描述变更字段的 DetPatch 列表。"""
    patches: List[DetPatch] = []
    for idx in range(min(len(before), len(after))):
        base, work = before[idx], after[idx]
        updates = {k: v for k, v in work.items() if k not in base or base[k] is not v}
        if updates:
            patches.append(DetPatch(det_index=idx, updates=updates, source=source))
    return patches


def _mark_stage_degraded(detections: Sequence[Dict[str, Any]], stage: str, reason: str) -> None:
    """阶段整体失败时把未识别槽位显式标记为降级 unknown，绝不伪装成真实空槽。"""
    for det in detections:
        if det.get("class_name") not in _SLOT_CLASSES_FOR_DEGRADE or str(det.get("name") or ""):
            continue
        det.update({
            "is_empty": False, "name": "unknown", "similarity": 0.0, "degraded": True,
            "degraded_stage": str(stage), "degraded_reason": str(reason)[:200],
            "match": {"name": "unknown", "canonical_name": "unknown", "similarity": 0.0, "category": "",
                      "is_empty": False, "template_path": "", "degraded": True},
        })


def _clone_recognition_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """识别结果的轻量结构化克隆（只复制外层容器与检测框两层，绝不 deepcopy 图像/大数组）。"""
    if not isinstance(result, dict):
        return result  # type: ignore[return-value]

    def _clone_det(det: Any) -> Any:
        if not isinstance(det, dict):
            return det
        out = dict(det)
        for key in ("match", "ocr", "match_quality"):
            if isinstance(out.get(key), dict):
                out[key] = dict(out[key])
        return out

    cloned = dict(result)
    for key in ("detections", "ocr_results"):
        if isinstance(result.get(key), list):
            cloned[key] = [_clone_det(d) for d in result[key]]
    for key in ("extra_info", "timing_ms"):
        if isinstance(result.get(key), dict):
            cloned[key] = dict(result[key])
    return cloned


def _stage_worker(fn: Any) -> Tuple[bool, Any, Dict[str, Any], float, str]:
    """在子线程内执行单个阶段：异常被就地收敛为 failed 结果，绝不外泄。"""
    ts = time.perf_counter()
    try:
        value, extra = fn()
    except Exception as exc:
        return False, None, {}, max(0.0, (time.perf_counter() - ts) * 1000.0), f"{type(exc).__name__}: {exc}"
    return True, value, dict(extra or {}), max(0.0, (time.perf_counter() - ts) * 1000.0), ""


def _collect_future(fut: Any) -> Tuple[bool, Any, Dict[str, Any], float, str]:
    """等待 future 并二次兜底：连工作线程自身崩溃也不会炸毁 recognize()。"""
    try:
        return fut.result()
    except Exception as exc:
        return False, None, {}, 0.0, f"{type(exc).__name__}: {exc}"


class _LazyMetricGalleryView:
    """延迟加载期间对外暴露的最小素材库视图：categories 直接返回空元组，绝不触发 CUDA 初始化。"""

    __slots__ = ("_proxy",)

    def __init__(self, proxy: "_LazyMetricEngineProxy") -> None:
        self._proxy = proxy

    @property
    def categories(self) -> Tuple[str, ...]:
        return ()

    def __bool__(self) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._proxy._ensure_engine().gallery, name)


class _LazyMetricEngineProxy:
    """metric_engine 透明延迟代理：首次真正调用引擎方法时才构建 DeepMetricEngine。

    对 is not None / bool() 等检查保持「已存在」语义；读取 gallery 返回轻量占位视图；
    读取任意真实方法/属性时才通过宿主识别器的 _ensure_metric_engine() 按需初始化并转发。
    """

    __slots__ = ("_owner_ref", "_gallery_view")

    def __init__(self, owner: "LiveGameRecognizer") -> None:
        self._owner_ref: Optional["weakref.ReferenceType[LiveGameRecognizer]"] = weakref.ref(owner)
        self._gallery_view: Optional[_LazyMetricGalleryView] = _LazyMetricGalleryView(self)

    def _owner(self) -> "LiveGameRecognizer":
        owner = self._owner_ref() if self._owner_ref is not None else None
        if owner is None:
            raise RuntimeError("延迟度量引擎的宿主识别器已被回收")
        return owner

    def _ensure_engine(self) -> Any:
        engine = self._owner()._ensure_metric_engine()
        if engine is None:
            raise RuntimeError("DeepMetricEngine 当前不可用（素材库或依赖缺失）")
        return engine

    def _lazy_release(self) -> None:
        """释放流程专用：仅断开引用，不初始化引擎。"""
        self._owner_ref = None
        self._gallery_view = None

    def _lazy_is_deferred(self) -> bool:
        return True

    @property
    def gallery(self) -> _LazyMetricGalleryView:
        return self._gallery_view  # type: ignore[return-value]

    @staticmethod
    def _unavailable_attr(name: str) -> Any:
        """懒加载失败后的安全替身：query_batch 返回空候选，其余方法静默 no-op。"""
        if name == "query_batch":
            def _empty_query(crops: Any = None, *args: Any, **kwargs: Any) -> Any:
                try:
                    count = len(crops) if crops is not None else 0
                except TypeError:
                    count = 0
                return [[] for _ in range(max(0, count))]

            return _empty_query
        if name in ("query", "query_batch_single"):
            return lambda *args, **kwargs: []

        def _noop(*args: Any, **kwargs: Any) -> None:
            return None

        return _noop

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        engine = self._owner()._ensure_metric_engine()
        return self._unavailable_attr(name) if engine is None else getattr(engine, name)

    def __bool__(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"<LazyMetricEngineProxy {'pending' if self._owner_ref is not None else 'released'}>"


class LiveGameRecognizer:
    """视觉感知层门面：YOLO 目标定位 + DeepMetric 批量特征检索 + 局部/按需 OCR"""

    def __init__(
        self,
        yolo_weights: Optional[str] = None,
        gallery_dir: Optional[str] = None,
        conf_thresh: float = 0.25,
        output_base: Optional[str] = None,
        device: Optional[str] = None,
        backbone_type: Optional[str] = None,
        history_sample_rate: float = 0.05,
        iou_thresh: float = 0.45,
        enable_metric: bool = True,
        enable_ocr: bool = True,
        enable_sub_recognition: bool = True,
        warmup: bool = True,
        save_session: bool = False,
        btn_battle_conf: Optional[float] = None,
        cpu_threads: Optional[int] = None,
        prefer_onnx: Optional[bool] = None,
        yolo_imgsz: Optional[int] = None,
        lazy_metric: Optional[bool] = None,
    ) -> None:
        self.yolo_weights = Path(yolo_weights or get_yolo_weights())
        self.gallery_dir = Path(gallery_dir or get_gallery_dir())
        self.conf_thresh = float(conf_thresh)
        self._explicit_btn_battle_conf: Optional[float] = None if btn_battle_conf is None else float(btn_battle_conf)
        self.iou_thresh = float(iou_thresh)
        self.device = self._resolve_device_str(device)
        self._explicit_backbone_type: Optional[str] = None if backbone_type is None else str(backbone_type)
        raw_backbone = self._explicit_backbone_type or getattr(GLOBAL_SETTINGS.deep_metric, "backbone", "dinov2")
        # 未显式指定 backbone 且在纯 CPU / DirectML / OpenVINO 上运行时，若存在蒸馏轻量 ONNX
        # （metric_mobilenetv3.onnx）自动选用 mobilenet_v3，避免 CPU 跑 ViT 耗时 >3s
        if self._explicit_backbone_type is None and str(self.device).lower() in ("cpu", "dml", "directml", "openvino"):
            if (self.gallery_dir.parent / "models" / "metric_mobilenetv3.onnx").exists():
                raw_backbone = "mobilenet_v3"
        self.backbone_type = self._resolve_backbone_name(raw_backbone)
        self.output_base = Path(output_base) if output_base else get_captures_dir()
        self.history_sample_rate = float(history_sample_rate)
        self.enable_metric = bool(enable_metric)
        self.enable_ocr = bool(enable_ocr)
        self.enable_sub_recognition = bool(enable_sub_recognition)
        self.warmup = bool(warmup)
        self._warmed_up: bool = False
        self.save_session_default = bool(save_session)
        self.write_preview_default: bool = False

        vision_cfg = getattr(GLOBAL_SETTINGS, "vision", None)
        dm_cfg = getattr(GLOBAL_SETTINGS, "deep_metric", None)
        det_cfg = getattr(GLOBAL_SETTINGS, "detection_loss", None)
        raw_threads = (
            cpu_threads if cpu_threads is not None
            else (getattr(vision_cfg, "cpu_threads", None) or getattr(dm_cfg, "cpu_threads", None)
                  or getattr(GLOBAL_SETTINGS, "cpu_threads", None) or 4)
        )
        self.cpu_threads = max(1, int(raw_threads))

        self._explicit_prefer_onnx: Optional[bool] = None if prefer_onnx is None else bool(prefer_onnx)
        if prefer_onnx is not None:
            self.prefer_onnx = bool(prefer_onnx)
        else:
            v_pref = getattr(vision_cfg, "prefer_onnx", None)
            self.prefer_onnx = bool(v_pref) if v_pref is not None else bool(getattr(dm_cfg, "prefer_onnx", False))

        raw_imgsz = (
            yolo_imgsz if yolo_imgsz is not None
            else (getattr(vision_cfg, "yolo_imgsz", None) or getattr(det_cfg, "yolo_imgsz", None)
                  or getattr(GLOBAL_SETTINGS, "yolo_imgsz", None) or 1280)
        )
        self.yolo_imgsz = max(32, int(raw_imgsz))

        self.yolo_model: Any = None
        self._yolo_loaded_from_weights: bool = False
        # metric_engine 懒加载：ArcFace 可用时默认推迟 DeepMetric 初始化；显式 lazy_metric=False 保持旧行为
        self._lazy_metric_default: bool = True if lazy_metric is None else bool(lazy_metric)
        self._metric_engine_deferred: bool = False
        self._metric_engine_init_failed: bool = False
        self.metric_engine: Any = None
        self.ocr_engine: Any = None
        self.capturer: Any = None
        self.font_drawer = ChineseLabelDrawer()

        self._cache_lock = threading.RLock()
        self._roi_ocr_memo: "OrderedDict[Tuple[Any, ...], Any]" = OrderedDict()
        self._slot_metric_memo: "OrderedDict[Tuple[Any, ...], List[Dict[str, Any]]]" = OrderedDict()
        self._last_frame_gray_thumb: Optional[np.ndarray] = None
        self._last_recognition_result: Optional[Dict[str, Any]] = None
        self._last_recognition_flags: Optional[Tuple[bool, bool]] = None
        self._last_metric_cfg_sig: Optional[Tuple[Any, ...]] = None
        self._cached_gallery_cats_sig: Optional[Tuple[int, int]] = None
        self._cached_gallery_cats_pair: Tuple[str, str] = ("characters", "characters")

        self._init_model()
        self._init_metric_engine()
        self._init_ocr_engine()
        self._init_capture()
        if self.warmup:
            self.warmup_engines(runs=2)

    # -- 引擎装配 ---------------------------------------------------------
    def _get_cache_lock(self) -> threading.RLock:
        """懒加载缓存互斥锁，兼容测试中通过 __new__ 跳过 __init__ 构造的实例"""
        lock = getattr(self, "_cache_lock", None)
        if lock is None:
            lock = self._cache_lock = threading.RLock()
        return lock

    @classmethod
    def _resolve_device_str(cls, device_arg: Optional[str]) -> str:
        return YoloRuntime.resolve_device_str(device_arg)

    @staticmethod
    def _resolve_backbone_name(raw_name: str) -> str:
        return YoloRuntime.resolve_backbone_name(raw_name)

    @property
    def btn_battle_conf(self) -> float:
        if getattr(self, "_explicit_btn_battle_conf", None) is not None:
            return self._explicit_btn_battle_conf
        return float(getattr(GLOBAL_SETTINGS.detection_loss, "btn_battle_conf", 0.25))

    @btn_battle_conf.setter
    def btn_battle_conf(self, value: float) -> None:
        self._explicit_btn_battle_conf = float(value)

    @staticmethod
    def _has_cuda() -> bool:
        return YoloRuntime.has_cuda()

    def _init_model(self) -> None:
        YoloRuntime.init_model(self)

    def _init_metric_engine(self) -> None:
        """度量引擎初始化：ArcFace ONNX 可用时默认懒加载 DINOv2/DeepMetric（按需回退才占显存）。"""
        self._metric_engine_deferred = False
        self._metric_engine_init_failed = False
        self.metric_engine = None
        if not bool(getattr(self, "enable_metric", True)):
            return
        try:
            SlotMetricMatcher._init_arcface_classifier(self)
        except Exception as exc:
            logger.warning("ArcFace ONNX 分类器初始化异常: %s", exc)
            self.arcface_classifier = None
        if self._should_defer_metric_engine():
            self._defer_metric_engine()
            return
        # ArcFace 不可用（或显式禁用懒加载）：保持旧行为，立即构建 DeepMetricEngine 兜底
        prev_arcface = self.__dict__.get("arcface_classifier", None)
        prev_use_arcface = getattr(self, "use_arcface", True)
        self.use_arcface = False  # ArcFace 结果已确定，避免 init_metric_engine 内重复构建
        try:
            SlotMetricMatcher.init_metric_engine(self)
        finally:
            self.use_arcface = prev_use_arcface
            if prev_arcface is not None:
                self.arcface_classifier = prev_arcface

    def _should_defer_metric_engine(self) -> bool:
        """ArcFace 闭集分类器已接管绝大多数识别时，DINOv2 不再需要常驻显存。"""
        if not bool(getattr(self, "_lazy_metric_default", True)) or not bool(getattr(self, "enable_metric", True)):
            return False
        return getattr(self, "arcface_classifier", None) is not None

    def _defer_metric_engine(self) -> None:
        """以透明代理占位，首次真正回退识别时才构建 DeepMetricEngine。"""
        with self._get_cache_lock():
            self._metric_engine_deferred = True
            self._metric_engine_init_failed = False
            self.metric_engine = _LazyMetricEngineProxy(self)
            dm_cfg = getattr(GLOBAL_SETTINGS, "deep_metric", None)
            # 预先写入配置签名，避免首帧 sync_metric_config 通过 hasattr(proxy, "configure") 提前触发加载
            self._last_metric_cfg_sig = (
                bool(getattr(dm_cfg, "gemm_accel", True)),
                float(getattr(dm_cfg, "cluster_sim_threshold", 0.8)),
                int(getattr(dm_cfg, "min_cluster_samples", 3)),
                bool(getattr(dm_cfg, "fuse_color_score", True)),
                float(getattr(dm_cfg, "color_score_weight", 0.25)),
            )
        logger.info("DeepMetricEngine 已启用懒加载：ArcFace 命中时不再常驻 DINOv2 CUDA 显存，首次回退识别时按需初始化")

    def _peek_metric_engine(self) -> Any:
        """返回已真实实例化的 metric_engine（绝不触发懒加载）；未加载时返回 None。"""
        engine = self.__dict__.get("metric_engine", None)
        return None if isinstance(engine, _LazyMetricEngineProxy) else engine

    def _ensure_metric_engine(self) -> Any:
        """按需构建真正的 DeepMetricEngine（幂等、线程安全、失败安全降级）。"""
        with self._get_cache_lock():
            engine = self._peek_metric_engine()
            if engine is not None:
                return engine
            if getattr(self, "_metric_engine_init_failed", False):
                return None
            if not bool(getattr(self, "enable_metric", True)):
                self.metric_engine = None
                self._metric_engine_deferred = False
                return None
            if getattr(self, "gallery_dir", None) is None:
                self._metric_engine_init_failed = True
                return None
            prev_placeholder = self.__dict__.get("metric_engine", None)
            prev_arcface = self.__dict__.get("arcface_classifier", None)
            prev_use_arcface = getattr(self, "use_arcface", True)
            self.metric_engine = None
            if prev_arcface is not None:
                self.use_arcface = False  # 复用已加载的 ArcFace，避免懒加载时重复构建闭集分类器
            try:
                SlotMetricMatcher.init_metric_engine(self)
            except Exception as exc:
                logger.warning("DeepMetricEngine 懒加载异常，已降级为仅 ArcFace 通道: %s", exc)
            finally:
                self.use_arcface = prev_use_arcface
                if prev_arcface is not None:
                    self.arcface_classifier = prev_arcface
            engine = self._peek_metric_engine()
            if engine is None:
                # 保留代理占位，避免调用方二次访问 owner.metric_engine 拿到 None 而报 AttributeError
                if prev_placeholder is not None:
                    self.metric_engine = prev_placeholder
                self._metric_engine_init_failed = True
                logger.warning("DeepMetricEngine 不可用：回退检索将返回空候选，不影响 ArcFace 主识别路径")
                return None
            self._metric_engine_deferred = False
            logger.info("DeepMetricEngine 首次回退识别需求已触发，按需初始化完成")
            return engine

    def _sync_metric_config(self) -> None:
        SlotMetricMatcher.sync_metric_config(self)

    def _init_ocr_engine(self) -> None:
        SlotOcrPipeline.init_ocr_engine(self)

    def switch_device(self, device: str, cpu_threads: int = 4) -> None:
        """动态切换整套感知引擎 (YOLO / DeepMetric / RapidOCR) 在 CPU 与 CUDA 间运行。"""
        YoloRuntime.switch_device(self, device, cpu_threads=cpu_threads)

    def _call_ocr_single(self, frame: np.ndarray, box_i: List[int], mode: str, det_skip: bool, clean_conf: bool) -> Any:
        return SlotOcrPipeline.call_ocr_single(self, frame, box_i, mode, det_skip, clean_conf)

    def _compute_ocr_cache_key(self, frame: np.ndarray, eff_box: Sequence[float], mode: str, det_skip: bool,
                               clean_conf: bool) -> Optional[Tuple[List[int], Tuple[Any, ...]]]:
        return SlotOcrPipeline.compute_ocr_cache_key(frame, eff_box, mode, det_skip, clean_conf)

    def _ocr_roi_cached(self, frame: np.ndarray, box: Optional[Sequence[float]] = None, mode: str = "text", *,
                        bbox: Optional[Sequence[float]] = None, det_skip_override: Optional[bool] = None) -> Any:
        return SlotOcrPipeline.ocr_roi_cached(self, frame, box=box, mode=mode, bbox=bbox,
                                              det_skip_override=det_skip_override)

    def _init_capture(self) -> None:
        YoloRuntime.init_capture(self)

    def warmup_engines(self, runs: int = 2) -> Dict[str, int]:
        """执行全零张量预热 (默认 2 次)，消除 ORT / CUDA / DirectML 首帧抖动。"""
        n_runs = max(1, int(runs))
        counts: Dict[str, int] = {"yolo": 0, "arcface": 0, "empty_head": 0, "metric": 0}
        detect_fn = getattr(getattr(self, "yolo_model", None), "detect_boxes", None)
        if callable(detect_fn):
            dummy_frame = np.zeros((360, 640, 3), dtype=np.uint8)
            for _ in range(n_runs):
                try:
                    list(detect_fn(dummy_frame, conf_thresh=self.conf_thresh, btn_battle_conf=self.btn_battle_conf,
                                   iou_thresh=self.iou_thresh, imgsz=getattr(self, "yolo_imgsz", None)))
                    counts["yolo"] += 1
                except Exception:
                    break
        arc = getattr(self, "arcface_classifier", None)
        if arc is not None:
            sz = int(getattr(arc, "size", 192) or 192)
            dummy_crop = np.zeros((sz, sz, 3), dtype=np.uint8)
            for _ in range(n_runs):
                try:
                    if hasattr(arc, "_run_sess"):
                        arc._run_sess(np.zeros((1, 3, sz, sz), dtype=np.float32))
                    elif hasattr(arc, "forward"):
                        arc.forward([dummy_crop])
                    counts["arcface"] += 1
                except Exception:
                    break
            if getattr(arc, "empty_sess", None) is not None and hasattr(arc, "predict_empty_probs"):
                e_sz = int(getattr(arc, "empty_size", 64) or 64)
                dummy_e = np.zeros((e_sz, e_sz, 3), dtype=np.uint8)
                for _ in range(n_runs):
                    try:
                        arc.predict_empty_probs([dummy_e])
                        counts["empty_head"] += 1
                    except Exception:
                        break
        # 懒加载代理未实例化时不做零张量预热，避免无谓地把 DINOv2 拉进 CUDA 显存
        me = self._peek_metric_engine()
        if me is not None and hasattr(me, "_forward_batch"):
            in_sz = getattr(me, "input_size", (224, 224)) or (224, 224)
            mw, mh = int(in_sz[0]), int(in_sz[1])
            dummy_m = np.zeros((1, 3, mh, mw), dtype=np.float32)
            for _ in range(n_runs):
                try:
                    me._forward_batch(dummy_m)
                    counts["metric"] += 1
                except Exception:
                    break
        self._warmed_up = True
        return counts

    def _inference_ctx(self):
        return YoloRuntime.inference_ctx()

    def _iter_yolo_boxes(self, frame: np.ndarray, h: int, w: int):
        return YoloRuntime.iter_yolo_boxes(self, frame, h, w)

    def count_detections(self, frame: Optional[np.ndarray]) -> int:
        """只统计检测框数量：与 len(recognize(frame)["detections"]) 严格相等（用于过渡确认）"""
        return YoloRuntime.count_detections(self, frame)

    @staticmethod
    def _downsample_gray_thumb(frame: np.ndarray, ensure_own: bool = False) -> np.ndarray:
        return YoloRuntime.downsample_gray_thumb(frame, ensure_own=ensure_own)

    def is_static_frame(self, frame: np.ndarray, diff_thresh: float = 0.6) -> bool:
        """Pruning 3A: 使用 16x 降采样灰度 MAD 判断当前帧是否完全静止。"""
        return YoloRuntime.is_static_frame(self, frame, diff_thresh=diff_thresh)

    # -- 识别主链路 -------------------------------------------------------
    def _run_parallel_stages(self, frame: np.ndarray, detections: List[Dict[str, Any]],
                             season_mgr: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any], float, float, List[StageOutcome]]:
        """GPU DeepMetric 与 CPU RapidOCR 并行执行。

        并发安全契约：两阶段各自拿到只读检测框快照，通过 DetPatch 返回变更，主线程按
        metric -> ocr 的明确优先级单点顺序合并，杜绝同一份 det 的并发写。
        """
        from concurrent.futures import ThreadPoolExecutor

        pool = getattr(self, "_parallel_stage_pool", None)
        if pool is None:
            with self._get_cache_lock():
                pool = getattr(self, "_parallel_stage_pool", None)
                if pool is None:
                    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="RecStage")
                    self._parallel_stage_pool = pool
        base_snapshot = _snapshot_detections(detections)
        metric_work = _snapshot_detections(base_snapshot)
        ocr_work = _snapshot_detections(base_snapshot)
        fut_m = pool.submit(_stage_worker, lambda: SlotMetricMatcher.run_metric_stage(
            self, frame, metric_work, run_metric=True, season_mgr=season_mgr))
        # 度量依赖型复核（弹窗标题栏 / 商店名牌）必须延后到主线程合并后再跑，
        # 否则子线程读不到 metric 写入的 is_empty / similarity / match_quality。
        fut_o = pool.submit(_stage_worker, lambda: SlotOcrPipeline.run_ocr_stage(
            self, frame, ocr_work, defer_metric_dependent=True))
        m_ok, _metric_applied, metric_extra, metric_ms, m_reason = _collect_future(fut_m)
        o_ok, ocr_results, ocr_extra, ocr_ms, o_reason = _collect_future(fut_o)
        stage_outcomes: List[StageOutcome] = []
        if m_ok:
            stage_outcomes.append(StageOutcome("metric", "ok", "", metric_ms))
        else:
            logger.warning("识别子阶段 metric 失败（已隔离）: %s", m_reason)
            metric_extra = {"metric_error": m_reason}
            stage_outcomes.append(StageOutcome("metric", "failed", m_reason, metric_ms))
        if o_ok:
            stage_outcomes.append(StageOutcome("ocr", "ok", "", ocr_ms))
        else:
            logger.warning("识别子阶段 ocr 失败（已隔离）: %s", o_reason)
            ocr_extra = {"ocr_error": o_reason}
            stage_outcomes.append(StageOutcome("ocr", "failed", o_reason, ocr_ms))
            ocr_results = ocr_results if isinstance(ocr_results, list) else []
        # 主线程单点合并：metric 补丁先应用，ocr 补丁后应用（后者覆盖同名键）
        patches: List[DetPatch] = []
        if m_ok:
            patches.extend(_diff_det_patches(base_snapshot, metric_work, "metric"))
        if o_ok:
            patches.extend(_diff_det_patches(base_snapshot, ocr_work, "ocr"))
        merge_det_patches(detections, patches)
        if not m_ok:
            _mark_stage_degraded(detections, "metric", m_reason)
        metric_extra["det_patches"] = len(patches)
        if isinstance(ocr_extra, dict):
            ocr_extra.pop("_ocr_secondary_deferred", None)
        # metric 补丁合并 → 单线程补跑 ocr_nameplate（显式优先级，无竞态）
        if o_ok:
            t_sec = time.perf_counter()
            try:
                sec_results, sec_extra = SlotOcrPipeline.run_ocr_secondary_stage(self, frame, detections)
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                logger.warning("识别子阶段 ocr_nameplate 失败（已隔离）: %s", reason)
                stage_outcomes.append(StageOutcome("ocr_nameplate", "failed", reason, 0.0))
            else:
                ocr_results = list(ocr_results or []) + list(sec_results or [])
                for key, value in (sec_extra or {}).items():
                    if key == "_special_header_ocr":
                        prev = str(ocr_extra.get(key) or "").strip()
                        ocr_extra[key] = f"{prev} {value}".strip()
                    else:
                        ocr_extra.setdefault(key, value)
                stage_outcomes.append(StageOutcome(
                    "ocr_nameplate", "ok", "", max(0.0, (time.perf_counter() - t_sec) * 1000.0)))
        return ocr_results, metric_extra, ocr_extra, metric_ms, ocr_ms, stage_outcomes

    def _run_serial_stages(self, frame: np.ndarray, detections: List[Dict[str, Any]], season_mgr: Any,
                           run_metric: bool, can_run_ocr: bool
                           ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any], float, float, List[StageOutcome]]:
        """度量/OCR 不可并行（或其中之一被关闭）时的串行单点执行通道。"""
        stage_outcomes: List[StageOutcome] = []
        metric_extra: Dict[str, Any] = {}
        ocr_extra: Dict[str, Any] = {}
        ocr_results: List[Dict[str, Any]] = []
        t_metric_start = time.perf_counter()
        try:
            _metric_applied, metric_extra = SlotMetricMatcher.run_metric_stage(
                self, frame, detections, run_metric=run_metric, season_mgr=season_mgr)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            logger.warning("识别子阶段 metric 失败（已隔离）: %s", reason)
            metric_extra = {"metric_error": reason}
            stage_outcomes.append(StageOutcome("metric", "failed", reason, 0.0))
            _mark_stage_degraded(detections, "metric", reason)
        else:
            stage_outcomes.append(StageOutcome("metric", "ok", "", 0.0))
        metric_ms = max(0.0, (time.perf_counter() - t_metric_start) * 1000.0)
        last = stage_outcomes[-1]
        stage_outcomes[-1] = StageOutcome(last.stage, last.status, last.reason, metric_ms)

        t_ocr_start = time.perf_counter()
        if can_run_ocr:
            try:
                ocr_results, ocr_extra = SlotOcrPipeline.run_ocr_stage(self, frame, detections)
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                logger.warning("识别子阶段 ocr 失败（已隔离）: %s", reason)
                ocr_extra = {"ocr_error": reason}
                stage_outcomes.append(StageOutcome("ocr", "failed", reason, 0.0))
                ocr_results = []
            else:
                stage_outcomes.append(StageOutcome("ocr", "ok", "", 0.0))
        else:
            ocr_extra = {}
            stage_outcomes.append(StageOutcome("ocr", "skipped", "ocr_disabled", 0.0))
        ocr_ms = max(0.0, (time.perf_counter() - t_ocr_start) * 1000.0)
        if stage_outcomes[-1].stage == "ocr":
            last = stage_outcomes[-1]
            stage_outcomes[-1] = StageOutcome(last.stage, last.status, last.reason, ocr_ms)
        return ocr_results, metric_extra, ocr_extra, metric_ms, ocr_ms, stage_outcomes

    def recognize(
        self,
        frame: Optional[np.ndarray],
        run_ocr: bool = True,
        run_metric: bool = True,
        skip_if_static: bool = False,
        diff_thresh: float = 0.6,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """默认快路径全要素识别（源头统一归一化判空与名称属性，记录真实子阶段耗时）"""
        empty_res: Dict[str, Any] = {
            "detections": [], "ocr_results": [], "resolution": (1920, 1080), "extra_info": {},
            "timing_ms": {"yolo_ms": 0.0, "metric_ms": 0.0, "ocr_ms": 0.0},
        }
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim != 3:
            return empty_res
        h, w = frame.shape[:2]
        empty_res["resolution"] = (w, h)
        if getattr(self, "yolo_model", None) is None:
            return empty_res

        cur_flags = (bool(run_ocr), bool(run_metric))
        lock = self._get_cache_lock()
        if skip_if_static:
            is_static = self.is_static_frame(frame, diff_thresh=diff_thresh)
            with lock:
                last_res = getattr(self, "_last_recognition_result", None)
                if is_static and last_res is not None and getattr(self, "_last_recognition_flags", None) == cur_flags:
                    # 缓存只读快照 + 轻量结构化克隆返回：避免 4Hz 热路径反复 deepcopy 整份结果
                    return _clone_recognition_result(last_res)
        else:
            thumb = self._downsample_gray_thumb(frame, ensure_own=True)
            with lock:
                self._last_frame_gray_thumb = thumb

        t_yolo_start = time.perf_counter()
        detections: List[Dict[str, Any]] = []
        for cid, conf, (x1, y1, x2, y2), cname in self._iter_yolo_boxes(frame, h, w):
            detections.append({
                "class_id": cid, "class_name": cname, "cn_name": CLASS_CN_NAMES.get(cid, cname),
                "conf": round(conf, 4), "box": [x1, y1, x2, y2],
                "center": [int(round((x1 + x2) / 2.0)), int(round((y1 + y2) / 2.0))],
                "name": "", "similarity": 0.0, "is_empty": False, "category": "",
                "raw_label": "", "match": None, "ocr": None,
            })
        yolo_ms = max(0.0, (time.perf_counter() - t_yolo_start) * 1000.0)
        season_mgr = get_season_manager()
        can_run_ocr = bool(run_ocr and getattr(self, "ocr_engine", None) is not None)
        can_run_metric = bool(run_metric and getattr(self, "metric_engine", None) is not None)
        if can_run_metric and can_run_ocr:
            ocr_results, metric_extra, ocr_extra, metric_ms, ocr_ms, stage_outcomes = self._run_parallel_stages(
                frame, detections, season_mgr)
        else:
            ocr_results, metric_extra, ocr_extra, metric_ms, ocr_ms, stage_outcomes = self._run_serial_stages(
                frame, detections, season_mgr, run_metric, can_run_ocr)
        extra_info: Dict[str, Any] = {}
        extra_info.update(metric_extra)
        extra_info.update(ocr_extra)
        extra_info["stages"] = [outcome.to_dict() for outcome in stage_outcomes]
        extra_info["degraded"] = any(outcome.status in ("failed", "degraded") for outcome in stage_outcomes)
        timing_ms = {"yolo_ms": round(yolo_ms, 3), "metric_ms": round(metric_ms, 3), "ocr_ms": round(ocr_ms, 3)}
        extra_info["timing_ms"] = dict(timing_ms)
        result = {"detections": detections, "ocr_results": ocr_results, "resolution": (w, h),
                  "extra_info": extra_info, "timing_ms": timing_ms}
        if not extra_info.get("degraded"):
            with lock:
                # 缓存只读快照：两层浅克隆（不 deepcopy 大数组），与返回对象彻底解耦
                self._last_recognition_result = _clone_recognition_result(result)
                self._last_recognition_flags = cur_flags
        return result

    def recognize_rois_ocr(self, frame: np.ndarray,
                           boxes_or_detections: List[Union[List[int], Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """B 类预留：按需局部 OCR，先查 _roi_ocr_memo，未命中且 det_skip 开启时走批量旁路。"""
        return SlotOcrPipeline.recognize_rois_ocr(self, frame, boxes_or_detections)

    def estimate_star_from_roi(self, frame: np.ndarray, box: Sequence[float]) -> Dict[int, float]:
        """B 类预留：局部星标 ROI HSV 金/银星级后验概率估计通道。"""
        return SlotMetricMatcher.estimate_star_from_roi(frame, box)

    def draw_detections(self, frame: np.ndarray, detections: List[Dict[str, Any]], *args: Any, **kwargs: Any) -> np.ndarray:
        return FrameReporter.draw_detections(self, frame, detections, *args, **kwargs)

    def _render_full_annotations(self, frame: np.ndarray, targets: List[Dict[str, Any]], capture_ms: float = 0.0,
                                 yolo_ms: float = 0.0, metric_ms: float = 0.0, ocr_ms: float = 0.0) -> np.ndarray:
        return FrameReporter.render_full_annotations(self, frame, targets, capture_ms, yolo_ms, metric_ms, ocr_ms)

    def capture_frame(self, prefer_game: bool = True, custom_image: Optional[str] = None,
                      allow_desktop_fallback: bool = True) -> Tuple[Optional[np.ndarray], str, float]:
        return YoloRuntime.capture_frame(self, prefer_game=prefer_game, custom_image=custom_image,
                                         allow_desktop_fallback=allow_desktop_fallback)

    def process_and_identify(self, frame: Optional[np.ndarray], source_name: str = "capture",
                             capture_ms: float = 0.0, fast_mode: bool = False,
                             save_session: Optional[bool] = None, write_preview_file: Optional[bool] = None,
                             render_annotations: bool = True) -> Optional[Dict[str, Any]]:
        return FrameReporter.process_and_identify(
            self, frame, source_name=source_name, capture_ms=capture_ms, fast_mode=fast_mode,
            save_session=save_session, write_preview_file=write_preview_file, render_annotations=render_annotations)

    def release(self) -> None:
        YoloRuntime.release(self)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="视觉感知引擎独立调试入口")
    parser.add_argument("--test-image", type=str, default=None, help="离线测试图片路径")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    args = parser.parse_args(list(argv) if argv is not None else sys.argv[1:])
    recognizer = LiveGameRecognizer(conf_thresh=args.conf)
    if args.test_image:
        mat, src, _cost = recognizer.capture_frame(custom_image=args.test_image)
        if mat is not None:
            print("识别成功:", recognizer.recognize(mat))
        else:
            print(f"读取图片失败: {src}")


__all__ = [
    "LiveGameRecognizer", "CLASS_NAMES", "CLASS_CN_NAMES", "COLOR_PALETTE", "OCR_ENABLED_CLASSES",
    "parse_population_text", "parse_ocr_decision", "encode_frame_to_bytes_io", "ChineseLabelDrawer",
    "generate_html_report", "print_terminal_summary", "main",
]


if __name__ == "__main__":
    main()