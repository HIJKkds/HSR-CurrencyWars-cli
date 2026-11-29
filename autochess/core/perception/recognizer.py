# -*- coding: utf-8 -*-
"""
core/perception/recognizer.py - 视觉感知全要素识别中枢门面 (Facade)

内部实现拆分于 `core/perception/_recognizer/`：
- `yolo_runtime.py`: YOLO 模型初始化、设备切换、取框推理、静态帧判定与采帧；
- `slot_ocr_pipeline.py`: 局部/批量 Det-skip OCR 识别、混淆纠偏与语义解析；
- `slot_metric_matcher.py`: DeepMetric 槽位与装备向量检索、星标 HSV 估计 (B 类预留)；
- `frame_reporter.py`: 帧标注渲染、内存编码、真实分段耗时统计与会话报告导出。
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import copy
import logging
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from core.infra.config import (
    get_captures_dir,
    get_gallery_dir,
    get_yolo_weights,
)
from core.perception.html_reporter import generate_html_report, print_terminal_summary
from core.perception.visualizer import (
    COLOR_PALETTE,
    ChineseLabelDrawer,
)
from core.perception._recognizer.frame_reporter import (
    FrameReporter,
    encode_frame_to_bytes_io,
)
from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher
from core.perception._recognizer.slot_ocr_pipeline import (
    SlotOcrPipeline,
    _clean_numeric_tokens,
    _is_single_line_flat_box,
    parse_ocr_decision,
    parse_population_text,
)
from core.perception._recognizer.yolo_runtime import (
    BOARD_UNIT_CLASSES,
    CHARACTER_SLOT_CLASSES,
    CLASS_CN_NAMES,
    CLASS_NAMES,
    ITEM_SLOT_CLASSES,
    OCR_ENABLED_CLASSES,
    SHOP_CARD_CLASSES,
    YoloRuntime,
)
from core.season.manager import get_season_manager
from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("LiveGameRecognizer")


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
    ) -> None:
        self.yolo_weights = Path(yolo_weights or get_yolo_weights())
        self.gallery_dir = Path(gallery_dir or get_gallery_dir())
        self.conf_thresh = float(conf_thresh)
        self._explicit_btn_battle_conf: Optional[float] = (
            None if btn_battle_conf is None else float(btn_battle_conf)
        )
        self.iou_thresh = float(iou_thresh)
        self.device = self._resolve_device_str(device)
        self._explicit_backbone_type: Optional[str] = (
            None if backbone_type is None else str(backbone_type)
        )
        raw_backbone = self._explicit_backbone_type or getattr(GLOBAL_SETTINGS.deep_metric, "backbone", "dinov2")
        # 通用跨硬件提速路由：未显式指定 backbone 且在纯 CPU / DirectML / OpenVINO 上运行时，
        # 若存在蒸馏轻量 ONNX（metric_mobilenetv3.onnx），自动选用 mobilenet_v3，避免 CPU 跑 ViT 耗时 >3s
        if self._explicit_backbone_type is None and str(self.device).lower() in ("cpu", "dml", "directml", "openvino"):
            mn_onnx = self.gallery_dir.parent / "models" / "metric_mobilenetv3.onnx"
            if mn_onnx.exists():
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
            cpu_threads
            if cpu_threads is not None
            else (
                getattr(vision_cfg, "cpu_threads", None)
                or getattr(dm_cfg, "cpu_threads", None)
                or getattr(GLOBAL_SETTINGS, "cpu_threads", None)
                or 4
            )
        )
        self.cpu_threads = max(1, int(raw_threads))

        self._explicit_prefer_onnx: Optional[bool] = (
            None if prefer_onnx is None else bool(prefer_onnx)
        )
        if prefer_onnx is not None:
            self.prefer_onnx = bool(prefer_onnx)
        else:
            v_pref = getattr(vision_cfg, "prefer_onnx", None)
            if v_pref is not None:
                self.prefer_onnx = bool(v_pref)
            else:
                self.prefer_onnx = bool(getattr(dm_cfg, "prefer_onnx", False))

        raw_imgsz = (
            yolo_imgsz
            if yolo_imgsz is not None
            else (
                getattr(vision_cfg, "yolo_imgsz", None)
                or getattr(det_cfg, "yolo_imgsz", None)
                or getattr(GLOBAL_SETTINGS, "yolo_imgsz", None)
                or 1280
            )
        )
        self.yolo_imgsz = max(32, int(raw_imgsz))

        self.yolo_model: Any = None
        self._yolo_loaded_from_weights: bool = False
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

    def _get_cache_lock(self) -> threading.RLock:
        """懒加载缓存互斥锁，兼容测试中通过 __new__ 跳过 __init__ 构造的实例"""
        lock = getattr(self, "_cache_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._cache_lock = lock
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
        SlotMetricMatcher.init_metric_engine(self)

    def _sync_metric_config(self) -> None:
        SlotMetricMatcher.sync_metric_config(self)

    def _init_ocr_engine(self) -> None:
        SlotOcrPipeline.init_ocr_engine(self)

    def switch_device(self, device: str, cpu_threads: int = 4) -> None:
        """动态切换整套感知引擎 (YOLO / DeepMetric / RapidOCR) 在 CPU 与 CUDA 间运行。"""
        YoloRuntime.switch_device(self, device, cpu_threads=cpu_threads)

    def _call_ocr_single(
        self,
        frame: np.ndarray,
        box_i: List[int],
        mode: str,
        det_skip: bool,
        clean_conf: bool,
    ) -> Any:
        return SlotOcrPipeline.call_ocr_single(self, frame, box_i, mode, det_skip, clean_conf)

    def _compute_ocr_cache_key(
        self,
        frame: np.ndarray,
        eff_box: Sequence[float],
        mode: str,
        det_skip: bool,
        clean_conf: bool,
    ) -> Optional[Tuple[List[int], Tuple[Any, ...]]]:
        return SlotOcrPipeline.compute_ocr_cache_key(frame, eff_box, mode, det_skip, clean_conf)

    def _ocr_roi_cached(
        self,
        frame: np.ndarray,
        box: Optional[Sequence[float]] = None,
        mode: str = "text",
        *,
        bbox: Optional[Sequence[float]] = None,
        det_skip_override: Optional[bool] = None,
    ) -> Any:
        return SlotOcrPipeline.ocr_roi_cached(
            self, frame, box=box, mode=mode, bbox=bbox, det_skip_override=det_skip_override
        )

    def _init_capture(self) -> None:
        YoloRuntime.init_capture(self)

    def warmup_engines(self, runs: int = 2) -> Dict[str, int]:
        """执行全零张量预热 (默认 2 次)，消除 ORT / CUDA / DirectML 首帧抖动。"""
        n_runs = max(1, int(runs))
        counts: Dict[str, int] = {"yolo": 0, "arcface": 0, "empty_head": 0, "metric": 0}
        yolo = getattr(self, "yolo_model", None)
        if yolo is not None:
            detect_fn = getattr(yolo, "detect_boxes", None)
            if callable(detect_fn):
                dummy_frame = np.zeros((360, 640, 3), dtype=np.uint8)
                for _ in range(n_runs):
                    try:
                        list(detect_fn(dummy_frame, conf_thresh=self.conf_thresh, btn_battle_conf=self.btn_battle_conf, iou_thresh=self.iou_thresh, imgsz=getattr(self, "yolo_imgsz", None)))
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

        me = getattr(self, "metric_engine", None)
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
            "detections": [],
            "ocr_results": [],
            "resolution": (1920, 1080),
            "extra_info": {},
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
                last_flags = getattr(self, "_last_recognition_flags", None)
                if is_static and last_res is not None and last_flags == cur_flags:
                    return copy.deepcopy(last_res)
        else:
            thumb = self._downsample_gray_thumb(frame, ensure_own=True)
            with lock:
                self._last_frame_gray_thumb = thumb

        t_yolo_start = time.perf_counter()
        detections: List[Dict[str, Any]] = []
        for cid, conf, (x1, y1, x2, y2), cname in self._iter_yolo_boxes(frame, h, w):
            detections.append({
                "class_id": cid,
                "class_name": cname,
                "cn_name": CLASS_CN_NAMES.get(cid, cname),
                "conf": round(conf, 4),
                "box": [x1, y1, x2, y2],
                "center": [int(round((x1 + x2) / 2.0)), int(round((y1 + y2) / 2.0))],
                "name": "",
                "similarity": 0.0,
                "is_empty": False,
                "category": "",
                "raw_label": "",
                "match": None,
                "ocr": None,
            })
        yolo_ms = max(0.0, (time.perf_counter() - t_yolo_start) * 1000.0)

        season_mgr = get_season_manager()
        extra_info: Dict[str, Any] = {}

        ocr_results: List[Dict[str, Any]] = []
        can_run_ocr = bool(run_ocr and getattr(self, "ocr_engine", None) is not None)
        can_run_metric = bool(run_metric and getattr(self, "metric_engine", None) is not None)

        if can_run_metric and can_run_ocr:
            # GPU DeepMetric 与 CPU RapidOCR 作用于完全不相交的检测框集合，双线程并行重叠耗时！
            from concurrent.futures import ThreadPoolExecutor

            pool = getattr(self, "_parallel_stage_pool", None)
            if pool is None:
                pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="RecStage")
                self._parallel_stage_pool = pool

            def _timed_metric() -> Tuple[bool, Dict[str, Any], float]:
                ts = time.perf_counter()
                applied, m_ext = SlotMetricMatcher.run_metric_stage(
                    self, frame, detections, run_metric=True, season_mgr=season_mgr
                )
                return applied, m_ext, max(0.0, (time.perf_counter() - ts) * 1000.0)

            def _timed_ocr() -> Tuple[List[Dict[str, Any]], Dict[str, Any], float]:
                ts = time.perf_counter()
                o_res, o_ext = SlotOcrPipeline.run_ocr_stage(self, frame, detections)
                return o_res, o_ext, max(0.0, (time.perf_counter() - ts) * 1000.0)

            fut_m = pool.submit(_timed_metric)
            fut_o = pool.submit(_timed_ocr)
            _metric_applied, metric_extra, metric_ms = fut_m.result()
            ocr_results, ocr_extra, ocr_ms = fut_o.result()
            extra_info.update(metric_extra)
            extra_info.update(ocr_extra)
        else:
            t_metric_start = time.perf_counter()
            _metric_applied, metric_extra = SlotMetricMatcher.run_metric_stage(
                self, frame, detections, run_metric=run_metric, season_mgr=season_mgr
            )
            metric_ms = max(0.0, (time.perf_counter() - t_metric_start) * 1000.0)
            extra_info.update(metric_extra)

            t_ocr_start = time.perf_counter()
            if can_run_ocr:
                ocr_results, ocr_extra = SlotOcrPipeline.run_ocr_stage(self, frame, detections)
                extra_info.update(ocr_extra)
            ocr_ms = max(0.0, (time.perf_counter() - t_ocr_start) * 1000.0)

        timing_ms = {
            "yolo_ms": round(yolo_ms, 3),
            "metric_ms": round(metric_ms, 3),
            "ocr_ms": round(ocr_ms, 3),
        }
        extra_info["timing_ms"] = dict(timing_ms)

        result = {
            "detections": detections,
            "ocr_results": ocr_results,
            "resolution": (w, h),
            "extra_info": extra_info,
            "timing_ms": timing_ms,
        }
        with lock:
            self._last_recognition_result = copy.deepcopy(result)
            self._last_recognition_flags = cur_flags
        return result

    def recognize_rois_ocr(
        self,
        frame: np.ndarray,
        boxes_or_detections: List[Union[List[int], Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        """B 类预留：按需局部 OCR，先查 _roi_ocr_memo，未命中且 det_skip 开启时走批量旁路。"""
        return SlotOcrPipeline.recognize_rois_ocr(self, frame, boxes_or_detections)

    def estimate_star_from_roi(self, frame: np.ndarray, box: Sequence[float]) -> Dict[int, float]:
        """B 类预留：局部星标 ROI HSV 金/银星级后验概率估计通道。"""
        return SlotMetricMatcher.estimate_star_from_roi(frame, box)

    def draw_detections(
        self, frame: np.ndarray, detections: List[Dict[str, Any]], *args: Any, **kwargs: Any
    ) -> np.ndarray:
        return FrameReporter.draw_detections(self, frame, detections, *args, **kwargs)

    def _render_full_annotations(
        self,
        frame: np.ndarray,
        targets: List[Dict[str, Any]],
        capture_ms: float = 0.0,
        yolo_ms: float = 0.0,
        metric_ms: float = 0.0,
        ocr_ms: float = 0.0,
    ) -> np.ndarray:
        return FrameReporter.render_full_annotations(
            self, frame, targets, capture_ms, yolo_ms, metric_ms, ocr_ms
        )

    def capture_frame(
        self,
        prefer_game: bool = True,
        custom_image: Optional[str] = None,
        allow_desktop_fallback: bool = True,
    ) -> Tuple[Optional[np.ndarray], str, float]:
        return YoloRuntime.capture_frame(
            self,
            prefer_game=prefer_game,
            custom_image=custom_image,
            allow_desktop_fallback=allow_desktop_fallback,
        )

    def process_and_identify(
        self,
        frame: Optional[np.ndarray],
        source_name: str = "capture",
        capture_ms: float = 0.0,
        fast_mode: bool = False,
        save_session: Optional[bool] = None,
        write_preview_file: Optional[bool] = None,
        render_annotations: bool = True,
    ) -> Optional[Dict[str, Any]]:
        return FrameReporter.process_and_identify(
            self,
            frame,
            source_name=source_name,
            capture_ms=capture_ms,
            fast_mode=fast_mode,
            save_session=save_session,
            write_preview_file=write_preview_file,
            render_annotations=render_annotations,
        )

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
            res = recognizer.recognize(mat)
            print("识别成功:", res)
        else:
            print(f"读取图片失败: {src}")


__all__ = [
    "LiveGameRecognizer",
    "CLASS_NAMES",
    "CLASS_CN_NAMES",
    "COLOR_PALETTE",
    "OCR_ENABLED_CLASSES",
    "parse_population_text",
    "parse_ocr_decision",
    "encode_frame_to_bytes_io",
    "ChineseLabelDrawer",
    "generate_html_report",
    "print_terminal_summary",
    "main",
]


if __name__ == "__main__":
    main()
