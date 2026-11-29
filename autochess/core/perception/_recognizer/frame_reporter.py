# -*- coding: utf-8 -*-
"""
core/perception/_recognizer/frame_reporter.py - 帧标注渲染、内存图像编码与结构化诊断报告生成
"""
from __future__ import annotations

import datetime
import io
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from core.perception.html_reporter import generate_html_report
from core.perception.metric_engine import imread_unicode
from core.perception.visualizer import (
    COLOR_PALETTE,
    ChineseLabelDrawer,
    build_overview_comparison_board,
    build_pair_comparison_card,
    render_full_annotations,
)


def encode_frame_to_bytes_io(frame: np.ndarray, ext: str = ".jpg") -> io.BytesIO:
    """将 OpenCV ndarray 图像在纯内存中编码为 io.BytesIO 缓冲区（不触及磁盘）。"""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("frame must be a non-empty numpy.ndarray")
    norm_ext = str(ext or ".jpg").strip()
    if not norm_ext.startswith("."):
        norm_ext = f".{norm_ext}"
    ok, encoded = cv2.imencode(norm_ext, frame)
    if not ok or encoded is None:
        raise RuntimeError(f"cv2.imencode failed for extension '{norm_ext}'")
    buf = io.BytesIO(encoded.tobytes())
    buf.seek(0)
    return buf


class FrameReporter:
    """帧渲染、分段耗时统计与离线会话导出器"""

    @staticmethod
    def draw_detections(
        owner: Any,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        *args: Any,
        **kwargs: Any,
    ) -> np.ndarray:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return frame
        vis = frame.copy()
        drawer = getattr(owner, "font_drawer", None) or ChineseLabelDrawer()
        for det in detections:
            box = det.get("box", [0, 0, 0, 0])
            cid = int(det.get("class_id", 0))
            color = COLOR_PALETTE.get(cid, (0, 255, 0))
            x1, y1, x2, y2 = [int(v) for v in box[:4]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            name = det.get("name") or det.get("cn_name") or det.get("class_name", "")
            conf = float(det.get("conf", 0.0))
            sim = float(det.get("similarity", 0.0))
            label = f"{name} ({conf:.2f}|{sim:.2f})" if sim > 0 else f"{name} {conf:.2f}"
            vis = drawer.draw_banner_text(vis, label, (x1, max(0, y1 - 18)), font_size=14)
        return vis

    @staticmethod
    def render_full_annotations(
        owner: Any,
        frame: np.ndarray,
        targets: List[Dict[str, Any]],
        capture_ms: float = 0.0,
        yolo_ms: float = 0.0,
        metric_ms: float = 0.0,
        ocr_ms: float = 0.0,
    ) -> np.ndarray:
        drawer = getattr(owner, "font_drawer", None) or ChineseLabelDrawer()
        return render_full_annotations(
            drawer,
            frame,
            targets,
            capture_ms,
            yolo_ms,
            metric_ms,
            ocr_ms,
            device_str=getattr(owner, "device", "cpu"),
        )

    @classmethod
    def process_and_identify(
        cls,
        owner: Any,
        frame: Optional[np.ndarray],
        source_name: str = "capture",
        capture_ms: float = 0.0,
        fast_mode: bool = False,
        save_session: Optional[bool] = None,
        write_preview_file: Optional[bool] = None,
        render_annotations: bool = True,
    ) -> Optional[Dict[str, Any]]:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim != 3:
            return None

        t0 = time.perf_counter()
        raw_result = owner.recognize(frame)
        pipeline_ms = (time.perf_counter() - t0) * 1000.0

        extra_info = raw_result.get("extra_info", {}) or {}
        timing_raw = raw_result.get("timing_ms") or extra_info.get("timing_ms") or {}
        if isinstance(timing_raw, dict) and timing_raw:
            yolo_ms = float(timing_raw.get("yolo_ms", pipeline_ms) or 0.0)
            metric_ms = float(timing_raw.get("metric_ms", 0.0) or 0.0)
            ocr_ms = float(timing_raw.get("ocr_ms", 0.0) or 0.0)
        else:
            yolo_ms = pipeline_ms
            metric_ms = 0.0
            ocr_ms = 0.0

        detections = raw_result.get("detections", [])
        w, h = raw_result.get("resolution", (frame.shape[1], frame.shape[0]))
        targets = [{**det, "index": i} for i, det in enumerate(detections, 1)]

        should_save = getattr(owner, "save_session_default", False) if save_session is None else bool(save_session)
        should_write_preview = (
            bool(getattr(owner, "write_preview_default", True))
            if write_preview_file is None
            else bool(write_preview_file)
        )

        if not render_annotations and not should_save and not should_write_preview:
            annotated_frame = frame
        else:
            render_fn = getattr(owner, "_render_full_annotations", None)
            annotated_frame = (
                render_fn(frame, targets, capture_ms, yolo_ms, metric_ms, ocr_ms)
                if callable(render_fn)
                else cls.draw_detections(owner, frame, targets)
            )

        now = datetime.datetime.now()
        timestamp = now.strftime("%Y%m%d_%H%M%S")

        report: Dict[str, Any] = {
            "source": source_name,
            "timestamp": timestamp,
            "datetime": now.isoformat(),
            "resolution": {"width": w, "height": h},
            "performance": {
                "capture_ms": capture_ms,
                "yolo_infer_ms": round(yolo_ms, 3),
                "deep_metric_ms": round(metric_ms, 3),
                "ocr_infer_ms": round(ocr_ms, 3),
                "total_pipeline_ms": round(pipeline_ms + capture_ms, 3),
            },
            "timing_ms": {
                "yolo_ms": round(yolo_ms, 3),
                "metric_ms": round(metric_ms, 3),
                "ocr_ms": round(ocr_ms, 3),
            },
            "detections": targets,
            "ocr_results": raw_result.get("ocr_results", []),
            "extra_info": extra_info,
            "raw_frame": frame,
            "annotated_frame": annotated_frame,
            "session_dir": "",
            "report_path": "",
            "annotated_path": "",
        }

        if should_save:
            session_dir = owner.output_base / "sessions" / f"session_{timestamp}"
            for sub in ("crops", "matched_gallery", "comparisons"):
                (session_dir / sub).mkdir(parents=True, exist_ok=True)

            ann_path = session_dir / "annotated_capture.png"
            cv2.imencode(".png", frame)[1].tofile(str(session_dir / "raw_capture.png"))
            cv2.imencode(".png", annotated_frame)[1].tofile(str(ann_path))

            drawer = getattr(owner, "font_drawer", None) or ChineseLabelDrawer()
            records: List[Dict[str, Any]] = []

            for t in targets:
                idx = t["index"]
                x1, y1, x2, y2 = t["box"]
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    crop_rel = f"crops/{idx:02d}_{t['class_name']}.png"
                    cv2.imencode(".png", crop)[1].tofile(str(session_dir / crop_rel))
                    t["crop_file"] = crop_rel

                    m_info = t.get("match") or {}
                    tmpl_p = m_info.get("template_path", "") if isinstance(m_info, dict) else ""
                    gal_img = imread_unicode(tmpl_p) if tmpl_p and Path(tmpl_p).exists() else None
                    if gal_img is None or gal_img.size == 0:
                        gal_img = np.full_like(crop, 128)

                    gal_rel = f"matched_gallery/{idx:02d}_gallery.png"
                    cv2.imencode(".png", gal_img)[1].tofile(str(session_dir / gal_rel))
                    t["gallery_template_file"] = gal_rel

                    comp_rel = f"comparisons/{idx:02d}_comparison.png"
                    build_pair_comparison_card(
                        drawer,
                        crop,
                        gal_img,
                        t.get("name") or t.get("cn_name") or "",
                        t.get("name") or "-",
                        float(t.get("similarity", 0.0)),
                        float(t.get("conf", 0.0)),
                        session_dir / comp_rel,
                    )
                    t["comparison_card_file"] = comp_rel

                    records.append({
                        "index": idx,
                        "cn_name": t.get("cn_name", ""),
                        "crop_img": crop,
                        "gallery_img": gal_img,
                        "friendly_name": t.get("name") or "-",
                        "similarity": float(t.get("similarity", 0.0)),
                        "yolo_conf": float(t.get("conf", 0.0)),
                        "box": t.get("box", [0, 0, 0, 0]),
                    })

            build_overview_comparison_board(drawer, records, session_dir / "overview_comparison_board.png")
            generate_html_report(session_dir, report)

            report["session_dir"] = str(session_dir)
            report["report_path"] = str(session_dir / "report.html")
            report["annotated_path"] = str(ann_path)
        else:
            if should_write_preview:
                preview_path = owner.output_base / "live_preview.jpg"
                preview_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imencode(".jpg", annotated_frame)[1].tofile(str(preview_path))
                report["annotated_path"] = str(preview_path)

        return report


__all__ = [
    "encode_frame_to_bytes_io",
    "FrameReporter",
]
