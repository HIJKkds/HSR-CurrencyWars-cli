# -*- coding: utf-8 -*-
"""
autochess/tools/eval_vision_stratified.py - 离线截图分层视觉质量与逐类框数评估工具

功能：
1. 扫描指定离线截图目录（递归或平铺），调用 LiveGameRecognizer（或注入的识别器桩）执行识别；
2. 统计并输出逐类检测框数 (per_class_box_counts) 与各槽位识别质量指标 (slot_quality, 含 match_quality)；
3. 原子落盘为结构化 JSON 报告，供实机回放分层验收与 CI 比对。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import cv2
import numpy as np

_WORKING_ROOT = Path(__file__).resolve().parents[1]
_YOLO_ROOT = _WORKING_ROOT.parent / "YOLO"
for _p in (str(_WORKING_ROOT), str(_YOLO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.perception._recognizer.yolo_runtime import (
    CHARACTER_SLOT_CLASSES,
    CLASS_NAMES,
    ITEM_SLOT_CLASSES,
)

try:
    from utils.image_io import imread_unicode
except ImportError:
    def imread_unicode(file_path: Union[str, Path], flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
        p_str = str(file_path)
        if not os.path.isfile(p_str):
            return None
        buf = np.fromfile(p_str, dtype=np.uint8)
        return cv2.imdecode(buf, flags) if buf.size > 0 else None

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
ALL_SLOT_CLASSES = sorted(set(CHARACTER_SLOT_CLASSES) | set(ITEM_SLOT_CLASSES))


def collect_image_paths(
    input_dir: Union[str, Path],
    *,
    recursive: bool = False,
    limit: int = 0,
) -> List[Path]:
    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"截图目录不存在: {root}")
    if root.is_file():
        return [root] if root.suffix.lower() in IMAGE_EXTS else []
    it: Iterable[Path] = root.rglob("*") if recursive else root.iterdir()
    paths = sorted(p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if limit > 0:
        paths = paths[:limit]
    return paths


def _summarize_numeric(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"mean": None, "p50": None, "p10": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def evaluate_frames(
    image_paths: Sequence[Union[str, Path]],
    recognizer: Any,
    *,
    run_ocr: bool = True,
    run_metric: bool = True,
) -> Dict[str, Any]:
    """对给定图像路径序列执行视觉识别并聚合逐类框数与槽位识别质量统计。"""
    all_class_names: List[str] = [CLASS_NAMES[k] for k in sorted(CLASS_NAMES.keys())]
    per_frame_class_counts: Dict[str, List[int]] = {cname: [] for cname in all_class_names}

    slot_buckets: Dict[str, Dict[str, Any]] = {}
    for sc in ALL_SLOT_CLASSES:
        slot_buckets[sc] = {
            "total_slots": 0,
            "non_empty_slots": 0,
            "empty_slots": 0,
            "low_confidence_slots": 0,
            "ocr_verified_slots": 0,
            "similarities": [],
            "non_empty_similarities": [],
            "mq_count": 0,
            "mq_uncertain_count": 0,
            "mq_cos_top1": [],
            "mq_cos_gap": [],
            "mq_backends": {},
        }

    timings: Dict[str, List[float]] = {"yolo_ms": [], "metric_ms": [], "ocr_ms": []}
    per_frame_records: List[Dict[str, Any]] = []
    processed_frames = 0
    failed_frames = 0
    total_detections = 0

    for raw_path in image_paths:
        img_path = Path(raw_path)
        frame = imread_unicode(img_path)
        if frame is None or getattr(frame, "size", 0) == 0:
            failed_frames += 1
            per_frame_records.append({"file": img_path.name, "error": "unreadable_image"})
            continue

        res = recognizer.recognize(frame, run_ocr=run_ocr, run_metric=run_metric) or {}
        dets = list(res.get("detections") or ())
        t_ms = res.get("timing_ms") or {}
        for tk in ("yolo_ms", "metric_ms", "ocr_ms"):
            if tk in t_ms and t_ms[tk] is not None:
                timings[tk].append(float(t_ms[tk]))

        frame_cls_counts: Dict[str, int] = {}
        frame_slot_non_empty = 0
        frame_slot_empty = 0
        frame_uncertain = 0

        for det in dets:
            cname = str(det.get("class_name") or "unknown")
            frame_cls_counts[cname] = frame_cls_counts.get(cname, 0) + 1
            if cname not in per_frame_class_counts:
                per_frame_class_counts[cname] = [0] * processed_frames

            if cname in ALL_SLOT_CLASSES:
                b = slot_buckets[cname]
                b["total_slots"] += 1
                is_empty = bool(det.get("is_empty", False)) or str(det.get("name") or "").lower() == "empty"
                sim = float(det.get("similarity", 0.0) or 0.0)
                b["similarities"].append(sim)
                if is_empty:
                    b["empty_slots"] += 1
                    frame_slot_empty += 1
                else:
                    b["non_empty_slots"] += 1
                    b["non_empty_similarities"].append(sim)
                    frame_slot_non_empty += 1
                if bool(det.get("low_confidence", False)):
                    b["low_confidence_slots"] += 1
                if bool(det.get("ocr_verified", False)):
                    b["ocr_verified_slots"] += 1

                mq = det.get("match_quality")
                if isinstance(mq, dict):
                    b["mq_count"] += 1
                    if bool(mq.get("uncertain", False)):
                        b["mq_uncertain_count"] += 1
                        frame_uncertain += 1
                    if mq.get("cos_top1") is not None:
                        b["mq_cos_top1"].append(float(mq["cos_top1"]))
                    if mq.get("cos_gap") is not None:
                        b["mq_cos_gap"].append(float(mq["cos_gap"]))
                    bk = str(mq.get("backend") or "unknown")
                    b["mq_backends"][bk] = b["mq_backends"].get(bk, 0) + 1

        for cname, lst in per_frame_class_counts.items():
            lst.append(frame_cls_counts.get(cname, 0))

        processed_frames += 1
        total_detections += len(dets)
        per_frame_records.append({
            "file": img_path.name,
            "resolution": list(res.get("resolution") or (frame.shape[1], frame.shape[0])),
            "total_detections": len(dets),
            "class_counts": frame_cls_counts,
            "slot_summary": {
                "non_empty": frame_slot_non_empty,
                "empty": frame_slot_empty,
                "uncertain": frame_uncertain,
            },
            "timing_ms": dict(t_ms),
        })

    per_class_box_counts: Dict[str, Dict[str, Any]] = {}
    for cname, counts in per_frame_class_counts.items():
        total_b = int(sum(counts))
        frames_with = int(sum(1 for c in counts if c > 0))
        per_class_box_counts[cname] = {
            "total_boxes": total_b,
            "frames_with_class": frames_with,
            "mean_boxes_per_frame": round(total_b / max(1, processed_frames), 4),
            "min_boxes_per_frame": int(min(counts)) if counts else 0,
            "max_boxes_per_frame": int(max(counts)) if counts else 0,
        }

    slot_quality: Dict[str, Any] = {}
    overall_slots = 0
    overall_non_empty = 0
    overall_empty = 0
    overall_low_conf = 0
    overall_ocr_verified = 0
    overall_non_empty_sims: List[float] = []
    overall_mq_count = 0
    overall_mq_uncertain = 0
    overall_mq_cos_top1: List[float] = []
    overall_mq_cos_gap: List[float] = []
    overall_mq_backends: Dict[str, int] = {}

    for sc, b in slot_buckets.items():
        overall_slots += b["total_slots"]
        overall_non_empty += b["non_empty_slots"]
        overall_empty += b["empty_slots"]
        overall_low_conf += b["low_confidence_slots"]
        overall_ocr_verified += b["ocr_verified_slots"]
        overall_non_empty_sims.extend(b["non_empty_similarities"])
        overall_mq_count += b["mq_count"]
        overall_mq_uncertain += b["mq_uncertain_count"]
        overall_mq_cos_top1.extend(b["mq_cos_top1"])
        overall_mq_cos_gap.extend(b["mq_cos_gap"])
        for bk, cnt in b["mq_backends"].items():
            overall_mq_backends[bk] = overall_mq_backends.get(bk, 0) + cnt

        sim_stats = _summarize_numeric(b["non_empty_similarities"])
        mq_cos1 = _summarize_numeric(b["mq_cos_top1"])
        mq_gap = _summarize_numeric(b["mq_cos_gap"])
        slot_quality[sc] = {
            "total_slots": b["total_slots"],
            "non_empty_slots": b["non_empty_slots"],
            "empty_slots": b["empty_slots"],
            "low_confidence_slots": b["low_confidence_slots"],
            "ocr_verified_slots": b["ocr_verified_slots"],
            "non_empty_similarity": sim_stats,
            "match_quality_stats": {
                "with_match_quality": b["mq_count"],
                "uncertain_count": b["mq_uncertain_count"],
                "uncertain_rate": round(b["mq_uncertain_count"] / max(1, b["mq_count"]), 4) if b["mq_count"] else 0.0,
                "cos_top1": mq_cos1,
                "cos_gap": mq_gap,
                "backend_counts": dict(b["mq_backends"]),
            },
        }

    slot_quality["overall"] = {
        "total_slots": overall_slots,
        "non_empty_slots": overall_non_empty,
        "empty_slots": overall_empty,
        "low_confidence_slots": overall_low_conf,
        "ocr_verified_slots": overall_ocr_verified,
        "non_empty_similarity": _summarize_numeric(overall_non_empty_sims),
        "match_quality_stats": {
            "with_match_quality": overall_mq_count,
            "uncertain_count": overall_mq_uncertain,
            "uncertain_rate": round(overall_mq_uncertain / max(1, overall_mq_count), 4) if overall_mq_count else 0.0,
            "cos_top1": _summarize_numeric(overall_mq_cos_top1),
            "cos_gap": _summarize_numeric(overall_mq_cos_gap),
            "backend_counts": overall_mq_backends,
        },
    }

    avg_timing = {
        k: (round(float(np.mean(v)), 3) if v else 0.0) for k, v in timings.items()
    }

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary": {
            "total_frames": len(image_paths),
            "processed_frames": processed_frames,
            "failed_frames": failed_frames,
            "total_detections": total_detections,
            "avg_timing_ms": avg_timing,
        },
        "per_class_box_counts": per_class_box_counts,
        "slot_quality": slot_quality,
        "per_frame": per_frame_records,
    }


def evaluate_directory(
    input_dir: Union[str, Path],
    *,
    recognizer: Any = None,
    output_json: Optional[Union[str, Path]] = None,
    recursive: bool = False,
    limit: int = 0,
    device: str = "auto",
    run_ocr: bool = True,
    run_metric: bool = True,
) -> Dict[str, Any]:
    """评估离线截图目录，返回统计字典并可选原子写入 JSON 文件。"""
    paths = collect_image_paths(input_dir, recursive=recursive, limit=limit)
    created_local = False
    if recognizer is None:
        from core.perception.recognizer import LiveGameRecognizer

        recognizer = LiveGameRecognizer(device=device, enable_ocr=run_ocr, enable_metric=run_metric)
        created_local = True

    try:
        report = evaluate_frames(paths, recognizer, run_ocr=run_ocr, run_metric=run_metric)
        report["input_dir"] = str(Path(input_dir).resolve())
    finally:
        if created_local and hasattr(recognizer, "release"):
            try:
                recognizer.release()
            except Exception:
                pass

    if output_json is not None:
        out_p = Path(output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
        tmp_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp_p), str(out_p))
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="离线截图分层视觉质量与逐类框数评估工具")
    parser.add_argument("--input-dir", required=True, help="离线截图目录路径")
    parser.add_argument("--output", default="", help="输出统计 JSON 路径（留空则打印至 stdout）")
    parser.add_argument("--recursive", action="store_true", help="递归扫描子目录")
    parser.add_argument("--limit", type=int, default=0, help="最多评估多少帧 (0=全部)")
    parser.add_argument("--device", type=str, default="auto", help="推理设备 (auto/cpu/cuda/dml)")
    parser.add_argument("--no-ocr", action="store_true", help="关闭 OCR 阶段")
    parser.add_argument("--no-metric", action="store_true", help="关闭特征匹配阶段")
    args = parser.parse_args(argv)

    report = evaluate_directory(
        args.input_dir,
        output_json=args.output or None,
        recursive=args.recursive,
        limit=max(0, int(args.limit)),
        device=args.device,
        run_ocr=not args.no_ocr,
        run_metric=not args.no_metric,
    )
    if args.output:
        print(json.dumps({"output": str(Path(args.output).resolve()), "summary": report["summary"]}, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
