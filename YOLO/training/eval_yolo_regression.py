# -*- coding: utf-8 -*-
"""
YOLO/training/eval_yolo_regression.py - 50 帧逐类召回与框数一致性回归门禁 (§3.1.4)

功能：
1. 加载基线 ONNX (默认 runs/my_model/weights/best.onnx) 与候选 ONNX，在验证图/实机截屏目录上运行对比；
2. 统计 15 类逐类框数差异 (baseline_total, candidate_total, delta, mean_abs_diff)；
3. 校验棋盘占用一致性 (slot_front + slot_bench 框数与基线/标注一致率)；
4. 校验 slot_item 零漏检（相对参考/标注不得少检）；
5. 原子落盘 reports/yolo_regression_diff.json，支持 --strict 作为上线晋升前硬门禁。
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

_YOLO_ROOT = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = _YOLO_ROOT.parent
if str(_YOLO_ROOT) not in sys.path:
    sys.path.insert(0, str(_YOLO_ROOT))
from deep_metric.paths import get_app_dir
_APP_ROOT = get_app_dir(_PROJECT_ROOT)
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from training.trainer_common import DEFAULT_YOLO_CLASS_NAMES

IMAGE_EXTS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
BOARD_OCCUPANCY_CLASSES: Tuple[str, ...] = ("slot_front", "slot_bench")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def _imread_unicode(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def collect_eval_frames(
    images_dir: Union[str, Path],
    *,
    val_txt: Optional[Union[str, Path]] = None,
    max_frames: int = 50,
) -> List[Path]:
    """收集用于回归评测的图像列表（优先 val_txt，若超限则均匀抽样至 max_frames）。"""
    img_dir = Path(images_dir)
    candidates: List[Path] = []
    if val_txt is not None and Path(val_txt).is_file():
        for raw in Path(val_txt).read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line:
                continue
            p = Path(line)
            if not p.is_file():
                p = img_dir / line.replace("\\", "/").rsplit("/", 1)[-1]
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                candidates.append(p)
    else:
        if img_dir.is_dir():
            candidates = sorted(
                p for p in img_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )

    limit = max(1, int(max_frames))
    if len(candidates) <= limit:
        return candidates
    indices = np.linspace(0, len(candidates) - 1, num=limit, dtype=int)
    return [candidates[int(i)] for i in indices]


def load_gt_class_counts(label_path: Optional[Path], class_names: Mapping[int, str] = DEFAULT_YOLO_CLASS_NAMES) -> Optional[Dict[str, int]]:
    if label_path is None or not label_path.is_file():
        return None
    counts: Dict[str, int] = {cname: 0 for cname in class_names.values()}
    for row in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        toks = row.strip().split()
        if len(toks) < 5:
            continue
        try:
            cid = int(float(toks[0]))
        except (TypeError, ValueError):
            continue
        cname = class_names.get(cid)
        if cname is not None:
            counts[cname] = counts.get(cname, 0) + 1
    return counts


def count_boxes_by_class(
    detections: Sequence[Tuple[int, float, Tuple[int, int, int, int], str]],
    class_names: Mapping[int, str] = DEFAULT_YOLO_CLASS_NAMES,
) -> Dict[str, int]:
    counts: Dict[str, int] = {cname: 0 for cname in class_names.values()}
    for cid, _conf, _box, cname in detections:
        resolved = cname or class_names.get(int(cid), f"class_{int(cid)}")
        counts[resolved] = counts.get(resolved, 0) + 1
    return counts


def evaluate_regression_pair(
    baseline_runner: Any,
    candidate_runner: Any,
    frame_paths: Sequence[Path],
    *,
    labels_dir: Optional[Union[str, Path]] = None,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    imgsz: Optional[int] = None,
    class_names: Mapping[int, str] = DEFAULT_YOLO_CLASS_NAMES,
    min_board_match_rate: float = 0.90,
    max_slot_item_miss_frames: int = 0,
) -> Dict[str, Any]:
    """对比基线与候选模型在多帧图像上的逐类框数一致性、棋盘占用一致性与 slot_item 零漏检。"""
    if not frame_paths:
        raise ValueError("未找到可用于回归评测的图像帧！")

    lbl_dir = Path(labels_dir) if labels_dir else None
    base_totals: collections.Counter[str] = collections.Counter()
    cand_totals: collections.Counter[str] = collections.Counter()
    abs_diffs: collections.Counter[str] = collections.Counter()
    gt_totals: collections.Counter[str] = collections.Counter()
    gt_available_frames = 0

    board_match_frames = 0
    board_mismatches: List[Dict[str, Any]] = []
    item_miss_frames = 0
    item_misses: List[Dict[str, Any]] = []
    ref_item_total = 0
    cand_item_matched_total = 0

    base_latencies_ms: List[float] = []
    cand_latencies_ms: List[float] = []
    per_frame_details: List[Dict[str, Any]] = []

    for img_p in frame_paths:
        mat = _imread_unicode(img_p)
        if mat is None:
            raise ValueError(f"无法读取评测图像: {img_p}")

        t0 = time.perf_counter()
        base_dets = baseline_runner.detect_boxes(mat, conf_thresh=conf_thresh, iou_thresh=iou_thresh, imgsz=imgsz)
        base_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        cand_dets = candidate_runner.detect_boxes(mat, conf_thresh=conf_thresh, iou_thresh=iou_thresh, imgsz=imgsz)
        cand_latencies_ms.append((time.perf_counter() - t1) * 1000.0)

        b_counts = count_boxes_by_class(base_dets, class_names=class_names)
        c_counts = count_boxes_by_class(cand_dets, class_names=class_names)
        gt_counts = load_gt_class_counts(lbl_dir / f"{img_p.stem}.txt", class_names=class_names) if lbl_dir else None

        for cname in class_names.values():
            bv = int(b_counts.get(cname, 0))
            cv = int(c_counts.get(cname, 0))
            base_totals[cname] += bv
            cand_totals[cname] += cv
            abs_diffs[cname] += abs(cv - bv)
            if gt_counts is not None:
                gt_totals[cname] += int(gt_counts.get(cname, 0))
        if gt_counts is not None:
            gt_available_frames += 1

        # 参考基准：若提供了 GT 标签优先以 GT 为真值，否则以基线模型作为一致性锚点
        ref_counts = gt_counts if gt_counts is not None else b_counts
        ref_board = sum(int(ref_counts.get(k, 0)) for k in BOARD_OCCUPANCY_CLASSES)
        base_board = sum(int(b_counts.get(k, 0)) for k in BOARD_OCCUPANCY_CLASSES)
        cand_board = sum(int(c_counts.get(k, 0)) for k in BOARD_OCCUPANCY_CLASSES)
        if cand_board == ref_board:
            board_match_frames += 1
        else:
            board_mismatches.append({
                "image": img_p.name,
                "ref_board_count": ref_board,
                "baseline_board_count": base_board,
                "candidate_board_count": cand_board,
                "ref_source": "gt_label" if gt_counts is not None else "baseline_onnx",
            })

        ref_item = int(ref_counts.get("slot_item", 0))
        cand_item = int(c_counts.get("slot_item", 0))
        ref_item_total += ref_item
        cand_item_matched_total += min(cand_item, ref_item)
        if cand_item < ref_item:
            item_miss_frames += 1
            item_misses.append({
                "image": img_p.name,
                "ref_slot_item": ref_item,
                "baseline_slot_item": int(b_counts.get("slot_item", 0)),
                "candidate_slot_item": cand_item,
                "miss_count": ref_item - cand_item,
            })

        per_frame_details.append({
            "image": img_p.name,
            "baseline_total_boxes": sum(b_counts.values()),
            "candidate_total_boxes": sum(c_counts.values()),
            "board_occupancy_ref": ref_board,
            "board_occupancy_candidate": cand_board,
            "slot_item_ref": ref_item,
            "slot_item_candidate": cand_item,
        })

    n_frames = len(frame_paths)
    per_class_diff: List[Dict[str, Any]] = []
    zero_candidate_classes: List[str] = []
    for cid in sorted(class_names.keys()):
        cname = str(class_names[cid])
        b_tot = int(base_totals[cname])
        c_tot = int(cand_totals[cname])
        if (b_tot > 0 or gt_totals[cname] > 0) and c_tot == 0:
            zero_candidate_classes.append(cname)
        row: Dict[str, Any] = {
            "class_id": int(cid),
            "class_name": cname,
            "baseline_total": b_tot,
            "candidate_total": c_tot,
            "delta": c_tot - b_tot,
            "mean_abs_diff_per_frame": round(abs_diffs[cname] / float(n_frames), 4),
        }
        if gt_available_frames > 0:
            row["gt_total"] = int(gt_totals[cname])
        per_class_diff.append(row)

    board_match_rate = board_match_frames / float(n_frames)
    slot_item_recall = (cand_item_matched_total / float(ref_item_total)) if ref_item_total > 0 else 1.0

    failures: List[str] = []
    if board_match_rate < float(min_board_match_rate):
        failures.append(
            f"board_occupancy_match_rate={board_match_rate:.3f} < {min_board_match_rate:.3f} "
            f"(mismatches={len(board_mismatches)}/{n_frames})"
        )
    if item_miss_frames > int(max_slot_item_miss_frames):
        failures.append(
            f"slot_item_miss_frames={item_miss_frames} > {max_slot_item_miss_frames} "
            f"(recall_vs_ref={slot_item_recall:.3f})"
        )
    if zero_candidate_classes:
        failures.append(f"candidate_zero_detection_classes={zero_candidate_classes}")

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "frame_count": n_frames,
        "gt_label_frames": gt_available_frames,
        "board_occupancy": {
            "exact_match_frames": board_match_frames,
            "exact_match_rate": round(board_match_rate, 4),
            "mismatches": board_mismatches,
        },
        "slot_item_check": {
            "ref_total": ref_item_total,
            "candidate_matched_total": cand_item_matched_total,
            "recall_vs_ref": round(slot_item_recall, 4),
            "miss_frames_count": item_miss_frames,
            "misses": item_misses,
        },
        "latency_ms": {
            "baseline_avg_ms": round(float(np.mean(base_latencies_ms)), 3),
            "candidate_avg_ms": round(float(np.mean(cand_latencies_ms)), 3),
        },
        "zero_candidate_classes": zero_candidate_classes,
        "per_class_diff": per_class_diff,
        "per_frame": per_frame_details,
        "gate_passed": len(failures) == 0,
        "gate_failures": failures,
    }


def evaluate_negative_purity(
    candidate_runner: Any,
    images_dir: Union[str, Path],
    *,
    labels_dir: Optional[Union[str, Path]] = None,
    extra_neg_dirs: Optional[Sequence[Union[str, Path]]] = None,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    imgsz: int = 1280,
    class_names: Mapping[int, str] = DEFAULT_YOLO_CLASS_NAMES,
    max_item_fp: int = 2,
    max_total_fp: int = 15,
) -> Dict[str, Any]:
    """负样本/战斗/结算帧误检纯度审计：统计所有非棋盘帧（GT 不含 slot_front/bench/shop/item）与额外战斗负样本目录中的误检框数。"""
    img_root = Path(images_dir)
    lbl_root = Path(labels_dir) if labels_dir else None
    neg_items: List[Tuple[Path, set]] = []

    if lbl_root is not None and lbl_root.is_dir():
        for lp in sorted(lbl_root.glob("*.txt")):
            gt_counts = load_gt_class_counts(lp, class_names=class_names) or {}
            if any(gt_counts.get(c, 0) > 0 for c in ("slot_front", "slot_bench", "slot_shop", "slot_item")):
                continue
            gt_present = {c for c, cnt in gt_counts.items() if cnt > 0}
            for ext in IMAGE_EXTS:
                ip = img_root / (lp.stem + ext)
                if ip.is_file():
                    neg_items.append((ip, gt_present))
                    break

    for extra_d in (extra_neg_dirs or ()):
        ed = Path(extra_d)
        if not ed.is_dir():
            continue
        for ip in sorted(ed.iterdir()):
            if ip.is_file() and ip.suffix.lower() in IMAGE_EXTS:
                neg_items.append((ip, set()))

    fp_by_class: Dict[str, int] = collections.Counter()
    fp_examples: List[Dict[str, Any]] = []
    checked = 0
    for ip, gt_present in neg_items:
        frame = _imread_unicode(ip)
        if frame is None:
            continue
        checked += 1
        dets = candidate_runner.detect_boxes(
            frame,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            imgsz=imgsz,
        )
        frame_fps = []
        for cid, cf, box, cname in dets:
            resolved = cname or class_names.get(int(cid), f"class_{int(cid)}")
            if resolved not in gt_present:
                fp_by_class[resolved] += 1
                frame_fps.append({"cls": resolved, "conf": round(float(cf), 3), "box": list(box)})
        if frame_fps and len(fp_examples) < 20:
            fp_examples.append({"image": ip.name, "gt_classes": sorted(gt_present), "fps": frame_fps})

    item_fp = int(fp_by_class.get("slot_item", 0))
    total_fp = int(sum(fp_by_class.values()))
    failures: List[str] = []
    if item_fp > int(max_item_fp):
        failures.append(f"neg_slot_item_fp={item_fp} > {max_item_fp}")
    if total_fp > int(max_total_fp):
        failures.append(f"neg_total_fp={total_fp} > {max_total_fp}")
    return {
        "checked_frames": checked,
        "slot_item_fp": item_fp,
        "total_fp": total_fp,
        "fp_by_class": dict(sorted(fp_by_class.items())),
        "examples": fp_examples,
        "passed": len(failures) == 0,
        "failures": failures,
    }


def run_regression_cli(
    *,
    baseline_onnx: Union[str, Path],
    candidate_onnx: Union[str, Path],
    images_dir: Union[str, Path],
    val_txt: Optional[Union[str, Path]] = None,
    labels_dir: Optional[Union[str, Path]] = None,
    max_frames: int = 50,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    imgsz: int = 1280,
    device: str = "auto",
    output_path: Union[str, Path] = _YOLO_ROOT / "reports" / "yolo_regression_diff.json",
    min_board_match_rate: float = 0.90,
    max_slot_item_miss_frames: int = 0,
    neg_audit: bool = False,
    extra_neg_dirs: Optional[Sequence[Union[str, Path]]] = None,
    max_neg_item_fp: int = 2,
    max_neg_total_fp: int = 15,
) -> Dict[str, Any]:
    from core.perception._recognizer.direct_onnx_yolo import DirectOnnxYoloRunner

    base_p = Path(baseline_onnx)
    cand_p = Path(candidate_onnx)
    if not base_p.is_file():
        raise FileNotFoundError(f"基线 ONNX 模型不存在: {base_p}")
    if not cand_p.is_file():
        raise FileNotFoundError(f"候选 ONNX 模型不存在: {cand_p}")

    frames = collect_eval_frames(images_dir, val_txt=val_txt, max_frames=max_frames)
    base_runner = DirectOnnxYoloRunner(base_p, device=device, imgsz=imgsz, class_names=DEFAULT_YOLO_CLASS_NAMES)
    cand_runner = DirectOnnxYoloRunner(cand_p, device=device, imgsz=imgsz, class_names=DEFAULT_YOLO_CLASS_NAMES)

    report = evaluate_regression_pair(
        base_runner,
        cand_runner,
        frames,
        labels_dir=labels_dir,
        conf_thresh=conf_thresh,
        iou_thresh=iou_thresh,
        imgsz=imgsz,
        min_board_match_rate=min_board_match_rate,
        max_slot_item_miss_frames=max_slot_item_miss_frames,
    )
    if neg_audit:
        neg_res = evaluate_negative_purity(
            cand_runner,
            images_dir,
            labels_dir=labels_dir,
            extra_neg_dirs=extra_neg_dirs,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            imgsz=imgsz,
            max_item_fp=max_neg_item_fp,
            max_total_fp=max_neg_total_fp,
        )
        report["negative_purity"] = neg_res
        if not neg_res["passed"]:
            report["gate_failures"].extend(neg_res["failures"])
            report["gate_passed"] = False
    report["baseline_onnx"] = str(base_p.resolve())
    report["candidate_onnx"] = str(cand_p.resolve())
    out_p = Path(output_path)
    _atomic_write_json(out_p, report)
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="YOLO 50 帧逐类回归与框数一致性门禁")
    parser.add_argument("--baseline-onnx", default=str(_YOLO_ROOT / "runs" / "my_model" / "weights" / "best.onnx"), help="生产基线 ONNX 路径")
    parser.add_argument("--candidate-onnx", required=True, help="待验收候选 ONNX 路径")
    parser.add_argument("--images-dir", default=str(_YOLO_ROOT / "my_dataset_v15" / "images"), help="验证集或实机截屏图像目录")
    parser.add_argument("--val-txt", default="", help="可选 val.txt 索引路径")
    parser.add_argument("--labels-dir", default="", help="可选真值 labels 目录 (若提供则以 GT 校验棋盘占用与 slot_item 零漏检)")
    parser.add_argument("--max-frames", type=int, default=50, help="抽样评测帧数 (默认 50)")
    parser.add_argument("--conf", type=float, default=0.25, help="默认置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="默认 NMS IoU 阈值")
    parser.add_argument("--imgsz", type=int, default=1280, help="推理基准尺寸")
    parser.add_argument("--device", default="auto", help="推理设备 (auto/cuda/cpu)")
    parser.add_argument("--min-board-match-rate", type=float, default=0.90, help="slot_front+slot_bench 占用一致率下限")
    parser.add_argument("--max-item-miss", type=int, default=0, help="允许 slot_item 少检的最大帧数 (默认 0)")
    parser.add_argument("--neg-audit", action="store_true", help="启用负样本/战斗/结算帧误检纯度硬门禁")
    parser.add_argument("--extra-neg-dir", action="append", default=[], help="额外纯负样本截屏目录（如 captures/bad_cases），可多次指定")
    parser.add_argument("--max-neg-item-fp", type=int, default=2, help="负样本审计允许的 slot_item 最大误检数 (默认 2)")
    parser.add_argument("--max-neg-total-fp", type=int, default=15, help="负样本审计允许的总误检上限 (默认 15)")
    parser.add_argument("--output", default=str(_YOLO_ROOT / "reports" / "yolo_regression_diff.json"), help="差分报告输出 JSON")
    parser.add_argument("--strict", action="store_true", help="门禁不通过时以非零退出码终止")
    args = parser.parse_args(argv)

    report = run_regression_cli(
        baseline_onnx=args.baseline_onnx,
        candidate_onnx=args.candidate_onnx,
        images_dir=args.images_dir,
        val_txt=args.val_txt or None,
        labels_dir=args.labels_dir or None,
        max_frames=args.max_frames,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        output_path=args.output,
        min_board_match_rate=args.min_board_match_rate,
        max_slot_item_miss_frames=args.max_item_miss,
        neg_audit=bool(args.neg_audit),
        extra_neg_dirs=args.extra_neg_dir or None,
        max_neg_item_fp=args.max_neg_item_fp,
        max_neg_total_fp=args.max_neg_total_fp,
    )

    print("=" * 78)
    print(f"YOLO 回归门禁报告 ({report['frame_count']} 帧): gate_passed={report['gate_passed']}")
    print(f"  棋盘占用一致率 (slot_front+slot_bench): {report['board_occupancy']['exact_match_rate']:.2%}")
    print(f"  slot_item 少检帧数: {report['slot_item_check']['miss_frames_count']} | recall_vs_ref={report['slot_item_check']['recall_vs_ref']:.4f}")
    if report["gate_failures"]:
        print("  [!] 门禁阻断原因:", "; ".join(report["gate_failures"]))
    print(f"  [+] 报告已保存: {args.output}")
    print("=" * 78)

    if args.strict and not report["gate_passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
