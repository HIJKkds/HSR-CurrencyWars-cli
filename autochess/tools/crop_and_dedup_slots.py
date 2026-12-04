# -*- coding: utf-8 -*-
"""15 分类 YOLO 槽位切片 + 多模式视觉去重（perceptual / metric / exact / none），支持视频抽帧。"""
from __future__ import annotations
import argparse, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tools._common import ALL_SUPPORTED_CLASSES, CLASS_ALIASES, DEFAULT_CLASSES, IMAGE_EXTS, NAME_TO_ID, VIDEO_EXTS, ClassAwareDeduplicator, KeptSample, _extract_core_roi, compute_dhash, compute_hsv_hist, compute_sharpness, compute_visual_vector, detect_target_slots, ensure_paths, get_logger, hamming_distance, imread_unicode, imwrite_unicode, iter_source_frames, load_yolo_detector, normalize_requested_classes, parse_yolo_label_file, save_json
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
logger = get_logger("CropAndDedupSlots")
def crop_and_dedup_slots(input_path: pathlib.Path, output_dir: pathlib.Path, classes=None, labels_dir=None, weights_path=None, conf_thresh: float = 0.25, iou_thresh: float = 0.45, imgsz: int = 1280, min_side_px: int = 12, dedup_mode: str = "perceptual", dhash_thresh: int = 10, cos_thresh: float = 0.94, hist_thresh: float = 0.90, metric_thresh: float = 0.90, keep_best: bool = True, video_stride: int = 15, device=None, yolo_model=None, metric_engine=None) -> dict[str, dict[str, int]]:
    allowed_classes = normalize_requested_classes(classes)
    active_names = sorted(allowed_classes.values())
    output_dir.mkdir(parents=True, exist_ok=True)
    for cname in active_names:
        (output_dir / cname).mkdir(parents=True, exist_ok=True)
    deduper = ClassAwareDeduplicator(mode=dedup_mode, dhash_thresh=dhash_thresh, cos_thresh=cos_thresh, hist_thresh=hist_thresh, metric_thresh=metric_thresh, keep_best=keep_best, metric_engine=metric_engine)
    stats = {cname: {"detected": 0, "saved": 0, "replaced": 0, "skipped_dup": 0} for cname in active_names}
    frame_count = 0
    for stem_name, frame, img_path in iter_source_frames(input_path, video_stride=video_stride):
        frame_count += 1
        h, w = frame.shape[:2]
        slots = []
        if img_path is not None:
            lbl_candidate = (labels_dir / f"{img_path.stem}.txt") if labels_dir else img_path.with_suffix(".txt")
            slots = parse_yolo_label_file(lbl_candidate, w, h, allowed_classes=allowed_classes)
        if not slots:
            if yolo_model is None:
                ensure_paths()
                yolo_model, _ = load_yolo_detector(weights_path=weights_path, device=device)
            slots = detect_target_slots(yolo_model, frame, conf_thresh=conf_thresh, iou_thresh=iou_thresh, device=device, allowed_classes=allowed_classes, imgsz=imgsz)
        per_class_seq = {c: 0 for c in active_names}
        for cls_name, conf, (x1, y1, x2, y2) in slots:
            if (x2 - x1) < min_side_px or (y2 - y1) < min_side_px:
                continue
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            stats[cls_name]["detected"] += 1
            per_class_seq[cls_name] += 1
            candidate_path = output_dir / cls_name / f"{stem_name}_{cls_name}_{per_class_seq[cls_name]:02d}_conf{conf:.2f}.png"
            decision, target_path = deduper.check_and_register(cls_name=cls_name, crop=crop, conf=conf, candidate_path=candidate_path)
            if decision == "duplicate" or target_path is None:
                stats[cls_name]["skipped_dup"] += 1
                continue
            if imwrite_unicode(target_path, crop):
                if decision == "keep":
                    stats[cls_name]["saved"] += 1
                elif decision == "replace":
                    stats[cls_name]["replaced"] += 1
                    stats[cls_name]["skipped_dup"] += 1
        if frame_count % 20 == 0:
            logger.info(f"已处理 {frame_count} 帧 | 保留/检出: " + ", ".join(f"{c}={stats[c]['saved']}/{stats[c]['detected']}" for c in active_names))
    save_json(output_dir / "dedup_summary.json", {"input": str(input_path), "output": str(output_dir), "frames_processed": frame_count, "dedup_mode": dedup_mode, "classes": active_names, "stats": stats})
    logger.info(f"切片与去重完成！共处理 {frame_count} 帧，汇总已写入 {output_dir / 'dedup_summary.json'}")
    return stats
def main() -> None:
    parser = argparse.ArgumentParser(description="基于 15 分类 YOLO 模型的槽位切片与智能视觉去重工具 (partner/slot_shop/slot_bench/slot_front/slot_item)")
    parser.add_argument("--input", type=str, default=str(PROJECT_ROOT / "captures" / "snapshots"), help="输入图片目录、单张图片或视频路径 (默认: <autochess>/captures/snapshots)")
    parser.add_argument("--output", type=str, default=str(PROJECT_ROOT / "captures" / "snapshots" / "crops_dedup"), help="去重切片输出目录 (默认: <autochess>/captures/snapshots/crops_dedup)")
    parser.add_argument("--classes", type=str, nargs="+", default=None, help="目标类别（默认: slot_partner slot_shop slot_bench slot_front slot_item，支持简写 partner/shop/bench/front/item）")
    parser.add_argument("--labels-dir", type=str, default=None, help="可选：同名 YOLO .txt 标签目录")
    parser.add_argument("--weights", type=str, default=None, help="可选：自定义 YOLO 权重路径")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO 检测置信度阈值 (默认: 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="YOLO NMS IoU 阈值 (默认: 0.45)")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO 推理分辨率 (默认: 1280)")
    parser.add_argument("--min-side", type=int, default=12, help="最小切片边长像素 (默认: 12)")
    parser.add_argument("--dedup-mode", type=str, choices=["perceptual", "metric", "exact", "none"], default="perceptual", help="去重模式: perceptual(默认视觉去重) / metric(DINOv2特征) / exact(像素精确) / none(不去重)")
    parser.add_argument("--dhash-thresh", type=int, default=10, help="perceptual 模式 pHash 最大汉明距离 (默认: 10)")
    parser.add_argument("--cos-thresh", type=float, default=0.94, help="perceptual 模式 32x32 视觉余弦阈值 (默认: 0.94)")
    parser.add_argument("--hist-thresh", type=float, default=0.90, help="HSV 色彩直方图相似度阈值 (默认: 0.90)")
    parser.add_argument("--metric-thresh", type=float, default=0.90, help="metric 模式 DeepMetric 余弦阈值 (默认: 0.90)")
    parser.add_argument("--no-keep-best", action="store_true", help="禁用重复时择优替换（默认保留置信度/清晰度更高者）")
    parser.add_argument("--video-stride", type=int, default=15, help="输入为视频时的抽帧步长 (默认: 15)")
    parser.add_argument("--device", type=str, default=None, help="推理设备，如 cpu 或 cuda:0")
    args = parser.parse_args()
    stats = crop_and_dedup_slots(input_path=pathlib.Path(args.input), output_dir=pathlib.Path(args.output), classes=args.classes, labels_dir=pathlib.Path(args.labels_dir) if args.labels_dir else None, weights_path=pathlib.Path(args.weights) if args.weights else None, conf_thresh=args.conf, iou_thresh=args.iou, imgsz=args.imgsz, min_side_px=args.min_side, dedup_mode=args.dedup_mode, dhash_thresh=args.dhash_thresh, cos_thresh=args.cos_thresh, hist_thresh=args.hist_thresh, metric_thresh=args.metric_thresh, keep_best=not args.no_keep_best, video_stride=args.video_stride, device=args.device)
    print("\n==================== 切片与去重统计 ====================")
    total_det = total_saved = 0
    for cname, st in stats.items():
        det, saved, dup = st["detected"], st["saved"], st["skipped_dup"]
        rate = (dup / det * 100.0) if det > 0 else 0.0
        total_det += det; total_saved += saved
        print(f"  - {cname:<16}: 检出 {det:4d} | 保留 {saved:4d} | 去重 {dup:4d} ({rate:5.1f}%)")
    total_dup = total_det - total_saved
    total_rate = (total_dup / total_det * 100.0) if total_det > 0 else 0.0
    print("--------------------------------------------------------")
    print(f"  - {'合计':<14}: 检出 {total_det:4d} | 保留 {total_saved:4d} | 去重 {total_dup:4d} ({total_rate:5.1f}%)")
    print(f"  - 输出目录       : {args.output}")
    print("========================================================\n")
if __name__ == "__main__":
    main()
