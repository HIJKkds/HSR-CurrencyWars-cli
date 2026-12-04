# -*- coding: utf-8 -*-
"""把 captures/snapshots 图片按 YOLO 标注（缺失时用生产权重检测）切成各类槽位小图。"""
from __future__ import annotations
import argparse, hashlib, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tools._common import IMAGE_EXTS, NAME_TO_CLASS_ID, TARGET_CLASSES, TARGET_CLASS_NAMES, detect_target_slots, ensure_paths, get_logger, imread_unicode, imwrite_unicode, load_yolo_detector, parse_yolo_label_file
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
logger = get_logger("CropSnapshotsSlots")
def crop_snapshots(input_dir: pathlib.Path, output_dir: pathlib.Path, labels_dir=None, weights_path=None, conf_thresh: float = 0.25, iou_thresh: float = 0.45, min_side_px: int = 12, dedup: bool = False, device=None, classes=None) -> dict[str, int]:
    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")
    if classes:
        allowed_classes = {NAME_TO_CLASS_ID[c]: c for c in classes if c in NAME_TO_CLASS_ID}
        if not allowed_classes:
            raise ValueError(f"无效的目标类别 {classes}，支持: {sorted(TARGET_CLASS_NAMES)}")
    else:
        allowed_classes = dict(TARGET_CLASSES)
    active_names = set(allowed_classes.values())
    image_files = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not image_files:
        logger.warning(f"在目录 {input_dir} 下未找到任何图片文件。")
        return {c: 0 for c in active_names}
    for cname in active_names:
        (output_dir / cname).mkdir(parents=True, exist_ok=True)
    yolo_model, counts, seen_digests = None, {c: 0 for c in active_names}, set()
    logger.info(f"共发现 {len(image_files)} 张图片，准备提取 {sorted(active_names)} 切片...")
    for img_idx, img_path in enumerate(image_files, start=1):
        frame = imread_unicode(img_path)
        if frame is None or frame.size == 0:
            continue
        h, w = frame.shape[:2]
        lbl_candidate = (labels_dir / f"{img_path.stem}.txt") if labels_dir else img_path.with_suffix(".txt")
        slots = parse_yolo_label_file(lbl_candidate, w, h, allowed_classes=allowed_classes)
        if not slots:
            if yolo_model is None:
                ensure_paths()
                yolo_model, _ = load_yolo_detector(weights_path=weights_path, device=device)
            slots = detect_target_slots(yolo_model, frame, conf_thresh=conf_thresh, iou_thresh=iou_thresh, device=device, allowed_classes=allowed_classes)
        per_class_idx = {c: 0 for c in active_names}
        for cls_name, conf, (x1, y1, x2, y2) in slots:
            if (x2 - x1) < min_side_px or (y2 - y1) < min_side_px:
                continue
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            if dedup:
                digest = hashlib.blake2b(crop[::2, ::2].tobytes(), digest_size=8).digest()
                if digest in seen_digests:
                    continue
                seen_digests.add(digest)
            per_class_idx[cls_name] += 1
            out_path = output_dir / cls_name / f"{img_path.stem}_{cls_name}_{per_class_idx[cls_name]:02d}_conf{conf:.2f}.png"
            if imwrite_unicode(out_path, crop):
                counts[cls_name] += 1
        if img_idx % 20 == 0 or img_idx == len(image_files):
            logger.info(f"进度 [{img_idx}/{len(image_files)}] | 累计已切片: " + ", ".join(f"{c}={counts[c]}" for c in sorted(active_names)))
    logger.info(f"切片全部完成！保存根目录: {output_dir}")
    return counts
def main() -> None:
    parser = argparse.ArgumentParser(description="将 captures/snapshots 下图片的 slot_shop、slot_front、slot_bench 单独切片导出")
    parser.add_argument("--input-dir", type=str, default=str(PROJECT_ROOT / "captures" / "snapshots"), help="输入图片目录 (默认: <autochess>/captures/snapshots)")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "captures" / "snapshots" / "crops"), help="切片输出目录 (默认: <autochess>/captures/snapshots/crops)")
    parser.add_argument("--labels-dir", type=str, default=None, help="可选：外部 YOLO .txt 标签目录（未提供则自动使用 YOLO 模型推理检测）")
    parser.add_argument("--weights", type=str, default=None, help="可选：自定义 YOLO 权重路径 (默认使用生产模型 best.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO 检测置信度阈值 (默认: 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="YOLO NMS IoU 阈值 (默认: 0.45)")
    parser.add_argument("--dedup", action="store_true", help="是否对完全相同的重复切片去重")
    parser.add_argument("--device", type=str, default=None, help="推理设备，如 cpu 或 cuda:0")
    parser.add_argument("--classes", type=str, nargs="+", default=None, help="可选：指定提取的类别 (默认全选: slot_shop slot_front slot_bench slot_item)")
    args = parser.parse_args()
    counts = crop_snapshots(input_dir=pathlib.Path(args.input_dir), output_dir=pathlib.Path(args.output_dir), labels_dir=pathlib.Path(args.labels_dir) if args.labels_dir else None, weights_path=pathlib.Path(args.weights) if args.weights else None, conf_thresh=args.conf, iou_thresh=args.iou, dedup=args.dedup, device=args.device, classes=args.classes)
    print("\n================ 切片统计汇总 ================")
    for cls_name in (args.classes or ("slot_shop", "slot_front", "slot_bench", "slot_item")):
        if cls_name in counts:
            print(f"  - {cls_name:<12}: {counts.get(cls_name, 0)} 张")
    print(f"  - 输出路径    : {args.output_dir}")
    print("==============================================")
if __name__ == "__main__":
    main()
