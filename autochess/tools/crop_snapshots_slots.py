# -*- coding: utf-8 -*-
"""
tools/crop_snapshots_slots.py - 自动切片脚本
功能：
扫描 "autochess\captures\snapshots"（或指定输入目录）下的全部图片，
将标注/检测类型为 slot_shop (id=7)、slot_front (id=5) 与 slot_bench (id=6) 的图像区域单独裁剪出来，
按类别分目录保存至输出目录（默认: autochess\captures\snapshots_crops/<class_name>/）。

支持两种框源模式（自动优先或参数指定）：
1. 若同目录（或 --labels-dir）下存在同名 YOLO .txt 标注文件，可直接按标注坐标精确裁剪；
2. 否则自动调用生产级 YOLO 权重 (A:\YOLO\runs\my_model\weights\best.pt / best.onnx) 检测并裁剪。
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.infra.config import get_yolo_home, get_yolo_weights

logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")
logger = logging.getLogger("CropSnapshotsSlots")

TARGET_CLASSES: Dict[int, str] = {
    5: "slot_front",
    6: "slot_bench",
    7: "slot_shop",
    8: "slot_item",
    12: "slot_partner",
    14: "slot_special_shop",
}
NAME_TO_CLASS_ID: Dict[str, int] = {v: k for k, v in TARGET_CLASSES.items()}
TARGET_CLASS_NAMES: Set[str] = set(TARGET_CLASSES.values())
IMAGE_EXTS: Set[str] = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def imread_unicode(path: Path) -> Optional[np.ndarray]:
    """兼容中文/特殊字符路径的图像读取"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception as exc:
        logger.warning(f"读取图片失败 {path}: {exc}")
        return None


def imwrite_unicode(path: Path, img: np.ndarray) -> bool:
    """兼容中文/特殊字符路径的图像保存"""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        ext = path.suffix.lower() or ".png"
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False
        buf.tofile(str(path))
        return True
    except Exception as exc:
        logger.warning(f"保存切片失败 {path}: {exc}")
        return False


def parse_yolo_label_file(
    label_path: Path,
    img_w: int,
    img_h: int,
    allowed_classes: Optional[Dict[int, str]] = None,
) -> List[Tuple[str, float, Tuple[int, int, int, int]]]:
    """解析同名 YOLO 格式 .txt 标注文件，返回 [(class_name, conf, (x1, y1, x2, y2)), ...]"""
    cls_map = allowed_classes or TARGET_CLASSES
    boxes: List[Tuple[str, float, Tuple[int, int, int, int]]] = []
    if not label_path.exists():
        return boxes
    try:
        for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            if cls_id not in cls_map:
                continue
            xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            conf = float(parts[5]) if len(parts) >= 6 else 1.0
            x1 = max(0, min(img_w - 1, int(round((xc - bw / 2.0) * img_w))))
            y1 = max(0, min(img_h - 1, int(round((yc - bh / 2.0) * img_h))))
            x2 = max(x1 + 1, min(img_w, int(round((xc + bw / 2.0) * img_w))))
            y2 = max(y1 + 1, min(img_h, int(round((yc + bh / 2.0) * img_h))))
            boxes.append((cls_map[cls_id], conf, (x1, y1, x2, y2)))
    except Exception as exc:
        logger.warning(f"解析标注文件失败 {label_path}: {exc}")
    return boxes


def load_yolo_detector(weights_path: Optional[Path] = None, device: Optional[str] = None):
    """加载 YOLO 模型用于自动框选切片"""
    from ultralytics import YOLO

    w_path = Path(weights_path) if weights_path else get_yolo_weights()
    if not w_path.exists():
        onnx_candidate = w_path.with_suffix(".onnx")
        if onnx_candidate.exists():
            w_path = onnx_candidate
        else:
            fallback = get_yolo_home() / "runs" / "my_model" / "weights" / "best.pt"
            if fallback.exists():
                w_path = fallback
    if not w_path.exists():
        raise FileNotFoundError(f"未找到 YOLO 权重文件: {w_path}")

    logger.info(f"加载 YOLO 模型权重: {w_path}")
    return YOLO(str(w_path)), device


def detect_target_slots(
    model,
    frame: np.ndarray,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    device: Optional[str] = None,
    allowed_classes: Optional[Dict[int, str]] = None,
    imgsz: int = 1280,
) -> List[Tuple[str, float, Tuple[int, int, int, int]]]:
    """使用 YOLO 模型检测目标类别并返回从左到右排序的框列表"""
    cls_map = allowed_classes or TARGET_CLASSES
    h, w = frame.shape[:2]
    kwargs = {
        "conf": conf_thresh,
        "iou": iou_thresh,
        "imgsz": imgsz,
        "classes": list(cls_map.keys()),
        "verbose": False,
    }
    if device:
        kwargs["device"] = device

    results = model(frame, **kwargs)
    extracted: List[Tuple[str, float, Tuple[int, int, int, int]]] = []
    if not results or getattr(results[0], "boxes", None) is None:
        return extracted

    for box in results[0].boxes:
        cls_id = int(box.cls[0].item() if hasattr(box.cls[0], "item") else box.cls[0])
        if cls_id not in cls_map:
            continue
        conf = float(box.conf[0].item() if hasattr(box.conf[0], "item") else box.conf[0])
        raw_xyxy = box.xyxy[0].tolist() if hasattr(box.xyxy[0], "tolist") else list(box.xyxy[0])
        x1 = max(0, min(w - 1, int(round(float(raw_xyxy[0])))))
        y1 = max(0, min(h - 1, int(round(float(raw_xyxy[1])))))
        x2 = max(x1 + 1, min(w, int(round(float(raw_xyxy[2])))))
        y2 = max(y1 + 1, min(h, int(round(float(raw_xyxy[3])))))
        extracted.append((cls_map[cls_id], conf, (x1, y1, x2, y2)))

    # 按类别及从左到右排序，便于编号稳定
    extracted.sort(key=lambda item: (item[0], item[2][0], item[2][1]))
    return extracted


def crop_snapshots(
    input_dir: Path,
    output_dir: Path,
    labels_dir: Optional[Path] = None,
    weights_path: Optional[Path] = None,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    min_side_px: int = 12,
    dedup: bool = False,
    device: Optional[str] = None,
    classes: Optional[List[str]] = None,
) -> Dict[str, int]:
    """执行批量切片主流程"""
    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    if classes:
        allowed_classes = {
            NAME_TO_CLASS_ID[c]: c for c in classes if c in NAME_TO_CLASS_ID
        }
        if not allowed_classes:
            raise ValueError(f"无效的目标类别 {classes}，支持: {sorted(TARGET_CLASS_NAMES)}")
    else:
        allowed_classes = dict(TARGET_CLASSES)

    active_names = set(allowed_classes.values())

    image_files = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not image_files:
        logger.warning(f"在目录 {input_dir} 下未找到任何图片文件。")
        return {c: 0 for c in active_names}

    for cname in active_names:
        (output_dir / cname).mkdir(parents=True, exist_ok=True)

    yolo_model = None
    counts: Dict[str, int] = {c: 0 for c in active_names}
    seen_digests: Set[bytes] = set()

    logger.info(f"共发现 {len(image_files)} 张图片，准备提取 {sorted(active_names)} 切片...")

    for img_idx, img_path in enumerate(image_files, start=1):
        frame = imread_unicode(img_path)
        if frame is None or frame.size == 0:
            continue
        h, w = frame.shape[:2]

        # 1. 优先检查是否存在同名 YOLO .txt 标签文件
        lbl_candidate = (labels_dir / f"{img_path.stem}.txt") if labels_dir else img_path.with_suffix(".txt")
        slots = parse_yolo_label_file(lbl_candidate, w, h, allowed_classes=allowed_classes)

        # 2. 若无外部标签文件，则调用 YOLO 模型检测
        if not slots:
            if yolo_model is None:
                yolo_model, _ = load_yolo_detector(weights_path=weights_path, device=device)
            slots = detect_target_slots(
                yolo_model,
                frame,
                conf_thresh=conf_thresh,
                iou_thresh=iou_thresh,
                device=device,
                allowed_classes=allowed_classes,
            )

        per_class_idx: Dict[str, int] = {c: 0 for c in active_names}
        for cls_name, conf, (x1, y1, x2, y2) in slots:
            if (x2 - x1) < min_side_px or (y2 - y1) < min_side_px:
                continue
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            if dedup:
                sample = np.ascontiguousarray(crop[::2, ::2])
                digest = hashlib.blake2b(sample.tobytes(), digest_size=8).digest()
                if digest in seen_digests:
                    continue
                seen_digests.add(digest)

            per_class_idx[cls_name] += 1
            slot_seq = per_class_idx[cls_name]
            out_name = f"{img_path.stem}_{cls_name}_{slot_seq:02d}_conf{conf:.2f}.png"
            out_path = output_dir / cls_name / out_name
            if imwrite_unicode(out_path, crop):
                counts[cls_name] += 1

        if img_idx % 20 == 0 or img_idx == len(image_files):
            summary_str = ", ".join(f"{c}={counts[c]}" for c in sorted(active_names))
            logger.info(f"进度 [{img_idx}/{len(image_files)}] | 累计已切片: {summary_str}")

    logger.info(f"切片全部完成！保存根目录: {output_dir}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="将 captures/snapshots 下图片的 slot_shop、slot_front、slot_bench 单独切片导出"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=str(PROJECT_ROOT / "captures" / "snapshots"),
        help="输入图片目录 (默认: <autochess>/captures/snapshots)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "captures" / "snapshots" / "crops"),
        help="切片输出目录 (默认: <autochess>/captures/snapshots/crops)",
    )
    parser.add_argument(
        "--labels-dir",
        type=str,
        default=None,
        help="可选：外部 YOLO .txt 标签目录（未提供则自动使用 YOLO 模型推理检测）",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="可选：自定义 YOLO 权重路径 (默认使用生产模型 best.pt)",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO 检测置信度阈值 (默认: 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="YOLO NMS IoU 阈值 (默认: 0.45)")
    parser.add_argument("--dedup", action="store_true", help="是否对完全相同的重复切片去重")
    parser.add_argument("--device", type=str, default=None, help="推理设备，如 cpu 或 cuda:0")
    parser.add_argument(
        "--classes",
        type=str,
        nargs="+",
        default=None,
        help="可选：指定提取的类别 (默认全选: slot_shop slot_front slot_bench slot_item)",
    )
    args = parser.parse_args()

    counts = crop_snapshots(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        labels_dir=Path(args.labels_dir) if args.labels_dir else None,
        weights_path=Path(args.weights) if args.weights else None,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        dedup=args.dedup,
        device=args.device,
        classes=args.classes,
    )
    print("\n================ 切片统计汇总 ================")
    for cls_name in (args.classes or ("slot_shop", "slot_front", "slot_bench", "slot_item")):
        if cls_name in counts:
            print(f"  - {cls_name:<12}: {counts.get(cls_name, 0)} 张")
    print(f"  - 输出路径    : {args.output_dir}")
    print("==============================================")


if __name__ == "__main__":
    main()
