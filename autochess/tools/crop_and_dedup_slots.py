# -*- coding: utf-8 -*-
"""
tools/crop_and_dedup_slots.py - 15分类 YOLO 槽位切片与智能视觉去重工具

基于现有 15 分类 YOLO 权重 (imgsz=1280) 与工具链，默认切片以下 5 类目标：
  - slot_partner (支持简写别名: partner, class_id=12)
  - slot_shop    (class_id=7)
  - slot_bench   (class_id=6)
  - slot_front   (class_id=5)
  - slot_item    (class_id=8)
（亦可通过 --classes 追加 slot_special_shop, class_id=14）

支持 3 种去重模式（按类别独立去重，不跨类误删）：
  1. perceptual (默认，推荐)：核心区 dHash 汉明距离 + 32x32 视觉余弦相似度 + HSV 色彩直方图联合判定，
     兼顾抗 YOLO 框 1~4px 抖动与低误杀率，纯 CPU 极速运行；
  2. metric：复用现有 DeepMetricEngine (DINOv2 / MobileNetV3) 嵌入向量余弦相似度去重；
  3. exact：快速像素字节哈希精确去重；
  4. none：不去重。

用法示例：
  # 默认扫描 autochess\captures\snapshots 并开启视觉去重
  python tools/crop_and_dedup_slots.py

  # 仅切片 partner 和 slot_item，使用更严格的去重阈值
  python tools/crop_and_dedup_slots.py --classes partner slot_item --dhash-thresh 5 --cos-thresh 0.95

  # 使用现有 DeepMetricEngine 特征去重
  python tools/crop_and_dedup_slots.py --dedup-mode metric --metric-thresh 0.90

  # 从录屏视频抽帧切片并去重
  python tools/crop_and_dedup_slots.py --input D:\videos\match01.mp4 --video-stride 15
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.crop_snapshots_slots import (
    IMAGE_EXTS,
    detect_target_slots,
    imread_unicode,
    imwrite_unicode,
    load_yolo_detector,
    parse_yolo_label_file,
)

logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")
logger = logging.getLogger("CropAndDedupSlots")

VIDEO_EXTS: Set[str] = {".mp4", ".avi", ".mkv", ".mov", ".flv", ".wmv"}

ALL_SUPPORTED_CLASSES: Dict[int, str] = {
    5: "slot_front",
    6: "slot_bench",
    7: "slot_shop",
    8: "slot_item",
    12: "slot_partner",
    14: "slot_special_shop",
}

DEFAULT_CLASSES: Tuple[str, ...] = (
    "slot_partner",
    "slot_shop",
    "slot_bench",
    "slot_front",
    "slot_item",
)

CLASS_ALIASES: Dict[str, str] = {
    "partner": "slot_partner",
    "shop": "slot_shop",
    "bench": "slot_bench",
    "front": "slot_front",
    "item": "slot_item",
    "special_shop": "slot_special_shop",
}

NAME_TO_ID: Dict[str, int] = {v: k for k, v in ALL_SUPPORTED_CLASSES.items()}


def normalize_requested_classes(classes: Optional[Sequence[str]]) -> Dict[int, str]:
    """解析用户指定的类别列表（支持 partner 等简写别名），返回 {class_id: class_name}。"""
    if not classes:
        return {NAME_TO_ID[name]: name for name in DEFAULT_CLASSES}

    resolved: Dict[int, str] = {}
    invalid: List[str] = []
    for raw in classes:
        key = str(raw).strip().lower()
        canonical = CLASS_ALIASES.get(key, key)
        if canonical in NAME_TO_ID:
            resolved[NAME_TO_ID[canonical]] = canonical
        else:
            invalid.append(raw)

    if invalid:
        valid_str = ", ".join(sorted(set(NAME_TO_ID.keys()) | set(CLASS_ALIASES.keys())))
        raise ValueError(f"不支持的类别: {invalid}，可选类别: {valid_str}")
    return resolved


def _extract_core_roi(crop: np.ndarray, margin_ratio: float = 0.08) -> np.ndarray:
    """裁掉边缘一定比例，缓解 YOLO 检测框 1~4px 抖动对相似度的影响。"""
    h, w = crop.shape[:2]
    if h < 16 or w < 16 or margin_ratio <= 0.0:
        return crop
    dy = max(1, int(round(h * margin_ratio)))
    dx = max(1, int(round(w * margin_ratio)))
    if h - 2 * dy < 8 or w - 2 * dx < 8:
        return crop
    return crop[dy : h - dy, dx : w - dx]


def compute_dhash(img: np.ndarray) -> int:
    """计算 64-bit DCT 感知哈希 (pHash)，对平坦区噪声与 1~4px 框偏移更稳健。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low_freq = dct[:8, :8].copy()
    # 排除 (0,0) 直流分量后再取中位数，抗整体亮度偏移
    ac_vals = low_freq.flatten()[1:]
    med = float(np.median(ac_vals))
    bits = 0
    for val in low_freq.flatten():
        bits = (bits << 1) | int(val > med)
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_visual_vector(img: np.ndarray, size: int = 32) -> np.ndarray:
    """计算归一化后的 32x32 BGR 展平向量，用于快速余弦相似度比对。"""
    resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    vec = resized.astype(np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


def compute_hsv_hist(img: np.ndarray) -> np.ndarray:
    """计算归一化 HSV 色彩直方图（忽略极暗像素的色相噪点），防止构图相似但配色不同的卡片误合并。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # 过滤 V < 24 的极暗像素，避免暗部 ±1 噪声导致 H/S 剧烈跳变
    mask = cv2.inRange(hsv, np.array([0, 0, 24], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
    if int(cv2.countNonZero(mask)) < 16:
        mask = None
    hist = cv2.calcHist([hsv], [0, 1], mask, [18, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L2)
    return hist.reshape(-1).astype(np.float32)


def compute_sharpness(img: np.ndarray) -> float:
    """计算图像拉普拉斯方差作为清晰度指标（择优保留时参考）。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


@dataclass
class KeptSample:
    out_path: Path
    quality_score: float
    dhash: int = 0
    vis_vec: Optional[np.ndarray] = None
    hsv_hist: Optional[np.ndarray] = None
    metric_vec: Optional[np.ndarray] = None
    exact_digest: bytes = b""


class ClassAwareDeduplicator:
    """
    按类别独立运行的视觉去重器。
    支持：
      - perceptual: dHash + 32x32 视觉余弦 + HSV 色彩直方图
      - metric:     复用现有 DeepMetricEngine 嵌入向量 + HSV 色彩直方图
      - exact:      blake2b 像素字节哈希
      - none:       不去重
    """

    def __init__(
        self,
        mode: str = "perceptual",
        dhash_thresh: int = 10,
        cos_thresh: float = 0.94,
        hist_thresh: float = 0.90,
        metric_thresh: float = 0.90,
        keep_best: bool = True,
        metric_engine=None,
    ) -> None:
        if mode not in ("perceptual", "metric", "exact", "none"):
            raise ValueError(f"不支持的去重模式: {mode}")
        self.mode = mode
        self.dhash_thresh = int(dhash_thresh)
        self.cos_thresh = float(cos_thresh)
        self.hist_thresh = float(hist_thresh)
        self.metric_thresh = float(metric_thresh)
        self.keep_best = bool(keep_best)
        self._metric_engine = metric_engine

        self._buckets: Dict[str, List[KeptSample]] = {}
        self._exact_sets: Dict[str, Set[bytes]] = {}

    def _ensure_metric_engine(self):
        if self._metric_engine is None:
            from core.perception.metric_engine import DeepMetricEngine

            self._metric_engine = DeepMetricEngine()
        return self._metric_engine

    def _extract_metric_vec(self, crop: np.ndarray) -> np.ndarray:
        engine = self._ensure_metric_engine()
        if hasattr(engine, "extract_feature"):
            feat = engine.extract_feature(crop)
        elif hasattr(engine, "extract_features"):
            feats = engine.extract_features([crop])
            feat = feats[0]
        else:
            raise RuntimeError("DeepMetricEngine 缺少 extract_feature / extract_features 方法")
        vec = np.asarray(feat, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec /= norm
        return vec

    @staticmethod
    def _quality_score(crop: np.ndarray, conf: float) -> float:
        h, w = crop.shape[:2]
        area_bonus = min(1.0, (h * w) / (160.0 * 160.0)) * 0.25
        sharp_bonus = min(1.0, compute_sharpness(crop) / 800.0) * 0.15
        return float(conf) + area_bonus + sharp_bonus

    def check_and_register(
        self,
        cls_name: str,
        crop: np.ndarray,
        conf: float,
        candidate_path: Path,
    ) -> Tuple[str, Optional[Path]]:
        """
        判定切片是否重复并更新索引。
        返回:
          ("keep", candidate_path)         -> 唯一新样本，保存到 candidate_path
          ("replace", old_out_path)        -> 与旧样本重复，但当前质量更高，覆写 old_out_path
          ("duplicate", None)              -> 重复样本且无需替换，跳过保存
        """
        if self.mode == "none":
            return "keep", candidate_path

        if self.mode == "exact":
            sample = np.ascontiguousarray(crop[::2, ::2])
            digest = hashlib.blake2b(sample.tobytes(), digest_size=12).digest()
            seen = self._exact_sets.setdefault(cls_name, set())
            if digest in seen:
                return "duplicate", None
            seen.add(digest)
            return "keep", candidate_path

        core = _extract_core_roi(crop, margin_ratio=0.08)
        quality = self._quality_score(crop, conf)
        bucket = self._buckets.setdefault(cls_name, [])

        if self.mode == "perceptual":
            dh = compute_dhash(core)
            vvec = compute_visual_vector(core, size=32)
            hhist = compute_hsv_hist(core)

            for idx, kept in enumerate(bucket):
                if hamming_distance(dh, kept.dhash) <= self.dhash_thresh:
                    cos_sim = float(np.dot(vvec, kept.vis_vec))
                    if cos_sim >= self.cos_thresh:
                        hist_sim = float(np.dot(hhist, kept.hsv_hist))
                        if hist_sim >= self.hist_thresh:
                            if self.keep_best and quality > kept.quality_score + 1e-4:
                                bucket[idx] = KeptSample(
                                    out_path=kept.out_path,
                                    quality_score=quality,
                                    dhash=dh,
                                    vis_vec=vvec,
                                    hsv_hist=hhist,
                                )
                                return "replace", kept.out_path
                            return "duplicate", None

            bucket.append(
                KeptSample(
                    out_path=candidate_path,
                    quality_score=quality,
                    dhash=dh,
                    vis_vec=vvec,
                    hsv_hist=hhist,
                )
            )
            return "keep", candidate_path

        # mode == "metric"
        mvec = self._extract_metric_vec(crop)
        hhist = compute_hsv_hist(core)
        for idx, kept in enumerate(bucket):
            cos_sim = float(np.dot(mvec, kept.metric_vec))
            if cos_sim >= self.metric_thresh:
                hist_sim = float(np.dot(hhist, kept.hsv_hist))
                if hist_sim >= max(0.75, self.hist_thresh - 0.10):
                    if self.keep_best and quality > kept.quality_score + 1e-4:
                        bucket[idx] = KeptSample(
                            out_path=kept.out_path,
                            quality_score=quality,
                            hsv_hist=hhist,
                            metric_vec=mvec,
                        )
                        return "replace", kept.out_path
                    return "duplicate", None

        bucket.append(
            KeptSample(
                out_path=candidate_path,
                quality_score=quality,
                hsv_hist=hhist,
                metric_vec=mvec,
            )
        )
        return "keep", candidate_path


def iter_source_frames(
    source_path: Path,
    video_stride: int = 15,
) -> Iterator[Tuple[str, np.ndarray, Optional[Path]]]:
    """
    统一遍历单图、图片目录或视频文件。
    产出: (stem_name, bgr_frame, image_path_or_none)
    """
    if source_path.is_file():
        ext = source_path.suffix.lower()
        if ext in IMAGE_EXTS:
            frame = imread_unicode(source_path)
            if frame is not None and frame.size > 0:
                yield source_path.stem, frame, source_path
        elif ext in VIDEO_EXTS:
            cap = cv2.VideoCapture(str(source_path))
            try:
                idx = 0
                stride = max(1, int(video_stride))
                while cap.isOpened():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if idx % stride == 0 and frame is not None and frame.size > 0:
                        yield f"{source_path.stem}_f{idx:06d}", frame, None
                    idx += 1
            finally:
                cap.release()
        else:
            raise ValueError(f"不支持的输入文件格式: {source_path}")
    elif source_path.is_dir():
        for p in sorted(source_path.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                frame = imread_unicode(p)
                if frame is not None and frame.size > 0:
                    yield p.stem, frame, p
    else:
        raise FileNotFoundError(f"输入路径不存在: {source_path}")


def crop_and_dedup_slots(
    input_path: Path,
    output_dir: Path,
    classes: Optional[Sequence[str]] = None,
    labels_dir: Optional[Path] = None,
    weights_path: Optional[Path] = None,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    imgsz: int = 1280,
    min_side_px: int = 12,
    dedup_mode: str = "perceptual",
    dhash_thresh: int = 10,
    cos_thresh: float = 0.94,
    hist_thresh: float = 0.90,
    metric_thresh: float = 0.90,
    keep_best: bool = True,
    video_stride: int = 15,
    device: Optional[str] = None,
    yolo_model=None,
    metric_engine=None,
) -> Dict[str, Dict[str, int]]:
    """执行切片与视觉去重主流程，返回按类别统计的字典。"""
    allowed_classes = normalize_requested_classes(classes)
    active_names = sorted(allowed_classes.values())

    output_dir.mkdir(parents=True, exist_ok=True)
    for cname in active_names:
        (output_dir / cname).mkdir(parents=True, exist_ok=True)

    deduper = ClassAwareDeduplicator(
        mode=dedup_mode,
        dhash_thresh=dhash_thresh,
        cos_thresh=cos_thresh,
        hist_thresh=hist_thresh,
        metric_thresh=metric_thresh,
        keep_best=keep_best,
        metric_engine=metric_engine,
    )

    stats: Dict[str, Dict[str, int]] = {
        cname: {"detected": 0, "saved": 0, "replaced": 0, "skipped_dup": 0}
        for cname in active_names
    }

    frame_count = 0
    for stem_name, frame, img_path in iter_source_frames(input_path, video_stride=video_stride):
        frame_count += 1
        h, w = frame.shape[:2]

        slots = []
        if img_path is not None:
            lbl_candidate = (
                (labels_dir / f"{img_path.stem}.txt")
                if labels_dir
                else img_path.with_suffix(".txt")
            )
            slots = parse_yolo_label_file(lbl_candidate, w, h, allowed_classes=allowed_classes)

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
                imgsz=imgsz,
            )

        per_class_seq: Dict[str, int] = {c: 0 for c in active_names}
        for cls_name, conf, (x1, y1, x2, y2) in slots:
            if (x2 - x1) < min_side_px or (y2 - y1) < min_side_px:
                continue
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            stats[cls_name]["detected"] += 1
            per_class_seq[cls_name] += 1
            seq = per_class_seq[cls_name]
            candidate_name = f"{stem_name}_{cls_name}_{seq:02d}_conf{conf:.2f}.png"
            candidate_path = output_dir / cls_name / candidate_name

            decision, target_path = deduper.check_and_register(
                cls_name=cls_name,
                crop=crop,
                conf=conf,
                candidate_path=candidate_path,
            )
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
            brief = ", ".join(
                f"{c}={stats[c]['saved']}/{stats[c]['detected']}" for c in active_names
            )
            logger.info(f"已处理 {frame_count} 帧 | 保留/检出: {brief}")

    summary_payload = {
        "input": str(input_path),
        "output": str(output_dir),
        "frames_processed": frame_count,
        "dedup_mode": dedup_mode,
        "classes": active_names,
        "stats": stats,
    }
    (output_dir / "dedup_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(f"切片与去重完成！共处理 {frame_count} 帧，汇总已写入 {output_dir / 'dedup_summary.json'}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="基于 15 分类 YOLO 模型的槽位切片与智能视觉去重工具 (partner/slot_shop/slot_bench/slot_front/slot_item)"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(PROJECT_ROOT / "captures" / "snapshots"),
        help="输入图片目录、单张图片或视频路径 (默认: <autochess>/captures/snapshots)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "captures" / "snapshots" / "crops_dedup"),
        help="去重切片输出目录 (默认: <autochess>/captures/snapshots/crops_dedup)",
    )
    parser.add_argument(
        "--classes",
        type=str,
        nargs="+",
        default=None,
        help="目标类别（默认: slot_partner slot_shop slot_bench slot_front slot_item，支持简写 partner/shop/bench/front/item）",
    )
    parser.add_argument("--labels-dir", type=str, default=None, help="可选：同名 YOLO .txt 标签目录")
    parser.add_argument("--weights", type=str, default=None, help="可选：自定义 YOLO 权重路径")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO 检测置信度阈值 (默认: 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="YOLO NMS IoU 阈值 (默认: 0.45)")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO 推理分辨率 (默认: 1280)")
    parser.add_argument("--min-side", type=int, default=12, help="最小切片边长像素 (默认: 12)")
    parser.add_argument(
        "--dedup-mode",
        type=str,
        choices=["perceptual", "metric", "exact", "none"],
        default="perceptual",
        help="去重模式: perceptual(默认视觉去重) / metric(DINOv2特征) / exact(像素精确) / none(不去重)",
    )
    parser.add_argument("--dhash-thresh", type=int, default=10, help="perceptual 模式 pHash 最大汉明距离 (默认: 10)")
    parser.add_argument("--cos-thresh", type=float, default=0.94, help="perceptual 模式 32x32 视觉余弦阈值 (默认: 0.94)")
    parser.add_argument("--hist-thresh", type=float, default=0.90, help="HSV 色彩直方图相似度阈值 (默认: 0.90)")
    parser.add_argument("--metric-thresh", type=float, default=0.90, help="metric 模式 DeepMetric 余弦阈值 (默认: 0.90)")
    parser.add_argument("--no-keep-best", action="store_true", help="禁用重复时择优替换（默认保留置信度/清晰度更高者）")
    parser.add_argument("--video-stride", type=int, default=15, help="输入为视频时的抽帧步长 (默认: 15)")
    parser.add_argument("--device", type=str, default=None, help="推理设备，如 cpu 或 cuda:0")
    args = parser.parse_args()

    stats = crop_and_dedup_slots(
        input_path=Path(args.input),
        output_dir=Path(args.output),
        classes=args.classes,
        labels_dir=Path(args.labels_dir) if args.labels_dir else None,
        weights_path=Path(args.weights) if args.weights else None,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        imgsz=args.imgsz,
        min_side_px=args.min_side,
        dedup_mode=args.dedup_mode,
        dhash_thresh=args.dhash_thresh,
        cos_thresh=args.cos_thresh,
        hist_thresh=args.hist_thresh,
        metric_thresh=args.metric_thresh,
        keep_best=not args.no_keep_best,
        video_stride=args.video_stride,
        device=args.device,
    )

    print("\n==================== 切片与去重统计 ====================")
    total_det = 0
    total_saved = 0
    for cname, st in stats.items():
        det = st["detected"]
        saved = st["saved"]
        dup = st["skipped_dup"]
        rate = (dup / det * 100.0) if det > 0 else 0.0
        total_det += det
        total_saved += saved
        print(f"  - {cname:<16}: 检出 {det:4d} | 保留 {saved:4d} | 去重 {dup:4d} ({rate:5.1f}%)")
    total_dup = total_det - total_saved
    total_rate = (total_dup / total_det * 100.0) if total_det > 0 else 0.0
    print("--------------------------------------------------------")
    print(f"  - {'合计':<14}: 检出 {total_det:4d} | 保留 {total_saved:4d} | 去重 {total_dup:4d} ({total_rate:5.1f}%)")
    print(f"  - 输出目录       : {args.output}")
    print("========================================================\n")


if __name__ == "__main__":
    main()
