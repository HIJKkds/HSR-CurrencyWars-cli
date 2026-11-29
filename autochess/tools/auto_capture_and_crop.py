# -*- coding: utf-8 -*-
"""
tools/auto_capture_and_crop.py - 游戏窗口定时自动捕获、5类槽位实时切片与智能视觉去重脚本

功能：
1. 复用 core.infra.capture.get_shared_capture() 每隔指定秒数（默认 10s）自动捕获游戏窗口；
2. 将原图保存至 autochess\captures\snapshots\snapshot_YYYYMMDD_HHMMSS.png（可选 --no-save-snapshots）；
3. 使用 15 分类 YOLO 模型 (imgsz=1280) 实时切片以下 5 类目标：
   - slot_partner (别名 partner)
   - slot_shop
   - slot_bench
   - slot_front
   - slot_item
4. 集成 tools.crop_and_dedup_slots.ClassAwareDeduplicator 智能视觉去重（默认 perceptual 模式）：
   - 抗 YOLO 框 1~4px 抖动与轻度亮度/暗部噪点；
   - 重复时默认择优保留置信度与清晰度更高的切片；
   - 启动时自动预热已有输出目录的历史切片（--preload-existing 默认开启），重启脚本也不会重复保存。
"""
from __future__ import annotations

import argparse
import datetime
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.infra.capture import get_shared_capture
from core.infra.elevation import ensure_system_context
from tools.crop_and_dedup_slots import (
    DEFAULT_CLASSES,
    ClassAwareDeduplicator,
    normalize_requested_classes,
)
from tools.crop_snapshots_slots import (
    IMAGE_EXTS,
    detect_target_slots,
    imread_unicode,
    imwrite_unicode,
    load_yolo_detector,
)

logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")
logger = logging.getLogger("AutoCaptureAndCrop")


def _parse_conf_from_filename(path: Path) -> float:
    """从 *_conf0.92.png 文件名解析历史置信度，用于预热择优比较。"""
    stem = path.stem
    marker = "_conf"
    idx = stem.rfind(marker)
    if idx >= 0:
        try:
            return float(stem[idx + len(marker) :])
        except ValueError:
            pass
    return 0.50


def preload_existing_crops(
    deduper: ClassAwareDeduplicator,
    crops_dir: Path,
    active_names: Sequence[str],
) -> int:
    """启动时将输出目录中已有切片预热进视觉去重器，避免跨次运行重复保存。"""
    if deduper.mode == "none":
        return 0
    loaded = 0
    for cname in active_names:
        cdir = crops_dir / cname
        if not cdir.is_dir():
            continue
        for img_path in sorted(cdir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            crop = imread_unicode(img_path)
            if crop is None or crop.size == 0:
                continue
            conf = _parse_conf_from_filename(img_path)
            deduper.check_and_register(cname, crop, conf, img_path)
            loaded += 1
    return loaded


def run_auto_capture(
    interval_s: float = 10.0,
    snapshots_dir: Path = PROJECT_ROOT / "captures" / "snapshots",
    crops_dir: Path = PROJECT_ROOT / "captures" / "snapshots" / "crops_dedup",
    classes: Optional[Sequence[str]] = None,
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
    preload_existing: bool = True,
    save_snapshots: bool = True,
    device: Optional[str] = None,
    max_shots: int = 0,
    capturer: Any = None,
    yolo_model: Any = None,
    metric_engine: Any = None,
    skip_elevation: bool = False,
) -> Dict[str, Any]:
    """启动定时抓图、5类切片与智能视觉去重主循环。"""
    if not skip_elevation:
        ensure_system_context()

    allowed_classes = normalize_requested_classes(classes)
    active_names = sorted(allowed_classes.values())

    if save_snapshots:
        snapshots_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    for cname in active_names:
        (crops_dir / cname).mkdir(parents=True, exist_ok=True)

    deduper = ClassAwareDeduplicator(
        mode=dedup_mode,
        dhash_thresh=dhash_thresh,
        cos_thresh=cos_thresh,
        hist_thresh=hist_thresh,
        metric_thresh=metric_thresh,
        keep_best=keep_best,
        metric_engine=metric_engine,
    )

    preloaded = 0
    if preload_existing:
        preloaded = preload_existing_crops(deduper, crops_dir, active_names)
        if preloaded > 0:
            logger.info(f"已预热历史切片 {preloaded} 张进入去重索引（重启不重复保存）")

    if yolo_model is None:
        yolo_model, _ = load_yolo_detector(weights_path=weights_path, device=device)
    if capturer is None:
        capturer = get_shared_capture()

    class_stats: Dict[str, Dict[str, int]] = {
        cname: {"detected": 0, "saved": 0, "replaced": 0, "skipped_dup": 0}
        for cname in active_names
    }
    shots = 0

    logger.info(
        f"自动定时捕获+切片去重已启动 | 间隔: {interval_s}s | imgsz={imgsz} | 去重模式: {dedup_mode} | "
        f"类别: {active_names} | 切片目录: {crops_dir} (按 Ctrl+C 停止)"
    )

    try:
        while True:
            t_loop_start = time.perf_counter()

            frame = capturer.capture_single_frame(timeout=2.0)
            if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
                logger.warning("未捕获到《崩坏：星穹铁道》游戏窗口画面，等待下一轮重试...")
            else:
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                snap_stem = f"snapshot_{ts}"
                snap_path = snapshots_dir / f"{snap_stem}.png"
                if save_snapshots and snap_path.exists():
                    ms_tag = datetime.datetime.now().strftime("%f")[:3]
                    snap_stem = f"snapshot_{ts}_{ms_tag}"
                    snap_path = snapshots_dir / f"{snap_stem}.png"

                saved_ok = True
                if save_snapshots:
                    saved_ok = imwrite_unicode(snap_path, frame)

                if saved_ok:
                    shots += 1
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
                    shot_new: Dict[str, int] = {c: 0 for c in active_names}
                    shot_dup: Dict[str, int] = {c: 0 for c in active_names}

                    for cls_name, conf, (x1, y1, x2, y2) in slots:
                        if (x2 - x1) < min_side_px or (y2 - y1) < min_side_px:
                            continue
                        crop = frame[y1:y2, x1:x2]
                        if crop.size == 0:
                            continue

                        class_stats[cls_name]["detected"] += 1
                        per_class_seq[cls_name] += 1
                        slot_seq = per_class_seq[cls_name]
                        out_name = f"{snap_stem}_{cls_name}_{slot_seq:02d}_conf{conf:.2f}.png"
                        candidate_path = crops_dir / cls_name / out_name

                        decision, target_path = deduper.check_and_register(
                            cls_name=cls_name,
                            crop=crop,
                            conf=conf,
                            candidate_path=candidate_path,
                        )
                        if decision == "duplicate" or target_path is None:
                            class_stats[cls_name]["skipped_dup"] += 1
                            shot_dup[cls_name] += 1
                            continue

                        if imwrite_unicode(target_path, crop):
                            if decision == "keep":
                                class_stats[cls_name]["saved"] += 1
                                shot_new[cls_name] += 1
                            elif decision == "replace":
                                class_stats[cls_name]["replaced"] += 1
                                class_stats[cls_name]["skipped_dup"] += 1
                                shot_dup[cls_name] += 1

                    detail = ", ".join(
                        f"{c}=+{shot_new[c]}(重{shot_dup[c]})" for c in active_names
                    )
                    tag = snap_path.name if save_snapshots else snap_stem
                    logger.info(f"第 {shots} 次捕获 [{tag}] -> {detail}")

                    if max_shots > 0 and shots >= max_shots:
                        logger.info(f"已达到最大抓拍次数 ({max_shots})，自动停止。")
                        break

            elapsed = time.perf_counter() - t_loop_start
            sleep_s = max(0.2, float(interval_s) - elapsed)
            time.sleep(sleep_s)

    except KeyboardInterrupt:
        logger.info("收到用户中断 (Ctrl+C)，正在安全停止...")

    summary: Dict[str, Any] = {
        "shots": shots,
        "preloaded": preloaded,
        "dedup_mode": dedup_mode,
        "classes": active_names,
        "snapshots_dir": str(snapshots_dir) if save_snapshots else None,
        "crops_dir": str(crops_dir),
        "stats": class_stats,
    }
    try:
        (crops_dir / "dedup_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.warning(f"写入汇总文件失败: {exc}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="每隔 N 秒自动捕获游戏窗口并实时切片去重 (partner/slot_shop/slot_bench/slot_front/slot_item)"
    )
    parser.add_argument("--interval", type=float, default=10.0, help="截图间隔秒数 (默认: 10.0)")
    parser.add_argument(
        "--snapshots-dir",
        type=str,
        default=str(PROJECT_ROOT / "captures" / "snapshots"),
        help="截图原图保存目录 (默认: <autochess>/captures/snapshots)",
    )
    parser.add_argument(
        "--crops-dir",
        type=str,
        default=str(PROJECT_ROOT / "captures" / "snapshots" / "crops_dedup"),
        help="去重切片保存根目录 (默认: <autochess>/captures/snapshots/crops_dedup)",
    )
    parser.add_argument(
        "--classes",
        type=str,
        nargs="+",
        default=list(DEFAULT_CLASSES),
        help="需要切片的类别 (默认: slot_partner slot_shop slot_bench slot_front slot_item，支持简写 partner/shop/bench/front/item)",
    )
    parser.add_argument("--weights", type=str, default=None, help="可选：自定义 YOLO 权重路径")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO 检测置信度阈值 (默认: 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="YOLO NMS IoU 阈值 (默认: 0.45)")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO 推理分辨率 (默认: 1280)")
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
    parser.add_argument("--no-keep-best", action="store_true", help="禁用重复时择优替换")
    parser.add_argument("--no-preload", action="store_true", help="启动时不预热已有切片目录")
    parser.add_argument("--no-save-snapshots", action="store_true", help="仅保存去重切片，不保存整张游戏原图")
    parser.add_argument("--device", type=str, default=None, help="推理设备，如 cpu 或 cuda:0")
    parser.add_argument("--max-shots", type=int, default=0, help="最大抓拍次数 (0 表示持续运行)")
    args = parser.parse_args()

    summary = run_auto_capture(
        interval_s=args.interval,
        snapshots_dir=Path(args.snapshots_dir),
        crops_dir=Path(args.crops_dir),
        classes=args.classes,
        weights_path=Path(args.weights) if args.weights else None,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        imgsz=args.imgsz,
        dedup_mode=args.dedup_mode,
        dhash_thresh=args.dhash_thresh,
        cos_thresh=args.cos_thresh,
        hist_thresh=args.hist_thresh,
        metric_thresh=args.metric_thresh,
        keep_best=not args.no_keep_best,
        preload_existing=not args.no_preload,
        save_snapshots=not args.no_save_snapshots,
        device=args.device,
        max_shots=args.max_shots,
    )

    print("\n================ 本次自动捕获+去重切片汇总 ================")
    print(f"  - 原图抓拍    : {summary['shots']} 张" + (f" -> {args.snapshots_dir}" if not args.no_save_snapshots else " (未存原图)"))
    if summary.get("preloaded", 0) > 0:
        print(f"  - 预热历史切片: {summary['preloaded']} 张")
    for cname, st in summary["stats"].items():
        det = st["detected"]
        saved = st["saved"]
        dup = st["skipped_dup"]
        rate = (dup / det * 100.0) if det > 0 else 0.0
        print(f"  - {cname:<14}: 检出 {det:4d} | 新增 {saved:4d} | 去重 {dup:4d} ({rate:5.1f}%)")
    print(f"  - 切片目录    : {args.crops_dir}")
    print("===========================================================\n")


if __name__ == "__main__":
    main()
