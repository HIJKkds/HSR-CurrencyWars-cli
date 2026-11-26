# -*- coding: utf-8 -*-
"""
tools/season_harvester.py - 新赛季图库自动采集与静态校验器
1. harvest: 从视频或截图目录中自动提取 slot_shop/slot_bench/slot_item 候选裁切图，通过 YOLO 框选并利用 RapidOCR 识别名称精准归档；
2. validate: 静态检查模板齐备性、配方闭合性及两两特征余弦冲突矩阵。
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 通过 core.infra.config 自动确保项目根路径与 YOLO 路径就绪
from core.infra.config import (
    config,
    get_gallery_dir,
    get_project_root,
    get_yolo_home,
    get_yolo_weights,
)
from core.perception.ocr_engine import RapidOCREngine
from core.season.manager import SeasonAssetManager, get_season_manager

logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")
logger = logging.getLogger("SeasonHarvester")

video_exts = {".mp4", ".avi", ".mkv", ".mov", ".flv"}
image_exts = {".png", ".jpg", ".jpeg", ".bmp"}


def _iter_frames(source_path: Path):
    """按与原实现完全相同的顺序/筛选规则逐帧产出（内存恒定 1 帧）"""
    if source_path.is_file():
        if source_path.suffix.lower() in video_exts:
            cap = cv2.VideoCapture(str(source_path))
            try:
                frame_idx = 0
                while cap.isOpened():
                    ret, f = cap.read()
                    if not ret:
                        break
                    if frame_idx % 15 == 0:
                        yield f"{source_path.stem}_f{frame_idx}", f
                    frame_idx += 1
            finally:
                cap.release()
        elif source_path.suffix.lower() in image_exts:
            data = np.fromfile(str(source_path), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is not None:
                yield source_path.stem, img
    elif source_path.is_dir():
        for p in sorted(source_path.iterdir()):
            if p.is_file() and p.suffix.lower() in image_exts:
                data = np.fromfile(str(p), dtype=np.uint8)
                img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if img is not None:
                    yield p.stem, img


class SeasonHarvester:
    """赛季图库采集与闭环校验器"""

    def __init__(self, season_dir: Optional[Path] = None) -> None:
        self.season_mgr = SeasonAssetManager(season_dir=season_dir) if season_dir else get_season_manager()
        self.season_dir = Path(self.season_mgr.season_dir)

    def harvest(self, source_path: Path, output_dir: Optional[Path] = None) -> None:
        """从视频或截图目录中提取卡片切片并归档至赛季图库"""
        out_dir = Path(output_dir) if output_dir else get_gallery_dir()
        characters_dir = out_dir / "characters"
        characters_low_dir = out_dir / "characters_low"
        items_dir = out_dir / "items"

        for p in (characters_dir, characters_low_dir, items_dir):
            p.mkdir(parents=True, exist_ok=True)

        source_path = Path(source_path)
        logger.info(f"开始从数据源 {source_path} 采集模板并归档至 {out_dir}...")

        yolo_weights = get_yolo_weights()
        if not yolo_weights.exists():
            for fallback_name in ("yolo26n.pt", "yolo11n.pt"):
                fallback = get_yolo_home() / "weights" / fallback_name
                if fallback.exists():
                    yolo_weights = fallback
                    break

        logger.info(f"加载 YOLO 权重: {yolo_weights}")
        from ultralytics import YOLO

        yolo_model = YOLO(str(yolo_weights))
        ocr_engine = RapidOCREngine()

        logger.info(f"开始流式处理样本: {source_path}")

        target_classes = {5: "slot_front", 6: "slot_bench", 7: "slot_shop", 8: "slot_item"}
        char_names = set(self.season_mgr.manifest.characters.keys())
        item_names = set(self.season_mgr.manifest.equipment.keys())

        def _next_variant_path(target_dir: Path, canonical_name: str) -> Path:
            idx = 1
            while True:
                candidate = target_dir / f"{canonical_name}_v{idx}.png"
                if not candidate.exists():
                    return candidate
                idx += 1

        harvested_count = 0
        for stem_name, frame in _iter_frames(source_path):
            h, w = frame.shape[:2]
            results = yolo_model(frame, conf=0.45, imgsz=1280, verbose=False)
            if not results or not len(results[0].boxes):
                continue

            boxes = results[0].boxes
            for b_idx, box in enumerate(boxes):
                cls_id = int(box.cls[0].item())
                if cls_id not in target_classes:
                    continue

                cls_name = target_classes[cls_id]
                x1, y1, x2, y2 = [int(v.item()) for v in box.xyxy[0]]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if (x2 - x1) < 20 or (y2 - y1) < 20:
                    continue

                crop = frame[y1:y2, x1:x2]
                ch, cw = crop.shape[:2]

                if cls_name in ("slot_shop", "slot_bench", "slot_front"):
                    ocr_res, _ = ocr_engine.detect_and_recognize(crop)
                    combined_text = "".join([d["text"] for d in ocr_res]).replace(" ", "")

                    matched_char = None
                    if combined_text:
                        if combined_text in char_names:
                            matched_char = combined_text
                        elif len(combined_text) >= 2:
                            for cname in sorted(char_names, key=len, reverse=True):
                                if cname in combined_text or combined_text in cname:
                                    matched_char = cname
                                    break
                        if not matched_char:
                            matched_char = self.season_mgr.resolve_character_name(combined_text)
                            if matched_char not in char_names:
                                matched_char = None

                    if matched_char:
                        center_crop = crop[int(ch * 0.12):int(ch * 0.70), int(cw * 0.14):int(cw * 0.82)]
                        save_target = center_crop if center_crop.size > 0 else crop
                        target_dir = characters_dir if cls_name == "slot_shop" else characters_low_dir
                        save_path = _next_variant_path(target_dir, matched_char)
                        cv2.imencode(".png", save_target)[1].tofile(str(save_path))
                        harvested_count += 1

                elif cls_name == "slot_item":
                    ocr_res, _ = ocr_engine.detect_and_recognize(crop)
                    combined_text = "".join([d["text"] for d in ocr_res]).replace(" ", "")
                    matched_item = None
                    if combined_text:
                        if combined_text in item_names:
                            matched_item = combined_text
                        elif len(combined_text) >= 2:
                            for iname in sorted(item_names, key=len, reverse=True):
                                if iname in combined_text or combined_text in iname:
                                    matched_item = iname
                                    break
                        if not matched_item:
                            matched_item = self.season_mgr.resolve_equipment_name(combined_text)
                            if matched_item not in item_names:
                                matched_item = None

                    if matched_item:
                        save_path = _next_variant_path(items_dir, matched_item)
                        cv2.imencode(".png", crop)[1].tofile(str(save_path))
                        harvested_count += 1

        logger.info(f"模板采集扫描完毕: 成功提取并归档 {harvested_count} 份模板资产至 {out_dir}。")

    def validate(self) -> bool:
        """静态校验赛季资产齐备性与配方闭合性"""
        logger.info(f"开始静态校验赛季资产: 赛季ID={self.season_mgr.manifest.season_id} ...")
        errors: List[str] = []
        warnings: List[str] = []

        manifest = self.season_mgr.manifest
        if not manifest.characters:
            errors.append("角色表 (characters.json) 为空或未加载任何角色！")
        else:
            logger.info(f"角色齐备性检查通过: 共 {len(manifest.characters)} 名角色。")

        if not manifest.bonds:
            warnings.append("羁绊表 (bonds.json) 为空或未加载！")
        else:
            logger.info(f"羁绊齐备性检查通过: 共 {len(manifest.bonds)} 个羁绊。")

        if not manifest.equipment:
            errors.append("装备表 (equipment.json) 为空！")
        else:
            logger.info(f"装备齐备性检查通过: 共 {len(manifest.equipment)} 件装备。")

        recipe_count = len(self.season_mgr._recipe_lookup)
        logger.info(f"已展开多源装备合成配方: {recipe_count} 条")
        if recipe_count == 0:
            warnings.append("未发现任何装备合成配方！")
        else:
            for (item_a, item_b), product in self.season_mgr._recipe_lookup.items():
                if product not in manifest.equipment:
                    warnings.append(f"配方产物 [{product}] 未在装备表中定义！(原料: {item_a} + {item_b})")

        for char_name, char_cfg in manifest.characters.items():
            for mb in char_cfg.multi_bonds:
                if mb not in manifest.bonds:
                    warnings.append(f"角色 [{char_name}] 所属羁绊 [{mb}] 未在羁绊表中登记！")
            if char_cfg.independent_bond and char_cfg.independent_bond not in manifest.bonds:
                warnings.append(f"角色 [{char_name}] 独立羁绊 [{char_cfg.independent_bond}] 未在羁绊表中登记！")

        # 检查图库模板齐备性与两两特征余弦冲突矩阵 (Cosine Conflict Matrix > 0.92)
        gallery_paths = [
            self.season_dir / "gallery",
            get_gallery_dir(),
        ]
        active_gallery = None
        for gp in gallery_paths:
            if gp.exists() and any(gp.iterdir()):
                active_gallery = gp
                break

        if not active_gallery:
            warnings.append("未找到可用图库目录，图库特征校验跳过。")
        else:
            logger.info(f"开始图库特征与余弦冲突矩阵校验: {active_gallery}")
            try:
                from core.perception.metric_engine import DeepMetricEngine

                metric_engine = DeepMetricEngine(gallery_dir=active_gallery)
                if hasattr(metric_engine, "gallery") and hasattr(metric_engine.gallery, "features"):
                    feats = metric_engine.gallery.features
                    labels = metric_engine.gallery.canonical_labels
                    cats = metric_engine.gallery.categories

                    if feats is not None and len(feats) > 0:
                        sim_matrix = feats @ feats.T
                        n = len(labels)
                        conflict_pairs = []
                        for i in range(n):
                            for j in range(i + 1, n):
                                if cats[i] == cats[j] and labels[i] != labels[j]:
                                    sim = float(sim_matrix[i, j])
                                    if sim > 0.92:
                                        conflict_pairs.append((cats[i], labels[i], labels[j], sim))

                        logger.info(f"余弦冲突矩阵计算完毕: 共比对 {n} 份模板，检出高相似冲突对数: {len(conflict_pairs)}")
                        for cat, la, lb, sim in conflict_pairs:
                            warnings.append(f"特征余弦冲突告警 (sim={sim:.3f} > 0.92) [{cat}]: [{la}] 与 [{lb}] 视觉特征高度重叠！")
            except Exception as e:
                warnings.append(f"DeepMetric 图库特征余弦比对异常: {e}")

        print("\n" + "=" * 60)
        print("赛季资产静态健康度报告")
        print("=" * 60)
        print(f"致命错误 (Errors): {len(errors)} 项")
        for err in errors:
            print(f"  [ERROR] {err}")
        print(f"潜在警告 (Warnings): {len(warnings)} 项")
        for w in warnings[:15]:
            print(f"  [WARN] {w}")
        if len(warnings) > 15:
            print(f"  ... 另有 {len(warnings) - 15} 项警告省略")

        is_passed = len(errors) == 0
        print("-" * 60)
        print(f"最终校验结论: {'[通过]' if is_passed else '[未通过]'}")
        print("=" * 60 + "\n")
        return is_passed


def main():
    parser = argparse.ArgumentParser(description="新赛季图库自动化采集与资产静态校验工具")
    parser.add_argument("--mode", choices=["harvest", "validate"], default="validate", help="操作模式")
    parser.add_argument("--season-dir", type=str, default="", help="赛季资产目录路径")
    parser.add_argument("--source", type=str, default="", help="录屏视频或截图目录路径 (harvest 模式)")
    parser.add_argument("--output", type=str, default="", help="切片输出目录路径 (harvest 模式)")
    args = parser.parse_args()

    s_dir = Path(args.season_dir) if args.season_dir else None
    harvester = SeasonHarvester(season_dir=s_dir)

    if args.mode == "validate":
        success = harvester.validate()
        sys.exit(0 if success else 1)
    elif args.mode == "harvest":
        if not args.source:
            print("错误: --mode harvest 必须提供 --source 数据源路径！")
            sys.exit(1)
        out = Path(args.output) if args.output else None
        harvester.harvest(Path(args.source), output_dir=out)


if __name__ == "__main__":
    main()
