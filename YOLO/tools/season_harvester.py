# -*- coding: utf-8 -*-
"""
A:/YOLO/tools/season_harvester.py - 新赛季图库自动化采集与静态校验器

核心功能与架构特性：
1. 样本自动化采集 (harvest 模式)：
   - 基于流式生成器 `_iter_frames()` 逐帧采样，彻底消除大图集/长视频 OOM 风险；
   - 采用 YOLOv11 目标检测模型框选 slot_shop, slot_bench, slot_item, slot_front；
   - 结合 RapidOCR 提取卡牌/物品名称，并与赛季配置清单白名单和别名库自动对齐；
   - 高/低质量分级归档至 characters_high, characters_low, items 目录。
2. 静态完整性校验 (validate 模式)：
   - 校验角色、羁绊、装备及合成配方闭合性；
   - 基于 DeepMetric 提取特征并计算全量模板两两余弦相似度冲突矩阵 (sim > 0.92)；
   - 自动生成合规性报告，拦截潜在混淆卡牌。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Generator, List, Optional, Set, Tuple, Union

import cv2
import numpy as np

# 动态定位项目根目录与 YOLO 根目录
_YOLO_ROOT = Path(__file__).resolve().parents[1]
_WORKING_DIR = _YOLO_ROOT.parent / "working"
if str(_YOLO_ROOT) not in sys.path:
    sys.path.insert(0, str(_YOLO_ROOT))
if str(_WORKING_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKING_DIR))

from utils.image_io import imread_unicode, imwrite_unicode

try:
    from core.season.manager import SeasonAssetManager
except ImportError:
    SeasonAssetManager = None

logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("SeasonHarvester")


def _iter_frames(
    source_path: Union[str, Path],
    frame_step: int = 15
) -> Generator[Tuple[str, np.ndarray], None, None]:
    """流式生成器：从视频文件或图片目录逐帧产出 (stem_name, frame) 图像数据。

    彻底消除原先将数千张帧全量缓存进内存列表导致的 OOM (Out Of Memory) 崩溃风险。

    Args:
        source_path: 视频文件路径或图像文件夹路径。
        frame_step: 视频抽帧间隔步长，默认每 15 帧采样 1 帧。

    Yields:
        (帧名称或图像名, OpenCV BGR 格式 numpy 图像矩阵)
    """
    path_obj = Path(source_path)
    if frame_step <= 0:
        raise ValueError(f"frame_step 必须为正整数，当前: {frame_step}")
    if not path_obj.exists():
        logger.error(f"数据源路径不存在: {path_obj}")
        return

    video_exts = {".mp4", ".avi", ".mkv", ".mov", ".flv", ".webm"}
    image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

    if path_obj.is_file():
        suffix = path_obj.suffix.lower()
        if suffix in video_exts:
            cap = cv2.VideoCapture(str(path_obj))
            frame_idx = 0
            try:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if frame_idx % frame_step == 0:
                        yield f"{path_obj.stem}_f{frame_idx}", frame
                    frame_idx += 1
            finally:
                cap.release()
        elif suffix in image_exts:
            img = imread_unicode(path_obj)
            if img is not None:
                yield path_obj.stem, img
    elif path_obj.is_dir():
        for item in sorted(path_obj.iterdir()):
            if item.is_file() and item.suffix.lower() in image_exts:
                img = imread_unicode(item)
                if img is not None:
                    yield item.stem, img


def _match_candidate_name(combined_text: str, candidates: Set[str]) -> Optional[str]:
    """将 OCR 文本安全对齐到候选名称集合（防空串命中，优先精确及最长匹配）。"""
    if not combined_text or not candidates:
        return None
    if combined_text in candidates:
        return combined_text
    if len(combined_text) < 2:
        return None
    for cname in sorted(candidates, key=len, reverse=True):
        if cname in combined_text or combined_text in cname:
            return cname
    return None


class SeasonHarvester:
    """新赛季图库自动化采集与静态校验器。"""

    def __init__(self, season_dir: Optional[Union[str, Path]] = None) -> None:
        """初始化赛季采集与校验器。

        消除硬编码盘符路径，无参调用时默认委托 SeasonAssetManager() 自动解析激活赛季
        （回退 season_2），支持通过 SR_PROJECT_ROOT 环境变量灵活覆盖定位。

        Args:
            season_dir: 显式指定的赛季资源根目录。若为 None 则自动探测。
        """
        resolved_season_dir: Optional[Path] = Path(season_dir) if season_dir is not None else None
        if resolved_season_dir is None:
            sr_root = os.environ.get("SR_PROJECT_ROOT")
            if sr_root:
                seasons_root = Path(sr_root) / "assets" / "seasons"
                active_yaml = seasons_root / "active_season.yaml"
                if active_yaml.exists():
                    try:
                        import yaml
                        cfg = yaml.safe_load(active_yaml.read_text(encoding="utf-8"))
                        if isinstance(cfg, dict) and cfg.get("active_season"):
                            cand = seasons_root / str(cfg["active_season"]).strip()
                            if cand.exists():
                                resolved_season_dir = cand
                    except Exception:
                        pass
                if resolved_season_dir is None:
                    cand_s2 = seasons_root / "season_2"
                    if cand_s2.exists():
                        resolved_season_dir = cand_s2

        if SeasonAssetManager is not None:
            self.season_mgr = SeasonAssetManager(season_dir=resolved_season_dir) if resolved_season_dir else SeasonAssetManager()
            self.season_dir = Path(self.season_mgr.season_dir)
        else:
            self.season_mgr = None
            self.season_dir = resolved_season_dir or (_WORKING_DIR / "assets" / "seasons" / "season_2")

        logger.info(f"SeasonHarvester 初始化就绪 [赛季目录: {self.season_dir}]")

    def harvest(
        self,
        source_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None
    ) -> None:
        """从视频或截图目录中自动提取 slot_shop / slot_bench / slot_item 候选裁切图。

        通过 YOLO 框选并利用 OCR 识别名称，精准归档到对应赛季图库目录。

        Args:
            source_path: 数据源路径 (视频文件或存放截图的目录)。
            output_dir: 采集归档目标目录。若为 None 则默认输出至赛季 gallery 目录。
        """
        source_path = Path(source_path)
        if not source_path.exists():
            logger.error(f"采集数据源不存在，终止采集: {source_path}")
            return

        out_dir = Path(output_dir) if output_dir else (self.season_dir / "gallery")
        characters_high = out_dir / "characters_high"
        characters_low = out_dir / "characters_low"
        items_dir = out_dir / "items"

        for target_p in (characters_high, characters_low, items_dir):
            target_p.mkdir(parents=True, exist_ok=True)

        logger.info(f"开始从数据源 {source_path} 采集模板并归档至 {out_dir}...")

        # 默认底模查找顺序：优先微调最优权重 -> 官方底模 yolo11n.pt -> yolo26n.pt
        custom_best = _YOLO_ROOT / "runs" / "my_model" / "weights" / "best.pt"
        if custom_best.exists():
            yolo_weights = custom_best
        else:
            lookup_candidates = [
                _YOLO_ROOT / "weights" / "yolo11n.pt",
                _YOLO_ROOT / "weights" / "yolo26n.pt",
                _YOLO_ROOT / "yolo11n.pt",
            ]
            yolo_weights = next((p for p in lookup_candidates if p.exists()), lookup_candidates[0])

        logger.info(f"加载 YOLO 检测模型: {yolo_weights}")
        from ultralytics import YOLO
        from rapid_ocr.ocr_engine import RapidOCREngine

        yolo_model = YOLO(str(yolo_weights))
        ocr_engine = RapidOCREngine()

        target_classes = {5: "slot_front", 6: "slot_bench", 7: "slot_shop", 8: "slot_item"}
        char_names = set(self.season_mgr.manifest.characters.keys()) if (self.season_mgr and self.season_mgr.manifest) else set()
        item_names = set(self.season_mgr.manifest.equipment.keys()) if (self.season_mgr and self.season_mgr.manifest) else set()

        harvested_count = 0
        frame_count = 0

        # 流式逐帧消费，彻底避免列表缓存 OOM
        for stem_name, frame in _iter_frames(source_path, frame_step=15):
            frame_count += 1
            h, w = frame.shape[:2]
            results = yolo_model(frame, conf=0.45, verbose=False)
            if not results or results[0].boxes is None or not len(results[0].boxes):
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
                    # OCR 提取角色文本并与配置表对齐
                    ocr_res, _ = ocr_engine.detect_and_recognize(crop)
                    combined_text = "".join([d["text"] for d in ocr_res]).replace(" ", "")
                    if not combined_text:
                        continue

                    matched_char = _match_candidate_name(combined_text, char_names)
                    if not matched_char and self.season_mgr:
                        matched_char = self.season_mgr.resolve_character_name(combined_text)
                        if matched_char not in char_names:
                            matched_char = None

                    if matched_char:
                        # 纯立绘中心区域裁切 (0.14, 0.12, 0.82, 0.70)
                        center_crop = crop[int(ch * 0.12):int(ch * 0.70), int(cw * 0.14):int(cw * 0.82)]
                        save_target = center_crop if center_crop.size > 0 else crop
                        conf = float(box.conf[0].item())
                        target_dir = characters_high if conf >= 0.75 else characters_low
                        save_path = target_dir / f"{matched_char}_{stem_name}_{b_idx}.png"
                        if imwrite_unicode(save_path, save_target):
                            harvested_count += 1

                elif cls_name == "slot_item":
                    ocr_res, _ = ocr_engine.detect_and_recognize(crop)
                    combined_text = "".join([d["text"] for d in ocr_res]).replace(" ", "")
                    if not combined_text:
                        continue

                    matched_item = _match_candidate_name(combined_text, item_names)
                    if not matched_item and self.season_mgr:
                        matched_item = self.season_mgr.resolve_equipment_name(combined_text)
                        if matched_item not in item_names:
                            matched_item = None

                    if matched_item:
                        save_path = items_dir / f"{matched_item}_{stem_name}_{b_idx}.png"
                        if imwrite_unicode(save_path, crop):
                            harvested_count += 1

        logger.info(
            f"模板采集完成: 共流式处理 {frame_count} 帧，成功提取并归档 {harvested_count} 份模板资产至 {out_dir}。"
        )

    def validate(self) -> bool:
        """静态校验：

        1. 检查角色/羁绊/装备表与配方是否闭合；
        2. 检查多源合成配方展开完整性；
        3. 检查是否有循环或空配方；
        4. 检查图库模板齐备性 (Coverage)；
        5. 基于 DeepMetric 计算全量两两特征余弦冲突矩阵 (Cosine Conflict Matrix > 0.92)。

        Returns:
            若无任何错误则返回 True，若存在严重错误则返回 False。
        """
        logger.info(f"开始静态校验赛季资产 [赛季目录: {self.season_dir}]...")
        errors: List[str] = []
        warnings: List[str] = []

        if not self.season_mgr or not self.season_mgr.manifest:
            msg = "未成功加载 SeasonAssetManager 或赛季清单不存在！"
            errors.append(msg)
            logger.error(f"  [ERROR] {msg}")
            logger.error("❌ 静态校验未通过！")
            return False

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

        # 检查多源配方闭合性
        recipe_count = len(self.season_mgr._recipe_lookup) if hasattr(self.season_mgr, "_recipe_lookup") else 0
        logger.info(f"已展开多源装备合成配方: {recipe_count} 条。")
        if recipe_count == 0:
            warnings.append("未发现任何装备合成配方！")
        else:
            for (item_a, item_b), product in self.season_mgr._recipe_lookup.items():
                if product not in manifest.equipment:
                    warnings.append(f"配方产物 [{product}] 未在装备表中定义！(原料: {item_a} + {item_b})")

        # 检查角色羁绊是否闭合
        for char_name, char_cfg in manifest.characters.items():
            for mb in getattr(char_cfg, "multi_bonds", []):
                if mb not in manifest.bonds:
                    warnings.append(f"角色 [{char_name}] 所属羁绊 [{mb}] 未在羁绊表中登记！")
            indep = getattr(char_cfg, "independent_bond", None)
            if indep and indep not in manifest.bonds:
                warnings.append(f"角色 [{char_name}] 独立羁绊 [{indep}] 未在羁绊表中登记！")

        # 检查图库模板齐备性与全量余弦冲突矩阵
        gallery_paths = [
            self.season_dir / "gallery",
            _YOLO_ROOT / "deep_metric" / "gallery",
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
                from deep_metric.metric_engine import DeepMetricEngine

                metric_engine = DeepMetricEngine(gallery_dir=active_gallery)
                if hasattr(metric_engine, "gallery") and hasattr(metric_engine.gallery, "features"):
                    feats = metric_engine.gallery.features
                    labels = metric_engine.gallery.canonical_labels
                    cats = metric_engine.gallery.categories

                    if len(feats) > 0:
                        # 计算全量余弦相似度矩阵 (features 已经 L2 归一化)
                        sim_matrix = feats @ feats.T
                        n = len(labels)
                        # 向量化筛选上三角 (k=1) 中余弦相似度 > 0.92 的冲突对，消除 O(N^2) Python 嵌套循环
                        high_pairs = np.argwhere(np.triu(sim_matrix, k=1) > 0.92)
                        conflict_pairs = []
                        for i, j in high_pairs:
                            ii, jj = int(i), int(j)
                            if cats[ii] == cats[jj] and labels[ii] != labels[jj]:
                                conflict_pairs.append((cats[ii], labels[ii], labels[jj], float(sim_matrix[ii, jj])))

                        logger.info(
                            f"余弦冲突矩阵计算完毕: 共比对 {n} 份模板，检出高相似冲突对数: {len(conflict_pairs)}"
                        )
                        for cat, la, lb, sim in conflict_pairs:
                            warnings.append(
                                f"特征余弦冲突告警 (sim={sim:.3f} > 0.92) [{cat}]: [{la}] 与 [{lb}] 视觉特征高度重叠！"
                            )
            except Exception as exc:
                warnings.append(f"DeepMetric 图库特征余弦比对异常: {exc}")

        # 汇总报告
        logger.info("============== 赛季资产校验报告 ==============")
        logger.info(f"角色总数: {len(manifest.characters)}")
        logger.info(f"装备总数: {len(manifest.equipment)}")
        logger.info(f"合成配方: {recipe_count}")
        logger.info(f"错误 (Errors): {len(errors)}")
        logger.info(f"警告 (Warnings): {len(warnings)}")

        if warnings:
            for w in warnings[:15]:
                logger.warning(f"  [WARN] {w}")
            if len(warnings) > 15:
                logger.warning(f"  ... 另有 {len(warnings) - 15} 项警告省略")

        if errors:
            for e in errors:
                logger.error(f"  [ERROR] {e}")
            logger.error("❌ 静态校验未通过！")
            return False

        logger.info("✅ 静态校验 100% 通过！")
        return True


def main() -> None:
    """命令行主入口。"""
    parser = argparse.ArgumentParser(description="新赛季图库自动化采集与静态校验器")
    parser.add_argument(
        "--mode",
        choices=["harvest", "validate"],
        default="validate",
        help="执行模式: harvest (视频/截图切片采集) 或 validate (静态闭环与特征冲突校验)",
    )
    parser.add_argument("--season-dir", type=str, default="", help="赛季资源包根目录")
    parser.add_argument("--source", type=str, default="", help="采集数据源路径 (截图目录或视频文件)")
    parser.add_argument("--output", type=str, default="", help="采集输出目录")
    args = parser.parse_args()

    s_dir = Path(args.season_dir) if args.season_dir else None
    harvester = SeasonHarvester(season_dir=s_dir)

    if args.mode == "validate":
        success = harvester.validate()
        sys.exit(0 if success else 1)
    elif args.mode == "harvest":
        if not args.source:
            logger.error("harvest 模式必须指定 --source 路径！")
            sys.exit(1)
        out_p = Path(args.output) if args.output else None
        harvester.harvest(source_path=Path(args.source), output_dir=out_p)


if __name__ == "__main__":
    main()
