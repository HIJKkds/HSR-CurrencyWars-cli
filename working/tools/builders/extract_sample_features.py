# -*- coding: utf-8 -*-
"""
tools/extract_sample_features.py - 样本集多模态感知特征批处理提取与离线缓存器

功能：
1. 遍历 working/captures/history, test_samples 以及 YOLO 数据集中的实机样本；
2. 调用 LiveGameRecognizer 提取单帧多模态特征 (YOLO目标类别及数量、OCR词条、横向卡槽布局等)；
3. 基于结构化特征与图片上下文赋予基准标注 (Ground Truth Label)；
4. 序列化导出至 a:\\working\\captures\\sample_features_cache.json，
   彻底消除后续网格调优与遗传算法时重复加载庞大深度学习模型的数百秒开销。
"""

import os
import sys
import json
import time
import argparse
import logging
from collections import Counter
from pathlib import Path
from typing import List, Dict, Any, Optional

import cv2
import numpy as np

# 路径自适应注入
WORKING_DIR = Path(__file__).resolve().parents[2]
if str(WORKING_DIR) not in sys.path:
    sys.path.insert(0, str(WORKING_DIR))
from core.infra.config import config, get_yolo_home

from core.perception.recognizer import LiveGameRecognizer
from core.state_machine.context import PerceptionContext
from core.state_machine.base import StateID

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FeatureExtractor")


def infer_ground_truth_label(c_counts: Dict[str, int], ocr_text: str, card_count: int, file_name: str) -> str:
    """基于先验强约束为历史样本推断高质量地面真值 (Pseudo Ground-Truth)"""
    ocr_lower = ocr_text.lower()
    fn_lower = file_name.lower()

    # 1. 大厅/入场判定
    if any(k in ocr_lower for k in ["开始「货币战争」", "货币战争", "开始挑战", "开启挑战", "进入探索"]) and c_counts.get("slot_shop", 0) == 0:
        return StateID.LOBBY.value

    # 2. 胜利与结算
    if any(k in ocr_lower for k in ["战斗胜利", "通关", "胜利", "领取奖励", "点击空白处"]) and c_counts.get("slot_shop", 0) == 0:
        return StateID.SETTLEMENT.value

    # 3. 投资环境选择 (开局3选1)
    if any(k in ocr_lower for k in ["投资环境", "环境刷新", "选择投资环境", "环境"]) and card_count in [2, 3]:
        return StateID.ENV_SELECT.value

    # 4. 投资策略选择 (1-3, 2-2, 3-2 3选1)
    if any(k in ocr_lower for k in ["投资策略", "选择投资策略", "刷新策略", "剩余刷新", "策略", "重投"]) and card_count in [2, 3]:
        return StateID.STRATEGY_SELECT.value

    # 5. 遭遇节点 (2选1)
    if any(k in ocr_lower for k in ["遭遇", "选择敌人", "强敌", "难度", "普通"]) and card_count == 2:
        return StateID.ENCOUNTER.value

    # 6. 补给节点 (5选1)
    if (any(k in ocr_lower for k in ["补给", "招募", "加入备战席"]) or card_count >= 4) and c_counts.get("slot_front", 0) == 0:
        return StateID.SUPPLY.value

    # 7. 战斗节点 (合并 1-1, 1-2 等奖励节点与常规战斗：无商店卡牌，且前台或备战席存在槽位)
    if (c_counts.get("slot_front", 0) >= 1 or c_counts.get("slot_bench", 0) >= 1) and c_counts.get("slot_shop", 0) == 0:
        return StateID.COMBAT.value

    # 9. 兜底回退按三选一卡牌
    if card_count == 3:
        return StateID.STRATEGY_SELECT.value

    return StateID.UNKNOWN.value


def collect_sample_paths(sample_dirs: List[Path], max_samples: int = 100) -> List[Path]:
    """多目录聚合收集可用图片路径"""
    all_imgs: List[Path] = []
    exts = [".png", ".jpg", ".jpeg", ".bmp"]

    for sdir in sample_dirs:
        if not sdir.exists():
            continue
        for p in sorted(sdir.glob("*")):
            if p.is_file() and p.suffix.lower() in exts:
                # 排除带有局部切片标记的非全屏图
                if "crop" not in p.name.lower() and "thumb" not in p.name.lower():
                    all_imgs.append(p)

    # 均匀采样抽样
    if len(all_imgs) > max_samples:
        step = len(all_imgs) / max_samples
        selected = [all_imgs[int(i * step)] for i in range(max_samples)]
        return selected
    return all_imgs


def main():
    parser = argparse.ArgumentParser(description="提取样本集多模态特征并缓存")
    parser.add_argument("--max-samples", type=int, default=40, help="最大抽样数量")
    parser.add_argument("--output", type=str, default=str(WORKING_DIR / "captures" / "sample_features_cache.json"), help="输出缓存文件")
    args = parser.parse_args()

    yolo_dir = get_yolo_home()
    sample_dirs = [
        WORKING_DIR / "captures" / "history",
        WORKING_DIR / "captures" / "test_samples",
        yolo_dir / "my_dataset" / "images" / "val"
    ]

    img_paths = collect_sample_paths(sample_dirs, max_samples=args.max_samples)
    logger.info(f"成功筛选出 {len(img_paths)} 张代表性样本图片，准备启动多模态模型提取特征...")

    recognizer = LiveGameRecognizer()
    cached_dataset: List[Dict[str, Any]] = []

    for idx, img_path in enumerate(img_paths, 1):
        try:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue

            # 执行单帧推理
            report = recognizer.process_and_identify(frame, source_name=img_path.name)
            ctx = PerceptionContext.from_recognizer_report(frame, report)

            c_counts = dict(
                Counter(
                    str(d.get("class_name"))
                    for d in ctx.detections
                    if d.get("class_name")
                )
            )
            card_count = len(ctx.get_unique_cards("slot_shop"))
            all_text = ctx.all_ocr_text

            gt_label = infer_ground_truth_label(c_counts, all_text, card_count, img_path.name)

            sample_entry = {
                "id": idx,
                "file_name": img_path.name,
                "file_path": str(img_path),
                "resolution": list(ctx.resolution),
                "ground_truth": gt_label,
                "class_counts": c_counts,
                "card_count": card_count,
                "all_ocr_text": all_text,
                "ocr_tokens": [t["text"] for t in ctx.ocr_tokens if t.get("text")],
                "detections_summary": [
                    {"class_name": d.get("class_name"), "conf": round(float(d.get("conf", 0.0)), 3)}
                    for d in ctx.detections
                ]
            }
            cached_dataset.append(sample_entry)
            logger.info(f"[{idx}/{len(img_paths)}] 提取完成: {img_path.name} -> 推断真值: {gt_label} (卡槽数: {card_count}, 检出类别: {list(c_counts.keys())})")

        except Exception as e:
            logger.warning(f"处理样本 {img_path.name} 异常: {e}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cached_dataset, f, ensure_ascii=False, indent=2)

    logger.info(f"🎉 特征提取完毕！已成功保存 {len(cached_dataset)} 条样本特征至: {out_path}")


if __name__ == "__main__":
    main()
