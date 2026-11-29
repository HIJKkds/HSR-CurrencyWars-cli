# -*- coding: utf-8 -*-
"""
crop_equipment_matrix.py - 装备合成矩阵图自动精准切片工具

功能特性：
1. 几何投影网格切片：基于《崩坏：星穹铁道》货币战争装备合成表的 12x12 下三角矩阵结构，精准切割全部 79 个图标。
2. 自动分类归档：
   - base/       : 11 种基础散件图标
   - synthetic/  : 57 种二合一进阶合成装备图标
   - emblems/    : 11 种羁绊/阵营转职星徽图标
   - gallery/    : 可直接同步至 A:\YOLO\deep_metric\gallery\items 素材库供度量学习比对！
3. 纯净内缩去黑边：自动按卡槽中心对齐裁剪，剔除表格边框黑线，输出正方形清晰图标 (42x42)。
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Optional, Dict, Tuple, List, Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from core.infra.config import get_captures_dir, get_gallery_dir

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("EquipCropper")

# 11 种基础散件的标准映射（对应行0~10 与 列1~11）
# 行 0~10 散件名称 (Y轴)
BASE_ITEMS_ROW = [
    "种子袋",   # Row 0
    "蓝水晶",   # Row 1
    "轮滑鞋",   # Row 2
    "折叠刀",   # Row 3
    "玩具枪",   # Row 4
    "金星星",   # Row 5
    "吊坠",     # Row 6
    "背包",     # Row 7
    "钻头",     # Row 8
    "电池",     # Row 9
    "红宝石",   # Row 10 (转职/金冠)
]

# 列 1~11 散件名称 (X轴，对应底部行)
BASE_ITEMS_COL = [
    "蓝水晶",   # Col 1
    "轮滑鞋",   # Col 2
    "折叠刀",   # Col 3
    "玩具枪",   # Col 4
    "金星星",   # Col 5
    "吊坠",     # Col 6
    "背包",     # Col 7
    "钻头",     # Col 8
    "电池",     # Col 9
    "红宝石",   # Col 10
    "种子袋",   # Col 11
]

def crop_equipment_matrix(
    image_path: str,
    output_dir: Optional[str] = None,
    sync_gallery_dir: Optional[str] = None,
) -> Dict[str, Any]:
    if output_dir is None:
        output_dir = str(get_captures_dir() / "crops_equipment")
    if sync_gallery_dir is None:
        sync_gallery_dir = str(get_gallery_dir() / "items")
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"未找到输入图片: {image_path}")

    # 读取原图 (采用 np.fromfile 免疫 Windows 中文路径异常)
    img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法解码图像文件: {image_path}")

    h, w = img.shape[:2]
    logger.info(f"成功载入合成表图片，分辨率: {w}x{h}")

    # 12x12 网格切分坐标点（经过像素级实测校验）
    y_cuts = [0, 49, 98, 147, 196, 246, 295, 344, 393, 443, 492, 541, 595]
    x_cuts = [7, 65, 124, 183, 242, 300, 359, 418, 477, 535, 594, 653, 710]

    # 输出目录初始化
    dir_all = os.path.join(output_dir, "all")
    dir_base = os.path.join(output_dir, "base")
    dir_synth = os.path.join(output_dir, "synthetic")
    dir_emblem = os.path.join(output_dir, "emblems")

    for d in [dir_all, dir_base, dir_synth, dir_emblem]:
        os.makedirs(d, exist_ok=True)

    if sync_gallery_dir:
        os.makedirs(sync_gallery_dir, exist_ok=True)

    vis_img = img.copy()
    bg_color = np.array([71, 70, 70], dtype=np.float32)

    cropped_records = []
    crop_half_size = 21  # 42x42 正方形切片，完美去除表格黑边

    for r in range(12):
        for c in range(12):
            y1, y2 = y_cuts[r], y_cuts[r + 1]
            x1, x2 = x_cuts[c], x_cuts[c + 1]

            # 提取单元格中心区域校验是否为空白背景
            center_patch = img[y1 + 8:y2 - 8, x1 + 8:x2 - 8]
            if center_patch.size == 0:
                continue

            diff = np.mean(np.abs(center_patch.astype(np.float32) - bg_color))
            std_val = np.std(center_patch)

            # 非空白单元格
            if diff > 15 or std_val > 15:
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                # 42x42 正方形去黑边裁剪
                crop_y1 = max(0, cy - crop_half_size)
                crop_y2 = min(h, cy + crop_half_size)
                crop_x1 = max(0, cx - crop_half_size)
                crop_x2 = min(w, cx + crop_half_size)

                icon_crop = img[crop_y1:crop_y2, crop_x1:crop_x2]

                # 自动判定类别与语义命名
                is_base = False
                is_emblem = False
                category = "synthetic"
                item_name = f"synth_r{r:02d}_c{c:02d}"

                if c == 0 and r < 11:
                    is_base = True
                    category = "base"
                    item_name = f"base_{r:02d}_{BASE_ITEMS_ROW[r]}"
                elif r == 11 and 1 <= c <= 11:
                    is_base = True
                    category = "base"
                    item_name = f"base_bot_{c:02d}_{BASE_ITEMS_COL[c - 1]}"
                elif r == 10 and 1 <= c <= 11:
                    is_emblem = True
                    category = "emblem"
                    item_name = f"emblem_{c:02d}_红宝石配{BASE_ITEMS_COL[c - 1]}"
                else:
                    # 普通合成装备：由 row 散件 + col 散件合成
                    row_base = BASE_ITEMS_ROW[r] if r < 11 else "未知"
                    col_base = BASE_ITEMS_COL[c - 1] if 1 <= c <= 11 else "未知"
                    item_name = f"synth_{row_base}+{col_base}"

                # 存储全部图标
                fname = f"{item_name}.png"
                cv2.imencode(".png", icon_crop)[1].tofile(os.path.join(dir_all, fname))

                # 按类别分别归档
                if is_base:
                    cv2.imencode(".png", icon_crop)[1].tofile(os.path.join(dir_base, fname))
                elif is_emblem:
                    cv2.imencode(".png", icon_crop)[1].tofile(os.path.join(dir_emblem, fname))
                else:
                    cv2.imencode(".png", icon_crop)[1].tofile(os.path.join(dir_synth, fname))

                # 同步至素材库
                if sync_gallery_dir:
                    cv2.imencode(".png", icon_crop)[1].tofile(os.path.join(sync_gallery_dir, fname))

                # 在可视化图上绘制框与编号
                color = (0, 255, 0) if is_base else ((0, 165, 255) if is_emblem else (255, 255, 0))
                cv2.rectangle(vis_img, (crop_x1, crop_y1), (crop_x2, crop_y2), color, 1)

                cropped_records.append({
                    "row": r,
                    "col": c,
                    "category": category,
                    "name": item_name,
                    "center": (cx, cy),
                    "bbox": [crop_x1, crop_y1, crop_x2, crop_y2]
                })

    # 保存可视化复核图
    overview_path = os.path.join(output_dir, "overview_equipment_crops.png")
    cv2.imencode(".png", vis_img)[1].tofile(overview_path)

    # 保存元数据索引 JSON
    meta_path = os.path.join(output_dir, "equipment_crops_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "total_items": len(cropped_records),
            "categories_count": {
                "base": sum(1 for x in cropped_records if x["category"] == "base"),
                "synthetic": sum(1 for x in cropped_records if x["category"] == "synthetic"),
                "emblems": sum(1 for x in cropped_records if x["category"] == "emblem")
            },
            "items": cropped_records
        }, f, ensure_ascii=False, indent=2)

    logger.info(f"✅ 切片完成！共提取 {len(cropped_records)} 个图标：")
    logger.info(f"   ├─ 基础散件 (base): {sum(1 for x in cropped_records if x['category'] == 'base')} 个 -> {dir_base}")
    logger.info(f"   ├─ 合成装备 (synthetic): {sum(1 for x in cropped_records if x['category'] == 'synthetic')} 个 -> {dir_synth}")
    logger.info(f"   ├─ 羁绊徽章 (emblems): {sum(1 for x in cropped_records if x['category'] == 'emblem')} 个 -> {dir_emblem}")
    if sync_gallery_dir:
        logger.info(f"   └─ 已同步至素材库: {sync_gallery_dir}")

    return {
        "count": len(cropped_records),
        "output_dir": output_dir,
        "overview_path": overview_path
    }


if __name__ == "__main__":
    default_img = get_captures_dir() / "game_window_current.png"
    target_img = sys.argv[1] if len(sys.argv) > 1 else str(default_img)
    if not os.path.exists(target_img):
        print(f"❌ 目标图像不存在: {target_img}\n用法: python crop_equipment_matrix.py <图片路径>")
        sys.exit(1)
    crop_equipment_matrix(target_img)
