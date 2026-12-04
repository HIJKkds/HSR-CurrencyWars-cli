# -*- coding: utf-8 -*-
"""装备合成矩阵图（12×12 下三角）几何网格切片并按类别归档。"""
from __future__ import annotations
import os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import ensure_paths, get_logger, imread_unicode, imwrite_unicode, save_json
ensure_paths()
from core.infra.config import get_captures_dir, get_gallery_dir
import cv2, numpy as np
logger = get_logger("EquipCropper")
BASE_ITEMS_ROW = ["种子袋", "蓝水晶", "轮滑鞋", "折叠刀", "玩具枪", "金星星", "吊坠", "背包", "钻头", "电池", "红宝石"]
BASE_ITEMS_COL = ["蓝水晶", "轮滑鞋", "折叠刀", "玩具枪", "金星星", "吊坠", "背包", "钻头", "电池", "红宝石", "种子袋"]
def crop_equipment_matrix(image_path, output_dir=None, sync_gallery_dir=None):
    if output_dir is None: output_dir = str(get_captures_dir() / "crops_equipment")
    if sync_gallery_dir is None: sync_gallery_dir = str(get_gallery_dir() / "items")
    if not os.path.exists(image_path): raise FileNotFoundError(f"未找到输入图片: {image_path}")
    if (img := imread_unicode(image_path)) is None: raise ValueError(f"无法解码图像文件: {image_path}")
    h, w = img.shape[:2]; logger.info(f"成功载入合成表图片，分辨率: {w}x{h}")
    y_cuts = [0, 49, 98, 147, 196, 246, 295, 344, 393, 443, 492, 541, 595]; x_cuts = [7, 65, 124, 183, 242, 300, 359, 418, 477, 535, 594, 653, 710]
    dir_all, dir_base, dir_synth, dir_emblem = (os.path.join(output_dir, n) for n in ("all", "base", "synthetic", "emblems"))
    for d in [dir_all, dir_base, dir_synth, dir_emblem]: os.makedirs(d, exist_ok=True)
    if sync_gallery_dir: os.makedirs(sync_gallery_dir, exist_ok=True)
    vis_img = img.copy(); bg_color = np.array([71, 70, 70], dtype=np.float32); cropped_records = []
    for r in range(12):
        for c in range(12):
            y1, y2, x1, x2 = y_cuts[r], y_cuts[r + 1], x_cuts[c], x_cuts[c + 1]
            patch = img[y1 + 8:y2 - 8, x1 + 8:x2 - 8]
            if patch.size == 0: continue
            if np.mean(np.abs(patch.astype(np.float32) - bg_color)) <= 15 and np.std(patch) <= 15: continue
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            crop_y1, crop_y2 = max(0, cy - 21), min(h, cy + 21); crop_x1, crop_x2 = max(0, cx - 21), min(w, cx + 21)
            icon_crop = img[crop_y1:crop_y2, crop_x1:crop_x2]
            is_base = is_emblem = False; category = "synthetic"; item_name = f"synth_r{r:02d}_c{c:02d}"
            if c == 0 and r < 11: is_base, category, item_name = True, "base", f"base_{r:02d}_{BASE_ITEMS_ROW[r]}"
            elif r == 11 and 1 <= c <= 11: is_base, category, item_name = True, "base", f"base_bot_{c:02d}_{BASE_ITEMS_COL[c - 1]}"
            elif r == 10 and 1 <= c <= 11: is_emblem, category, item_name = True, "emblem", f"emblem_{c:02d}_红宝石配{BASE_ITEMS_COL[c - 1]}"
            else:
                row_base = BASE_ITEMS_ROW[r] if r < 11 else "未知"; col_base = BASE_ITEMS_COL[c - 1] if 1 <= c <= 11 else "未知"
                item_name = f"synth_{row_base}+{col_base}"
            fname = f"{item_name}.png"; imwrite_unicode(os.path.join(dir_all, fname), icon_crop)
            imwrite_unicode(os.path.join(dir_base if is_base else (dir_emblem if is_emblem else dir_synth), fname), icon_crop)
            if sync_gallery_dir: imwrite_unicode(os.path.join(sync_gallery_dir, fname), icon_crop)
            cv2.rectangle(vis_img, (crop_x1, crop_y1), (crop_x2, crop_y2), (0, 255, 0) if is_base else ((0, 165, 255) if is_emblem else (255, 255, 0)), 1)
            cropped_records.append({"row": r, "col": c, "category": category, "name": item_name, "center": (cx, cy), "bbox": [crop_x1, crop_y1, crop_x2, crop_y2]})
    overview_path = os.path.join(output_dir, "overview_equipment_crops.png"); imwrite_unicode(overview_path, vis_img)
    cats = {k: sum(1 for x in cropped_records if x["category"] == k) for k in ("base", "synthetic", "emblem")}
    save_json(os.path.join(output_dir, "equipment_crops_meta.json"), {"total_items": len(cropped_records), "categories_count": {"base": cats["base"], "synthetic": cats["synthetic"], "emblems": cats["emblem"]}, "items": cropped_records}, indent=2)
    logger.info(f"✅ 切片完成！共提取 {len(cropped_records)} 个图标：")
    logger.info("   ├─ 基础散件 (base): %d 个 -> %s", cats["base"], dir_base); logger.info("   ├─ 合成装备 (synthetic): %d 个 -> %s", cats["synthetic"], dir_synth)
    logger.info("   ├─ 羁绊徽章 (emblems): %d 个 -> %s", cats["emblem"], dir_emblem)
    if sync_gallery_dir: logger.info("   └─ 已同步至素材库: %s", sync_gallery_dir)
    return {"count": len(cropped_records), "output_dir": output_dir, "overview_path": overview_path}
if __name__ == "__main__":
    target_img = sys.argv[1] if len(sys.argv) > 1 else str(get_captures_dir() / "game_window_current.png")
    if not os.path.exists(target_img):
        print(f"❌ 目标图像不存在: {target_img}\n用法: python crop_equipment_matrix.py <图片路径>"); sys.exit(1)
    crop_equipment_matrix(target_img)
