# -*- coding: utf-8 -*-
"""
A:/YOLO/scripts/debug/check_dataset.py - YOLO 数据集规范、标注与划分完整性校验脚本

核心功能：
1. 修复原脚本基于 parent 相对路径错位 Bug，准确定位 `YOLO_ROOT / "my_dataset"`；
2. 读取 data.yaml 获取类别配置契约；
3. 支持扁平结构 (my_dataset/images 与 my_dataset/labels) 与划分索引 (train.txt 与 val.txt) 双重校验；
4. 校验标注框格式 (5 元素)、归一化边界 [0.0, 1.0]、空标签、缺失标签及各类别数量分布统计。
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Set

import yaml

# 动态定位 YOLO 工程根目录
_YOLO_ROOT = Path(__file__).resolve().parents[2]
if str(_YOLO_ROOT) not in sys.path:
    sys.path.insert(0, str(_YOLO_ROOT))


def check_dataset() -> bool:
    """全面校验数据集规范与完整性。

    Returns:
        若数据集配置合法且无格式损坏错误返回 True，否则返回 False。
    """
    dataset_dir = _YOLO_ROOT / "my_dataset"
    yaml_path = dataset_dir / "data.yaml"

    print("=" * 65)
    print("           YOLO 数据集规范与完整性全要素校验")
    print("=" * 65)
    print(f"[*] 数据集根目录: {dataset_dir}")
    print(f"[*] 配置文件路径: {yaml_path}\n")

    if not yaml_path.exists():
        print(f"[Error] 未找到数据集配置文件: {yaml_path}")
        return False

    with open(yaml_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    raw_names: Any = data_cfg.get("names", {})
    if isinstance(raw_names, list):
        names: Dict[int, str] = {i: str(v) for i, v in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        names = {}

    print(f"[1] 类别配置契约 (共 {len(names)} 类):")
    for k, v in sorted(names.items(), key=lambda x: x[0]):
        print(f"    - ID {k}: {v}")

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"

    if not images_dir.exists():
        print(f"[Error] 图像目录不存在: {images_dir}")
        return False
    if not labels_dir.exists():
        print(f"[Error] 标签目录不存在: {labels_dir}")
        return False

    all_disk_images = [p for p in images_dir.iterdir() if p.suffix.lower() in image_extensions]
    all_disk_labels = [p for p in labels_dir.iterdir() if p.suffix.lower() == ".txt"]
    print(f"\n[2] 磁盘样本平铺统计:")
    print(f"    - 发现图像文件: {len(all_disk_images)} 张")
    print(f"    - 发现标签文件: {len(all_disk_labels)} 个")

    has_fatal_error = False
    split_image_names: Dict[str, Set[str]] = {"train": set(), "val": set()}

    # 校验 train.txt 与 val.txt 划分
    for split in ["train", "val"]:
        txt_path = dataset_dir / f"{split}.txt"
        print(f"\n[3] 校验数据集划分: [{split}] ({txt_path.name})")

        if not txt_path.exists():
            print(f"    [Warning] 划分索引文件不存在: {txt_path}")
            continue

        raw_lines = [l.strip() for l in txt_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"    - 索引条目总数: {len(raw_lines)} 张")

        if len(raw_lines) == 0:
            print(f"    [Notice] 当前划分索引为空！")
            continue

        missing_images = 0
        missing_labels = 0
        corrupted_lines = 0
        bbox_out_of_bounds = 0
        class_counter = Counter()

        for line in raw_lines:
            img_p = Path(line)
            if not img_p.exists():
                filename = line.replace("\\", "/").rsplit("/", 1)[-1]
                fallback = images_dir / filename
                if fallback.exists():
                    img_p = fallback
                else:
                    missing_images += 1
                    has_fatal_error = True
                    continue

            split_image_names[split].add(img_p.name)
            lbl_file = labels_dir / f"{img_p.stem}.txt"
            if not lbl_file.exists():
                missing_labels += 1
            else:
                try:
                    with open(lbl_file, "r", encoding="utf-8") as lf:
                        for line_idx, l in enumerate(lf):
                            parts = l.strip().split()
                            if not parts:
                                continue
                            if len(parts) != 5:
                                corrupted_lines += 1
                                print(f"    [Format Error] {lbl_file.name} 第 {line_idx + 1} 行格式不合规 (应为 5 个值): {l.strip()}")
                                has_fatal_error = True
                                continue
                            try:
                                cls_id = int(parts[0])
                                coords = [float(x) for x in parts[1:]]
                                if cls_id not in names:
                                    corrupted_lines += 1
                                    print(f"    [Class Error] {lbl_file.name} 第 {line_idx + 1} 行类别 ID 未在 data.yaml 中定义: {cls_id}")
                                    has_fatal_error = True
                                    continue
                                class_counter[cls_id] += 1
                                if not all(math.isfinite(c) for c in coords):
                                    bbox_out_of_bounds += 1
                                    print(f"    [BBox Error] {lbl_file.name} 第 {line_idx + 1} 行含 NaN/Inf 非法坐标: {coords}")
                                    has_fatal_error = True
                                    continue
                                xc, yc, bw, bh = coords
                                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                                    bbox_out_of_bounds += 1
                                    print(f"    [BBox Error] {lbl_file.name} 第 {line_idx + 1} 行坐标越界或零宽高: {coords}")
                                    has_fatal_error = True
                            except ValueError:
                                corrupted_lines += 1
                                has_fatal_error = True
                except Exception as exc:
                    print(f"    [Read Error] 读取 {lbl_file.name} 失败: {exc}")
                    corrupted_lines += 1
                    has_fatal_error = True

        if missing_images > 0:
            print(f"    [Error] 共有 {missing_images} 张索引图片在磁盘不存在！")
        else:
            print(f"    [OK] 索引内所有图像磁盘文件均存在。")

        if missing_labels > 0:
            print(f"    [Notice] 共有 {missing_labels} 张图片未标注 (为纯背景负样本)。")
        else:
            print(f"    [OK] 所有图片均已匹配对应标注文件。")

        if corrupted_lines == 0 and bbox_out_of_bounds == 0:
            print(f"    [OK] 标注文件格式与坐标范围均合规。")

        print(f"    - 各类别标注框分布统计:")
        for cls_id in sorted(names.keys()):
            name = names.get(cls_id, f"class_{cls_id}")
            count = class_counter.get(cls_id, 0)
            print(f"      - ID {cls_id:>2} ({name:<14}): {count:>5} 个目标")

    overlap = split_image_names["train"] & split_image_names["val"]
    if overlap:
        print(f"\n    [Error] 检测到训练集与验证集存在 {len(overlap)} 张重叠泄漏样本: {sorted(overlap)[:5]}")
        has_fatal_error = True

    print("\n" + "=" * 65)
    if has_fatal_error:
        print("[!] 数据集校验完成：检测到格式或越界错误，请根据上述提示修复！")
        return False
    else:
        print("[+] 数据集校验 100% 通过！结构与标注均合规。")
        print("=" * 65)
        return True


if __name__ == "__main__":
    success = check_dataset()
    sys.exit(0 if success else 1)
