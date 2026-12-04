# -*- coding: utf-8 -*-
"""A:/YOLO/scripts/debug/check_dataset.py - YOLO 数据集规范、标注与划分完整性校验。"""
import math, sys; from collections import Counter; from pathlib import Path; from typing import Any, Dict, Set, Tuple; import yaml
try: from . import _common as C  # 兼容 `python <script>` 与 `import scripts.debug.<script>` 两种入口
except ImportError: import _common as C

def _scan_split(split: str, dataset_dir: Path, images_dir: Path, labels_dir: Path, names: Dict[int, str]) -> Tuple[bool, Set[str]]:
    """校验单个划分（索引 / 图片 / 标签 / 类别 ID / 坐标范围），返回 (是否有致命错误, 图片名集合)。"""; txt_path = dataset_dir / f"{split}.txt"; print(f"\n[3] 校验数据集划分: [{split}] ({txt_path.name})")
    if not txt_path.exists(): print(f"    [Warning] 划分索引文件不存在: {txt_path}"); return False, set()
    raw_lines = C.read_index(txt_path); print(f"    - 索引条目总数: {len(raw_lines)} 张")
    if not raw_lines: print("    [Notice] 当前划分索引为空！"); return False, set()
    fatal, missing_images, missing_labels, corrupted_lines, bbox_out_of_bounds = False, 0, 0, 0, 0; class_counter: Counter = Counter(); img_names: Set[str] = set()
    for line in raw_lines:
        img_p = Path(line)
        if not img_p.exists():
            img_p = images_dir / line.replace("\\", "/").rsplit("/", 1)[-1]
            if not img_p.exists(): missing_images += 1; fatal = True; continue
        img_names.add(img_p.name); lbl_file = labels_dir / f"{img_p.stem}.txt"
        if not lbl_file.exists(): missing_labels += 1; continue
        try: lbl_lines = lbl_file.read_text(encoding="utf-8").splitlines()
        except Exception as exc: print(f"    [Read Error] 读取 {lbl_file.name} 失败: {exc}"); corrupted_lines += 1; fatal = True; continue
        for line_idx, lbl in enumerate(lbl_lines):
            parts = lbl.split()
            if not parts: continue
            if len(parts) != 5: print(f"    [Format Error] {lbl_file.name} 第 {line_idx + 1} 行格式不合规 (应为 5 个值): {lbl.strip()}"); corrupted_lines += 1; fatal = True; continue
            try: cls_id, coords = int(parts[0]), [float(x) for x in parts[1:]]
            except ValueError: corrupted_lines += 1; fatal = True; continue
            if cls_id not in names: print(f"    [Class Error] {lbl_file.name} 第 {line_idx + 1} 行类别 ID 未在 data.yaml 中定义: {cls_id}"); corrupted_lines += 1; fatal = True; continue
            class_counter[cls_id] += 1; xc, yc, bw, bh = coords
            if not all(math.isfinite(c) for c in coords): print(f"    [BBox Error] {lbl_file.name} 第 {line_idx + 1} 行含 NaN/Inf 非法坐标: {coords}"); bbox_out_of_bounds += 1; fatal = True
            elif not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0): print(f"    [BBox Error] {lbl_file.name} 第 {line_idx + 1} 行坐标越界或零宽高: {coords}"); bbox_out_of_bounds += 1; fatal = True
    print(f"    [Error] 共有 {missing_images} 张索引图片在磁盘不存在！" if missing_images else "    [OK] 索引内所有图像磁盘文件均存在。")
    print(f"    [Notice] 共有 {missing_labels} 张图片未标注 (为纯背景负样本)。" if missing_labels else "    [OK] 所有图片均已匹配对应标注文件。")
    if corrupted_lines == 0 and bbox_out_of_bounds == 0: print("    [OK] 标注文件格式与坐标范围均合规。")
    print("    - 各类别标注框分布统计:")
    for cls_id in sorted(names.keys()): print(f"      - ID {cls_id:>2} ({names.get(cls_id, f'class_{cls_id}'):<14}): {class_counter.get(cls_id, 0):>5} 个目标")
    return fatal, img_names

def check_dataset() -> bool:
    """全面校验数据集规范与完整性：无格式损坏 / 越界 / 泄漏错误返回 True，否则 False。"""; dataset_dir = C.YOLO_ROOT / "my_dataset"
    yaml_path = dataset_dir / "data.yaml"; C.banner("           YOLO 数据集规范与完整性全要素校验", [f"[*] 数据集根目录: {dataset_dir}", f"[*] 配置文件路径: {yaml_path}"])
    if not yaml_path.exists(): print(f"[Error] 未找到数据集配置文件: {yaml_path}"); return False
    raw_names: Any = (yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}).get("names", {}); names = C.normalize_names(raw_names); print(f"[1] 类别配置契约 (共 {len(names)} 类):")
    for k, v in sorted(names.items(), key=lambda x: x[0]): print(f"    - ID {k}: {v}")
    images_dir, labels_dir = dataset_dir / "images", dataset_dir / "labels"
    if not images_dir.exists(): print(f"[Error] 图像目录不存在: {images_dir}"); return False
    if not labels_dir.exists(): print(f"[Error] 标签目录不存在: {labels_dir}"); return False
    print(f"\n[2] 磁盘样本平铺统计:\n    - 发现图像文件: {len([p for p in images_dir.iterdir() if p.suffix.lower() in C.IMAGE_EXTS])} 张\n    - 发现标签文件: {len([p for p in labels_dir.iterdir() if p.suffix.lower() == '.txt'])} 个")
    has_fatal_error, split_image_names = False, {"train": set(), "val": set()}
    for split in ("train", "val"): fatal, img_names = _scan_split(split, dataset_dir, images_dir, labels_dir, names); has_fatal_error, split_image_names[split] = has_fatal_error or fatal, img_names
    overlap = split_image_names["train"] & split_image_names["val"]
    if overlap: print(f"\n    [Error] 检测到训练集与验证集存在 {len(overlap)} 张重叠泄漏样本: {sorted(overlap)[:5]}"); has_fatal_error = True
    print("\n" + "=" * 65)
    if has_fatal_error: print("[!] 数据集校验完成：检测到格式或越界错误，请根据上述提示修复！"); return False
    print("[+] 数据集校验 100% 通过！结构与标注均合规。"); print("=" * 65); return True

def main() -> None:
    """命令行入口（无必填参数，--help 正常退出）。"""; C.make_parser("YOLO 数据集规范、标注与划分完整性校验脚本").parse_args(); sys.exit(0 if check_dataset() else 1)
if __name__ == "__main__": main()
