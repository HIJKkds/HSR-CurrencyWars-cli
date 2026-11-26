# -*- coding: utf-8 -*-
"""
tools/dataset/export_label_studio_to_yolo15.py - Label Studio JSON -> YOLO 15分类数据集导出工具

功能：
1. 读取 Label Studio 导出的 JSON 任务列表（支持 rectanglelabels 标注）；
2. 严格映射到核心感知链路定义的 15 类 YOLO 类别 ID (0..14)；
3. 自动定位原始图片（支持本地路径、Label Studio `/data/local-files/?d=...` 与 `--images-dir` 匹配）；
4. 按固定随机种子切分 train / val (默认 85% / 15%)，生成 `images/`, `labels/`, `train.txt`, `val.txt` 与 `data.yaml`。

用法示例：
  python tools/dataset/export_label_studio_to_yolo15.py \
      --input A:/label/export.json \
      --images-dir A:/working/captures/snapshots \
      --output A:/YOLO/my_dataset_v15
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 与 core/perception/recognizer.py CLASS_NAMES 保持严格一致 (0..14)
YOLO15_CLASS_NAMES: Dict[int, str] = {
    0: "btn_battle",
    1: "btn_refresh",
    2: "btn_buy_exp",
    3: "num_gold",
    4: "num_pop",
    5: "slot_front",
    6: "slot_bench",
    7: "slot_shop",
    8: "slot_item",
    9: "drop_mineral",
    10: "num_hp",
    11: "num_stage",
    12: "slot_partner",
    13: "btn_auto_battle",
    14: "slot_special_shop",
}
NAME_TO_ID: Dict[str, int] = {name: cid for cid, name in YOLO15_CLASS_NAMES.items()}


def resolve_task_image_path(
    task: Dict[str, Any],
    images_dir: Optional[Path] = None,
) -> Optional[Path]:
    """从 Label Studio task.data 中解析本地图片绝对路径。"""
    data = task.get("data") or {}
    raw_ref = str(data.get("image") or data.get("img") or "").strip()
    if not raw_ref:
        return None

    # 处理 Label Studio /data/local-files/?d=... 或 /data/upload/...
    if "d=" in raw_ref:
        parsed = urllib.parse.urlparse(raw_ref)
        qs = urllib.parse.parse_qs(parsed.query)
        if "d" in qs and qs["d"]:
            raw_ref = urllib.parse.unquote(qs["d"][0])
    else:
        raw_ref = urllib.parse.unquote(raw_ref)

    candidate = Path(raw_ref)
    if candidate.is_file():
        return candidate

    basename = Path(raw_ref).name
    # 处理 Label Studio 上传前缀 (如 8位hash-原文件名.png)
    stripped_name = basename.split("-", 1)[1] if "-" in basename else basename

    if images_dir is not None and images_dir.is_dir():
        for name in (basename, stripped_name):
            p = images_dir / name
            if p.is_file():
                return p
            # 递归兜底查找一次
            matches = list(images_dir.rglob(name))
            if matches:
                return matches[0]
    return None


def extract_yolo_lines_from_task(task: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """
    从单个 Label Studio task 提取 YOLO 归一化标注行。
    返回: (yolo_lines, unknown_labels)
    """
    annotations = task.get("annotations") or task.get("completions") or []
    if not annotations:
        return [], []

    # 优先取最后一条未取消的标注
    chosen = None
    for ann in reversed(annotations):
        if not ann.get("was_cancelled", False):
            chosen = ann
            break
    if chosen is None:
        return [], []

    lines: List[str] = []
    unknown: List[str] = []
    for item in chosen.get("result") or []:
        if item.get("type") not in ("rectanglelabels", "rectangle"):
            continue
        val = item.get("value") or {}
        labels = val.get("rectanglelabels") or val.get("labels") or []
        if not labels:
            continue
        label_name = str(labels[0]).strip()
        if label_name not in NAME_TO_ID:
            unknown.append(label_name)
            continue

        x = float(val.get("x", 0.0)) / 100.0
        y = float(val.get("y", 0.0)) / 100.0
        w = float(val.get("width", 0.0)) / 100.0
        h = float(val.get("height", 0.0)) / 100.0
        if w <= 0.0 or h <= 0.0:
            continue

        xc = max(0.0, min(1.0, x + w / 2.0))
        yc = max(0.0, min(1.0, y + h / 2.0))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))
        cid = NAME_TO_ID[label_name]
        lines.append(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

    return lines, unknown


def export_dataset(
    input_json: Path,
    output_dir: Path,
    images_dir: Optional[Path] = None,
    val_ratio: float = 0.15,
    seed: int = 42,
    copy_images: bool = True,
) -> Dict[str, Any]:
    """将 Label Studio JSON 导出为标准 YOLO 15分类数据集。"""
    raw = json.loads(input_json.read_text(encoding="utf-8"))
    tasks = raw if isinstance(raw, list) else [raw]

    img_out_dir = output_dir / "images"
    lbl_out_dir = output_dir / "labels"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    exported_imgs: List[Path] = []
    skipped_missing_img = 0
    skipped_empty_ann = 0
    total_boxes = 0
    unknown_labels: set[str] = set()

    for idx, task in enumerate(tasks):
        lines, unk = extract_yolo_lines_from_task(task)
        unknown_labels.update(unk)
        if not lines:
            skipped_empty_ann += 1
            continue

        src_img = resolve_task_image_path(task, images_dir=images_dir)
        if src_img is None:
            skipped_missing_img += 1
            continue

        dest_img = img_out_dir / src_img.name
        if copy_images and src_img.resolve() != dest_img.resolve():
            shutil.copy2(src_img, dest_img)

        dest_lbl = lbl_out_dir / f"{src_img.stem}.txt"
        dest_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
        exported_imgs.append(dest_img if copy_images else src_img)
        total_boxes += len(lines)

    rng = random.Random(seed)
    shuffled = list(exported_imgs)
    rng.shuffle(shuffled)
    val_count = int(round(len(shuffled) * val_ratio)) if len(shuffled) > 1 else 0
    if val_ratio > 0 and len(shuffled) >= 2 and val_count == 0:
        val_count = 1
    val_imgs = sorted(shuffled[:val_count])
    train_imgs = sorted(shuffled[val_count:])

    (output_dir / "train.txt").write_text(
        "\n".join(p.as_posix() for p in train_imgs) + ("\n" if train_imgs else ""),
        encoding="utf-8",
    )
    (output_dir / "val.txt").write_text(
        "\n".join(p.as_posix() for p in val_imgs) + ("\n" if val_imgs else ""),
        encoding="utf-8",
    )

    yaml_lines = ["names:"]
    for cid in sorted(YOLO15_CLASS_NAMES.keys()):
        yaml_lines.append(f"  {cid}: {YOLO15_CLASS_NAMES[cid]}")
    yaml_lines.extend([
        f"path: {output_dir.resolve().as_posix()}",
        "train: train.txt",
        "val: val.txt",
    ])
    (output_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    return {
        "tasks_total": len(tasks),
        "exported_images": len(exported_imgs),
        "train_count": len(train_imgs),
        "val_count": len(val_imgs),
        "total_boxes": total_boxes,
        "skipped_missing_img": skipped_missing_img,
        "skipped_empty_ann": skipped_empty_ann,
        "unknown_labels": sorted(unknown_labels),
        "data_yaml": str(output_dir / "data.yaml"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Label Studio JSON -> YOLO 15分类数据集导出工具")
    parser.add_argument("--input", type=str, required=True, help="Label Studio 导出的 JSON 文件路径")
    parser.add_argument(
        "--images-dir",
        type=str,
        default=str(PROJECT_ROOT / "captures" / "snapshots"),
        help="原始图片检索目录",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT.parent / "YOLO" / "my_dataset_v15"),
        help="输出 YOLO 15类数据集目录 (默认 <YOLO>/my_dataset_v15)",
    )
    parser.add_argument("--val-ratio", type=float, default=0.15, help="验证集比例 (默认 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="切分随机种子 (默认 42)")
    parser.add_argument("--no-copy-images", action="store_true", help="仅写入原图路径而不复制图片")
    args = parser.parse_args()

    summary = export_dataset(
        input_json=Path(args.input),
        output_dir=Path(args.output),
        images_dir=Path(args.images_dir) if args.images_dir else None,
        val_ratio=args.val_ratio,
        seed=args.seed,
        copy_images=not args.no_copy_images,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
