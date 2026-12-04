# -*- coding: utf-8 -*-
"""Label Studio JSON -> YOLO 15 分类数据集导出工具。"""
from __future__ import annotations
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import ensure_paths, get_logger, load_json, save_json, read_text, write_text
ensure_paths(); import argparse, json, random, shutil, urllib.parse
YOLO15_CLASS_NAMES = {0: "btn_battle", 1: "btn_refresh", 2: "btn_buy_exp", 3: "num_gold", 4: "num_pop", 5: "slot_front", 6: "slot_bench", 7: "slot_shop", 8: "slot_item", 9: "drop_mineral", 10: "num_hp", 11: "num_stage", 12: "slot_partner", 13: "btn_auto_battle", 14: "slot_special_shop"}
NAME_TO_ID = {name: cid for cid, name in YOLO15_CLASS_NAMES.items()}
def resolve_task_image_path(task, images_dir=None):
    raw_ref = str((task.get("data") or {}).get("image") or (task.get("data") or {}).get("img") or "").strip()
    if not raw_ref: return None
    if "d=" in raw_ref: qs = urllib.parse.parse_qs(urllib.parse.urlparse(raw_ref).query); raw_ref = urllib.parse.unquote(qs["d"][0]) if qs.get("d") else raw_ref
    else: raw_ref = urllib.parse.unquote(raw_ref)
    if (candidate := pathlib.Path(raw_ref)).is_file(): return candidate
    basename = pathlib.Path(raw_ref).name; stripped_name = basename.split("-", 1)[1] if "-" in basename else basename
    if images_dir is not None and images_dir.is_dir():
        for name in (basename, stripped_name):
            if (p := images_dir / name).is_file(): return p
            if matches := list(images_dir.rglob(name)): return matches[0]
    return None
def extract_yolo_lines_from_task(task):
    annotations = task.get("annotations") or task.get("completions") or []
    chosen = next((ann for ann in reversed(annotations) if not ann.get("was_cancelled", False)), None) if annotations else None
    if chosen is None: return [], []
    lines = []; unknown = []
    for item in chosen.get("result") or []:
        if item.get("type") not in ("rectanglelabels", "rectangle"): continue
        val = item.get("value") or {}; labels = val.get("rectanglelabels") or val.get("labels") or []
        if not labels: continue
        if (label_name := str(labels[0]).strip()) not in NAME_TO_ID: unknown.append(label_name); continue
        x, y, w, h = (float(val.get(k, 0.0)) / 100.0 for k in ("x", "y", "width", "height"))
        if w <= 0.0 or h <= 0.0: continue
        xc = max(0.0, min(1.0, x + w / 2.0)); yc = max(0.0, min(1.0, y + h / 2.0)); w = max(0.0, min(1.0, w)); h = max(0.0, min(1.0, h)); lines.append(f"{NAME_TO_ID[label_name]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    return lines, unknown
def export_dataset(input_json: pathlib.Path, output_dir: pathlib.Path, images_dir: pathlib.Path = None, val_ratio: float = 0.15, seed: int = 42, copy_images: bool = True) -> dict:
    raw = load_json(input_json); tasks = raw if isinstance(raw, list) else [raw]
    img_out_dir, lbl_out_dir = output_dir / "images", output_dir / "labels"; img_out_dir.mkdir(parents=True, exist_ok=True); lbl_out_dir.mkdir(parents=True, exist_ok=True); exported_imgs = []; unknown_labels = set(); skipped_missing_img = skipped_empty_ann = total_boxes = 0
    for task in tasks:
        lines, unk = extract_yolo_lines_from_task(task); unknown_labels.update(unk)
        if not lines: skipped_empty_ann += 1; continue
        src_img = resolve_task_image_path(task, images_dir=images_dir)
        if src_img is None: skipped_missing_img += 1; continue
        dest_img = img_out_dir / src_img.name
        if copy_images and src_img.resolve() != dest_img.resolve(): shutil.copy2(src_img, dest_img)
        write_text(lbl_out_dir / f"{src_img.stem}.txt", "\n".join(lines) + "\n")
        exported_imgs.append(dest_img if copy_images else src_img); total_boxes += len(lines)
    rng = random.Random(seed); shuffled = list(exported_imgs); rng.shuffle(shuffled)
    val_count = max(1 if (val_ratio > 0 and len(shuffled) >= 2) else 0, int(round(len(shuffled) * val_ratio)) if len(shuffled) > 1 else 0); val_imgs, train_imgs = sorted(shuffled[:val_count]), sorted(shuffled[val_count:])
    for fname, imgs in (("train.txt", train_imgs), ("val.txt", val_imgs)): write_text(output_dir / fname, "\n".join(p.as_posix() for p in imgs) + ("\n" if imgs else ""))
    yaml_lines = ["names:"] + [f"  {cid}: {YOLO15_CLASS_NAMES[cid]}" for cid in sorted(YOLO15_CLASS_NAMES.keys())] + [f"path: {output_dir.resolve().as_posix()}", "train: train.txt", "val: val.txt"]; write_text(output_dir / "data.yaml", "\n".join(yaml_lines) + "\n"); return {"tasks_total": len(tasks), "exported_images": len(exported_imgs), "train_count": len(train_imgs), "val_count": len(val_imgs), "total_boxes": total_boxes, "skipped_missing_img": skipped_missing_img, "skipped_empty_ann": skipped_empty_ann, "unknown_labels": sorted(unknown_labels), "data_yaml": str(output_dir / "data.yaml")}
def main():
    parser = argparse.ArgumentParser(description="Label Studio JSON -> YOLO 15分类数据集导出工具")
    parser.add_argument("--input", type=str, required=True, help="Label Studio 导出的 JSON 文件路径"); parser.add_argument("--images-dir", type=str, default=str(pathlib.Path(__file__).resolve().parents[2] / "captures" / "snapshots"), help="原始图片检索目录")
    parser.add_argument("--output", type=str, default=str(pathlib.Path(__file__).resolve().parents[3] / "YOLO" / "my_dataset_v15"), help="输出 YOLO 15类数据集目录 (默认 <YOLO>/my_dataset_v15)"); parser.add_argument("--val-ratio", type=float, default=0.15, help="验证集比例 (默认 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="切分随机种子 (默认 42)"); parser.add_argument("--no-copy-images", action="store_true", help="仅写入原图路径而不复制图片"); args = parser.parse_args()
    summary = export_dataset(input_json=pathlib.Path(args.input), output_dir=pathlib.Path(args.output), images_dir=pathlib.Path(args.images_dir) if args.images_dir else None, val_ratio=args.val_ratio, seed=args.seed, copy_images=not args.no_copy_images); print(json.dumps(summary, ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()
