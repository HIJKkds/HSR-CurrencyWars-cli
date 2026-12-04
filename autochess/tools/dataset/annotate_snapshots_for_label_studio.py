# -*- coding: utf-8 -*-
"""用项目 YOLO 权重对截图批量推理并导出 Label Studio 任务文件与 XML 标签配置。"""
from __future__ import annotations
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import ensure_paths, get_logger, load_json, save_json, write_text
ensure_paths(); import argparse, json
from collections import Counter
DEFAULT_IMAGE_DIR = pathlib.Path(__file__).resolve().parents[2] / "captures" / "snapshots"
DEFAULT_WEIGHTS = pathlib.Path(__file__).resolve().parents[3] / "YOLO" / "runs" / "my_model" / "weights" / "best.pt"
DEFAULT_OUTPUT_JSON = DEFAULT_IMAGE_DIR / "label_studio_tasks.json"; DEFAULT_CONFIG_XML = DEFAULT_IMAGE_DIR / "label_studio_config.xml"
LABEL_COLORS = {"btn_battle": "#FF4D4F", "btn_refresh": "#FAAD14", "btn_buy_exp": "#13C2C2", "btn_auto_battle": "#36CFC9", "num_gold": "#FFD666", "num_pop": "#69C0FF", "num_hp": "#FF7A45", "num_stage": "#95DE64", "slot_front": "#52C41A", "slot_bench": "#1890FF", "slot_shop": "#EB2F96", "slot_special_shop": "#F759AB", "slot_item": "#722ED1", "drop_mineral": "#00E5FF", "slot_partner": "#B37FEB"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
def build_label_studio_xml(class_names):
    lines = ["<View>", '  <Image name="image" value="$image" zoom="true" zoomControl="true"/>', '  <RectangleLabels name="label" toName="image">']
    lines.extend(f'    <Label value="{class_names[cid]}" background="{LABEL_COLORS.get(class_names[cid], "#1E90FF")}"/>' for cid in sorted(class_names.keys()))
    return "\n".join(lines + ["  </RectangleLabels>", "</View>"]) + "\n"
def _clamp_pct(val, lo=0.0, hi=100.0): return max(lo, min(hi, val))
def annotate_snapshots(image_dir, weights_path, output_json, config_xml, conf=0.25, iou=0.45, imgsz=960, batch_size=16, local_prefix="/data/local-files/?d=", exclude_labels_dir=None, overwrite_config_xml=False, prefix=""):
    if not image_dir.is_dir(): raise FileNotFoundError(f"图片目录不存在: {image_dir}")
    if not weights_path.is_file(): raise FileNotFoundError(f"模型权重不存在: {weights_path}")
    excluded_stems = {p.stem for p in exclude_labels_dir.glob("*.txt")} if exclude_labels_dir is not None and exclude_labels_dir.is_dir() else set()
    all_images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS and (not prefix or p.name.startswith(prefix)))
    image_files = [p for p in all_images if p.stem not in excluded_stems]
    if not image_files: raise RuntimeError(f"目录下未找到待标注图片文件: {image_dir}")
    import torch; from ultralytics import YOLO
    device = "cuda:0" if torch.cuda.is_available() else "cpu"; model = YOLO(str(weights_path))
    names_map = {int(k): str(v) for k, v in model.names.items()}; model_version = weights_path.name
    tasks = []; class_counter = Counter(); all_confs = []; total_boxes = empty_images = 0
    for start in range(0, len(image_files), batch_size):
        batch_paths = image_files[start:start + batch_size]
        results = model.predict(source=[str(p) for p in batch_paths], conf=conf, iou=iou, imgsz=imgsz, device=device, verbose=False)
        for img_idx, (img_path, res) in enumerate(zip(batch_paths, results), start=start):
            orig_h, orig_w = res.orig_shape[:2]; ls_results = []; img_confs = []
            if (boxes := res.boxes) is not None and len(boxes) > 0:
                for box_idx, (xyxy, cid_f, score_f) in enumerate(zip(boxes.xyxy.detach().cpu().tolist(), boxes.cls.detach().cpu().tolist(), boxes.conf.detach().cpu().tolist())):
                    x1, y1, x2, y2 = (float(v) for v in xyxy); cid = int(cid_f); score = float(score_f)
                    x_pct = _clamp_pct((x1 / orig_w) * 100.0); y_pct = _clamp_pct((y1 / orig_h) * 100.0)
                    w_pct = _clamp_pct(((x2 - x1) / orig_w) * 100.0, 0.0, 100.0 - x_pct); h_pct = _clamp_pct(((y2 - y1) / orig_h) * 100.0, 0.0, 100.0 - y_pct)
                    if w_pct <= 0.0 or h_pct <= 0.0: continue
                    ls_results.append({"id": f"det_{img_idx:04d}_{box_idx}", "type": "rectanglelabels", "from_name": "label", "to_name": "image", "original_width": int(orig_w), "original_height": int(orig_h), "image_rotation": 0, "value": {"x": round(x_pct, 4), "y": round(y_pct, 4), "width": round(w_pct, 4), "height": round(h_pct, 4), "rotation": 0, "rectanglelabels": [names_map.get(cid, f"class_{cid}")]}, "score": round(score, 4)})
                    class_counter[names_map.get(cid, f"class_{cid}")] += 1; total_boxes += 1; img_confs.append(score); all_confs.append(score)
            if not ls_results: empty_images += 1
            tasks.append({"data": {"image": f"{local_prefix}{img_path.name}"}, "predictions": [{"model_version": model_version, "score": round(sum(img_confs) / len(img_confs), 4) if img_confs else 0.0, "result": ls_results}]})
    write_text(output_json, json.dumps(tasks, ensure_ascii=False, indent=2))
    if overwrite_config_xml or not config_xml.exists(): write_text(config_xml, build_label_studio_xml(names_map))
    return {"device": device, "weights": str(weights_path), "imgsz": imgsz, "excluded_count": len(all_images) - len(image_files), "total_images": len(image_files), "total_boxes": total_boxes, "empty_images": empty_images, "avg_conf": round(sum(all_confs) / len(all_confs), 4) if all_confs else 0.0, "class_counts": dict(sorted(class_counter.items())), "output_json": str(output_json), "config_xml": str(config_xml)}
def main():
    parser = argparse.ArgumentParser(description="对截图目录执行 YOLO 推理并导出 Label Studio 导入格式")
    parser.add_argument("--image-dir", type=pathlib.Path, default=DEFAULT_IMAGE_DIR); parser.add_argument("--weights", type=pathlib.Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-json", type=pathlib.Path, default=DEFAULT_OUTPUT_JSON); parser.add_argument("--config-xml", type=pathlib.Path, default=DEFAULT_CONFIG_XML)
    parser.add_argument("--conf", type=float, default=0.25); parser.add_argument("--iou", type=float, default=0.45); parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch-size", type=int, default=16); parser.add_argument("--local-prefix", type=str, default="/data/local-files/?d=")
    parser.add_argument("--exclude-labels-dir", type=pathlib.Path, default=None, help="跳过该目录下已有同名 .txt 标注的图片"); parser.add_argument("--overwrite-config-xml", action="store_true", help="强制覆盖已存在的 label_studio_config.xml")
    parser.add_argument("--prefix", type=str, default="", help="仅处理文件名以该前缀开头的图片"); args = parser.parse_args()
    summary = annotate_snapshots(image_dir=args.image_dir, weights_path=args.weights, output_json=args.output_json, config_xml=args.config_xml, conf=args.conf, iou=args.iou, imgsz=args.imgsz, batch_size=args.batch_size, local_prefix=args.local_prefix, exclude_labels_dir=args.exclude_labels_dir, overwrite_config_xml=args.overwrite_config_xml, prefix=args.prefix); print(json.dumps(summary, ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()
