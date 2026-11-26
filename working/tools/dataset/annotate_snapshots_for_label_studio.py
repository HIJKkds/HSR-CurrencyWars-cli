# -*- coding: utf-8 -*-
"""
使用项目 YOLO 权重对 A:\working\captures\snapshots 下的截图批量推理，
并导出为可直接导入 Label Studio 的 JSON 任务文件与 XML 标签配置。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import torch
from ultralytics import YOLO

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE_DIR = _PROJECT_ROOT / "captures" / "snapshots"
DEFAULT_WEIGHTS = _PROJECT_ROOT.parent / "YOLO" / "runs" / "my_model" / "weights" / "best.pt"
DEFAULT_OUTPUT_JSON = DEFAULT_IMAGE_DIR / "label_studio_tasks.json"
DEFAULT_CONFIG_XML = DEFAULT_IMAGE_DIR / "label_studio_config.xml"

LABEL_COLORS: Dict[str, str] = {
    "btn_battle": "#FF4D4F",
    "btn_refresh": "#FAAD14",
    "btn_buy_exp": "#13C2C2",
    "btn_auto_battle": "#36CFC9",
    "num_gold": "#FFD666",
    "num_pop": "#69C0FF",
    "num_hp": "#FF7A45",
    "num_stage": "#95DE64",
    "slot_front": "#52C41A",
    "slot_bench": "#1890FF",
    "slot_shop": "#EB2F96",
    "slot_special_shop": "#F759AB",
    "slot_item": "#722ED1",
    "drop_mineral": "#00E5FF",
    "slot_partner": "#B37FEB",
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def build_label_studio_xml(class_names: Dict[int, str]) -> str:
    lines = [
        "<View>",
        '  <Image name="image" value="$image" zoom="true" zoomControl="true"/>',
        '  <RectangleLabels name="label" toName="image">',
    ]
    for cid in sorted(class_names.keys()):
        cname = class_names[cid]
        color = LABEL_COLORS.get(cname, "#1E90FF")
        lines.append(f'    <Label value="{cname}" background="{color}"/>')
    lines.extend([
        "  </RectangleLabels>",
        "</View>",
    ])
    return "\n".join(lines) + "\n"


def _clamp_pct(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def annotate_snapshots(
    image_dir: Path,
    weights_path: Path,
    output_json: Path,
    config_xml: Path,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 960,
    batch_size: int = 16,
    local_prefix: str = "/data/local-files/?d=",
    exclude_labels_dir: Path | None = None,
    overwrite_config_xml: bool = False,
    prefix: str = "",
) -> Dict[str, Any]:
    if not image_dir.is_dir():
        raise FileNotFoundError(f"图片目录不存在: {image_dir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"模型权重不存在: {weights_path}")

    excluded_stems = set()
    if exclude_labels_dir is not None and exclude_labels_dir.is_dir():
        excluded_stems = {p.stem for p in exclude_labels_dir.glob("*.txt")}

    all_images = sorted(
        p for p in image_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTS
        and (not prefix or p.name.startswith(prefix))
    )
    image_files = [p for p in all_images if p.stem not in excluded_stems]
    if not image_files:
        raise RuntimeError(f"目录下未找到待标注图片文件: {image_dir}")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights_path))
    names_map: Dict[int, str] = {int(k): str(v) for k, v in model.names.items()}
    model_version = weights_path.name

    tasks: List[Dict[str, Any]] = []
    class_counter: Counter[str] = Counter()
    total_boxes = 0
    empty_images = 0
    all_confs: List[float] = []

    for start in range(0, len(image_files), batch_size):
        batch_paths = image_files[start : start + batch_size]
        results = model.predict(
            source=[str(p) for p in batch_paths],
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )

        for img_idx, (img_path, res) in enumerate(zip(batch_paths, results), start=start):
            orig_h, orig_w = res.orig_shape[:2]
            rel_name = img_path.name
            image_uri = f"{local_prefix}{rel_name}"

            ls_results: List[Dict[str, Any]] = []
            img_confs: List[float] = []

            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.detach().cpu().tolist()
                cls_list = boxes.cls.detach().cpu().tolist()
                conf_list = boxes.conf.detach().cpu().tolist()

                for box_idx, (xyxy, cid_f, score_f) in enumerate(zip(xyxy_list, cls_list, conf_list)):
                    x1, y1, x2, y2 = [float(v) for v in xyxy]
                    cid = int(cid_f)
                    score = float(score_f)
                    cname = names_map.get(cid, f"class_{cid}")

                    x_pct = _clamp_pct((x1 / orig_w) * 100.0)
                    y_pct = _clamp_pct((y1 / orig_h) * 100.0)
                    w_pct = _clamp_pct(((x2 - x1) / orig_w) * 100.0, 0.0, 100.0 - x_pct)
                    h_pct = _clamp_pct(((y2 - y1) / orig_h) * 100.0, 0.0, 100.0 - y_pct)
                    if w_pct <= 0.0 or h_pct <= 0.0:
                        continue

                    ls_results.append({
                        "id": f"det_{img_idx:04d}_{box_idx}",
                        "type": "rectanglelabels",
                        "from_name": "label",
                        "to_name": "image",
                        "original_width": int(orig_w),
                        "original_height": int(orig_h),
                        "image_rotation": 0,
                        "value": {
                            "x": round(x_pct, 4),
                            "y": round(y_pct, 4),
                            "width": round(w_pct, 4),
                            "height": round(h_pct, 4),
                            "rotation": 0,
                            "rectanglelabels": [cname],
                        },
                        "score": round(score, 4),
                    })
                    class_counter[cname] += 1
                    total_boxes += 1
                    img_confs.append(score)
                    all_confs.append(score)

            if not ls_results:
                empty_images += 1

            avg_img_score = round(sum(img_confs) / len(img_confs), 4) if img_confs else 0.0
            tasks.append({
                "data": {
                    "image": image_uri,
                },
                "predictions": [
                    {
                        "model_version": model_version,
                        "score": avg_img_score,
                        "result": ls_results,
                    }
                ],
            })

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    if overwrite_config_xml or not config_xml.exists():
        config_xml.write_text(build_label_studio_xml(names_map), encoding="utf-8")

    return {
        "device": device,
        "weights": str(weights_path),
        "imgsz": imgsz,
        "excluded_count": len(all_images) - len(image_files),
        "total_images": len(image_files),
        "total_boxes": total_boxes,
        "empty_images": empty_images,
        "avg_conf": round(sum(all_confs) / len(all_confs), 4) if all_confs else 0.0,
        "class_counts": dict(sorted(class_counter.items())),
        "output_json": str(output_json),
        "config_xml": str(config_xml),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="对截图目录执行 YOLO 推理并导出 Label Studio 导入格式")
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--config-xml", type=Path, default=DEFAULT_CONFIG_XML)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--local-prefix", type=str, default="/data/local-files/?d=")
    parser.add_argument("--exclude-labels-dir", type=Path, default=None, help="跳过该目录下已有同名 .txt 标注的图片")
    parser.add_argument("--overwrite-config-xml", action="store_true", help="强制覆盖已存在的 label_studio_config.xml")
    parser.add_argument("--prefix", type=str, default="", help="仅处理文件名以该前缀开头的图片")
    args = parser.parse_args()

    summary = annotate_snapshots(
        image_dir=args.image_dir,
        weights_path=args.weights,
        output_json=args.output_json,
        config_xml=args.config_xml,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        batch_size=args.batch_size,
        local_prefix=args.local_prefix,
        exclude_labels_dir=args.exclude_labels_dir,
        overwrite_config_xml=args.overwrite_config_xml,
        prefix=args.prefix,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
