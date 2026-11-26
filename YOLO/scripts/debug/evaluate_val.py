# -*- coding: utf-8 -*-
"""
A:/YOLO/scripts/debug/evaluate_val.py - YOLO 验证集离线精度详尽评测与可视化画框脚本

核心特性：
1. 彻底清理已过时的 `images/val` 死变量，准确定位 `YOLO_ROOT / "my_dataset"` 与 `val.txt`；
2. 若 `val.txt` 缺失或有效样本为 0 则明确打印错误并以非零状态码退出；
3. 输出完整 Precision / Recall / mAP50 / mAP50-95 与单张推理图对比；
4. 全面采用 `imwrite_unicode` 保存画框图，保证跨平台与中文路径安全。
"""

from __future__ import annotations

import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import yaml
from ultralytics import YOLO

# 动态定位工程根目录
_YOLO_ROOT = Path(__file__).resolve().parents[2]
if str(_YOLO_ROOT) not in sys.path:
    sys.path.insert(0, str(_YOLO_ROOT))

from utils.image_io import imwrite_unicode


def evaluate_validation() -> int:
    """运行验证集评测任务。

    Returns:
        成功完成评测返回 0，出现缺失或错误返回 1。
    """
    yolo_root = _YOLO_ROOT
    model_path = yolo_root / "runs" / "my_model" / "weights" / "best.pt"
    if not model_path.exists():
        fallback = yolo_root / "weights" / "yolo11n.pt"
        if fallback.exists():
            print(f"[!] 未检测到生产模型 {model_path}，回退使用基模: {fallback}")
            model_path = fallback
        else:
            print(f"[Error] 未找到可用模型权重: {model_path}")
            return 1

    dataset_dir = yolo_root / "my_dataset"
    data_yaml = dataset_dir / "data.yaml"
    val_txt = dataset_dir / "val.txt"
    labels_dir = dataset_dir / "labels"
    eval_out_dir = yolo_root / "runs" / "eval_val_results"
    eval_out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("                  YOLO 验证集详细识别评估报告")
    print("=" * 75)
    print(f"[*] 模型权重: {model_path}")
    print(f"[*] 配置文件: {data_yaml}")
    print(f"[*] 结果输出: {eval_out_dir}\n")

    if not val_txt.exists():
        print(f"[Error] 验证集索引文件缺失: {val_txt}")
        return 1

    images_dir = dataset_dir / "images"
    raw_lines = [l.strip() for l in val_txt.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_img_paths: List[Path] = []
    needs_temp_yaml = False
    for line in raw_lines:
        p = Path(line)
        if p.exists():
            val_img_paths.append(p)
        else:
            filename = line.replace("\\", "/").rsplit("/", 1)[-1]
            fb = images_dir / filename
            if fb.exists():
                val_img_paths.append(fb)
                needs_temp_yaml = True

    if len(val_img_paths) == 0:
        print(f"[Error] 验证集有效图片数量为 0，无法进行评测！")
        return 1

    print(f"[*] 验证集有效样本数: {len(val_img_paths)} 张")

    model = YOLO(str(model_path))

    # 1. 运行 Ultralytics 官方全量验证集评估 (若原 data.yaml 路径失效则构造临时自愈配置)
    eval_data_yaml = data_yaml
    temp_ctx = None
    try:
        yaml_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
        if not Path(str(yaml_cfg.get("path", ""))).exists():
            needs_temp_yaml = True
        if needs_temp_yaml:
            temp_ctx = tempfile.TemporaryDirectory()
            tmp_dir = Path(temp_ctx.name)
            tmp_val_txt = tmp_dir / "val.txt"
            tmp_val_txt.write_text("\n".join(str(p.resolve()) for p in val_img_paths) + "\n", encoding="utf-8")
            yaml_cfg["path"] = str(dataset_dir.resolve())
            yaml_cfg["val"] = str(tmp_val_txt.resolve())
            eval_data_yaml = tmp_dir / "data.yaml"
            eval_data_yaml.write_text(yaml.safe_dump(yaml_cfg, allow_unicode=True), encoding="utf-8")

        metrics = model.val(
            data=str(eval_data_yaml),
            imgsz=960,
            split="val",
            project=str(yolo_root / "runs"),
            name="eval_val",
            exist_ok=True,
            verbose=False,
        )
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

    class_names = model.names
    box = metrics.box
    print("\n【一、整体评估指标 (Overall Metrics)】")
    print(f"  - Precision (精准率): {box.mp:.4f}")
    print(f"  - Recall    (召回率): {box.mr:.4f}")
    print(f"  - mAP@0.5:            {box.map50:.4f}")
    print(f"  - mAP@0.5:0.95:       {box.map:.4f}")
    if hasattr(metrics, "speed") and "inference" in metrics.speed:
        print(f"  - 推理延迟:           {metrics.speed['inference']:.2f} ms / 图像\n")

    print("【二、各类别详细指标 (Per-Class Performance)】")
    print(f" {'ID':<3} | {'类别名称 (Class)':<15} | {'真实数':<6} | {'Precision':<9} | {'Recall':<9} | {'mAP50':<9} | {'mAP50-95':<9}")
    print("-" * 75)

    ap50 = box.ap50
    ap = box.ap
    precisions = box.p
    recalls = box.r
    ap_indices = list(box.ap_class_index)

    def _resolve_cls_name(names_obj: Any, cls_id: int) -> str:
        if isinstance(names_obj, dict):
            return str(names_obj.get(cls_id, names_obj.get(str(cls_id), cls_id)))
        if isinstance(names_obj, (list, tuple)) and 0 <= cls_id < len(names_obj):
            return str(names_obj[cls_id])
        return str(cls_id)

    # 统计验证集真实目标数
    gt_counts = Counter()
    for img_p in val_img_paths:
        lbl_p = labels_dir / f"{img_p.stem}.txt"
        if lbl_p.exists():
            with open(lbl_p, "r", encoding="utf-8") as lf:
                for line in lf:
                    parts = line.strip().split()
                    if parts:
                        try:
                            gt_counts[int(parts[0])] += 1
                        except ValueError:
                            continue

    for i, cid in enumerate(ap_indices):
        cname = _resolve_cls_name(class_names, cid)
        p = precisions[i] if i < len(precisions) else 0.0
        r = recalls[i] if i < len(recalls) else 0.0
        m50 = ap50[i] if i < len(ap50) else 0.0
        m = ap[i] if i < len(ap) else 0.0
        gt_n = gt_counts.get(cid, 0)
        print(f" {cid:<3} | {cname:<15} | {gt_n:<6} | {p:<9.4f} | {r:<9.4f} | {m50:<9.4f} | {m:<9.4f}")

    print("\n【三、验证集逐图实测抽样与画框保存】")
    total_gt = 0
    total_dt = 0
    total_val = len(val_img_paths)

    for idx, img_p in enumerate(val_img_paths, 1):
        lbl_p = labels_dir / f"{img_p.stem}.txt"
        gt_classes: List[str] = []
        if lbl_p.exists():
            with open(lbl_p, "r", encoding="utf-8") as lf:
                for line in lf:
                    parts = line.strip().split()
                    if parts:
                        try:
                            cid = int(parts[0])
                            gt_classes.append(_resolve_cls_name(class_names, cid))
                        except ValueError:
                            continue

        # 模型预测 (置信度 0.25, 960 分辨率)
        res = model.predict(str(img_p), imgsz=960, conf=0.25, verbose=False)[0]
        boxes = res.boxes

        # 安全保存画框图像 (跨平台中文/Unicode 兼容)
        plotted = res.plot()
        out_file = eval_out_dir / img_p.name
        if not imwrite_unicode(out_file, plotted):
            print(f"[Warning] 保存可视化画框图像失败: {out_file}")

        dt_info = []
        n_boxes = len(boxes) if boxes is not None else 0
        if boxes is not None:
            for b in boxes:
                cid = int(b.cls[0])
                conf = float(b.conf[0])
                dt_info.append(f"{_resolve_cls_name(class_names, cid)}({conf:.2f})")

        total_gt += len(gt_classes)
        total_dt += n_boxes

        if idx <= 10 or idx == total_val:
            print(f"[{idx:02d}/{total_val:02d}] 图片: {img_p.name}")
            print(f"       真实标注目标 ({len(gt_classes)} 个): {', '.join(gt_classes) if gt_classes else '无 (背景图)'}")
            print(f"       模型预测检出 ({n_boxes} 个): {', '.join(dt_info) if dt_info else '未检出目标'}")

    if total_val > 10:
        print(f"       ... 其余 {total_val - 10} 张图片评估与画框完成，已保存至输出目录。")

    print("\n" + "=" * 75)
    print("验证集评测完成！")
    print(f"- 验证集真实目标总数: {total_gt} 个")
    print(f"- 模型预测检出总数:   {total_dt} 个")
    print(f"- 带有画框对比的可视化图片已保存至: {eval_out_dir}")
    print("=" * 75)
    return 0


if __name__ == "__main__":
    exit_code = evaluate_validation()
    sys.exit(exit_code)
