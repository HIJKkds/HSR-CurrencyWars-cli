# -*- coding: utf-8 -*-
"""
A:/YOLO/scripts/debug/debug_inference.py - YOLO 生产模型快速推理与可视化画框调试脚本

核心功能：
1. 规范化命名，彻底修复原脚本在 `training/` 内相对路径查找失效问题；
2. 候选模型优先查找 `YOLO_ROOT / "runs" / "my_model" / "weights" / "best.pt"`；
3. 默认样本自动从 `val.txt` 第一张有效图片选取，也支持传入自定义图片路径；
4. 输出目录统一固定在 `YOLO_ROOT / "runs" / "detect"`。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from ultralytics import YOLO

# 动态定位工程根目录
_YOLO_ROOT = Path(__file__).resolve().parents[2]
if str(_YOLO_ROOT) not in sys.path:
    sys.path.insert(0, str(_YOLO_ROOT))


def run_debug_inference(
    image_source: Optional[str] = None,
    weights_path: Optional[str] = None,
    conf_thresh: float = 0.25,
    imgsz: int = 960
) -> int:
    """运行推理调试并保存检测画框结果。

    Args:
        image_source: 待推理的图像路径。若为 None 则从 val.txt 自动选取首张有效图片。
        weights_path: 指定的模型权重路径。若为 None 则自动优先查找生产 best.pt。
        conf_thresh: 目标置信度阈值。
        imgsz: 输入分辨率。

    Returns:
        成功完成推理返回 0，失败返回 1。
    """
    yolo_root = _YOLO_ROOT

    # 1. 确定模型权重
    if weights_path:
        model_path = Path(weights_path)
    else:
        candidates = [
            yolo_root / "runs" / "my_model" / "weights" / "best.pt",
            yolo_root / "weights" / "yolo11n.pt",
            yolo_root / "weights" / "yolo26n.pt",
            yolo_root / "yolo11n.pt",
        ]
        model_path = next((p for p in candidates if p.exists()), candidates[0])

    if not model_path.exists():
        print(f"[Error] 未找到可用模型权重: {model_path}")
        return 1

    print("=" * 65)
    print("           YOLO 单图/样本推理调试 (Debug Inference)")
    print("=" * 65)
    print(f"[*] 加载模型权重: {model_path}")

    model = YOLO(str(model_path))

    # 2. 确定推理样本图像
    target_img: Optional[Path] = None
    if image_source:
        candidate_img = Path(image_source)
        if candidate_img.exists():
            target_img = candidate_img
        else:
            print(f"[Error] 指定的图像路径不存在: {image_source}")
            return 1
    else:
        # 从 val.txt 选取首张有效图片
        val_txt = yolo_root / "my_dataset" / "val.txt"
        images_dir = yolo_root / "my_dataset" / "images"
        if val_txt.exists():
            lines = [l.strip() for l in val_txt.read_text(encoding="utf-8").splitlines() if l.strip()]
            for l in lines:
                p = Path(l)
                if p.exists():
                    target_img = p
                    break
                filename = l.replace("\\", "/").rsplit("/", 1)[-1]
                fb = images_dir / filename
                if fb.exists():
                    target_img = fb
                    break

        # 兜底：从 images 目录查找任意一张图片
        if target_img is None and images_dir.exists():
            for p in images_dir.iterdir():
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                    target_img = p
                    break

    if target_img is None:
        print("[Error] 未找到有效推理测试图像，请显式传入图片路径: python debug_inference.py <img_path>")
        return 1

    print(f"[*] 推理目标图像: {target_img}")
    detect_project = yolo_root / "runs" / "detect"
    detect_project.mkdir(parents=True, exist_ok=True)

    results = model.predict(
        source=str(target_img),
        imgsz=imgsz,
        conf=conf_thresh,
        save=True,
        save_txt=False,
        project=str(detect_project),
        name="debug_inference",
        exist_ok=True,
        verbose=False,
    )

    for r in results:
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            print("\n[+] 检测完成！未检测到目标。")
            continue
        print(f"\n[+] 检测完成！共检测到 {len(boxes)} 个目标:")
        for idx, box in enumerate(boxes, 1):
            cls_id = int(box.cls[0].item())
            if isinstance(model.names, dict):
                label = model.names.get(cls_id, str(cls_id))
            elif isinstance(model.names, (list, tuple)) and 0 <= cls_id < len(model.names):
                label = model.names[cls_id]
            else:
                label = str(cls_id)
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [int(v.item()) for v in box.xyxy[0]]
            print(f"  [{idx:>2}] 类别: {label:<15} 置信度: {conf:.2%} 坐标: [{x1}, {y1}, {x2}, {y2}]")

    out_dir = detect_project / "debug_inference"
    print(f"\n[+] 可视化画框结果已保存至: {out_dir}")
    print("=" * 65)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO 单图/样本推理调试工具")
    parser.add_argument("image", nargs="?", default=None, help="待测试图片路径 (缺省时自动从 val.txt 选取首张有效图片)")
    parser.add_argument("--weights", default=None, help="模型权重路径 (缺省优先 runs/my_model/weights/best.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="检测置信度阈值 (默认: 0.25)")
    parser.add_argument("--imgsz", type=int, default=960, help="推理输入尺寸 (默认: 960)")
    args = parser.parse_args()

    ret = run_debug_inference(
        image_source=args.image,
        weights_path=args.weights,
        conf_thresh=args.conf,
        imgsz=args.imgsz,
    )
    sys.exit(ret)


if __name__ == "__main__":
    main()
