# -*- coding: utf-8 -*-
"""
A:/YOLO/training/export.py - YOLO 模型轻量化端侧部署导出工具

支持格式：
- onnx (默认，支持 dynamic 动态轴与 onnxslim 结构简化)
- onnx-half / fp16 (半精度极速推理，降低显存并提升 FPS)
- torchscript / engine (TensorRT，如果环境支持)

使用示例：
    python export.py
    python export.py onnx
    python export.py fp16
    python export.py --weights runs/my_model/weights/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

# 确保 YOLO 根目录可导入
_YOLO_ROOT = Path(__file__).resolve().parents[1]
if str(_YOLO_ROOT) not in sys.path:
    sys.path.insert(0, str(_YOLO_ROOT))

from training.trainer_common import export_onnx, find_base_weights


def export_model(
    weights_path: Optional[str] = None,
    export_format: str = "onnx",
    dynamic: bool = True,
    simplify: bool = True,
    half: bool = False,
    imgsz: int = 960
) -> str:
    """导出 YOLO 模型为指定部署格式。

    Args:
        weights_path: 权重文件路径。若缺省则自动优先加载 runs/my_model/weights/best.pt。
        export_format: 导出目标格式 ('onnx', 'fp16', 'engine', 'torchscript')。
        dynamic: 是否启用动态轴。
        simplify: 是否使用 onnxslim 简化图结构。
        half: 是否开启半精度 (FP16)。
        imgsz: 输入图像像素尺寸。

    Returns:
        导出的模型文件绝对路径。
    """
    yolo_root = _YOLO_ROOT
    if weights_path:
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(f"指定的权重文件不存在: {path}")
    else:
        path = yolo_root / "runs" / "my_model" / "weights" / "best.pt"
        if not path.exists():
            fallback = find_base_weights(yolo_root)
            if fallback.exists():
                print(f"[!] 未找到目标权重 {path}，使用预训练基模 {fallback}")
                path = fallback
            else:
                raise FileNotFoundError(f"未找到可用权重文件: {path}")

    fmt = export_format.lower()
    is_half = half or fmt in ("fp16", "half", "onnx-half")
    target_format = "onnx" if fmt in ("fp16", "half", "onnx-half") else fmt

    if target_format == "onnx":
        return export_onnx(path, imgsz=imgsz, dynamic=dynamic, simplify=simplify, half=is_half)
    else:
        from ultralytics import YOLO
        model = YOLO(str(path))
        exported_path = model.export(
            format=target_format,
            dynamic=dynamic,
            simplify=simplify,
            half=is_half,
            imgsz=imgsz,
        )
        print(f"[+] 模型导出成功: {exported_path}")
        return str(exported_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO 模型端侧导出工具")
    parser.add_argument("format", nargs="?", default="onnx", help="导出格式: onnx, fp16, torchscript, engine (默认: onnx)")
    parser.add_argument("--weights", default="", help="待导出模型权重路径 (默认优先 runs/my_model/weights/best.pt)")
    parser.add_argument("--imgsz", type=int, default=960, help="输入尺寸 (默认: 960)")
    parser.add_argument("--half", action="store_true", help="是否启用 FP16 半精度加速")
    parser.add_argument("--no-dynamic", action="store_true", help="关闭动态轴")

    args = parser.parse_args()

    export_model(
        weights_path=args.weights if args.weights else None,
        export_format=args.format,
        dynamic=not args.no_dynamic,
        simplify=True,
        half=args.half,
        imgsz=args.imgsz,
    )


if __name__ == "__main__":
    main()
