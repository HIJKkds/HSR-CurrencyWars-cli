# -*- coding: utf-8 -*-
"""A:/YOLO/training/export.py - YOLO 模型原子安全端侧部署导出工具。"""
from __future__ import annotations

import argparse
import sys; from pathlib import Path; from typing import Optional, Tuple, Union

_YOLO_ROOT = Path(__file__).resolve().parents[1]
if str(_YOLO_ROOT) not in sys.path: sys.path.insert(0, str(_YOLO_ROOT))

from training.trainer_common import (
    atomic_export_onnx,
    find_base_weights,
    parse_imgsz_spec,
    promote_weights_to_prod,
)

def export_model(
    weights_path: Optional[str] = None,
    export_format: str = "onnx",
    dynamic: bool = False,
    simplify: bool = True,
    half: bool = False,
    imgsz: Union[int, str, Tuple[int, int]] = (736, 1280),
    output_path: Optional[str] = None,
    promote_to_prod: bool = False,
) -> str:
    """原子安全导出 YOLO 模型为指定部署格式。"""
    yolo_root = _YOLO_ROOT
    if weights_path:
        path = Path(weights_path)
        if not path.exists(): raise FileNotFoundError(f"指定的权重文件不存在: {path}")
    else:
        path = yolo_root / "runs" / "v15_p2_candidate" / "weights" / "best.pt"
        if not path.exists():
            fallback = find_base_weights(yolo_root)
            if not fallback.exists(): raise FileNotFoundError(f"未找到可用权重文件: {path}")
            print(f"[!] 未找到候选权重 {path}，使用预训练基模 {fallback}"); path = fallback

    fmt = export_format.lower()
    is_half = half or fmt in ("fp16", "half", "onnx-half"); target_format = "onnx" if fmt in ("fp16", "half", "onnx-half") else fmt; parsed_imgsz = parse_imgsz_spec(imgsz, default=(736, 1280))

    if target_format != "onnx":
        from ultralytics import YOLO; exported_path = YOLO(str(path)).export(
            format=target_format, dynamic=dynamic, simplify=simplify, half=is_half,
            imgsz=list(parsed_imgsz) if isinstance(parsed_imgsz, tuple) else parsed_imgsz)
        print(f"[+] 模型导出成功: {exported_path}")
        return str(exported_path)

    if promote_to_prod:
        promoted = promote_weights_to_prod(
            path, yolo_root / "runs" / "my_model" / "weights", imgsz=parsed_imgsz,
            dynamic=dynamic, simplify=simplify, half=is_half, expected_nc=15)
        return str(promoted["onnx"])
    target_onnx = Path(output_path) if output_path else path.with_suffix(".onnx"); prod_onnx = (yolo_root / "runs" / "my_model" / "weights" / "best.onnx").resolve()
    if target_onnx.resolve() == prod_onnx:
        raise ValueError(
            "[安全拦截] 默认禁止直接导出覆盖生产权重 runs/my_model/weights/best.onnx！"
            "请导出到候选路径，或在通过回归门禁后显式传入 --promote-to-prod。")
    return str(atomic_export_onnx(
        path, target_onnx, imgsz=parsed_imgsz, dynamic=dynamic, simplify=simplify,
        half=is_half, expected_nc=15, backup_dir=target_onnx.parent / "backups"))

def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO 模型端侧原子安全导出工具"); parser.add_argument("format", nargs="?", default="onnx", help="导出格式: onnx, fp16, torchscript, engine (默认: onnx)")
    parser.add_argument("--weights", default="", help="待导出模型权重路径"); parser.add_argument("--output", default="", help="输出 ONNX 路径（默认与权重同目录）")
    parser.add_argument("--imgsz", default="1280x736", help="输入尺寸 (如 1280x736 / 1024x576 / 960)"); parser.add_argument("--half", action="store_true", help="是否启用 FP16 半精度加速")
    parser.add_argument("--dynamic", action="store_true", help="开启动态轴 (默认静态单 shape)"); parser.add_argument("--no-dynamic", action="store_true", help="关闭动态轴 (兼容参数)")
    parser.add_argument("--promote-to-prod", action="store_true", help="校验通过后原子晋升至 runs/my_model/weights"); args = parser.parse_args(); export_model(
        weights_path=args.weights if args.weights else None,
        export_format=args.format,
        dynamic=bool(args.dynamic and not args.no_dynamic),
        simplify=True,
        half=args.half,
        imgsz=args.imgsz,
        output_path=args.output if args.output else None,
        promote_to_prod=args.promote_to_prod,
    )

if __name__ == "__main__":
    main()
