# -*- coding: utf-8 -*-
"""
A:/YOLO/training/train.py - 统一 YOLO 训练入口 (--mode full | inc | weighted)

整合原 train.py (full)、train_incremental.py (inc) 与 train_weighted.py (weighted)：
- 默认数据集切至 YOLO/my_dataset_v15/data.yaml，启动前强制断言 nc==15 且 names==CLASS_NAMES；
- 强制锁定 fliplr=0.0, flipud=0.0, degrees=0.0，支持 --p2 与 --rect 与静态单 shape 原子导出；
- 默认输出至 runs/<name> 候选目录，仅显式 --promote-to-prod 时才原子替换生产权重。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import torch
from ultralytics import YOLO

_YOLO_ROOT = Path(__file__).resolve().parents[1]
if str(_YOLO_ROOT) not in sys.path:
    sys.path.insert(0, str(_YOLO_ROOT))

from training.trainer_common import (
    DEFAULT_SAFE_AUGMENT_HYPERPARAMS,
    LOCKED_GEOMETRY_HYPERPARAMS,
    atomic_export_onnx,
    backup_weights,
    clean_dataset_caches,
    find_base_weights,
    get_default_data_yaml,
    parse_imgsz_spec,
    print_val_metrics,
    promote_weights_to_prod,
    resolve_and_verify_dataset,
    validate_dataset_contract,
    validate_train_hyperparams,
)


def build_unified_train_kwargs(
    *,
    data_yaml: Path,
    epochs: int,
    batch_size: int,
    imgsz: int,
    lr0: float,
    device: Union[int, str],
    runs_dir: Path,
    name: str,
    rect: bool = True,
    workers: int = 2,
) -> Dict[str, Any]:
    """构建统一训练超参，强锁定几何不变量与防色相畸变增强参数。"""
    kwargs: Dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": int(epochs),
        "batch": int(batch_size),
        "imgsz": int(imgsz),
        "rect": bool(rect),
        "device": device,
        "workers": int(workers),
        "project": str(runs_dir),
        "name": str(name),
        "exist_ok": True,
        "pretrained": True,
        "optimizer": "AdamW",
        "lr0": float(lr0),
        "lrf": 0.01,
        "weight_decay": 0.001,
        "cos_lr": True,
        "patience": 30,
        "box": 7.5,
        "cls": 0.6,
        "dfl": 1.5,
        "verbose": True,
    }
    kwargs.update(DEFAULT_SAFE_AUGMENT_HYPERPARAMS)
    kwargs.update(LOCKED_GEOMETRY_HYPERPARAMS)
    validate_train_hyperparams(kwargs)
    return kwargs


def run_training(
    *,
    mode: str = "full",
    epochs: Optional[int] = None,
    batch_size: int = 8,
    imgsz: int = 1280,
    name: str = "v15_candidate",
    half: bool = False,
    base_model: str = "",
    data_yaml: Optional[Union[str, Path]] = None,
    p2: bool = False,
    rect: bool = True,
    export_shape: Union[int, str, Tuple[int, int]] = (736, 1280),
    dynamic: bool = False,
    promote_to_prod: bool = False,
) -> None:
    eff_mode = str(mode or "full").strip().lower()
    if eff_mode not in ("full", "inc", "weighted"):
        raise ValueError(f"不支持的训练模式: {mode} (仅支持 full | inc | weighted)")

    if eff_mode == "weighted":
        from training.train_weighted import run_weighted_training

        run_weighted_training(
            epochs=epochs if epochs is not None else 100,
            batch_size=batch_size,
            imgsz=imgsz,
            name=name,
            half=half,
            base_model=base_model,
            resume_best=False,
            data_yaml=data_yaml,
            p2=p2,
            rect=rect,
            export_shape=export_shape,
            dynamic=dynamic,
            promote_to_prod=promote_to_prod,
        )
        return

    eff_epochs = epochs if epochs is not None else (50 if eff_mode == "full" else 30)
    lr0 = 0.0015 if eff_mode == "full" else 0.0008
    backup_name = (
        "best_backup_before_full_retrain.pt"
        if eff_mode == "full"
        else "best_backup_before_finetune.pt"
    )

    yolo_root = _YOLO_ROOT
    resolved_yaml = Path(data_yaml) if data_yaml else get_default_data_yaml(yolo_root)
    # 硬断言 15 类契约
    validate_dataset_contract(resolved_yaml)
    if str(name).strip() == "my_model" and not promote_to_prod:
        raise ValueError(
            "[安全拦截] 默认禁止直接写入生产实验目录 runs/my_model！请改用候选实验名（如 v15_candidate），"
            "或显式传入 --promote-to-prod。"
        )
    dataset_dir = resolved_yaml.parent

    runs_dir = yolo_root / "runs"
    weights_dir = runs_dir / name / "weights"
    current_best = weights_dir / "best.pt"

    device = 0 if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == 0 else "CPU"

    title = "Full Retrain" if eff_mode == "full" else "Safe Incremental Fine-tuning"
    print("=" * 75)
    print(f"      YOLOv11 15类统一训练管线 ({title}, mode={eff_mode}, p2={p2}, rect={rect})")
    print("=" * 75)
    print(f"[*] 运行设备: {device} ({gpu_name})")
    print(f"[*] 数据集配置: {resolved_yaml}")

    if eff_mode == "inc" and current_best.exists():
        backup_weights(weights_dir, target_backup_name=backup_name)
        init_weights: Union[str, Path] = current_best
    else:
        backup_weights(weights_dir, target_backup_name=backup_name)
        if base_model:
            cand = yolo_root / base_model
            init_weights = cand if cand.exists() else base_model
        else:
            init_weights = find_base_weights(yolo_root)

    print(f"[*] 训练初始底模: {init_weights}")
    clean_dataset_caches(dataset_dir)
    ds_info = resolve_and_verify_dataset(dataset_dir)
    print(f"[*] 训练集规模 (train.txt): {ds_info['train_count']} 张")
    print(f"[*] 验证集规模 (val.txt):   {ds_info['val_count']} 张")

    from training.train_weighted import load_training_model
    model = load_training_model(
        yolo_root=yolo_root,
        init_weights=init_weights,
        p2=p2,
        resume_best=(eff_mode == "inc" and current_best.exists()),
    )

    train_kwargs = build_unified_train_kwargs(
        data_yaml=resolved_yaml,
        epochs=eff_epochs,
        batch_size=batch_size,
        imgsz=imgsz,
        lr0=lr0,
        device=device,
        runs_dir=runs_dir,
        name=name,
        rect=rect,
    )

    print(f"[*] 启动训练 (mode={eff_mode}, epochs={eff_epochs}, batch={batch_size}, imgsz={imgsz}, lr0={lr0}, p2={p2}, rect={rect})...")
    t0 = time.time()
    model.train(**train_kwargs)

    train_cost = time.time() - t0
    print("\n" + "=" * 75)
    print(f"[+] 训练完成！耗时: {train_cost:.1f} 秒 ({train_cost / 60:.1f} 分钟)")
    print(f"[+] 最新权重已生成: {current_best}")
    print("=" * 75 + "\n")

    export_imgsz = parse_imgsz_spec(export_shape, default=(736, 1280))
    if current_best.exists():
        try:
            atomic_export_onnx(
                current_best,
                weights_dir / "best.onnx",
                imgsz=export_imgsz,
                dynamic=dynamic,
                simplify=True,
                half=half,
                expected_nc=15,
                backup_dir=weights_dir / "backups",
            )
        except Exception as exc:
            print(f"[-] 原子导出 ONNX 异常: {exc}")

        try:
            best_model = YOLO(str(current_best))
            val_metrics = best_model.val(data=str(resolved_yaml), imgsz=imgsz, split="val", verbose=False)
            report_path = yolo_root / "reports" / "yolo_per_class.json"
            print_val_metrics(val_metrics, best_model.names, report_path=report_path)
        except Exception as exc:
            print(f"[-] 评估异常: {exc}")

        if promote_to_prod:
            prod_dir = runs_dir / "my_model" / "weights"
            promoted = promote_weights_to_prod(
                current_best,
                prod_dir,
                imgsz=export_imgsz,
                dynamic=dynamic,
                simplify=True,
                half=half,
                expected_nc=15,
            )
            print(f"[+] 已显式晋升生产权重: {promoted['onnx']} / {promoted['pt']}")


def build_arg_parser(default_mode: str = "full") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLOv11 15类统一训练脚本 (--mode full|inc|weighted)")
    parser.add_argument("pos_epochs", nargs="?", type=int, default=None, help="训练轮数 (位置参数兼容)")
    parser.add_argument("pos_batch", nargs="?", type=int, default=None, help="批次大小 (位置参数兼容)")
    parser.add_argument("--mode", choices=["full", "inc", "weighted"], default=default_mode, help="训练模式: full | inc | weighted")
    parser.add_argument("--data", type=str, default="", help="数据集 data.yaml 路径 (默认: my_dataset_v15/data.yaml)")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数 (full 默认 50, inc 默认 30, weighted 默认 100)")
    parser.add_argument("--batch", type=int, default=8, help="批次大小 (默认: 8)")
    parser.add_argument("--imgsz", type=int, default=1280, help="输入图像长边尺寸 (默认: 1280)")
    parser.add_argument("--name", type=str, default="v15_candidate", help="输出实验名称 (默认不覆盖生产 my_model)")
    parser.add_argument("--model", type=str, default="", help="可选基础权重路径 (如 yolo11s.pt)")
    parser.add_argument("--p2", action="store_true", help="启用 P2 (stride=4) 小目标四检测头结构")
    parser.add_argument("--rect", dest="rect", action="store_true", default=True, help="启用矩形 letterbox 训练 (默认开启)")
    parser.add_argument("--no-rect", dest="rect", action="store_false", help="关闭矩形训练")
    parser.add_argument("--export-shape", type=str, default="1280x736", help="静态 ONNX 导出尺寸 (默认 1280x736)")
    parser.add_argument("--dynamic", action="store_true", help="导出动态轴 ONNX (默认静态单 shape)")
    parser.add_argument("--half", action="store_true", help="导出 ONNX 时启用 FP16 半精度")
    parser.add_argument("--promote-to-prod", action="store_true", help="显式校验后原子覆盖 runs/my_model/weights")
    return parser


def main(argv: Optional[Sequence[str]] = None, default_mode: str = "full") -> None:
    parser = build_arg_parser(default_mode=default_mode)
    args = parser.parse_args(argv)
    epochs = args.pos_epochs if args.pos_epochs is not None else args.epochs
    batch_size = args.pos_batch if args.pos_batch is not None else args.batch
    run_training(
        mode=args.mode,
        epochs=epochs,
        batch_size=batch_size,
        imgsz=args.imgsz,
        name=args.name,
        half=args.half,
        base_model=args.model,
        data_yaml=args.data if args.data else None,
        p2=args.p2,
        rect=args.rect,
        export_shape=args.export_shape,
        dynamic=args.dynamic,
        promote_to_prod=args.promote_to_prod,
    )


if __name__ == "__main__":
    main()
