# -*- coding: utf-8 -*-
"""A:/YOLO/training/train.py - 统一 YOLO 训练入口 (--mode full | inc | weighted)。"""
from __future__ import annotations

import argparse
import sys; import time; from pathlib import Path; from typing import Any, Dict, Optional, Sequence, Tuple, Union

_YOLO_ROOT = Path(__file__).resolve().parents[1]
if str(_YOLO_ROOT) not in sys.path: sys.path.insert(0, str(_YOLO_ROOT))

from training.trainer_common import (
    DEFAULT_SAFE_AUGMENT_HYPERPARAMS,
    LOCKED_GEOMETRY_HYPERPARAMS,
    add_common_train_args,
    find_base_weights,
    finalize_training_run,
    load_contract_and_guard,
    prepare_dataset_and_report,
    print_run_header,
    print_train_done,
    resolve_device,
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
        "data": str(data_yaml), "epochs": int(epochs), "batch": int(batch_size), "imgsz": int(imgsz),
        "rect": bool(rect), "device": device, "workers": int(workers), "project": str(runs_dir),
        "name": str(name), "exist_ok": True, "pretrained": True, "optimizer": "AdamW",
        "lr0": float(lr0), "lrf": 0.01, "weight_decay": 0.001, "cos_lr": True, "patience": 30,
        "box": 7.5, "cls": 0.6, "dfl": 1.5, "verbose": True,
    }
    kwargs.update(DEFAULT_SAFE_AUGMENT_HYPERPARAMS)
    kwargs.update(LOCKED_GEOMETRY_HYPERPARAMS); validate_train_hyperparams(kwargs); return kwargs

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
    if eff_mode not in ("full", "inc", "weighted"): raise ValueError(f"不支持的训练模式: {mode} (仅支持 full | inc | weighted)")
    if eff_mode == "weighted":
        from training.train_weighted import run_weighted_training; run_weighted_training(
            epochs=epochs if epochs is not None else 100, batch_size=batch_size, imgsz=imgsz,
            name=name, half=half, base_model=base_model, resume_best=False, data_yaml=data_yaml,
            p2=p2, rect=rect, export_shape=export_shape, dynamic=dynamic,
            promote_to_prod=promote_to_prod)
        return

    eff_epochs = epochs if epochs is not None else (50 if eff_mode == "full" else 30)
    lr0 = 0.0015 if eff_mode == "full" else 0.0008; backup_name = "best_backup_before_full_retrain.pt" if eff_mode == "full" else "best_backup_before_finetune.pt"; yolo_root = _YOLO_ROOT
    # 硬断言 15 类契约（共享 contract 模块为唯一真值闸门）+ 生产目录唯一闸门
    resolved_yaml = load_contract_and_guard(data_yaml, name, promote_to_prod)
    runs_dir = yolo_root / "runs"; weights_dir = runs_dir / name / "weights"; current_best = weights_dir / "best.pt"; device, gpu_name = resolve_device()
    title = "Full Retrain" if eff_mode == "full" else "Safe Incremental Fine-tuning"; print_run_header(f"      YOLOv11 15类统一训练管线 ({title}, mode={eff_mode}, p2={p2}, rect={rect})",
                     device, gpu_name, resolved_yaml)

    resume_from_best = eff_mode == "inc" and current_best.exists()
    if resume_from_best: init_weights: Union[str, Path] = current_best
    elif base_model: cand = yolo_root / base_model; init_weights = cand if cand.exists() else base_model
    else: init_weights = find_base_weights(yolo_root)
    prepare_dataset_and_report(resolved_yaml, init_weights, backup_name, weights_dir)

    from training.train_weighted import load_training_model
    model = load_training_model(yolo_root=yolo_root, init_weights=init_weights, p2=p2, resume_best=resume_from_best); train_kwargs = build_unified_train_kwargs(
        data_yaml=resolved_yaml, epochs=eff_epochs, batch_size=batch_size, imgsz=imgsz,
        lr0=lr0, device=device, runs_dir=runs_dir, name=name, rect=rect)

    print(f"[*] 启动训练 (mode={eff_mode}, epochs={eff_epochs}, batch={batch_size}, imgsz={imgsz}, "
          f"lr0={lr0}, p2={p2}, rect={rect})...")
    t0 = time.time()
    model.train(**train_kwargs); print_train_done("训练完成", time.time() - t0, current_best); finalize_training_run(
        current_best, resolved_yaml, imgsz, export_shape=export_shape, half=half, dynamic=dynamic,
        promote_to_prod=promote_to_prod, runs_dir=runs_dir)

def build_arg_parser(default_mode: str = "full") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLOv11 15类统一训练脚本 (--mode full|inc|weighted)"); add_common_train_args(
        parser, epochs_default=None,
        epochs_help="训练轮数 (full 默认 50, inc 默认 30, weighted 默认 100)",
        name_default="v15_candidate")
    parser.add_argument("--mode", choices=["full", "inc", "weighted"], default=default_mode,
                        help="训练模式: full | inc | weighted")
    return parser

def main(argv: Optional[Sequence[str]] = None, default_mode: str = "full") -> None:
    args = build_arg_parser(default_mode=default_mode).parse_args(argv); run_training(
        mode=args.mode,
        epochs=args.pos_epochs if args.pos_epochs is not None else args.epochs,
        batch_size=args.pos_batch if args.pos_batch is not None else args.batch,
        imgsz=args.imgsz, name=args.name, half=args.half, base_model=args.model,
        data_yaml=args.data if args.data else None, p2=args.p2, rect=args.rect,
        export_shape=args.export_shape, dynamic=args.dynamic, promote_to_prod=args.promote_to_prod)

if __name__ == "__main__":
    main()
