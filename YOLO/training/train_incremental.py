# -*- coding: utf-8 -*-
"""
A:/YOLO/training/train_incremental.py - 增补样本增量微调训练脚本

微调保护策略：
1. 锁定基底权重：以 runs/my_model/weights/best.pt 作为预训练起点；
2. 小步慢跑：lr0=0.001, lrf=0.01, cos_lr=True，防止灾难性遗忘；
3. 早停保护：patience=10，避免过度拟合；
4. 损失强化：box=8.5, dfl=1.8，强化微小目标边界框贴合；
5. 自动验证比对与 ONNX (dynamic + onnxslim) 导出。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
import torch
from ultralytics import YOLO

# 确保 YOLO 根目录可导入
_YOLO_ROOT = Path(__file__).resolve().parents[1]
if str(_YOLO_ROOT) not in sys.path:
    sys.path.insert(0, str(_YOLO_ROOT))

from training.trainer_common import (
    backup_weights,
    clean_dataset_caches,
    export_onnx,
    find_base_weights,
    print_val_metrics,
    resolve_and_verify_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv11 安全增量微调训练脚本")
    parser.add_argument("pos_epochs", nargs="?", type=int, default=None, help="训练轮数 (位置参数兼容)")
    parser.add_argument("pos_batch", nargs="?", type=int, default=None, help="批次大小 (位置参数兼容)")
    parser.add_argument("--epochs", type=int, default=30, help="训练轮数 (默认: 30)")
    parser.add_argument("--batch", type=int, default=8, help="批次大小 (默认: 8)")
    parser.add_argument("--imgsz", type=int, default=960, help="输入图像尺寸 (默认: 960)")
    parser.add_argument("--name", type=str, default="my_model", help="输出实验名称 (默认: my_model)")
    parser.add_argument("--half", action="store_true", help="导出 ONNX 时启用 FP16 半精度")
    args = parser.parse_args()

    epochs = args.pos_epochs if args.pos_epochs is not None else args.epochs
    batch_size = args.pos_batch if args.pos_batch is not None else args.batch
    imgsz = args.imgsz

    yolo_root = _YOLO_ROOT
    dataset_dir = yolo_root / "my_dataset"
    data_yaml = dataset_dir / "data.yaml"
    runs_dir = yolo_root / "runs"
    weights_dir = runs_dir / args.name / "weights"
    current_best = weights_dir / "best.pt"

    device = 0 if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == 0 else "CPU"

    print("=" * 75)
    print("           YOLOv11 安全增量微调训练 (Safe Incremental Fine-tuning)")
    print("=" * 75)
    print(f"[*] 运行设备: {device} ({gpu_name})")
    print(f"[*] 工程根目录: {yolo_root}")

    # 1. 动态锁定底模并执行安全备份
    if current_best.exists():
        backup_weights(weights_dir, target_backup_name="best_backup_before_finetune.pt")
        init_weights = current_best
    else:
        init_weights = find_base_weights(yolo_root)
        print(f"[*] 未检测到微调历史权重，从官方底模开始: {init_weights.name}")

    print(f"[*] 初始微调底模权重: {init_weights}")
    model = YOLO(str(init_weights))

    # 2. 清理历史缓存
    clean_dataset_caches(dataset_dir)

    # 3. 统计并自愈数据集规模
    ds_info = resolve_and_verify_dataset(dataset_dir)
    print(f"[*] 训练集规模 (train.txt): {ds_info['train_count']} 张")
    print(f"[*] 验证集规模 (val.txt):   {ds_info['val_count']} 张")

    # 4. 启动增量微调
    print(f"[*] 开始增量训练 (epochs={epochs}, batch={batch_size}, imgsz={imgsz}, lr0=0.001, cos_lr=True, box=8.5, dfl=1.8)...")
    t0 = time.time()

    model.train(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        workers=2,
        project=str(runs_dir),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        lr0=0.001,            # 降低初始学习率，保护基底先验
        lrf=0.01,             # 最终退火学习率
        cos_lr=True,          # 余弦退火调度
        patience=10,          # 10 轮验证集无提升即早停
        box=8.5,              # 提高边界框贴合回归权重
        dfl=1.8,              # 强化微小目标焦点损失
        hsv_v=0.3,            # 光照色调扰动，增强泛化
        close_mosaic=10,      # 最后 10 轮在真实无拼接界面收敛
        verbose=True
    )

    train_cost = time.time() - t0
    print("\n" + "=" * 75)
    print(f"[+] 增量微调训练完成！耗时: {train_cost:.1f} 秒 ({train_cost / 60:.1f} 分钟)")
    print(f"[+] 最新权重已生成: {current_best}")
    print("=" * 75 + "\n")

    # 5. 自动导出端侧 ONNX
    if current_best.exists():
        try:
            export_onnx(current_best, imgsz=imgsz, dynamic=True, simplify=True, half=args.half)
        except Exception as exc:
            print(f"[-] 导出 ONNX 异常: {exc}")

        # 6. 运行验证集全量对比测评
        try:
            best_model = YOLO(str(current_best))
            val_metrics = best_model.val(data=str(data_yaml), imgsz=imgsz, split="val", verbose=False)
            print_val_metrics(val_metrics, best_model.names)
        except Exception as exc:
            print(f"[-] 评估异常: {exc}")


if __name__ == "__main__":
    main()
