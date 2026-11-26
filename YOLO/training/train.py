# -*- coding: utf-8 -*-
"""
A:/YOLO/training/train.py - 基于扩增主数据集与历史最佳调参的 YOLO 全量重训脚本

配置与最佳超参数策略：
1. 底模：优先 weights/yolo11n.pt -> weights/yolo26n.pt -> yolo11n.pt
2. 图像尺寸：imgsz=960 (提升小目标晶矿与小图标的分辨率精度)
3. 批次大小：batch=8 (适配 RTX 显卡显存)
4. 学习率：lr0=0.003, lrf=0.01，余弦退火调度 (cos_lr=True)
5. 早停机制：patience=15
6. 光照扰动：hsv_v=0.3
7. 自动导出：动态轴 ONNX (onnxslim 优化) 并自动生成全要素评测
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
    parser = argparse.ArgumentParser(description="YOLOv11 扩增数据集模型全量重训脚本")
    parser.add_argument("pos_epochs", nargs="?", type=int, default=None, help="训练轮数 (位置参数兼容)")
    parser.add_argument("pos_batch", nargs="?", type=int, default=None, help="批次大小 (位置参数兼容)")
    parser.add_argument("--epochs", type=int, default=50, help="训练轮数 (默认: 50)")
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
    print("      YOLOv11 扩增数据集模型全量重训任务 (Full Retrain)")
    print("=" * 75)
    print(f"[*] 运行设备: {device} ({gpu_name})")
    print(f"[*] 工程根目录: {yolo_root}")

    # 1. 安全备份生产模型至 weights/backups/
    backup_weights(weights_dir, target_backup_name="best_backup_before_full_retrain.pt")

    # 2. 清理历史缓存
    clean_dataset_caches(dataset_dir)

    # 3. 校验并统计数据集规模 (含异机自愈)
    ds_info = resolve_and_verify_dataset(dataset_dir)
    print(f"[*] 训练集规模 (train.txt): {ds_info['train_count']} 张")
    print(f"[*] 验证集规模 (val.txt):   {ds_info['val_count']} 张")

    # 4. 动态选取底模
    base_model_path = find_base_weights(yolo_root)
    print(f"[*] 加载预训练底模: {base_model_path}")
    model = YOLO(str(base_model_path))

    # 5. 启动重训
    print(f"[*] 启动重训 (epochs={epochs}, batch={batch_size}, imgsz={imgsz}, lr0=0.003, cos_lr=True, patience=15)...")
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
        lr0=0.003,            # 最佳初始学习率
        lrf=0.01,             # 余弦退火最终学习率
        cos_lr=True,          # 余弦退火调度
        patience=15,          # 15 轮验证集无提升即早停
        hsv_v=0.3,            # 光照色调扰动适应特效
        verbose=True
    )

    train_cost = time.time() - t0
    print("\n" + "=" * 75)
    print(f"[+] 重训完成！耗时: {train_cost:.1f} 秒 ({train_cost / 60:.1f} 分钟)")
    print(f"[+] 最新权重已生成: {current_best}")
    print("=" * 75 + "\n")

    # 6. 自动导出端侧 ONNX 模型
    if current_best.exists():
        try:
            export_onnx(current_best, imgsz=imgsz, dynamic=True, simplify=True, half=args.half)
        except Exception as exc:
            print(f"[-] 导出 ONNX 异常: {exc}")

        # 7. 运行验证集评估
        try:
            best_model = YOLO(str(current_best))
            val_metrics = best_model.val(data=str(data_yaml), imgsz=imgsz, split="val", verbose=False)
            print_val_metrics(val_metrics, best_model.names)
        except Exception as exc:
            print(f"[-] 评估异常: {exc}")


if __name__ == "__main__":
    main()
