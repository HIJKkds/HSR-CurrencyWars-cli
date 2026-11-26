# -*- coding: utf-8 -*-
"""
train_weighted.py - YOLOv11s 15类 类别敏感惩罚加权训练脚本 (Colab 自包含独立运行版)

使用方式：
    python train_weighted.py [epochs] [batch_size]
例如：
    python train_weighted.py 100 8
    python train_weighted.py --epochs 100 --batch 8 --imgsz 1280 --model yolo11s.pt

类别索引 (0~9 与项目既有体系 100% 兼容，10~14 为新增 5 类)：
    0: btn_battle        (2.0x 强化惩罚)
    1: btn_refresh
    2: btn_buy_exp
    3: num_gold
    4: num_pop
    5: slot_front
    6: slot_bench
    7: slot_shop         (1.2x 强化惩罚)
    8: slot_item         (1.5x 强化惩罚)
    9: drop_mineral
   10: num_hp
   11: num_stage
   12: slot_partner
   13: btn_auto_battle
   14: slot_special_shop
"""

from __future__ import annotations

import argparse
import shutil
import time
import types
from pathlib import Path
from typing import Any

import torch
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import make_anchors, v8DetectionLoss
from ultralytics.utils.torch_utils import unwrap_model


class CustomWeightedDetectionLoss(v8DetectionLoss):
    """支持真实类别惩罚倍率、Quality Focal 调制与小目标局部加权的 YOLO 检测损失计算器"""

    def __init__(
        self,
        model: torch.nn.Module,
        penalty_multipliers: dict[int, float] | None = None,
        small_target_boost: float = 1.3,
        focal_gamma: float = 0.5,
        tal_topk: int = 10,
        tal_topk2: int | None = None,
    ):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.penalty_multipliers = penalty_multipliers or {0: 2.0, 7: 1.2, 8: 1.5}
        self.small_target_boost = small_target_boost
        self.focal_gamma = focal_gamma

        nc = self.nc
        weights = torch.ones(nc, device=self.device, dtype=torch.float32)
        for cls_id, mult in self.penalty_multipliers.items():
            if cls_id < nc:
                weights[cls_id] = float(mult)
        if weights.mean() > 0:
            weights = weights / weights.mean()
        self.class_weights = weights.view(1, 1, -1)

    def get_assigned_targets_and_loss(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> tuple:
        """带类别真实加权与小目标局部增强的损失计算"""
        loss = torch.zeros(3, device=self.device)
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        bce_loss = self.bce(pred_scores, target_scores.to(dtype))
        if self.class_weights is not None:
            bce_loss = bce_loss * self.class_weights.to(self.device)

        if self.focal_gamma > 0.0:
            pred_prob = pred_scores.sigmoid()
            focal_factor = (target_scores.to(dtype) - pred_prob.detach()).abs().pow(self.focal_gamma)
            bce_loss = bce_loss * focal_factor

        loss[1] = bce_loss.sum() / target_scores_sum

        if fg_mask.sum():
            target_w = (target_bboxes[..., 2] - target_bboxes[..., 0]).clamp(min=1.0)
            target_h = (target_bboxes[..., 3] - target_bboxes[..., 1]).clamp(min=1.0)
            box_area = target_w * target_h
            img_area = float(imgsz[0] * imgsz[1])
            is_small = (box_area < (img_area * 0.03)) & fg_mask

            bbox_target_scores = target_scores
            if is_small.any():
                bbox_target_scores = target_scores.clone()
                bbox_target_scores[is_small] = bbox_target_scores[is_small] * self.small_target_boost

            box_l, dfl_l = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                bbox_target_scores,
                target_scores_sum,
                fg_mask,
                imgsz,
                stride_tensor,
            )
            loss[0], loss[2] = box_l, dfl_l
        else:
            loss[0] += pred_distri[..., :0].sum()

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            dict(zip(self.loss_names, loss.detach())),
        )


def _init_weighted_criterion(model: torch.nn.Module) -> CustomWeightedDetectionLoss:
    """为绑定模型初始化 CustomWeightedDetectionLoss，确保惰性重建时仍保留加权惩罚。"""
    penalty_multipliers = getattr(model, "_penalty_multipliers", None)
    return CustomWeightedDetectionLoss(
        model=model,
        penalty_multipliers=penalty_multipliers,
        small_target_boost=1.3,
        focal_gamma=0.5,
    )


class PenaltyDetectionTrainer(DetectionTrainer):
    """支持针对特定目标类别设置独立惩罚倍率与 CustomWeightedDetectionLoss 的自定义训练器"""

    def __init__(self, overrides=None, _callbacks=None):
        super().__init__(overrides=overrides, _callbacks=_callbacks)
        self.penalty_multipliers = {
            0: 2.0,  # btn_battle: 2.0x 强化惩罚漏检与误识
            7: 1.2,  # slot_shop:  1.2x 适度惩罚
            8: 1.5,  # slot_item:  1.5x 提高惩罚
        }

    def set_class_weights(self):
        nc = self.data["nc"]
        weights = torch.ones(nc, device=self.device, dtype=torch.float32)

        for cls_id, mult in self.penalty_multipliers.items():
            if cls_id < nc:
                weights[cls_id] = mult

        model = unwrap_model(self.model)
        if hasattr(model, "student_model"):
            model = model.student_model

        model.class_weights = weights
        model._penalty_multipliers = dict(self.penalty_multipliers)
        # 绑定 init_criterion 并在 save_model() 落盘前临时摘除，兼顾训练期重建与 checkpoint 纯净反序列化
        model.init_criterion = types.MethodType(_init_weighted_criterion, model)
        custom_criterion = model.init_criterion()
        model.criterion = custom_criterion
        self.criterion = custom_criterion

        LOGGER.info("=" * 60)
        LOGGER.info("[PenaltyDetectionTrainer] 已激活 CustomWeightedDetectionLoss 类别敏感惩罚矩阵:")
        names_cfg = self.data.get("names", {})
        for cid, w in enumerate(weights):
            if isinstance(names_cfg, dict):
                cname = names_cfg.get(cid, names_cfg.get(str(cid), str(cid)))
            elif isinstance(names_cfg, (list, tuple)) and cid < len(names_cfg):
                cname = names_cfg[cid]
            else:
                cname = str(cid)
            marker = f" (>>> 强化惩罚 {w.item():.1f}x <<<)" if cid in self.penalty_multipliers else ""
            LOGGER.info(f"  [{cid:2d}] {cname:<18}: 损失权重 = {w.item():.2f}{marker}")
        LOGGER.info("=" * 60)

    def save_model(self):
        """保存 checkpoint 前临时摘除自定义损失与属性，确保导出的 best.pt/last.pt 100% 纯净可跨环境加载。"""
        polluted_attrs = ("criterion", "class_weights", "_penalty_multipliers", "init_criterion")
        saved_state = []
        targets = [unwrap_model(self.model)]
        if getattr(self, "ema", None) is not None and getattr(self.ema, "ema", None) is not None:
            targets.append(unwrap_model(self.ema.ema))
        for obj in targets:
            rec = {}
            for attr in polluted_attrs:
                if attr in obj.__dict__:
                    rec[attr] = obj.__dict__.pop(attr)
            saved_state.append((obj, rec))
        try:
            super().save_model()
        finally:
            for obj, rec in saved_state:
                for attr, val in rec.items():
                    obj.__dict__[attr] = val


def main():
    parser = argparse.ArgumentParser(description="YOLOv11s 15类 云端加权惩罚训练脚本")
    parser.add_argument("pos_epochs", nargs="?", type=int, default=None, help="训练轮数 (位置参数兼容)")
    parser.add_argument("pos_batch", nargs="?", type=int, default=None, help="批次大小 (位置参数兼容)")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数 (默认: 100)")
    parser.add_argument("--batch", type=int, default=8, help="批次大小 (默认: 8)")
    parser.add_argument("--imgsz", type=int, default=1280, help="输入图像尺寸 (默认: 1280)")
    parser.add_argument("--model", type=str, default="yolo11s.pt", help="基础预训练权重 (默认: yolo11s.pt)")
    parser.add_argument("--resume-best", action="store_true", help="优先从 runs/my_model/weights/best.pt 继续增量微调")
    parser.add_argument("--half", action="store_true", help="导出 ONNX 时启用 FP16 半精度")
    parser.add_argument("--cache", type=str, default="", help="数据集缓存方式 (如 ram / disk，留空为关闭)")
    args = parser.parse_args()

    epochs = args.pos_epochs if args.pos_epochs is not None else args.epochs
    batch_size = args.pos_batch if args.pos_batch is not None else args.batch
    imgsz = args.imgsz

    base_dir = Path(__file__).resolve().parent
    runs_dir = base_dir / "runs"
    weights_dir = runs_dir / "my_model" / "weights"
    backups_dir = weights_dir / "backups"
    current_best = weights_dir / "best.pt"
    data_yaml = base_dir / "my_dataset" / "data.yaml"

    if not data_yaml.exists():
        raise FileNotFoundError(f"未找到数据集配置文件: {data_yaml}")

    yaml_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    target_nc = int(yaml_cfg.get("nc") or len(yaml_cfg.get("names", {})))

    device = 0 if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == 0 else "CPU"

    print("=" * 75)
    print(f"      YOLOv11s ({target_nc}类) 类别敏感惩罚强化训练 (Google Colab)")
    print("=" * 75)
    print(f"[*] 运行设备: {device} ({gpu_name})")

    # 1. 选择初始底模（仅在显式 --resume-best 且类别数一致时复用旧 best.pt）
    init_weights: str
    if args.resume_best and current_best.exists():
        backups_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        hist_backup = backups_dir / f"best_backup_{timestamp}.pt"
        shutil.copy2(str(current_best), str(hist_backup))
        print(f"[*] 已生成时间戳基底备份: {hist_backup.name}")
        init_weights = str(current_best)
    else:
        local_model = base_dir / args.model
        init_weights = str(local_model) if local_model.exists() else args.model
    print(f"[*] 训练初始底模: {init_weights}")

    # 2. 清理旧缓存
    for c in (base_dir / "my_dataset").rglob("*.cache"):
        try:
            c.unlink()
            print(f"[*] 已清理旧缓存: {c.name}")
        except Exception:
            pass

    # 3. 跨平台路径自愈 (保留分层划分，将 train.txt / val.txt 路径修正为当前磁盘绝对路径)
    images_dir = base_dir / "my_dataset" / "images"
    split_counts = {"train": 0, "val": 0}
    for split_key, split_txt_name in (("train", "train.txt"), ("val", "val.txt")):
        st_file = base_dir / "my_dataset" / split_txt_name
        if not st_file.exists():
            print(f"[Warning] 数据集索引文件不存在: {st_file}")
            continue
        raw_lines = [l.strip() for l in st_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        repaired_lines = []
        needs_fix = False
        missing_count = 0
        for line in raw_lines:
            p = Path(line)
            if p.exists():
                repaired_lines.append(str(p.resolve()))
            else:
                filename = line.replace("\\", "/").rsplit("/", 1)[-1]
                fb = images_dir / filename
                if fb.exists():
                    repaired_lines.append(str(fb.resolve()))
                    needs_fix = True
                else:
                    missing_count += 1
        if needs_fix and missing_count == 0 and len(repaired_lines) == len(raw_lines):
            st_file.write_text("\n".join(repaired_lines) + "\n", encoding="utf-8")
            print(f"[*] 已针对当前系统自愈重写 {split_txt_name}: {len(repaired_lines)} 条有效路径")
        elif missing_count > 0:
            print(f"[Warning] {split_txt_name} 存在 {missing_count} 条磁盘缺失样本，跳过重写。")
        split_counts[split_key] = len(repaired_lines)

    # 同步修正 data.yaml 中的 path 字段为当前绝对路径
    yaml_cfg["path"] = str((base_dir / "my_dataset").resolve())
    data_yaml.write_text(yaml.safe_dump(yaml_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    print(f"[*] 训练集规模: {split_counts['train']} 张, 验证集规模: {split_counts['val']} 张, 类别数: {target_nc}")

    model = YOLO(init_weights)

    # 4. 启动加权训练
    print(f"[*] 启动训练 (model={args.model}, epochs={epochs}, batch={batch_size}, imgsz={imgsz})...")
    t0 = time.time()

    model.train(
        trainer=PenaltyDetectionTrainer,
        data=str(data_yaml),
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        workers=4,
        project=str(runs_dir),
        name="my_model",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        patience=30,
        box=8.5,
        cls=0.8,
        dfl=1.8,
        hsv_s=0.4,
        hsv_v=0.2,
        fliplr=0.0,
        erasing=0.0,
        mosaic=0.4,
        close_mosaic=20,
        cache=args.cache if args.cache else False,
        verbose=True,
    )
    train_cost = time.time() - t0
    print("\n" + "=" * 75)
    print(f"[+] YOLOv11s 加权惩罚训练完成！耗时: {train_cost:.1f} 秒 ({train_cost / 60:.1f} 分钟)")
    print(f"[+] 最新权重已生成: {current_best}")
    print("=" * 75 + "\n")

    # 5. 自动导出 ONNX 与验证集详细评测
    if current_best.exists():
        best_model = None
        print("[*] 正在导出最优权重为 ONNX (dynamic=True, simplify=True)...")
        try:
            best_model = YOLO(str(current_best))
            onnx_path = best_model.export(
                format="onnx",
                imgsz=imgsz,
                dynamic=True,
                simplify=True,
                half=args.half,
            )
            print(f"[+] 成功导出端侧模型: {onnx_path}")
        except Exception as e:
            print(f"[-] 导出 ONNX 异常: {e}")

        print("\n[*] 正在运行验证集对比评测...")
        try:
            if best_model is None:
                best_model = YOLO(str(current_best))
            val_metrics = best_model.val(data=str(data_yaml), imgsz=imgsz, split="val", verbose=False)
            print("【整体评估指标】")
            print(f"  - Precision (精准率): {val_metrics.box.mp:.4f}")
            print(f"  - Recall (召回率):    {val_metrics.box.mr:.4f}")
            print(f"  - mAP@0.5:            {val_metrics.box.map50:.4f}")
            print(f"  - mAP@0.5:0.95:       {val_metrics.box.map:.4f}")
            print("\n【各类别详细指标】")
            for i, cid in enumerate(val_metrics.box.ap_class_index):
                cname = (
                    best_model.names[cid]
                    if isinstance(best_model.names, (list, tuple))
                    else best_model.names.get(cid, str(cid))
                )
                p = val_metrics.box.p[i]
                r = val_metrics.box.r[i]
                m50 = val_metrics.box.ap50[i]
                print(f"  [{cid:2d}] {cname:<18}: P={p:.4f}, R={r:.4f}, mAP50={m50:.4f}")
        except Exception as e:
            print(f"[-] 评估异常: {e}")
    else:
        print(f"[-] 未找到训练生成的最优权重 {current_best}，跳过导出与评测。")


if __name__ == "__main__":
    main()
