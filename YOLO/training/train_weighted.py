# -*- coding: utf-8 -*-
"""
A:/YOLO/training/train_weighted.py - 类别敏感惩罚加权训练脚本 (Weighted Penalty Training)

针对特定关键类别 (如 btn_battle, slot_item, slot_shop) 的漏检与错检设置更显著的反向传播惩罚：
1. 类别加权矩阵 (penalty_multipliers):
   - btn_battle (class 0): 3.0x 严厉惩罚漏检与误识 (保证战斗推进灵敏度)
   - slot_shop  (class 7): 1.5x 适度惩罚 (保持商店卡槽检出率与精确度平衡)
   - slot_item  (class 8): 2.0x 提高惩罚 (强化装备槽位检出与边框回归精度)
2. 训练策略:
   - 从现有最新最佳模型 runs/my_model/weights/best.pt 增量微调
   - 关闭拼接 (close_mosaic=10)，保护真实 UI 空间拓扑
   - 余弦退火 (cos_lr=True)，自适应梯度回传
"""

from __future__ import annotations

import argparse
import sys
import time
import types
from pathlib import Path
from typing import Any
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils.torch_utils import unwrap_model
from ultralytics.utils import LOGGER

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

from ultralytics.utils.loss import v8DetectionLoss, make_anchors

class CustomWeightedDetectionLoss(v8DetectionLoss):
    """支持真实类别惩罚倍率、Focal Loss与小目标损失加权的 YOLO 目标检测损失计算器"""

    def __init__(
        self,
        model: torch.nn.Module,
        penalty_multipliers: dict[int, float] | None = None,
        small_target_boost: float = 1.3,
        focal_gamma: float = 1.5,
        tal_topk: int = 10,
        tal_topk2: int | None = None,
        class_weights: dict[int, float] | torch.Tensor | list[float] | tuple[float, ...] | None = None,
    ):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.small_target_boost = float(small_target_boost)
        self.focal_gamma = float(focal_gamma)

        nc = self.nc
        weights = torch.ones(nc, device=self.device, dtype=torch.float32)

        if penalty_multipliers is not None:
            self.penalty_multipliers = {int(k): float(v) for k, v in penalty_multipliers.items()}
            for cls_id, mult in self.penalty_multipliers.items():
                if 0 <= cls_id < nc:
                    weights[cls_id] = mult
        elif class_weights is not None:
            if isinstance(class_weights, dict):
                self.penalty_multipliers = {int(k): float(v) for k, v in class_weights.items()}
                for cls_id, mult in self.penalty_multipliers.items():
                    if 0 <= cls_id < nc:
                        weights[cls_id] = mult
            else:
                cw = torch.as_tensor(class_weights, device=self.device, dtype=torch.float32).flatten()
                n_copy = min(nc, int(cw.numel()))
                if n_copy > 0:
                    weights[:n_copy] = cw[:n_copy]
                self.penalty_multipliers = {
                    i: float(weights[i].item()) for i in range(nc) if float(weights[i].item()) != 1.0
                }
        else:
            self.penalty_multipliers = {0: 3.0, 7: 1.5, 8: 2.0}
            for cls_id, mult in self.penalty_multipliers.items():
                if 0 <= cls_id < nc:
                    weights[cls_id] = mult

        mean_w = weights.mean()
        if mean_w > 0:
            weights = weights / mean_w
        self.class_weights = weights.view(1, 1, -1).to(self.device)

    def get_assigned_targets_and_loss(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> tuple:
        """带类别真实加权与小目标增强的损失计算"""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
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

        # 1. 真实类别加权 + Focal Loss 调制
        bce_loss = self.bce(pred_scores, target_scores.to(dtype))
        if self.class_weights is not None:
            if self.class_weights.device != self.device:
                self.class_weights = self.class_weights.to(self.device)
            bce_loss = bce_loss * self.class_weights

        if self.focal_gamma > 0.0:
            pred_prob = pred_scores.sigmoid()
            # Quality Focal 调制因子: 兼容 TAL 软标签且抑制高置信易样本梯度
            focal_factor = (target_scores.to(dtype) - pred_prob.detach()).abs().pow(self.focal_gamma)
            bce_loss = bce_loss * focal_factor

        loss[1] = bce_loss.sum() / target_scores_sum

        # 2. Bbox loss 与小目标 (Small Object) 贴合加权（仅对小目标前景锚点加权，避免影响同批常规目标）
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
    """为绑定模型初始化 CustomWeightedDetectionLoss，确保惰性重建时仍保留加权惩罚与超参。"""
    penalty_multipliers = getattr(model, "_penalty_multipliers", None)
    small_target_boost = float(getattr(model, "_small_target_boost", 1.3))
    focal_gamma = float(getattr(model, "_focal_gamma", 1.5))
    return CustomWeightedDetectionLoss(
        model=model,
        penalty_multipliers=penalty_multipliers,
        small_target_boost=small_target_boost,
        focal_gamma=focal_gamma,
    )


class PenaltyDetectionTrainer(DetectionTrainer):
    """支持针对特定目标类别设置独立惩罚倍率与 CustomWeightedDetectionLoss 的自定义训练器。"""

    def __init__(self, overrides=None, _callbacks=None):
        super().__init__(overrides=overrides, _callbacks=_callbacks)
        # 目标类别惩罚倍率字典 (类别 ID: 惩罚乘数)
        # 0: btn_battle, 1: btn_refresh, 2: btn_buy_exp, 3: num_gold, 4: num_pop,
        # 5: slot_front, 6: slot_bench, 7: slot_shop, 8: slot_item, 9: drop_mineral
        self.penalty_multipliers = {
            0: 3.0,  # btn_battle: 3.0x 严厉惩罚漏检
            7: 1.5,  # slot_shop:  1.5x 适度惩罚
            8: 2.0,  # slot_item:  2.0x 强化装备位
        }
        self.small_target_boost = 1.3
        self.focal_gamma = 1.5

    def set_class_weights(self):
        """覆盖默认权重计算，直接注入关键业务类别的惩罚矩阵并强制替换内部 criterion。"""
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
        model._small_target_boost = float(getattr(self, "small_target_boost", 1.3))
        model._focal_gamma = float(getattr(self, "focal_gamma", 1.5))

        # 绑定 init_criterion 并在 save_model() 落盘前临时摘除，兼顾训练期重建与 checkpoint 纯净反序列化
        model.init_criterion = types.MethodType(_init_weighted_criterion, model)
        custom_criterion = model.init_criterion()
        model.criterion = custom_criterion
        self.criterion = custom_criterion

        LOGGER.info("=" * 60)
        LOGGER.info("[PenaltyDetectionTrainer] 已成功激活 CustomWeightedDetectionLoss 真实类别敏感加权:")
        names_cfg = self.data.get("names", {})
        for cid, w in enumerate(weights):
            if isinstance(names_cfg, dict):
                cname = names_cfg.get(cid, names_cfg.get(str(cid), str(cid)))
            elif isinstance(names_cfg, (list, tuple)) and cid < len(names_cfg):
                cname = names_cfg[cid]
            else:
                cname = str(cid)
            marker = f" (>>> 强化惩罚 {w.item():.1f}x <<<)" if cid in self.penalty_multipliers else ""
            LOGGER.info(f"  [{cid}] {cname:<14}: 损失权重 = {w.item():.2f}{marker}")
        LOGGER.info("=" * 60)

    def save_model(self):
        """保存 checkpoint 前临时摘除自定义损失与属性，确保导出的 best.pt/last.pt 100% 纯净可跨环境加载。"""
        polluted_attrs = (
            "criterion",
            "class_weights",
            "_penalty_multipliers",
            "_small_target_boost",
            "_focal_gamma",
            "init_criterion",
        )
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


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv11 类别敏感惩罚强化训练脚本")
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
    print("      YOLOv11 类别敏感惩罚强化训练 (Weighted Penalty Fine-tuning)")
    print("=" * 75)
    print(f"[*] 运行设备: {device} ({gpu_name})")
    print(f"[*] 工程根目录: {yolo_root}")

    # 1. 备份现有模型
    if current_best.exists():
        backup_weights(weights_dir, target_backup_name="best_backup_before_weighted_train.pt")
        init_weights = current_best
    else:
        init_weights = find_base_weights(yolo_root)

    print(f"[*] 训练初始底模: {init_weights}")

    # 2. 清理旧缓存
    clean_dataset_caches(dataset_dir)

    # 3. 统计并自愈数据集规模
    ds_info = resolve_and_verify_dataset(dataset_dir)
    print(f"[*] 训练集规模 (train.txt): {ds_info['train_count']} 张")
    print(f"[*] 验证集规模 (val.txt):   {ds_info['val_count']} 张")

    model = YOLO(str(init_weights))

    # 4. 启动加权训练
    print(f"[*] 启动加权训练 (epochs={epochs}, batch={batch_size}, imgsz={imgsz}, cls_penalty=3.0x)...")
    t0 = time.time()

    model.train(
        trainer=PenaltyDetectionTrainer,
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
        lr0=0.0015,          # 针对微调的适中学习率
        lrf=0.01,
        cos_lr=True,
        patience=12,
        box=8.5,             # 边框贴合
        dfl=1.8,             # 焦点分布损失
        hsv_v=0.3,           # 光照扰动
        close_mosaic=10,     # 最后 10 轮关闭拼接
        verbose=True
    )

    train_cost = time.time() - t0
    print("\n" + "=" * 75)
    print(f"[+] 加权惩罚训练完成！耗时: {train_cost:.1f} 秒 ({train_cost / 60:.1f} 分钟)")
    print(f"[+] 最新权重已生成: {current_best}")
    print("=" * 75 + "\n")

    # 5. 自动导出 ONNX
    if current_best.exists():
        try:
            export_onnx(current_best, imgsz=imgsz, dynamic=True, simplify=True, half=args.half)
        except Exception as exc:
            print(f"[-] 导出 ONNX 异常: {exc}")

        # 6. 验证集详细测评
        try:
            best_model = YOLO(str(current_best))
            val_metrics = best_model.val(data=str(data_yaml), imgsz=imgsz, split="val", verbose=False)
            print_val_metrics(val_metrics, best_model.names)
        except Exception as exc:
            print(f"[-] 评估异常: {exc}")


if __name__ == "__main__":
    main()
