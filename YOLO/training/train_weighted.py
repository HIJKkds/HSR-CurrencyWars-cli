# -*- coding: utf-8 -*-
"""A:/YOLO/training/train_weighted.py - 类别敏感惩罚加权训练脚本 (Weighted Penalty Training)。"""
from __future__ import annotations

import argparse
import sys; import time; import types; from pathlib import Path; from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import torch
from ultralytics import YOLO; from ultralytics.models.yolo.detect.train import DetectionTrainer; from ultralytics.utils import LOGGER; from ultralytics.utils.loss import make_anchors, v8DetectionLoss
from ultralytics.utils.torch_utils import unwrap_model

_YOLO_ROOT = Path(__file__).resolve().parents[1]
if str(_YOLO_ROOT) not in sys.path: sys.path.insert(0, str(_YOLO_ROOT))

from training.trainer_common import (
    DEFAULT_P2_MODEL_YAML,
    DEFAULT_SAFE_AUGMENT_HYPERPARAMS,
    LOCKED_GEOMETRY_HYPERPARAMS,
    add_common_train_args,
    backup_weights,
    compute_dataset_class_frequencies,
    finalize_training_run,
    find_base_weights,
    load_contract_and_guard,
    prepare_dataset_and_report,
    print_run_header,
    print_train_done,
    resolve_device,
    validate_train_hyperparams,
)

SMALL_TARGET_BASE_SIDE = 48.0
SMALL_TARGET_BASE_IMGSZ = 1280.0; SMALL_TARGET_AREA_RATIO = (SMALL_TARGET_BASE_SIDE / SMALL_TARGET_BASE_IMGSZ) ** 2; DEFAULT_SMALL_TARGET_BOOST = 1.12; DEFAULT_FOCAL_GAMMA = 0.5
DEFAULT_BIZ_CRITICALITY: dict[int, float] = {
    0: 1.60,  # btn_battle: 战斗推进关键按钮
    7: 1.15,  # slot_shop:  商店卡槽
    8: 1.25,  # slot_item:  小尺寸装备槽
}

def compute_small_target_area_threshold(img_area: float) -> float:
    """计算相对 1280x1280 基准下 48x48 等效小目标面积阈值。"""; return max(0.0, float(img_area)) * SMALL_TARGET_AREA_RATIO

def compute_long_tail_biz_weights(
    nc: int,
    class_freqs: Mapping[int, float] | Sequence[float] | None = None,
    biz_multipliers: Mapping[int, float] | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """按 w_c = normalize(freq_c^-0.5 * biz_c) 计算归一化类别损失权重向量。"""
    weights = torch.ones(nc, device=device, dtype=torch.float32); biz_map = DEFAULT_BIZ_CRITICALITY if biz_multipliers is None else biz_multipliers
    freq_vec = torch.ones(nc, device=device, dtype=torch.float32); has_nonzero_freq = False
    if isinstance(class_freqs, Mapping):
        for cid, freq in class_freqs.items():
            ci = int(cid)
            if 0 <= ci < nc and float(freq) > 0: freq_vec[ci] = float(freq); has_nonzero_freq = True
    elif class_freqs is not None:
        seq = list(class_freqs)
        for ci in range(min(nc, len(seq))):
            if float(seq[ci]) > 0: freq_vec[ci] = float(seq[ci]); has_nonzero_freq = True
    if has_nonzero_freq:
        pos_vals = [float(freq_vec[i].item()) for i in range(nc) if float(freq_vec[i].item()) > 0]; ref_freq = float(sum(pos_vals) / max(1, len(pos_vals)))
        for ci in range(nc):
            f_val = float(freq_vec[ci].item())
            if f_val <= 1.0 and isinstance(class_freqs, Mapping) and int(ci) in class_freqs and float(class_freqs[ci]) <= 0: f_val = ref_freq
            weights[ci] = (max(1.0, f_val) ** -0.5)
    for cid, mult in biz_map.items():
        ci = int(cid)
        if 0 <= ci < nc: weights[ci] = weights[ci] * float(mult)
    mean_w = weights.mean()
    if mean_w > 0: weights = weights / mean_w
    return weights

class CustomWeightedDetectionLoss(v8DetectionLoss):
    """支持长尾×业务关键度加权、稳定化 Quality Focal 调制与等效小目标局部加权的 YOLO 检测损失计算器"""

    def __init__(
        self,
        model: torch.nn.Module,
        penalty_multipliers: dict[int, float] | None = None,
        small_target_boost: float = DEFAULT_SMALL_TARGET_BOOST,
        focal_gamma: float = DEFAULT_FOCAL_GAMMA,
        tal_topk: int = 10,
        tal_topk2: int | None = None,
        class_weights: dict[int, float] | torch.Tensor | list[float] | tuple[float, ...] | None = None,
        class_freqs: Mapping[int, float] | Sequence[float] | None = None,
        biz_multipliers: Mapping[int, float] | None = None,
    ):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.small_target_boost = float(small_target_boost); self.focal_gamma = float(focal_gamma); nc = self.nc; weights = torch.ones(nc, device=self.device, dtype=torch.float32)
        src = penalty_multipliers if penalty_multipliers is not None else class_weights
        if src is None:
            weights = compute_long_tail_biz_weights(
                nc=nc, class_freqs=class_freqs, biz_multipliers=biz_multipliers, device=self.device)
            self.penalty_multipliers = {i: float(weights[i].item()) for i in range(nc)}
        else:
            if penalty_multipliers is not None or isinstance(src, dict):
                self.penalty_multipliers = {int(k): float(v) for k, v in src.items()}
                for cls_id, mult in self.penalty_multipliers.items():
                    if 0 <= cls_id < nc: weights[cls_id] = mult
            else:
                cw = torch.as_tensor(src, device=self.device, dtype=torch.float32).flatten(); n_copy = min(nc, int(cw.numel()))
                if n_copy > 0: weights[:n_copy] = cw[:n_copy]
                self.penalty_multipliers = {
                    i: float(weights[i].item()) for i in range(nc) if float(weights[i].item()) != 1.0}
            mean_w = weights.mean()
            if mean_w > 0: weights = weights / mean_w
        self.class_weights = weights.view(1, 1, -1).to(self.device)

    def get_assigned_targets_and_loss(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> tuple:
        """带类别真实加权与小目标等效面积增强的损失计算"""; loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        pred_distri = preds["boxes"].permute(0, 2, 1).contiguous(); pred_scores = preds["scores"].permute(0, 2, 1).contiguous()
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5); dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]; imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]]); gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0); pred_bboxes = self.bbox_decode(anchor_points, pred_distri); _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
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
            if self.class_weights.device != self.device: self.class_weights = self.class_weights.to(self.device)
            bce_loss = bce_loss * self.class_weights
        if self.focal_gamma > 0.0: pred_prob = pred_scores.sigmoid(); bce_loss = bce_loss * (target_scores.to(dtype) - pred_prob.detach()).abs().pow(self.focal_gamma)
        loss[1] = bce_loss.sum() / target_scores_sum
        if fg_mask.sum():
            target_w = (target_bboxes[..., 2] - target_bboxes[..., 0]).clamp(min=1.0); target_h = (target_bboxes[..., 3] - target_bboxes[..., 1]).clamp(min=1.0)
            box_area = target_w * target_h; img_area = float(imgsz[0] * imgsz[1])
            small_area_thresh = compute_small_target_area_threshold(img_area); is_small = (box_area < small_area_thresh) & fg_mask; bbox_target_scores = target_scores
            if is_small.any(): bbox_target_scores = target_scores.clone(); bbox_target_scores[is_small] = bbox_target_scores[is_small] * self.small_target_boost
            box_l, dfl_l = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes / stride_tensor,
                bbox_target_scores, target_scores_sum, fg_mask, imgsz, stride_tensor)
            loss[0], loss[2] = box_l, dfl_l
        else: loss[0] += pred_distri[..., :0].sum()
        loss[0] *= self.hyp.box; loss[1] *= self.hyp.cls; loss[2] *= self.hyp.dfl; return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            dict(zip(self.loss_names, loss.detach())),
        )

def _init_weighted_criterion(model: torch.nn.Module) -> CustomWeightedDetectionLoss:
    """为绑定模型初始化 CustomWeightedDetectionLoss，确保惰性重建时仍保留加权惩罚与超参。"""; return CustomWeightedDetectionLoss(
        model=model,
        penalty_multipliers=getattr(model, "_penalty_multipliers", None),
        small_target_boost=float(getattr(model, "_small_target_boost", DEFAULT_SMALL_TARGET_BOOST)),
        focal_gamma=float(getattr(model, "_focal_gamma", DEFAULT_FOCAL_GAMMA)),
        class_freqs=getattr(model, "_class_freqs", None),
        biz_multipliers=getattr(model, "_biz_multipliers", None),
    )

class PenaltyDetectionTrainer(DetectionTrainer):
    """支持长尾补偿×业务关键度类别加权与 CustomWeightedDetectionLoss 的自定义训练器。"""

    def __init__(self, overrides=None, _callbacks=None):
        super().__init__(overrides=overrides, _callbacks=_callbacks); self.penalty_multipliers: dict[int, float] | None = None
        self.biz_multipliers: dict[int, float] = dict(DEFAULT_BIZ_CRITICALITY); self.class_freqs: dict[int, int] | None = None
        self.small_target_boost = DEFAULT_SMALL_TARGET_BOOST; self.focal_gamma = DEFAULT_FOCAL_GAMMA

    def set_class_weights(self):
        """注入类别敏感惩罚矩阵（长尾补偿 × 业务关键度，或显式覆盖字典）并强制替换内部 criterion。"""; nc = int(self.data["nc"])
        explicit_penalties = getattr(self, "penalty_multipliers", None); biz_map = getattr(self, "biz_multipliers", None) or DEFAULT_BIZ_CRITICALITY; class_freqs = getattr(self, "class_freqs", None)
        if explicit_penalties is None:
            if class_freqs is None: class_freqs = compute_dataset_class_frequencies(self.data, nc=nc)
            weights = compute_long_tail_biz_weights(
                nc=nc, class_freqs=class_freqs, biz_multipliers=biz_map, device=self.device)
        else:
            weights = torch.ones(nc, device=self.device, dtype=torch.float32)
            for cls_id, mult in explicit_penalties.items():
                if int(cls_id) < nc: weights[int(cls_id)] = float(mult)
            if weights.mean() > 0: weights = weights / weights.mean()
        model = unwrap_model(self.model)
        if hasattr(model, "student_model"): model = model.student_model
        model.class_weights = weights; model._penalty_multipliers = dict(explicit_penalties) if explicit_penalties is not None else None
        model._class_freqs = dict(class_freqs) if isinstance(class_freqs, Mapping) else class_freqs; model._biz_multipliers = dict(biz_map)
        model._small_target_boost = float(getattr(self, "small_target_boost", DEFAULT_SMALL_TARGET_BOOST)); model._focal_gamma = float(getattr(self, "focal_gamma", DEFAULT_FOCAL_GAMMA))
        model.init_criterion = types.MethodType(_init_weighted_criterion, model); custom_criterion = model.init_criterion(); model.criterion = custom_criterion; self.criterion = custom_criterion
        LOGGER.info("=" * 60); LOGGER.info("[PenaltyDetectionTrainer] 已激活 CustomWeightedDetectionLoss (small_boost=%.2f, focal_gamma=%.2f):",
                    model._small_target_boost, model._focal_gamma)
        names_cfg = self.data.get("names", {})
        for cid, w in enumerate(weights):
            if isinstance(names_cfg, dict): cname = names_cfg.get(cid, names_cfg.get(str(cid), str(cid)))
            elif isinstance(names_cfg, (list, tuple)) and cid < len(names_cfg): cname = names_cfg[cid]
            else: cname = str(cid)
            freq_info = f" freq={class_freqs.get(cid, '-')}" if isinstance(class_freqs, Mapping) else ""; LOGGER.info(f"  [{cid:2d}] {cname:<18}: 损失权重 = {w.item():.3f}{freq_info}")
        LOGGER.info("=" * 60)

    def save_model(self):
        """保存 checkpoint 前临时摘除自定义损失与属性，确保导出的 best.pt/last.pt 100% 纯净可跨环境加载。"""; polluted_attrs = (
            "criterion", "class_weights", "_penalty_multipliers", "_class_freqs", "_biz_multipliers",
            "_small_target_boost", "_focal_gamma", "init_criterion",
        )
        saved_state = []
        targets = [unwrap_model(self.model)]
        if getattr(self, "ema", None) is not None and getattr(self.ema, "ema", None) is not None: targets.append(unwrap_model(self.ema.ema))
        for obj in targets:
            rec = {}
            for attr in polluted_attrs:
                if attr in obj.__dict__: rec[attr] = obj.__dict__.pop(attr)
            saved_state.append((obj, rec))
        try: super().save_model()
        finally:
            for obj, rec in saved_state:
                for attr, val in rec.items(): obj.__dict__[attr] = val

def build_weighted_train_kwargs(
    *,
    data_yaml: Path,
    epochs: int,
    batch_size: int,
    imgsz: int,
    device: Union[int, str],
    runs_dir: Path,
    name: str,
    rect: bool = True,
    lr0: float = 0.0008,
    workers: int = 2,
    cache: Union[bool, str] = False,
) -> Dict[str, Any]:
    """构建并锁定几何/数据增强超参，确保 fliplr/flipud/degrees 恒为 0.0。"""
    kwargs: Dict[str, Any] = {
        "trainer": PenaltyDetectionTrainer, "data": str(data_yaml), "epochs": int(epochs),
        "batch": int(batch_size), "imgsz": int(imgsz), "rect": bool(rect), "device": device,
        "workers": int(workers), "project": str(runs_dir), "name": str(name), "exist_ok": True,
        "pretrained": True, "optimizer": "AdamW", "lr0": float(lr0), "lrf": 0.01,
        "weight_decay": 0.001, "cos_lr": True, "patience": 30, "box": 7.5, "cls": 0.6,
        "dfl": 1.5, "cache": cache, "verbose": True,
    }
    kwargs.update(DEFAULT_SAFE_AUGMENT_HYPERPARAMS)
    kwargs.update(LOCKED_GEOMETRY_HYPERPARAMS); validate_train_hyperparams(kwargs); return kwargs

def load_training_model(
    *,
    yolo_root: Path,
    init_weights: Union[str, Path],
    p2: bool = False,
    resume_best: bool = False,
) -> YOLO:
    """按是否启用 --p2 构造 YOLO11s-P2 (15类) 或加载基准模型。"""
    if not p2: return YOLO(str(init_weights))
    p2_yaml = yolo_root / DEFAULT_P2_MODEL_YAML
    if not p2_yaml.is_file(): raise FileNotFoundError(f"P2 结构配置文件不存在: {p2_yaml}")
    if resume_best and Path(init_weights).is_file():
        # 若从已训 P2 checkpoint 续训直接加载
        candidate = YOLO(str(init_weights))
        strides = getattr(candidate.model, "stride", None)
        if strides is not None and len(strides) == 4: return candidate
    model = YOLO(str(p2_yaml))
    if init_weights and str(init_weights).strip():
        try: model = model.load(str(init_weights)); print(f"[*] P2 模型已迁移骨干预训练权重: {init_weights}")
        except Exception as exc: print(f"[!] P2 模型迁移预训练权重部分跳过 ({exc})，使用随机初始化头继续。")
    return model

def run_weighted_training(
    *,
    epochs: int = 100,
    batch_size: int = 8,
    imgsz: int = 1280,
    name: str = "v15_p2_candidate",
    half: bool = False,
    base_model: str = "",
    resume_best: bool = False,
    data_yaml: Optional[Union[str, Path]] = None,
    p2: bool = False,
    rect: bool = True,
    export_shape: Union[int, str, Tuple[int, int]] = (736, 1280),
    dynamic: bool = False,
    promote_to_prod: bool = False,
    lr0: float = 0.0008,
    workers: int = 2,
    cache: Union[bool, str] = False,
) -> None:
    yolo_root = _YOLO_ROOT
    # 训练前硬断言 15 类真值契约（共享 contract 模块为唯一真值闸门）+ 生产目录唯一闸门
    resolved_yaml = load_contract_and_guard(data_yaml, name, promote_to_prod)
    runs_dir = yolo_root / "runs"; weights_dir = runs_dir / name / "weights"; current_best = weights_dir / "best.pt"; device, gpu_name = resolve_device()
    print_run_header(f"      YOLOv11 15类加权惩罚强化训练 (name={name}, p2={p2}, rect={rect})",
                     device, gpu_name, resolved_yaml)

    if resume_best and current_best.exists():
        backup_weights(weights_dir, target_backup_name="best_backup_before_weighted_train.pt"); init_weights: Union[str, Path] = current_best
    elif base_model: cand = yolo_root / base_model; init_weights = cand if cand.exists() else base_model
    else: init_weights = find_base_weights(yolo_root)
    prepare_dataset_and_report(resolved_yaml, init_weights)

    model = load_training_model(yolo_root=yolo_root, init_weights=init_weights, p2=p2, resume_best=resume_best)
    train_kwargs = build_weighted_train_kwargs(
        data_yaml=resolved_yaml, epochs=epochs, batch_size=batch_size, imgsz=imgsz, device=device,
        runs_dir=runs_dir, name=name, rect=rect, lr0=lr0, workers=workers, cache=cache)
    print(f"[*] 启动加权训练 (epochs={epochs}, batch={batch_size}, imgsz={imgsz}, p2={p2}, rect={rect})...")
    t0 = time.time(); model.train(**train_kwargs); print_train_done("加权惩罚训练完成", time.time() - t0, current_best); finalize_training_run(
        current_best, resolved_yaml, imgsz, export_shape=export_shape, half=half, dynamic=dynamic,
        promote_to_prod=promote_to_prod, runs_dir=runs_dir)

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLOv11 15类 类别敏感惩罚强化训练脚本"); add_common_train_args(parser, epochs_default=100, epochs_help="训练轮数 (默认: 100)",
                          name_default="v15_p2_candidate")
    parser.add_argument("--resume-best", action="store_true", help="从本次实验目录 best.pt 续训")
    parser.add_argument("--no-resume-best", action="store_true", help="强制从底模开始"); parser.add_argument("--lr0", type=float, default=0.0008, help="初始学习率 (默认 0.0008)")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader 线程数"); parser.add_argument("--cache", type=str, default="", help="数据缓存方式 (ram / disk / 空)"); return parser

def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv); run_weighted_training(
        epochs=args.pos_epochs if args.pos_epochs is not None else args.epochs,
        batch_size=args.pos_batch if args.pos_batch is not None else args.batch,
        imgsz=args.imgsz, name=args.name, half=args.half, base_model=args.model,
        resume_best=bool(args.resume_best and not args.no_resume_best),
        data_yaml=args.data if args.data else None, p2=args.p2, rect=args.rect,
        export_shape=args.export_shape, dynamic=args.dynamic,
        promote_to_prod=args.promote_to_prod, lr0=args.lr0, workers=args.workers,
        cache=args.cache if args.cache else False)

if __name__ == "__main__":
    main()
