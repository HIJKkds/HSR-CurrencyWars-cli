# -*- coding: utf-8 -*-
"""
train_weighted.py - YOLOv11 类别敏感惩罚加权训练脚本（合并版 / 单一参数化入口）

本文件由 cloud_package 内历史上 4 份近乎相同的训练拷贝合并而成，通过 --preset 一键还原
任一历史版本的全部配置（数据集路径 / 模型规模 / 类别权重 / epochs / batch / imgsz / 输出目录），
并可用 CLI 参数逐项覆盖；不再需要保留多份拷贝。

预置方案 (--preset)：
  n10        原 cloud_package/train_weighted.py
             yolo11n, 50e / b16 / 960, 惩罚 0=3.0 7=1.5 8=2.0, focal 1.5, 自动续训 best.pt
  s15        原 cloud_package_yolo11s_15cls/train_weighted.py
             yolo11s, 80e / b16 / 960, 惩罚 0=3.0 7=1.5 8=2.0, focal 1.5, patience 25
  s15-hires  原 cloud_package_yolo11s_15cls_v2 / _v3/train_weighted.py
             yolo11s, 100e / b8 / 1280, AdamW lr0=0.001, 惩罚 0=2.0 7=1.2 8=1.5, focal 0.5,
             cls=0.8, fliplr=0 关闭镜像, mosaic=0.4, close_mosaic=20（v3 的 --cache 已并入 --cache）
  auto       按 data.yaml 的 nc 自动选择（nc<=10 -> n10，否则 s15-hires）【默认】

用法：
    python train_weighted.py                          # auto 预置 + 该预置默认轮次
    python train_weighted.py 30                       # 兼容旧用法：位置参数 epochs
    python train_weighted.py 30 16                    # 兼容旧用法：epochs batch
    python train_weighted.py --preset s15 --epochs 120
    python train_weighted.py --preset s15-hires --cache ram --name my_model
    python train_weighted.py --preset n10 --penalty "0=3.5,7=1.8,8=2.2" --focal-gamma 1.5
    python train_weighted.py --preset s15-hires --model yolo11m.pt --imgsz 1536 --batch 4
    python train_weighted.py --dry-run                # 仅打印解析后的完整配置

类别索引（0~9 与项目既有体系 100% 兼容，10~14 为新增 5 类）：
    0: btn_battle   1: btn_refresh   2: btn_buy_exp   3: num_gold      4: num_pop
    5: slot_front   6: slot_bench    7: slot_shop     8: slot_item     9: drop_mineral
   10: num_hp      11: num_stage   12: slot_partner 13: btn_auto_battle 14: slot_special_shop
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import types
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import make_anchors, v8DetectionLoss
from ultralytics.utils.torch_utils import unwrap_model

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PRESET = "auto"

PRESET_ALIASES = {
    "auto": "auto",
    "n10": "n10",
    "legacy": "n10",
    "cloud_package": "n10",
    "s15": "s15",
    "15cls": "s15",
    "s15-hires": "s15-hires",
    "hires": "s15-hires",
    "v2": "s15-hires",
    "v3": "s15-hires",
    "15cls-v2": "s15-hires",
    "15cls-v3": "s15-hires",
}

USAGE_EPILOG = """
常用示例：
  python train_weighted.py 30                          # 兼容旧脚本：30 轮，其余取 auto 预置默认
  python train_weighted.py --preset n10                # 原 cloud_package 配置（yolo11n / 10 类 / 960）
  python train_weighted.py --preset s15 --epochs 100   # 原 15cls 配置（yolo11s / 960 / 惩罚 3.0-1.5-2.0）
  python train_weighted.py --preset s15-hires --cache ram   # v2/v3 高分辨率配置 + RAM 缓存
  python train_weighted.py --dry-run                   # 只解析并打印最终配置，不训练
"""


# ---------------------------------------------------------
# 1. 预置方案（完整覆盖原各版本差异参数）
# ---------------------------------------------------------
@dataclass(frozen=True)
class TrainPreset:
    """一份完整、可直接复现历史版本的训练配置。"""

    key: str
    title: str
    model: str
    epochs: int
    batch: int
    imgsz: int
    workers: int
    optimizer: str
    lr0: float
    lrf: float
    patience: int
    box: float
    cls: float
    dfl: float
    hsv_s: float
    hsv_v: float
    mosaic: float
    close_mosaic: int
    fliplr: float
    erasing: float
    focal_gamma: float
    small_target_boost: float
    penalty: Mapping[int, float]
    resume_best: bool = False
    cache: str = ""
    dynamic_onnx: bool = True


PRESETS: dict[str, TrainPreset] = {
    "n10": TrainPreset(
        key="n10",
        title="原 cloud_package 版（YOLO11n / 10 类 / 960）",
        model="yolo11n.pt",
        epochs=50,
        batch=16,
        imgsz=960,
        workers=4,
        optimizer="auto",
        lr0=0.002,
        lrf=0.01,
        patience=18,
        box=8.5,
        cls=0.5,
        dfl=1.8,
        hsv_s=0.7,
        hsv_v=0.35,
        mosaic=1.0,
        close_mosaic=15,
        fliplr=0.5,
        erasing=0.4,
        focal_gamma=1.5,
        small_target_boost=1.3,
        penalty={0: 3.0, 7: 1.5, 8: 2.0},
        resume_best=True,
    ),
    "s15": TrainPreset(
        key="s15",
        title="原 cloud_package_yolo11s_15cls 版（YOLO11s / 15 类 / 960）",
        model="yolo11s.pt",
        epochs=80,
        batch=16,
        imgsz=960,
        workers=4,
        optimizer="auto",
        lr0=0.002,
        lrf=0.01,
        patience=25,
        box=8.5,
        cls=0.5,
        dfl=1.8,
        hsv_s=0.7,
        hsv_v=0.35,
        mosaic=1.0,
        close_mosaic=15,
        fliplr=0.5,
        erasing=0.4,
        focal_gamma=1.5,
        small_target_boost=1.3,
        penalty={0: 3.0, 7: 1.5, 8: 2.0},
        resume_best=False,
    ),
    "s15-hires": TrainPreset(
        key="s15-hires",
        title="原 cloud_package_yolo11s_15cls_v2 / _v3 版（YOLO11s / 15 类 / 1280）",
        model="yolo11s.pt",
        epochs=100,
        batch=8,
        imgsz=1280,
        workers=4,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        patience=30,
        box=8.5,
        cls=0.8,
        dfl=1.8,
        hsv_s=0.4,
        hsv_v=0.2,
        mosaic=0.4,
        close_mosaic=20,
        fliplr=0.0,
        erasing=0.0,
        focal_gamma=0.5,
        small_target_boost=1.3,
        penalty={0: 2.0, 7: 1.2, 8: 1.5},
        resume_best=False,
    ),
}


def normalize_preset_name(name: str) -> str:
    """把用户输入（含历史副本别名）归一化为 PRESETS 的键。"""
    key = (name or DEFAULT_PRESET).strip().lower()
    if key in PRESET_ALIASES:
        return PRESET_ALIASES[key]
    valid = ", ".join(["auto", *PRESETS])
    raise SystemExit(f"[!] 未知 --preset {name!r}，可选值: {valid}")


def print_presets() -> None:
    """打印全部预置方案摘要。"""
    print("=" * 96)
    print("可用预置方案 (--preset)：")
    print("=" * 96)
    for key, p in PRESETS.items():
        print(f"[{key}]")
        print(f"    说明      : {p.title}")
        print(f"    模型/规模 : {p.model}  epochs={p.epochs} batch={p.batch} imgsz={p.imgsz}")
        print(f"    类别惩罚  : {format_penalty(p.penalty)}  focal_gamma={p.focal_gamma} small_boost={p.small_target_boost}")
        print(f"    优化调度  : optimizer={p.optimizer} lr0={p.lr0} lrf={p.lrf} patience={p.patience}")
        print(f"    增强      : mosaic={p.mosaic} close_mosaic={p.close_mosaic} fliplr={p.fliplr} "
              f"erasing={p.erasing} hsv_s={p.hsv_s} hsv_v={p.hsv_v}")
        print(f"    续训/输出 : resume_best={p.resume_best} cache={p.cache or 'off'}")
    print("[auto] 按 data.yaml 的 nc 自动选择：nc<=10 -> n10，否则 s15-hires")
    print("=" * 96)


# ---------------------------------------------------------
# 2. 小工具：数据集/惩罚参数解析
# ---------------------------------------------------------
def parse_penalty_spec(spec: str) -> dict[int, float]:
    """解析 "0=3.0,7=1.5,8=2.0" 形式的类别惩罚倍率；空串/none 表示不额外加权。"""
    text = (spec or "").strip()
    if text.lower() in {"", "none", "off", "no"}:
        return {}
    result: dict[int, float] = {}
    for chunk in text.replace(";", ",").split(","):
        item = chunk.strip()
        if not item:
            continue
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"惩罚倍率格式错误: {item!r}（应为 cls_id=multiplier）")
        key, value = item.split("=", 1)
        try:
            cls_id = int(key.strip())
            mult = float(value.strip())
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"惩罚倍率格式错误: {item!r}") from exc
        if cls_id < 0:
            raise argparse.ArgumentTypeError(f"类别索引不能为负: {item!r}")
        if mult <= 0:
            raise argparse.ArgumentTypeError(f"惩罚倍率必须 > 0: {item!r}")
        result[cls_id] = mult
    return result


def format_penalty(mapping: Mapping[int, float]) -> str:
    """把惩罚字典格式化为可回读的字符串。"""
    if not mapping:
        return "none"
    return ",".join(f"{k}={v:g}" for k, v in sorted(mapping.items()))


def resolve_data_yaml(args: argparse.Namespace) -> Path:
    """解析数据集 data.yaml 路径（相对路径按脚本目录解析）。"""
    if getattr(args, "data", None):
        candidate = Path(args.data).expanduser()
        if not candidate.is_absolute():
            candidate = (BASE_DIR / candidate).resolve()
        return candidate
    return (BASE_DIR / "my_dataset" / "data.yaml").resolve()


def read_dataset_nc(data_yaml: Path) -> Optional[int]:
    """读取 data.yaml 中的类别数；无法解析时返回 None。"""
    if not data_yaml.is_file():
        return None
    try:
        cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    except Exception:
        return None
    nc = cfg.get("nc")
    if nc is None:
        names = cfg.get("names")
        if isinstance(names, (Mapping, list, tuple)):
            nc = len(names)
    try:
        return int(nc) if nc is not None else None
    except (TypeError, ValueError):
        return None


def parse_onnx_shape(spec: str) -> Any:
    """解析 ONNX 导出尺寸："1280x736" 或 "1280" 或 ""。"""
    text = (spec or "").strip().lower().replace("*", "x")
    if not text:
        return None
    if "x" not in text:
        return int(text)
    w_str, h_str = text.split("x", 1)
    width, height = int(w_str), int(h_str)
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError(f"图像尺寸非法: {spec!r}")
    return (height, width)


# ---------------------------------------------------------
# 3. 自定义带权重检测损失与训练器
# ---------------------------------------------------------
class CustomWeightedDetectionLoss(v8DetectionLoss):
    """支持真实类别惩罚倍率、Quality Focal 调制与小目标局部加权的 YOLO 检测损失计算器。"""

    def __init__(
        self,
        model: torch.nn.Module,
        penalty_multipliers: Optional[Mapping[int, float]] = None,
        small_target_boost: float = 1.3,
        focal_gamma: float = 1.5,
        tal_topk: int = 10,
        tal_topk2: Optional[int] = None,
    ):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.penalty_multipliers = {int(k): float(v) for k, v in (penalty_multipliers or {}).items()}
        self.small_target_boost = float(small_target_boost)
        self.focal_gamma = float(focal_gamma)

        nc = self.nc
        weights = torch.ones(nc, device=self.device, dtype=torch.float32)
        for cls_id, mult in self.penalty_multipliers.items():
            if 0 <= cls_id < nc:
                weights[cls_id] = float(mult)
        if weights.mean() > 0:
            weights = weights / weights.mean()
        self.class_weights = weights.view(1, 1, -1)

    def get_assigned_targets_and_loss(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> tuple:
        """带类别真实加权与小目标局部增强的损失计算。"""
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
            if self.class_weights.device != self.device:
                self.class_weights = self.class_weights.to(self.device)
            bce_loss = bce_loss * self.class_weights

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
    return CustomWeightedDetectionLoss(
        model=model,
        penalty_multipliers=getattr(model, "_penalty_multipliers", None),
        small_target_boost=float(getattr(model, "_small_target_boost", 1.3)),
        focal_gamma=float(getattr(model, "_focal_gamma", 1.5)),
    )


class PenaltyDetectionTrainer(DetectionTrainer):
    """类别敏感惩罚训练器；惩罚矩阵/小目标增强/focal 强度由子类类属性注入。"""

    PENALTY_MULTIPLIERS: Mapping[int, float] = {0: 3.0, 7: 1.5, 8: 2.0}
    SMALL_TARGET_BOOST: float = 1.3
    FOCAL_GAMMA: float = 1.5
    POLLUTED_ATTRS: tuple[str, ...] = (
        "criterion",
        "class_weights",
        "_penalty_multipliers",
        "_small_target_boost",
        "_focal_gamma",
        "init_criterion",
    )

    def __init__(self, overrides=None, _callbacks=None):
        # 必须在 super().__init__() 之前就绪：基类构造内部会调用 set_class_weights()
        self.penalty_multipliers = {int(k): float(v) for k, v in type(self).PENALTY_MULTIPLIERS.items()}
        self.small_target_boost = float(type(self).SMALL_TARGET_BOOST)
        self.focal_gamma = float(type(self).FOCAL_GAMMA)
        super().__init__(overrides=overrides, _callbacks=_callbacks)

    def set_class_weights(self):
        """注入关键业务类别的惩罚矩阵并替换内部 criterion 为 CustomWeightedDetectionLoss。"""
        nc = int(self.data["nc"])
        weights = torch.ones(nc, device=self.device, dtype=torch.float32)
        for cls_id, mult in self.penalty_multipliers.items():
            if int(cls_id) < nc:
                weights[int(cls_id)] = float(mult)
        if weights.mean() > 0:
            weights = weights / weights.mean()

        model = unwrap_model(self.model)
        if hasattr(model, "student_model"):
            model = model.student_model

        model.class_weights = weights
        model._penalty_multipliers = dict(self.penalty_multipliers)
        model._small_target_boost = float(self.small_target_boost)
        model._focal_gamma = float(self.focal_gamma)
        model.init_criterion = types.MethodType(_init_weighted_criterion, model)
        custom_criterion = model.init_criterion()
        model.criterion = custom_criterion
        self.criterion = custom_criterion

        LOGGER.info("=" * 60)
        LOGGER.info(
            "[PenaltyDetectionTrainer] 已激活 CustomWeightedDetectionLoss "
            "(small_boost=%.2f, focal_gamma=%.2f):",
            self.small_target_boost,
            self.focal_gamma,
        )
        names_cfg = self.data.get("names", {})
        for cid, weight in enumerate(weights):
            if isinstance(names_cfg, dict):
                cname = names_cfg.get(cid, names_cfg.get(str(cid), str(cid)))
            elif isinstance(names_cfg, (list, tuple)) and cid < len(names_cfg):
                cname = names_cfg[cid]
            else:
                cname = str(cid)
            marker = f" (>>> 强化惩罚 {weight.item():.1f}x <<<)" if cid in self.penalty_multipliers else ""
            LOGGER.info(f"  [{cid:2d}] {cname:<18}: 损失权重 = {weight.item():.2f}{marker}")
        LOGGER.info("=" * 60)

    def save_model(self):
        """落盘前临时摘除自定义损失与属性，确保 best.pt / last.pt 纯净可跨环境加载。"""
        saved_state = []
        targets = [unwrap_model(self.model)]
        if getattr(self, "ema", None) is not None and getattr(self.ema, "ema", None) is not None:
            targets.append(unwrap_model(self.ema.ema))
        for obj in targets:
            record = {}
            for attr in type(self).POLLUTED_ATTRS:
                if attr in obj.__dict__:
                    record[attr] = obj.__dict__.pop(attr)
            saved_state.append((obj, record))
        try:
            super().save_model()
        finally:
            for obj, record in saved_state:
                for attr, value in record.items():
                    obj.__dict__[attr] = value


def build_trainer_class(preset: TrainPreset) -> type[PenaltyDetectionTrainer]:
    """按预置方案绑定惩罚矩阵与 focal/小目标强度，生成一次性训练器子类。"""
    suffix = preset.key.replace("-", "_")
    return type(
        f"WeightedTrainer_{suffix}",
        (PenaltyDetectionTrainer,),
        {
            "PENALTY_MULTIPLIERS": dict(preset.penalty),
            "SMALL_TARGET_BOOST": float(preset.small_target_boost),
            "FOCAL_GAMMA": float(preset.focal_gamma),
        },
    )


# ---------------------------------------------------------
# 4. 数据集与权重预处理
# ---------------------------------------------------------
def backup_weights(weights_dir: Path) -> Optional[Path]:
    """把现有 best.pt 备份到 backups/，返回备份路径。"""
    current_best = weights_dir / "best.pt"
    if not current_best.exists():
        return None
    backups_dir = weights_dir / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    hist_backup = backups_dir / f"best_backup_{timestamp}.pt"
    shutil.copy2(str(current_best), str(hist_backup))
    return hist_backup


def clean_dataset_caches(dataset_dir: Path) -> int:
    """清理数据集目录下的旧 *.cache，返回清理数量。"""
    removed = 0
    for cache_file in dataset_dir.rglob("*.cache"):
        try:
            cache_file.unlink()
            removed += 1
            print(f"[*] 已清理旧缓存: {cache_file.name}")
        except Exception:
            pass
    return removed


def repair_split_lists(dataset_dir: Path) -> dict[str, int]:
    """跨平台修复 train.txt / val.txt 中的路径（Colab Linux 解析 Windows 反斜杠）。"""
    images_dir = dataset_dir / "images"
    split_counts = {"train": 0, "val": 0}
    for split_key, split_txt_name in (("train", "train.txt"), ("val", "val.txt")):
        st_file = dataset_dir / split_txt_name
        if not st_file.exists():
            print(f"[Warning] 数据集索引文件不存在: {st_file}")
            continue
        raw_lines = [line.strip() for line in st_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        repaired_lines = []
        needs_fix = False
        missing_count = 0
        for line in raw_lines:
            path = Path(line)
            if path.exists():
                repaired_lines.append(str(path.resolve()))
            else:
                filename = line.replace("\\", "/").rsplit("/", 1)[-1]
                fallback = images_dir / filename
                if fallback.exists():
                    repaired_lines.append(str(fallback.resolve()))
                    needs_fix = True
                else:
                    missing_count += 1
        if needs_fix and missing_count == 0 and len(repaired_lines) == len(raw_lines):
            st_file.write_text("\n".join(repaired_lines) + "\n", encoding="utf-8")
            print(f"[*] 已针对当前系统自愈重写 {split_txt_name}: {len(repaired_lines)} 条有效路径")
        elif missing_count > 0:
            print(f"[Warning] {split_txt_name} 存在 {missing_count} 条磁盘缺失样本，跳过重写。")
        split_counts[split_key] = len(repaired_lines)
    return split_counts


def fix_data_yaml_path(data_yaml: Path, dataset_dir: Path) -> None:
    """把 data.yaml 的 path 字段改写为当前平台绝对路径。"""
    try:
        cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        print(f"[Warning] data.yaml 解析失败，跳过 path 修复: {exc}")
        return
    cfg["path"] = str(dataset_dir.resolve())
    data_yaml.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")


def resolve_init_weights(preset: TrainPreset, weights_dir: Path, backed_up: bool) -> Any:
    """决定初始底模：显式续训优先，否则使用预置/本地预训练权重。"""
    current_best = weights_dir / "best.pt"
    if preset.resume_best and current_best.exists() and backed_up:
        return str(current_best)
    local_model = BASE_DIR / preset.model
    return str(local_model) if local_model.exists() else preset.model


# ---------------------------------------------------------
# 5. 训练超参构建
# ---------------------------------------------------------
def build_train_kwargs(
    preset: TrainPreset,
    trainer_cls: type[PenaltyDetectionTrainer],
    data_yaml: Path,
    device: Any,
    project: Path,
    name: str,
    seed: int,
    rect: bool,
) -> dict[str, Any]:
    """把预置方案展开为 ultralytics model.train() 的完整参数表。"""
    kwargs: dict[str, Any] = {
        "trainer": trainer_cls,
        "data": str(data_yaml),
        "epochs": int(preset.epochs),
        "batch": int(preset.batch),
        "imgsz": int(preset.imgsz),
        "device": device,
        "workers": int(preset.workers),
        "project": str(project),
        "name": name,
        "exist_ok": True,
        "pretrained": True,
        "lr0": float(preset.lr0),
        "lrf": float(preset.lrf),
        "cos_lr": True,
        "patience": int(preset.patience),
        "box": float(preset.box),
        "cls": float(preset.cls),
        "dfl": float(preset.dfl),
        "hsv_s": float(preset.hsv_s),
        "hsv_v": float(preset.hsv_v),
        "mosaic": float(preset.mosaic),
        "close_mosaic": int(preset.close_mosaic),
        "fliplr": float(preset.fliplr),
        "erasing": float(preset.erasing),
        "rect": bool(rect),
        "seed": int(seed),
        "cache": preset.cache if preset.cache else False,
        "verbose": True,
    }
    if preset.optimizer and preset.optimizer.lower() != "auto":
        kwargs["optimizer"] = preset.optimizer
    return kwargs


def validate_train_kwargs(kwargs: Mapping[str, Any]) -> None:
    """训练前的硬性参数校验，避免静默跑空。"""
    if int(kwargs["epochs"]) <= 0:
        raise ValueError(f"epochs 必须 > 0，当前 {kwargs['epochs']}")
    if int(kwargs["batch"]) <= 0:
        raise ValueError(f"batch 必须 > 0，当前 {kwargs['batch']}")
    if int(kwargs["imgsz"]) < 64:
        raise ValueError(f"imgsz 过小，当前 {kwargs['imgsz']}")
    if int(kwargs["imgsz"]) % 32 != 0:
        print(f"[Warning] imgsz={kwargs['imgsz']} 不是 32 的倍数，ultralytics 会自动取整。")


# ---------------------------------------------------------
# 6. 导出与评估
# ---------------------------------------------------------
def export_onnx(current_best: Path, preset: TrainPreset, half: bool, onnx_shape: Any) -> Optional[str]:
    """导出 ONNX（默认动态轴，可用 --static-onnx/--onnx-shape 改为静态尺寸）。"""
    export_imgsz = onnx_shape if onnx_shape is not None else int(preset.imgsz)
    dynamic = bool(preset.dynamic_onnx)
    print(f"[*] 正在导出最优权重为 ONNX (imgsz={export_imgsz}, dynamic={dynamic}, simplify=True)...")
    try:
        model = YOLO(str(current_best))
        onnx_path = model.export(
            format="onnx",
            imgsz=export_imgsz,
            dynamic=dynamic,
            simplify=True,
            half=bool(half),
        )
        print(f"[+] 成功导出端侧模型: {onnx_path}")
        return str(onnx_path)
    except Exception as exc:
        print(f"[-] 导出 ONNX 异常: {exc}")
        return None


def evaluate_best(current_best: Path, data_yaml: Path, imgsz: int) -> Optional[dict[str, Any]]:
    """在验证集上评估 best.pt 并打印整体/各类别指标。"""
    print("\n[*] 正在运行验证集对比评测...")
    try:
        model = YOLO(str(current_best))
        metrics = model.val(data=str(data_yaml), imgsz=imgsz, split="val", verbose=False)
    except Exception as exc:
        print(f"[-] 评估异常: {exc}")
        return None
    print("【整体评估指标】")
    print(f"  - Precision (精准率): {metrics.box.mp:.4f}")
    print(f"  - Recall (召回率):    {metrics.box.mr:.4f}")
    print(f"  - mAP@0.5:            {metrics.box.map50:.4f}")
    print(f"  - mAP@0.5:0.95:       {metrics.box.map:.4f}")
    print("\n【各类别详细指标】")
    names = model.names
    for i, cid in enumerate(metrics.box.ap_class_index):
        cname = names[cid] if isinstance(names, (list, tuple)) else names.get(cid, str(cid))
        print(
            f"  [{cid:2d}] {cname:<18}: P={metrics.box.p[i]:.4f}, R={metrics.box.r[i]:.4f}, "
            f"mAP50={metrics.box.ap50[i]:.4f}"
        )
    return {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
    }


# ---------------------------------------------------------
# 7. CLI
# ---------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    """构建统一命令行解析器：预置方案 + 逐项覆盖。"""
    parser = argparse.ArgumentParser(
        prog="train_weighted.py",
        description="YOLOv11 类别敏感惩罚加权训练（合并版单一入口：--preset 覆盖原多份拷贝的配置）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=USAGE_EPILOG,
    )
    parser.add_argument("pos_epochs", nargs="?", type=int, default=None, help="训练轮数（位置参数，兼容旧用法）")
    parser.add_argument("pos_batch", nargs="?", type=int, default=None, help="批次大小（位置参数，兼容旧用法）")

    basic = parser.add_argument_group("预置与数据")
    basic.add_argument("--preset", default=DEFAULT_PRESET, metavar="NAME",
                       help="预置方案: auto|n10|s15|s15-hires（默认 auto：按 data.yaml 的 nc 选择）")
    basic.add_argument("--data", default=None, metavar="PATH",
                       help="数据集 data.yaml 路径（默认 <脚本目录>/my_dataset/data.yaml）")
    basic.add_argument("--model", default=None, metavar="WEIGHTS",
                       help="基础预训练权重（默认取预置方案，如 yolo11n.pt / yolo11s.pt）")
    basic.add_argument("--name", default=None, help="实验输出名称（默认 my_model）")
    basic.add_argument("--project", default=None, help="实验输出根目录（默认 <脚本目录>/runs）")

    train = parser.add_argument_group("训练规模")
    train.add_argument("--epochs", type=int, default=None, help="训练轮数（覆盖预置默认）")
    train.add_argument("--batch", type=int, default=None, help="批次大小（覆盖预置默认）")
    train.add_argument("--imgsz", type=int, default=None, help="输入图像尺寸（覆盖预置默认）")
    train.add_argument("--workers", type=int, default=None, help="DataLoader 线程数")
    train.add_argument("--device", default=None, help="训练设备（默认有 CUDA 用 0，否则 cpu）")
    train.add_argument("--seed", type=int, default=0, help="随机种子（默认 0）")

    loss = parser.add_argument_group("类别惩罚 / 损失")
    loss.add_argument("--penalty", default=None, metavar="SPEC",
                      help="类别惩罚倍率，如 \"0=3.0,7=1.5,8=2.0\"；none 表示不额外加权")
    loss.add_argument("--focal-gamma", dest="focal_gamma", type=float, default=None,
                      help="Quality Focal 调制指数（默认取预置：1.5 / 0.5）")
    loss.add_argument("--small-target-boost", dest="small_target_boost", type=float, default=None,
                      help="小目标局部损失增强系数（默认 1.3）")

    opt = parser.add_argument_group("优化器与超参")
    opt.add_argument("--optimizer", default=None, help="优化器（auto / SGD / AdamW ...）")
    opt.add_argument("--lr0", type=float, default=None, help="初始学习率")
    opt.add_argument("--lrf", type=float, default=None, help="最终学习率系数")
    opt.add_argument("--patience", type=int, default=None, help="早停耐心轮数")
    opt.add_argument("--box", type=float, default=None, help="边框回归损失增益")
    opt.add_argument("--cls", type=float, default=None, help="分类损失增益")
    opt.add_argument("--dfl", type=float, default=None, help="DFL 损失增益")

    aug = parser.add_argument_group("数据增强")
    aug.add_argument("--mosaic", type=float, default=None, help="Mosaic 拼接概率")
    aug.add_argument("--close-mosaic", dest="close_mosaic", type=int, default=None,
                     help="最后 N 轮关闭 Mosaic")
    aug.add_argument("--fliplr", type=float, default=None, help="水平镜像概率（UI 场景建议 0）")
    aug.add_argument("--erasing", type=float, default=None, help="随机擦除概率")
    aug.add_argument("--hsv-s", dest="hsv_s", type=float, default=None, help="饱和度扰动幅度")
    aug.add_argument("--hsv-v", dest="hsv_v", type=float, default=None, help="亮度扰动幅度")
    aug.add_argument("--rect", dest="rect", action="store_true", default=None, help="启用矩形 letterbox 训练")
    aug.add_argument("--no-rect", dest="rect", action="store_false", help="关闭矩形训练（默认）")

    run = parser.add_argument_group("续训 / 导出 / 校验")
    run.add_argument("--resume-best", dest="resume_best", action="store_true", default=None,
                     help="从 <project>/<name>/weights/best.pt 继续增量微调（先自动备份）")
    run.add_argument("--no-resume-best", dest="resume_best", action="store_false",
                     help="强制从底模开始训练")
    run.add_argument("--cache", default=None, metavar="MODE",
                     help="数据缓存方式（ram / disk / 空=关闭），等价原 v3 的 --cache")
    run.add_argument("--half", action="store_true", help="导出 ONNX 时启用 FP16 半精度")
    run.add_argument("--onnx-shape", dest="onnx_shape", default=None, metavar="WxH",
                     help="静态 ONNX 导出尺寸，如 1280x736（默认沿用训练 imgsz）")
    run.add_argument("--static-onnx", dest="static_onnx", action="store_true",
                     help="导出静态轴 ONNX（默认动态轴）")
    run.add_argument("--no-export", dest="no_export", action="store_true", help="跳过 ONNX 导出")
    run.add_argument("--no-val", dest="no_val", action="store_true", help="跳过训练后验证集评测")
    run.add_argument("--no-fix-paths", dest="no_fix_paths", action="store_true",
                     help="不自动重写 train.txt/val.txt 与 data.yaml 的 path 字段")
    run.add_argument("--dry-run", dest="dry_run", action="store_true", help="仅打印最终配置，不训练")
    run.add_argument("--list-presets", dest="list_presets", action="store_true", help="打印全部预置方案后退出")
    return parser


def resolve_preset(preset_name: str, data_yaml: Path) -> tuple[TrainPreset, str]:
    """解析 --preset（auto 时按数据集类别数选择），返回 (预置方案, 选择理由)。"""
    key = normalize_preset_name(preset_name)
    if key != "auto":
        return PRESETS[key], f"显式指定 --preset {key}"
    nc = read_dataset_nc(data_yaml)
    if nc is None:
        return PRESETS["n10"], f"未读到 data.yaml 的 nc（{data_yaml}），回退 n10"
    if nc <= 10:
        return PRESETS["n10"], f"data.yaml nc={nc} <= 10 -> n10"
    return PRESETS["s15-hires"], f"data.yaml nc={nc} > 10 -> s15-hires"


def apply_cli_overrides(preset: TrainPreset, args: argparse.Namespace) -> TrainPreset:
    """把 CLI 显式提供的参数覆盖到预置方案上。"""
    epochs = args.pos_epochs if args.pos_epochs is not None else args.epochs
    batch = args.pos_batch if args.pos_batch is not None else args.batch

    changes: dict[str, Any] = {}
    direct = {
        "epochs": epochs,
        "batch": batch,
        "imgsz": args.imgsz,
        "model": args.model,
        "workers": args.workers,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "lrf": args.lrf,
        "patience": args.patience,
        "box": args.box,
        "cls": args.cls,
        "dfl": args.dfl,
        "hsv_s": args.hsv_s,
        "hsv_v": args.hsv_v,
        "mosaic": args.mosaic,
        "close_mosaic": args.close_mosaic,
        "fliplr": args.fliplr,
        "erasing": args.erasing,
        "focal_gamma": args.focal_gamma,
        "small_target_boost": args.small_target_boost,
        "cache": args.cache,
    }
    for field_name, value in direct.items():
        if value is not None:
            changes[field_name] = value
    if args.resume_best is not None:
        changes["resume_best"] = bool(args.resume_best)
    if args.penalty is not None:
        changes["penalty"] = parse_penalty_spec(args.penalty)
    if args.static_onnx:
        changes["dynamic_onnx"] = False
    return replace(preset, **changes) if changes else preset


def print_banner(preset: TrainPreset, data_yaml: Path, device: Any, reason: str, args: argparse.Namespace) -> None:
    """打印最终生效的完整训练配置。"""
    nc = read_dataset_nc(data_yaml)
    print("=" * 78)
    print("      YOLOv11 类别敏感惩罚强化训练 (Weighted Penalty - 合并版单一入口)")
    print("=" * 78)
    print(f"[*] 预置方案  : {preset.key}  ({preset.title})")
    print(f"[*] 选择依据  : {reason}")
    print(f"[*] 数据集    : {data_yaml}  (nc={nc if nc is not None else '未知'})")
    print(f"[*] 设备      : {device}")
    print(f"[*] 模型/规模 : {preset.model}  epochs={preset.epochs} batch={preset.batch} imgsz={preset.imgsz}")
    print(f"[*] 类别惩罚  : {format_penalty(preset.penalty)}  focal_gamma={preset.focal_gamma} "
          f"small_boost={preset.small_target_boost}")
    print(f"[*] 优化调度  : optimizer={preset.optimizer} lr0={preset.lr0} lrf={preset.lrf} "
          f"patience={preset.patience} cos_lr=True")
    print(f"[*] 损失增益  : box={preset.box} cls={preset.cls} dfl={preset.dfl}")
    print(f"[*] 数据增强  : mosaic={preset.mosaic} close_mosaic={preset.close_mosaic} fliplr={preset.fliplr} "
          f"erasing={preset.erasing} hsv_s={preset.hsv_s} hsv_v={preset.hsv_v} rect={bool(args.rect)}")
    print(f"[*] 续训/缓存 : resume_best={preset.resume_best} cache={preset.cache or 'off'} workers={preset.workers}")
    print("=" * 78)


# ---------------------------------------------------------
# 8. 主流程
# ---------------------------------------------------------
def run_training(
    preset: TrainPreset,
    data_yaml: Path,
    device: Any,
    project: Path,
    name: str,
    seed: int,
    rect: bool,
    half: bool,
    onnx_shape: Any,
    do_export: bool,
    do_val: bool,
    fix_paths: bool,
) -> int:
    """执行一次完整的加权训练 + 导出 + 评测。"""
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"未找到数据集配置文件: {data_yaml}\n"
            f"    请先用 --data 指定 data.yaml，或在 {BASE_DIR / 'my_dataset'} 下准备数据集。"
        )

    dataset_dir = data_yaml.parent
    weights_dir = project / name / "weights"
    current_best = weights_dir / "best.pt"

    backup_path = backup_weights(weights_dir)
    if backup_path is not None:
        print(f"[*] 已生成时间戳基底备份: {backup_path.name}")
    init_weights = resolve_init_weights(preset, weights_dir, backed_up=backup_path is not None)
    print(f"[*] 训练初始底模: {init_weights}")

    clean_dataset_caches(dataset_dir)
    if fix_paths:
        split_counts = repair_split_lists(dataset_dir)
        fix_data_yaml_path(data_yaml, dataset_dir)
    else:
        split_counts = {"train": -1, "val": -1}
    if split_counts["train"] >= 0:
        print(f"[*] 训练集规模: {split_counts['train']} 张, 验证集规模: {split_counts['val']} 张")

    trainer_cls = build_trainer_class(preset)
    train_kwargs = build_train_kwargs(
        preset=preset,
        trainer_cls=trainer_cls,
        data_yaml=data_yaml,
        device=device,
        project=project,
        name=name,
        seed=seed,
        rect=rect,
    )
    validate_train_kwargs(train_kwargs)

    model = YOLO(str(init_weights))
    print(f"[*] 启动训练 (preset={preset.key}, epochs={preset.epochs}, batch={preset.batch}, "
          f"imgsz={preset.imgsz}, penalty={format_penalty(preset.penalty)})...")
    t0 = time.time()
    model.train(**train_kwargs)
    cost = time.time() - t0

    print("\n" + "=" * 75)
    print(f"[+] 加权惩罚训练完成！耗时: {cost:.1f} 秒 ({cost / 60:.1f} 分钟)")
    print(f"[+] 最新权重: {current_best}")
    print("=" * 75 + "\n")

    if not current_best.exists():
        print(f"[-] 未找到训练生成的最优权重 {current_best}，跳过导出与评测。")
        return 1

    if do_export:
        export_onnx(current_best, preset, half=half, onnx_shape=onnx_shape)
    if do_val:
        evaluate_best(current_best, data_yaml, imgsz=int(preset.imgsz))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """命令行入口。"""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_presets:
        print_presets()
        return 0

    data_yaml = resolve_data_yaml(args)
    preset, reason = resolve_preset(args.preset, data_yaml)
    preset = apply_cli_overrides(preset, args)

    if args.device is not None:
        device: Any = args.device
        if isinstance(device, str) and device.isdigit():
            device = int(device)
    else:
        device = 0 if torch.cuda.is_available() else "cpu"

    project = Path(args.project).expanduser().resolve() if args.project else (BASE_DIR / "runs")
    name = args.name or "my_model"
    onnx_shape = parse_onnx_shape(args.onnx_shape) if args.onnx_shape else None
    rect = bool(args.rect)

    print_banner(preset, data_yaml, device, reason, args)

    if args.dry_run:
        payload = {
            "preset": preset.key,
            "reason": reason,
            "data": str(data_yaml),
            "project": str(project),
            "name": name,
            "device": str(device),
            "epochs": preset.epochs,
            "batch": preset.batch,
            "imgsz": preset.imgsz,
            "model": preset.model,
            "penalty": format_penalty(preset.penalty),
            "focal_gamma": preset.focal_gamma,
            "small_target_boost": preset.small_target_boost,
            "optimizer": preset.optimizer,
            "lr0": preset.lr0,
            "patience": preset.patience,
            "resume_best": preset.resume_best,
            "cache": preset.cache or "off",
            "rect": rect,
            "export_onnx": not args.no_export,
            "onnx_shape": onnx_shape or preset.imgsz,
            "dynamic_onnx": preset.dynamic_onnx,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        print("[dry-run] 仅解析配置，未写入任何文件、未启动训练。")
        return 0

    return run_training(
        preset=preset,
        data_yaml=data_yaml,
        device=device,
        project=project,
        name=name,
        seed=int(args.seed),
        rect=rect,
        half=bool(args.half),
        onnx_shape=onnx_shape,
        do_export=not args.no_export,
        do_val=not args.no_val,
        fix_paths=not args.no_fix_paths,
    )


if __name__ == "__main__":
    sys.exit(main())
