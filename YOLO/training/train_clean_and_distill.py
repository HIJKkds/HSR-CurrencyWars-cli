# -*- coding: utf-8 -*-
"""A:/YOLO/training/train_clean_and_distill.py - 干净精调 + 教师→学生知识蒸馏两阶段管线 (prepare/teacher/distill)。"""
from __future__ import annotations

import argparse
import hashlib; import json; import os; import shutil; import sys; import tempfile; import time; from pathlib import Path; from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn; import torch.nn.functional as F

_YOLO_ROOT = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = _YOLO_ROOT.parent
if str(_YOLO_ROOT) not in sys.path: sys.path.insert(0, str(_YOLO_ROOT))

from training.contract import (
    NUM_CLASSES,
    guard_prod_output_dir,
    validate_15cls_contract,
    validate_export_artifact,
)
from training.trainer_common import DEFAULT_YOLO_CLASS_NAMES

CLEAN_DS_DIR = _YOLO_ROOT / "my_dataset_v15_clean"
TEACHER_RUN_DIR = _YOLO_ROOT / "runs" / "v15_clean_s_gpu"; STUDENT_RUN_DIR = _YOLO_ROOT / "runs" / "v15_distill_n_cpu"
OLD_BASELINE_PT = _YOLO_ROOT / "runs" / "my_model" / "weights" / "backups" / "20261130_pre_v15_p2" / "best.pt"; YOLO11N_PRETRAINED = _YOLO_ROOT / "weights" / "yolo11n.pt"
BAD_CASES_DIR = _PROJECT_ROOT / "autochess" / "captures" / "bad_cases"

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

def prepare_clean_dataset(
    src_ds: Path = _YOLO_ROOT / "my_dataset_v15",
    out_ds: Path = CLEAN_DS_DIR,
    extra_hard_neg_dir: Path = BAD_CASES_DIR,
    hard_neg_repeat: int = 3,
) -> Path:
    """构建无 Copy-Paste 污染的干净 15 类数据集，并注入实机战斗困难负样本。"""
    out_img_dir, out_lbl_dir = out_ds / "images", out_ds / "labels"; out_img_dir.mkdir(parents=True, exist_ok=True); out_lbl_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_lines(txt_path: Path, skip_cp: bool = False) -> List[str]:
        lines: List[str] = []
        for raw in txt_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or (skip_cp and ("cp_" in line.lower() or "copypaste" in line.lower())): continue
            p = Path(line)
            if not p.is_file(): p = src_ds / line
            if p.is_file(): lines.append(str(p.resolve()))
        return lines

    train_lines = _resolve_lines(src_ds / "train.txt", skip_cp=True)
    val_lines = _resolve_lines(src_ds / "val.txt"); hard_neg_added: List[str] = []
    if extra_hard_neg_dir.is_dir():
        for src_img in sorted(extra_hard_neg_dir.glob("unknown_timeout_*.png")):
            dst_img = out_img_dir / f"hardneg_{src_img.name}"; dst_lbl = out_lbl_dir / f"hardneg_{src_img.stem}.txt"
            if not dst_img.is_file() or dst_img.stat().st_size != src_img.stat().st_size: shutil.copy2(src_img, dst_img)
            dst_lbl.write_text("", encoding="utf-8"); hard_neg_added.append(str(dst_img.resolve()))
            for _ in range(max(1, int(hard_neg_repeat))): train_lines.append(str(dst_img.resolve()))

    train_txt, val_txt = out_ds / "train.txt", out_ds / "val.txt"
    train_txt.write_text("\n".join(train_lines) + "\n", encoding="utf-8"); val_txt.write_text("\n".join(val_lines) + "\n", encoding="utf-8")
    names_block = "\n".join(f"  {cid}: {cname}" for cid, cname in sorted(DEFAULT_YOLO_CLASS_NAMES.items())); data_yaml = out_ds / "data.yaml"; data_yaml.write_text(
        f"path: {out_ds.resolve()}\ntrain: {train_txt.resolve()}\nval: {val_txt.resolve()}\n"
        f"nc: {len(DEFAULT_YOLO_CLASS_NAMES)}\nnames:\n{names_block}\n", encoding="utf-8")
    meta = {
        "base_train_images": len(train_lines) - len(hard_neg_added) * max(1, int(hard_neg_repeat)),
        "hard_neg_unique": len(hard_neg_added),
        "hard_neg_repeat": max(1, int(hard_neg_repeat)),
        "total_train_entries": len(train_lines),
        "val_images": len(val_lines),
        "data_yaml": str(data_yaml.resolve()),
    }
    (out_ds / "prepare_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Stage 0] Clean dataset ready:", json.dumps(meta, ensure_ascii=False)); return data_yaml

def _run_dir_name_of(path: Path) -> str:
    """从目标产物/目录路径回溯所属 runs/<name> 实验名（用于生产目录闸门判定）。"""; parts = Path(path).parts
    if "weights" in parts:
        idx = parts.index("weights")
        if idx >= 1: return str(parts[idx - 1])
    return str(Path(path).parent.name)

def export_static_onnx(pt_path: Path, dst_onnx: Path, hw: Tuple[int, int]) -> Path:
    """导出指定静态分辨率 (H, W) 的 FP32 ONNX 并原子落盘（不覆写原目录同名 .onnx）。"""
    # 输出目录闸门：本管线无 --promote-to-prod，一律禁止写入 runs/my_model 命名目录
    guard_prod_output_dir(_run_dir_name_of(dst_onnx), False)
    from ultralytics import YOLO

    h, w = int(hw[0]), int(hw[1])
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp_pt = Path(td) / pt_path.name; shutil.copy2(pt_path, tmp_pt); exported = Path(YOLO(str(tmp_pt)).export(
            format="onnx", imgsz=[h, w], dynamic=False, half=False, simplify=True, opset=17, verbose=False))
        tmp_out = dst_onnx.with_name(dst_onnx.name + ".tmp")
        shutil.copy2(exported, tmp_out); os.replace(tmp_out, dst_onnx)
    print(f"[Export] {dst_onnx.name}: hw=({h},{w}), "
          f"size={dst_onnx.stat().st_size / 1048576:.2f} MB, sha256={_sha256(dst_onnx)[:12]}")
    try:
        export_report = validate_export_artifact(dst_onnx, expected_nc=NUM_CLASSES, half=False)
    except Exception as exc: print(f"[-] [导出校验失败] {dst_onnx}: {exc}"); raise RuntimeError(f"ONNX 导出产物校验失败，该产物不可用于生产: {dst_onnx}: {exc}") from exc
    print(f"[Export] 校验通过: nc={export_report['nc']}, channels={export_report['channels']}, "
          f"layout={export_report['layout']}, outputs={len(export_report['outputs'])}")
    return dst_onnx

def _clean_train_overrides(data_yaml: Path, epochs: int, batch: int, imgsz: int, workers: int,
                           run_dir: Path, **extra: Any) -> Dict[str, Any]:
    """构造 teacher/student 共用的干净精调超参（关闭 mixup/copy_paste/翻转，保留轻量 mosaic）。"""
    overrides: Dict[str, Any] = {
        "data": str(data_yaml), "epochs": int(epochs), "imgsz": int(imgsz), "rect": True,
        "cache": "ram", "batch": int(batch), "workers": int(workers),
        "device": 0 if torch.cuda.is_available() else "cpu", "amp": True, "optimizer": "AdamW",
        "lrf": 0.05, "cos_lr": True, "weight_decay": 0.0005, "box": 7.5, "cls": 0.65, "dfl": 1.5,
        "mosaic": 0.15, "mixup": 0.0, "copy_paste": 0.0, "fliplr": 0.0, "flipud": 0.0, "degrees": 0.0,
        "scale": 0.25, "hsv_h": 0.008, "hsv_s": 0.25, "hsv_v": 0.25, "auto_augment": "none",
        "erasing": 0.0, "project": str(run_dir.parent), "name": run_dir.name, "exist_ok": True,
        "plots": False, "verbose": True,
    }
    overrides.update(extra)
    return overrides

def train_teacher_yolo11s(
    data_yaml: Path,
    *,
    init_weights: Path = OLD_BASELINE_PT,
    epochs: int = 35,
    batch: int = 8,
    imgsz: int = 1280,
    workers: int = 4,
) -> Path:
    """Stage 1: 在干净 15 类数据集 + 战斗困难负样本上低学习率精调标准 P3/P4/P5 yolo11s。"""
    from ultralytics import YOLO

    if not init_weights.is_file():
        init_weights = _YOLO_ROOT / "runs" / "my_model" / "weights" / "best.pt"
    print(f"[Stage 1] Fine-tuning clean yolo11s Teacher from {init_weights} for {epochs} epochs..."); t0 = time.perf_counter(); YOLO(str(init_weights)).train(**_clean_train_overrides(
        data_yaml, epochs, batch, imgsz, workers, TEACHER_RUN_DIR,
        patience=15, lr0=0.0012, warmup_epochs=2.0, close_mosaic=15))
    best_pt = TEACHER_RUN_DIR / "weights" / "best.pt"
    if not best_pt.is_file(): raise FileNotFoundError(f"Teacher training did not produce {best_pt}")
    print(f"[Stage 1] Teacher yolo11s finished in {(time.perf_counter() - t0) / 60.0:.1f} min -> {best_pt}")
    # Export GPU 1280x736 static ONNX + reference CPU 960x544 static ONNX
    export_static_onnx(best_pt, TEACHER_RUN_DIR / "weights" / "best.onnx", (736, 1280))
    export_static_onnx(best_pt, TEACHER_RUN_DIR / "weights" / "best_s_cpu_960x544.onnx", (544, 960)); return best_pt

class _TeacherDistillCriterion(nn.Module):
    """封装标准 v8DetectionLoss + 冻结 Teacher 的多尺度特征/响应/DFL 三合一知识蒸馏损失。"""

    def __init__(
        self,
        base_criterion: nn.Module,
        teacher_model: nn.Module,
        student_channels: Sequence[int],
        teacher_channels: Sequence[int],
        *,
        lambda_cls: float = 1.2,
        lambda_dfl: float = 0.5,
        lambda_feat: float = 0.6,
        temperature: float = 2.0,
    ) -> None:
        super().__init__()
        self.base_criterion = base_criterion; self.teacher_model = teacher_model; self.lambda_cls = float(lambda_cls); self.lambda_dfl = float(lambda_dfl)
        self.lambda_feat = float(lambda_feat); self.temperature = float(temperature); self.adapters = nn.ModuleList(
            [nn.Conv2d(int(sc), int(tc), kernel_size=1, bias=False) for sc, tc in zip(student_channels, teacher_channels)])
        for m in self.adapters:
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def _run_teacher_train_outputs(self, imgs: torch.Tensor) -> Dict[str, Any]:
        """以冻结 BN/Dropout 的方式获取 Teacher 与训练态完全对齐的 {boxes, scores, feats}。"""
        # Detect 层仅在 training=True 时返回原始张量字典；其余层（尤其 BatchNorm2d）严格保持 eval()。
        self.teacher_model.eval()
        detect_head = self.teacher_model.model[-1]; prev_mode = detect_head.training; detect_head.train(True)
        try:
            with torch.no_grad(): return self.teacher_model(imgs)
        finally: detect_head.train(prev_mode)

    def forward(self, preds: Any, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        gt_loss, loss_items = self.base_criterion(preds, batch)
        if not isinstance(preds, dict) or "scores" not in preds or "feats" not in preds: return gt_loss, loss_items
        t_out = self._run_teacher_train_outputs(batch["img"])
        if not isinstance(t_out, dict) or "scores" not in t_out: return gt_loss, loss_items
        with torch.amp.autocast(device_type="cuda", enabled=False):
            # 1. 类别响应软蒸馏 (背景抑制 + 教师高置信正样本 5× 加权)
            s_scores, t_scores = preds["scores"].float(), t_out["scores"].detach().float()
            zero = s_scores.new_tensor(0.0)
            if s_scores.shape == t_scores.shape:
                t_probs = torch.sigmoid(t_scores); anchor_w = 1.0 + 4.0 * t_probs.max(dim=1, keepdim=True).values  # (B, 1, N)
                kd_cls = (F.binary_cross_entropy_with_logits(s_scores, t_probs, reduction="none") * anchor_w).mean()
            else: kd_cls = zero
            # 2. DFL 边框分布蒸馏 (仅在教师前景锚点 max_t_prob > 0.20 处对齐子像素定位)
            s_boxes, t_boxes = preds["boxes"].float(), t_out["boxes"].detach().float()
            kd_dfl = zero
            if s_boxes.shape == t_boxes.shape and s_scores.shape == t_scores.shape:
                fg_mask = t_probs.max(dim=1).values > 0.20  # (B, N)
                if fg_mask.any():
                    b_sz, ch_b, n_anc = s_boxes.shape; reg_max = ch_b // 4
                    s_dfl = s_boxes.view(b_sz, 4, reg_max, n_anc).permute(0, 3, 1, 2)[fg_mask]; t_dfl = t_boxes.view(b_sz, 4, reg_max, n_anc).permute(0, 3, 1, 2)[fg_mask]
                    T = self.temperature; kd_dfl = F.kl_div(F.log_softmax(s_dfl / T, dim=-1), F.softmax(t_dfl / T, dim=-1),
                                      reduction="batchmean") * (T * T)
            # 3. 多尺度 P3/P4/P5 特征归一化 MSE 蒸馏
            kd_feat = zero
            s_feats, t_feats = preds["feats"], t_out["feats"]
            if len(s_feats) == len(t_feats) == len(self.adapters):
                f_losses = []
                for sf, tf, adapter in zip(s_feats, t_feats, self.adapters):
                    proj = adapter(sf.float()); tf_f = tf.detach().float()
                    if proj.shape == tf_f.shape:
                        f_losses.append(F.mse_loss(F.normalize(proj, dim=1, eps=1e-6),
                                                   F.normalize(tf_f, dim=1, eps=1e-6)))
                if f_losses:
                    kd_feat = sum(f_losses) / float(len(f_losses))
            kd_total = self.lambda_cls * kd_cls + self.lambda_dfl * kd_dfl + self.lambda_feat * kd_feat; batch_scale = float(batch["img"].shape[0])
            if gt_loss.ndim == 1 and gt_loss.numel() >= 2: kd_vec = torch.zeros_like(gt_loss); kd_vec[1] = kd_total * batch_scale; total_loss = gt_loss + kd_vec
            else: total_loss = gt_loss + kd_total * batch_scale
        return total_loss, loss_items

def train_distilled_yolo11n(
    data_yaml: Path,
    teacher_pt: Path,
    *,
    student_init: Path = YOLO11N_PRETRAINED,
    epochs: int = 80,
    batch: int = 16,
    imgsz: int = 1024,
    workers: int = 4,
) -> Path:
    """Stage 2: 以干净 yolo11s 为 Teacher 蒸馏轻量 yolo11n (CPU 高速版)。"""
    from ultralytics import YOLO; from ultralytics.models.yolo.detect import DetectionTrainer

    if not teacher_pt.is_file():
        raise FileNotFoundError(f"Teacher weights not found: {teacher_pt}")
    student_src = str(student_init) if student_init.is_file() else "yolo11n.pt"; print(f"[Stage 2] Distilling yolo11n Student ({student_src}) from Teacher {teacher_pt} for {epochs} epochs...")
    t0 = time.perf_counter()

    # Load frozen teacher once and inspect its P3/P4/P5 channels
    teacher_net = YOLO(str(teacher_pt)).model
    for p in teacher_net.parameters(): p.requires_grad_(False)
    teacher_net.eval()

    class DistillDetectionTrainer(DetectionTrainer):
        def _setup_train(self):
            super()._setup_train(); dev = self.device; teacher_net.to(dev).eval()
            # Probe student & teacher Detect input channels with one dummy forward
            dummy = torch.zeros(1, 3, 256, 256, device=dev)
            s_det, t_det = self.model.model[-1], teacher_net.model[-1]; s_ch, t_ch = [], []
            hs = s_det.register_forward_pre_hook(lambda _m, inp: s_ch.extend(t.shape[1] for t in inp[0])); ht = t_det.register_forward_pre_hook(lambda _m, inp: t_ch.extend(t.shape[1] for t in inp[0]))
            was_tr = self.model.training; self.model.eval()
            with torch.no_grad(): self.model(dummy); teacher_net(dummy)
            self.model.train(was_tr); hs.remove(); ht.remove(); kd_crit = _TeacherDistillCriterion(
                base_criterion=self.model.init_criterion(), teacher_model=teacher_net,
                student_channels=s_ch, teacher_channels=t_ch, lambda_cls=1.2, lambda_dfl=0.5, lambda_feat=0.6).to(dev)
            self.model.criterion = kd_crit
            # Append adapter params into existing weight-decay param group so Ultralytics
            # LambdaLR scheduler & warmup handle them identically without mutating self.model!
            target_pg = (self.optimizer.param_groups[1] if len(self.optimizer.param_groups) > 1
                         else self.optimizer.param_groups[0])
            target_pg["params"].extend(list(kd_crit.adapters.parameters()))
            print(f"[Distill] Hooked Teacher->Student KD: student_ch={s_ch} -> teacher_ch={t_ch}")

    overrides = _clean_train_overrides(data_yaml, epochs, batch, imgsz, workers, STUDENT_RUN_DIR,
                                       model=student_src, patience=25, lr0=0.0025, warmup_epochs=3.0, close_mosaic=20)
    DistillDetectionTrainer(overrides=overrides).train()
    best_pt = STUDENT_RUN_DIR / "weights" / "best.pt"
    if not best_pt.is_file(): raise FileNotFoundError(f"Distilled student training did not produce {best_pt}")
    print(f"[Stage 2] Distilled yolo11n finished in {(time.perf_counter() - t0) / 60.0:.1f} min -> {best_pt}")
    # Export CPU static ONNX (1024x576) + ultra-fast (960x544)
    export_static_onnx(best_pt, STUDENT_RUN_DIR / "weights" / "best_cpu.onnx", (576, 1024))
    export_static_onnx(best_pt, STUDENT_RUN_DIR / "weights" / "best_cpu_960x544.onnx", (544, 960)); return best_pt

def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Clean YOLO11s fine-tune + Teacher->Student YOLO11n KD pipeline")
    parser.add_argument("--stage", choices=("prepare", "teacher", "distill", "all"), default="all"); parser.add_argument("--teacher-epochs", type=int, default=35)
    parser.add_argument("--teacher-batch", type=int, default=8); parser.add_argument("--student-epochs", type=int, default=80)
    parser.add_argument("--student-batch", type=int, default=16); parser.add_argument("--workers", type=int, default=4); args = parser.parse_args(argv)

    data_yaml = CLEAN_DS_DIR / "data.yaml"
    if args.stage in ("prepare", "all") or not data_yaml.is_file(): data_yaml = prepare_clean_dataset()
    # teacher/student 训练启动前：干净数据集 15 类契约硬断言（共享 contract 模块）
    clean_contract = validate_15cls_contract(data_yaml)
    print(f"[Contract] clean 数据集 15 类契约通过: nc={clean_contract['nc']}, "
          f"train={clean_contract['train']}, val={clean_contract['val']}, "
          f"labels_checked={clean_contract['labels_checked']}, yaml={clean_contract['yaml']}")
    # 输出目录闸门：本管线无 --promote-to-prod，禁止任何 runs/my_model 命名输出
    for run_dir in (TEACHER_RUN_DIR, STUDENT_RUN_DIR):
        guard_prod_output_dir(run_dir.name, False)

    teacher_pt = TEACHER_RUN_DIR / "weights" / "best.pt"
    if args.stage in ("teacher", "all"):
        teacher_pt = train_teacher_yolo11s(
            data_yaml, epochs=args.teacher_epochs, batch=args.teacher_batch, workers=args.workers)
    if args.stage in ("distill", "all"):
        if not teacher_pt.is_file(): teacher_pt = OLD_BASELINE_PT
        train_distilled_yolo11n(
            data_yaml, teacher_pt=teacher_pt, epochs=args.student_epochs,
            batch=args.student_batch, workers=args.workers)

if __name__ == "__main__":
    main()
