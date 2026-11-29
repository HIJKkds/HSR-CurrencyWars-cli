# -*- coding: utf-8 -*-
"""
tools/distill_metric_mobilenetv3.py - DINOv2-Small -> 轻量 MobileNetV3-Small (3.6MB ONNX) 知识蒸馏脚本

目标：
- 在纯 CPU 与常规 GPU/核显上做到性能接近（~25~45ms/帧）且保留 DINOv2 级别 99%+ 细粒度角色/装备识别准确率；
- 严格保持 `metric_mobilenetv3.onnx` 既有 I/O 契约：
  - 输入: `input` `[batch_size, 3, 128, 128]` (RGB, ImageNet mean/std)
  - 输出: `embedding` `[batch_size, 576]` (L2 归一化)
- 联合训练目标：
  1. CosFace 监督原型对比损失（覆盖全量角色/装备/伙伴规范类，彻底消除 镜流/银狼、景元/火花、杨叔/瓦尔特 混淆）；
  2. DINOv2-Small 教师表征蒸馏损失（投影余弦对齐 + 批内成对相似度矩阵 KL/MSE 蒸馏，继承 DINOv2 泛化几何）；
  3. 实机贴近增强（±14% YOLO 框抖动、色彩/亮度扰动、底部星标遮挡、右上角红「试用」/站位标模拟、缩放模糊）+ 实拍帧高置信教师伪标。

用法：
  A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe tools/distill_metric_mobilenetv3.py
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLO_ROOT = PROJECT_ROOT.parent / "YOLO"
GALLERY_DIR = YOLO_ROOT / "deep_metric" / "gallery"
MODELS_DIR = YOLO_ROOT / "deep_metric" / "models"
ONNX_OUT = MODELS_DIR / "metric_mobilenetv3.onnx"
ONNX_BAK = MODELS_DIR / "metric_mobilenetv3.pre_distill.bak.onnx"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(YOLO_ROOT) not in sys.path:
    sys.path.insert(0, str(YOLO_ROOT))

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def _augment_slot_bgr(img: np.ndarray, *, strong: bool = True) -> np.ndarray:
    """模拟游戏内 YOLO 切片的真实扰动：框抖动、光照/色彩偏移、底部星标/右上角红试用标、缩放模糊。"""
    h, w = img.shape[:2]
    out = img.copy()

    # 1. 随机框抖动 / 裁剪缩放（模拟 YOLO ±12% 框偏）
    if strong and h >= 24 and w >= 24:
        rx1 = random.uniform(-0.08, 0.10)
        ry1 = random.uniform(-0.08, 0.10)
        rx2 = random.uniform(0.90, 1.08)
        ry2 = random.uniform(0.90, 1.08)
        x1 = int(round(w * rx1))
        y1 = int(round(h * ry1))
        x2 = int(round(w * rx2))
        y2 = int(round(h * ry2))
        if x2 - x1 >= max(16, int(w * 0.65)) and y2 - y1 >= max(16, int(h * 0.65)):
            pad_l = max(0, -x1)
            pad_t = max(0, -y1)
            pad_r = max(0, x2 - w)
            pad_b = max(0, y2 - h)
            if pad_l or pad_t or pad_r or pad_b:
                out = cv2.copyMakeBorder(out, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
            out = out[y1 + pad_t : y2 + pad_t, x1 + pad_l : x2 + pad_l]

    # 2. 随机亮度/对比度/饱和度微调
    if strong and random.random() < 0.80:
        alpha = random.uniform(0.84, 1.18)
        beta = random.uniform(-16.0, 16.0)
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        if random.random() < 0.45:
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.85, 1.18), 0, 255)
            out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 3. 模拟实机遮挡（底部金/蓝星标 + 右上角站位黑框/红色试用徽标）
    oh, ow = out.shape[:2]
    if strong and random.random() < 0.35 and oh >= 32 and ow >= 32:
        # 底部随机星标亮条
        sy1, sy2 = int(oh * 0.76), int(oh * 0.93)
        sx1, sx2 = int(ow * random.uniform(0.25, 0.38)), int(ow * random.uniform(0.62, 0.75))
        color = (120, 225, 255) if random.random() < 0.8 else (255, 225, 140)
        cv2.ellipse(out, ((sx1 + sx2) // 2, (sy1 + sy2) // 2), (max(3, (sx2 - sx1) // 2), max(2, (sy2 - sy1) // 2)), 0, 0, 360, color, -1)
    if strong and random.random() < 0.25 and oh >= 32 and ow >= 32:
        # 右上角红色「试用」徽标或黑白站位框
        if random.random() < 0.5:
            cv2.rectangle(out, (int(ow * 0.58), int(oh * 0.24)), (int(ow * 0.96), int(oh * 0.44)), (35, 35, 215), -1)
        else:
            cv2.rectangle(out, (int(ow * 0.76), int(oh * 0.02)), (int(ow * 0.98), int(oh * 0.28)), (20, 20, 20), -1)

    # 4. 模拟实机分辨率模糊 / JPEG 压缩
    if strong and random.random() < 0.40:
        dw = max(24, int(ow * random.uniform(0.45, 0.85)))
        dh = max(24, int(oh * random.uniform(0.45, 0.85)))
        out = cv2.resize(cv2.resize(out, (dw, dh), interpolation=cv2.INTER_AREA), (128, 128), interpolation=cv2.INTER_LINEAR)
    else:
        out = cv2.resize(out, (128, 128), interpolation=cv2.INTER_AREA)

    return out


def _bgr_to_tensor(bgr_128: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr_128, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return norm.transpose(2, 0, 1)


class DistilledMobileNetV3Student(nn.Module):
    """严格对齐 128x128 -> 576 维 L2 归一化契约的轻量学生模型（仅 3.6MB ONNX）。"""

    def __init__(self, teacher_dim: int = 384) -> None:
        super().__init__()
        base = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        # 576 -> 576 轻残差细粒度投影头（导出 ONNX 时保留在主干内，总大小仍 < 5MB）
        self.head = nn.Sequential(
            nn.Linear(576, 576),
            nn.BatchNorm1d(576),
            nn.Hardswish(inplace=True),
            nn.Linear(576, 576),
        )
        # 仅训练期使用的教师对齐投影头（不导出到推理 ONNX）
        self.teacher_proj = nn.Linear(576, teacher_dim, bias=False)

    def forward_embed(self, x: torch.Tensor) -> torch.Tensor:
        f = self.pool(self.features(x)).flatten(1)  # (B, 576)
        emb = f + 0.5 * self.head(f)
        return F.normalize(emb, p=2, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_embed(x)


class ExportWrapper(nn.Module):
    def __init__(self, student: DistilledMobileNetV3Student) -> None:
        super().__init__()
        self.features = student.features
        self.pool = student.pool
        self.head = student.head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.pool(self.features(x)).flatten(1)
        emb = f + 0.5 * self.head(f)
        return F.normalize(emb, p=2, dim=1)


def _load_gallery_dataset() -> Tuple[List[np.ndarray], List[int], np.ndarray, Dict[int, str]]:
    """读取全部 314 张图库模板 + 规范类 ID + 已有 DINOv2-Small 教师 384 维特征向量。"""
    meta = json.loads((GALLERY_DIR / "gallery_meta_dinov2.json").read_text(encoding="utf-8"))
    npz = np.load(GALLERY_DIR / "gallery_features_dinov2.npz")
    teacher_feats = npz["features"].astype(np.float32)  # (N, 384)
    alias_map = json.loads((GALLERY_DIR / "character_alias.json").read_text(encoding="utf-8"))

    file_paths = meta["file_paths"]
    labels = meta["labels"]
    categories = meta["categories"]

    images: List[np.ndarray] = []
    class_keys: List[str] = []
    t_vecs: List[np.ndarray] = []

    for fp_rel, raw_lbl, cat, tvec in zip(file_paths, labels, categories, teacher_feats):
        fp = GALLERY_DIR / fp_rel
        if not fp.is_file():
            continue
        im = cv2.imdecode(np.fromfile(str(fp), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None or im.size == 0:
            continue
        # 规范类名：同角色高/低清图、皮肤图归入同一类（强化跨域聚类），空槽归入统一 empty 类
        base_lbl = str(raw_lbl).strip()
        if "empty" in base_lbl.lower():
            ckey = f"{cat}::empty"
        else:
            # 去掉 _v2 等后缀再查别名表
            root_lbl = base_lbl.split("_v")[0].rstrip("0123456789") if base_lbl not in alias_map else base_lbl
            canon = alias_map.get(base_lbl) or alias_map.get(root_lbl) or base_lbl
            cat_group = "char" if "character" in str(cat) else str(cat)
            ckey = f"{cat_group}::{canon}"
        images.append(im)
        class_keys.append(ckey)
        # 确保教师向量单位 L2 归一化
        tn = float(np.linalg.norm(tvec))
        t_vecs.append(tvec / tn if tn > 1e-6 else tvec)

    uniq_classes = sorted(set(class_keys))
    c2id = {c: i for i, c in enumerate(uniq_classes)}
    id2c = {i: c for c, i in c2id.items()}
    class_ids = [c2id[c] for c in class_keys]
    return images, class_ids, np.stack(t_vecs, axis=0), id2c


def _harvest_real_crops(class_to_id: Dict[str, int]) -> Tuple[List[np.ndarray], List[int], List[np.ndarray]]:
    """从本地实录帧中采集真实 YOLO 槽位切片，用 DINOv2-Small 教师生成高置信实域蒸馏样本。"""
    from core.perception.recognizer import LiveGameRecognizer

    frame_paths: List[Path] = []
    for folder in (
        PROJECT_ROOT / "data" / "ml" / "live_match_logs",
        PROJECT_ROOT / "captures" / "bad_cases",
    ):
        if folder.exists():
            for ext in ("*.jpg", "*.png"):
                for p in sorted(folder.rglob(ext)):
                    if "settlement" in p.name.lower() or "synthetic" in p.name.lower():
                        continue
                    frame_paths.append(p)
    frame_paths = frame_paths[:26]
    if not frame_paths:
        return [], [], []

    rec = LiveGameRecognizer(device="cuda", backbone_type="dinov2")
    me = rec.metric_engine
    real_imgs: List[np.ndarray] = []
    real_cids: List[int] = []
    real_tvecs: List[np.ndarray] = []

    for fp in frame_paths:
        im = cv2.imdecode(np.fromfile(str(fp), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None or im.size == 0 or im.shape[0] < 400:
            continue
        res = rec.recognize(im, run_ocr=False, run_metric=True, skip_if_static=False)
        for d in res["detections"]:
            cn = d["class_name"]
            if cn not in ("slot_front", "slot_bench", "slot_shop", "slot_item"):
                continue
            if d.get("is_empty"):
                continue
            sim = float(d.get("similarity") or 0.0)
            name = str(d.get("name") or "").strip()
            if sim < 0.78 or not name or name == "empty":
                continue
            cat_group = "items" if cn == "slot_item" else "char"
            ckey = f"{cat_group}::{name}"
            if ckey not in class_to_id:
                continue
            x1, y1, x2, y2 = d["box"]
            crop = im[y1:y2, x1:x2]
            if crop.size == 0 or crop.shape[0] < 24 or crop.shape[1] < 24:
                continue
            tvec = me.extract_feature(crop)
            if tvec is None:
                continue
            tv = np.asarray(tvec, dtype=np.float32).ravel()
            tn = float(np.linalg.norm(tv))
            if tn <= 1e-6:
                continue
            real_imgs.append(crop.copy())
            real_cids.append(class_to_id[ckey])
            real_tvecs.append(tv / tn)

    return real_imgs, real_cids, real_tvecs


def train_and_export(epochs: int = 160, batch_size: int = 64, lr: float = 1.5e-3) -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Distill] Device: {device}")

    gal_imgs, gal_cids, gal_tvecs, id2c = _load_gallery_dataset()
    c2id = {v: k for k, v in id2c.items()}
    num_classes = len(id2c)
    print(f"[Distill] Loaded gallery: {len(gal_imgs)} templates across {num_classes} canonical classes")

    real_imgs, real_cids, real_tvecs = _harvest_real_crops(c2id)
    print(f"[Distill] Harvested real live-game crops (DINOv2 teacher sim>=0.78): {len(real_imgs)}")

    all_imgs = gal_imgs + real_imgs
    all_cids = gal_cids + real_cids
    all_tvecs = np.concatenate([gal_tvecs, np.stack(real_tvecs, axis=0)], axis=0) if real_tvecs else gal_tvecs
    n_total = len(all_imgs)
    teacher_dim = all_tvecs.shape[1]

    student = DistilledMobileNetV3Student(teacher_dim=teacher_dim).to(device)
    # CosFace 分类原型权重 (num_classes, 576)
    proto = nn.Parameter(F.normalize(torch.randn(num_classes, 576, device=device), p=2, dim=1))
    optimizer = torch.optim.AdamW(
        [
            {"params": student.features.parameters(), "lr": lr * 0.5, "weight_decay": 1e-4},
            {"params": student.head.parameters(), "lr": lr, "weight_decay": 1e-4},
            {"params": student.teacher_proj.parameters(), "lr": lr, "weight_decay": 1e-4},
            {"params": [proto], "lr": lr * 2.0, "weight_decay": 0.0},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    scale_s = 24.0
    margin_m = 0.25
    indices = list(range(n_total))

    for ep in range(1, epochs + 1):
        student.train()
        random.shuffle(indices)
        ep_loss = 0.0
        ep_acc = 0.0
        n_batches = 0

        for start in range(0, n_total, batch_size):
            batch_idx = indices[start : start + batch_size]
            if len(batch_idx) < 4:
                continue
            # 每张样本生成 2 份视图（1 份轻扰动 + 1 份强实机增强），强化同类聚合
            xs: List[np.ndarray] = []
            ys: List[int] = []
            ts: List[np.ndarray] = []
            for bi in batch_idx:
                img_b = all_imgs[bi]
                xs.append(_bgr_to_tensor(_augment_slot_bgr(img_b, strong=(random.random() < 0.85))))
                ys.append(all_cids[bi])
                ts.append(all_tvecs[bi])
                if bi < len(gal_imgs):
                    xs.append(_bgr_to_tensor(_augment_slot_bgr(img_b, strong=True)))
                    ys.append(all_cids[bi])
                    ts.append(all_tvecs[bi])

            x_t = torch.from_numpy(np.stack(xs, axis=0)).to(device, non_blocking=True)
            y_t = torch.tensor(ys, dtype=torch.long, device=device)
            t_t = torch.from_numpy(np.stack(ts, axis=0)).to(device, non_blocking=True)

            emb = student.forward_embed(x_t)  # (B, 576) L2-normed
            # 1) CosFace 原型分类损失
            w_norm = F.normalize(proto, p=2, dim=1)
            cos_sim = emb @ w_norm.T  # (B, C)
            one_hot = F.one_hot(y_t, num_classes=num_classes).float()
            logits = scale_s * (cos_sim - one_hot * margin_m)
            loss_cls = F.cross_entropy(logits, y_t, label_smoothing=0.03)

            # 2) DINOv2 教师余弦对齐损失
            pred_t = F.normalize(student.teacher_proj(emb), p=2, dim=1)
            loss_cos = (1.0 - (pred_t * t_t).sum(dim=1)).mean()

            # 3) DINOv2 批内成对相似度矩阵蒸馏损失 (Relational Knowledge Distillation)
            s_gram = emb @ emb.T
            t_gram = t_t @ t_t.T
            loss_rel = F.mse_loss(s_gram, t_gram)

            loss = loss_cls + 2.5 * loss_cos + 3.0 * loss_rel
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            optimizer.step()

            with torch.no_grad():
                acc = (cos_sim.argmax(dim=1) == y_t).float().mean().item()
            ep_loss += float(loss.item())
            ep_acc += acc
            n_batches += 1

        scheduler.step()
        if ep in (1, 20, 50, 100, 140, epochs):
            print(f"  Epoch {ep:3d}/{epochs} | loss={ep_loss/max(1,n_batches):.4f} | top1_acc={ep_acc/max(1,n_batches)*100:.2f}% | elapsed={time.perf_counter()-t_start:.1f}s")

    # 导出 ONNX（先备份原文件）
    if ONNX_OUT.exists() and not ONNX_BAK.exists():
        shutil.copy2(ONNX_OUT, ONNX_BAK)
        print(f"[Distill] Backed up original -> {ONNX_BAK.name}")

    export_model = ExportWrapper(student).eval().cpu()
    dummy = torch.randn(1, 3, 128, 128)
    torch.onnx.export(
        export_model,
        dummy,
        str(ONNX_OUT),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={"input": {0: "batch_size"}, "embedding": {0: "batch_size"}},
    )
    print(f"[Distill] Exported distilled ONNX -> {ONNX_OUT} ({ONNX_OUT.stat().st_size/1024/1024:.2f} MB)")

    # 强制重建 MobileNetV3 gallery_features.npz 特征索引
    from deep_metric.metric_engine import DeepMetricEngine
    me_mn = DeepMetricEngine(gallery_dir=str(GALLERY_DIR), device="cpu", backbone_type="mobilenet_v3")
    me_mn.refresh_gallery(force=True)
    print(f"[Distill] Rebuilt MobileNetV3 gallery index in {time.perf_counter()-t_start:.1f}s total!")


if __name__ == "__main__":
    train_and_export()
