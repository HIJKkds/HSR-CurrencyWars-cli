# -*- coding: utf-8 -*-
"""
deep_metric/arcface_model.py
============================
L2 闭集高精度 ArcFace 槽位分类网络 (v1 单中心 + v2 Sub-center K=3 + AdaFace 质量自适应 margin) + 64x64 空槽二分类头。

设计要点:
  * 骨干: torchvision 预训练 (MobileNetV3-Large 默认, 兼顾 CPU 延迟与精度);
  * Neck: 1x1 Conv 降维 + BN + Hardswish + GAP + Dropout, 参数量极小;
  * Embedding: Linear -> BatchNorm1d -> L2 归一化 (ArcFace 特征, 256 维), 保留未归一化范数供 AdaFace 使用;
  * Sub-center ArcFace (K=3): 每类 3 个子中心, 前向取 max_k cos(theta_{c,k}), 天然拟合商店大图/备战小卡/立绘多模态;
  * AdaFace 质量自适应 margin: 训练期按特征 L2 范数动态调节角度间隔 (遮挡/低质图更宽容, 高清图更严格);
  * EmptySlotClassifier: 独立 64x64 轻量级深度可分离卷积二分类头 (<0.3ms), 与闭集解耦;
  * k-center 多原型提取 (K=4): 训练后为每类提取 K=4 个余弦 k-center 原型用于多原型检索与拒识。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "ArcMarginProduct",
    "SubCenterArcMarginProduct",
    "ArcFaceSlotNet",
    "InferenceWrapper",
    "EmptySlotClassifier",
    "EmptySlotInferenceWrapper",
    "build_backbone",
    "BACKBONE_SPECS",
    "count_parameters",
    "freeze_backbone_prefix",
    "greedy_kcenter_cosine",
    "extract_kcenter_prototypes",
    "save_prototypes_npz",
]

#: 骨干规格: feature 输出通道
BACKBONE_SPECS: Dict[str, int] = {
    "mobilenet_v3_large": 960,
    "mobilenet_v3_small": 576,
    "efficientnet_b0": 1280,
    "resnet18": 512,
}


class ArcMarginProduct(nn.Module):
    """标准单中心 ArcFace 角度间隔分类头 (兼容 v1 179 类权重)。"""

    def __init__(self, in_features: int, num_classes: int, s: float = 32.0, m: float = 0.35, easy_margin: bool = False):
        super().__init__()
        self.in_features = int(in_features)
        self.num_classes = int(num_classes)
        self.s = float(s)
        self.m = float(m)
        self.easy_margin = bool(easy_margin)
        self.weight = nn.Parameter(torch.empty(self.num_classes, self.in_features))
        nn.init.xavier_uniform_(self.weight)
        self.cos_m = math.cos(self.m)
        self.sin_m = math.sin(self.m)
        self.th = math.cos(math.pi - self.m)
        self.mm = math.sin(math.pi - self.m) * self.m
        self._build_cache()

    def _build_cache(self) -> None:
        self.register_buffer("_cos_m", torch.tensor(math.cos(self.m), dtype=torch.float32))
        self.register_buffer("_sin_m", torch.tensor(math.sin(self.m), dtype=torch.float32))
        self.register_buffer("_th", torch.tensor(math.cos(math.pi - self.m), dtype=torch.float32))
        self.register_buffer("_mm", torch.tensor(math.sin(math.pi - self.m) * self.m, dtype=torch.float32))

    def set_margin(self, m: float) -> None:
        self.m = float(m)
        self.cos_m = math.cos(self.m)
        self.sin_m = math.sin(self.m)
        self.th = math.cos(math.pi - self.m)
        self.mm = math.sin(math.pi - self.m) * self.m
        self._cos_m.fill_(math.cos(m))
        self._sin_m.fill_(math.sin(m))
        self._th.fill_(math.cos(math.pi - m))
        self._mm.fill_(math.sin(math.pi - m) * m)

    def forward(self, embedding: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        cosine = F.linear(F.normalize(embedding, dim=1), F.normalize(self.weight, dim=1)).clamp(-1.0, 1.0)
        if labels is None:
            return cosine * self.s
        sine = torch.sqrt(torch.clamp(1.0 - cosine * cosine, min=1e-9))
        phi = cosine * self._cos_m - sine * self._sin_m
        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self._th, phi, cosine - self._mm)
        one_hot = F.one_hot(labels, num_classes=self.num_classes).to(dtype=cosine.dtype)
        logits = one_hot * phi + (1.0 - one_hot) * cosine
        return logits * self.s


class SubCenterArcMarginProduct(nn.Module):
    """Sub-center ArcFace (K>=1 子中心 max_k cos) + AdaFace 质量自适应 margin。"""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        sub_centers: int = 3,
        s: float = 32.0,
        m: float = 0.35,
        adaface: bool = True,
        adaface_h: float = 0.333,
        adaface_t_alpha: float = 0.01,
        easy_margin: bool = False,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.num_classes = int(num_classes)
        self.sub_centers = max(1, int(sub_centers))
        self.s = float(s)
        self.m = float(m)
        self.adaface = bool(adaface)
        self.adaface_h = float(adaface_h)
        self.adaface_t_alpha = float(adaface_t_alpha)
        self.easy_margin = bool(easy_margin)

        self.weight = nn.Parameter(torch.empty(self.num_classes, self.sub_centers, self.in_features))
        nn.init.xavier_uniform_(self.weight)

        self.register_buffer("_cos_m", torch.tensor(math.cos(self.m), dtype=torch.float32))
        self.register_buffer("_sin_m", torch.tensor(math.sin(self.m), dtype=torch.float32))
        self.register_buffer("_th", torch.tensor(math.cos(math.pi - self.m), dtype=torch.float32))
        self.register_buffer("_mm", torch.tensor(math.sin(math.pi - self.m) * self.m, dtype=torch.float32))
        self.register_buffer("batch_mean", torch.tensor(20.0, dtype=torch.float32))
        self.register_buffer("batch_std", torch.tensor(3.3, dtype=torch.float32))
        self.register_buffer("_ada_initialized", torch.tensor(False, dtype=torch.bool))
        self._last_effective_margin_mean: float = float(self.m)

    def set_margin(self, m: float) -> None:
        self.m = float(m)
        self._cos_m.fill_(math.cos(m))
        self._sin_m.fill_(math.sin(m))
        self._th.fill_(math.cos(math.pi - m))
        self._mm.fill_(math.sin(math.pi - m) * m)

    def compute_adaptive_margins(self, feat_norm: torch.Tensor) -> torch.Tensor:
        """根据特征范数计算 AdaFace 每样本自适应角度间隔 m_i (范数大=高清图更严格, 范数小=遮挡/低清图更宽容)。"""
        safe_norm = torch.clamp(feat_norm.detach().float().view(-1, 1), min=1e-3, max=100.0)
        if self.training and safe_norm.shape[0] > 1:
            cur_mean = safe_norm.mean()
            cur_std = safe_norm.std(unbiased=False).clamp(min=1e-2)
            if not bool(self._ada_initialized.item()):
                self.batch_mean.copy_(cur_mean)
                self.batch_std.copy_(cur_std)
                self._ada_initialized.fill_(True)
            else:
                alpha = self.adaface_t_alpha
                self.batch_mean.mul_(1.0 - alpha).add_(alpha * cur_mean)
                self.batch_std.mul_(1.0 - alpha).add_(alpha * cur_std)
        z = (safe_norm - self.batch_mean) / (self.batch_std + 1e-3)
        margin_scaler = torch.clamp(z * self.adaface_h, -1.0, 1.0)
        min_m = min(0.05, max(1e-4, self.m * 0.5))
        max_m = min(1.0, max(min_m + 1e-3, self.m * 1.5))
        m_eff = torch.clamp(self.m * (1.0 + 0.5 * margin_scaler), min=min_m, max=max_m)
        self._last_effective_margin_mean = float(m_eff.mean().item())
        return m_eff

    def forward(
        self,
        embedding: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        feat_norm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_norm = F.normalize(embedding, dim=1)
        w_norm = F.normalize(self.weight, dim=2).reshape(self.num_classes * self.sub_centers, self.in_features)
        cos_sub = F.linear(x_norm, w_norm).view(-1, self.num_classes, self.sub_centers)
        cosine = cos_sub.max(dim=2).values.clamp(-1.0, 1.0)
        if labels is None:
            return cosine * self.s

        sine = torch.sqrt(torch.clamp(1.0 - cosine * cosine, min=1e-9))
        if self.adaface and feat_norm is not None:
            m_eff = self.compute_adaptive_margins(feat_norm).to(dtype=cosine.dtype)
            cos_m = torch.cos(m_eff)
            sin_m = torch.sin(m_eff)
            th = torch.cos(math.pi - m_eff)
            mm = torch.sin(math.pi - m_eff) * m_eff
            phi = cosine * cos_m - sine * sin_m
            if self.easy_margin:
                phi = torch.where(cosine > 0, phi, cosine)
            else:
                phi = torch.where(cosine > th, phi, cosine - mm)
        else:
            phi = cosine * self._cos_m - sine * self._sin_m
            if self.easy_margin:
                phi = torch.where(cosine > 0, phi, cosine)
            else:
                phi = torch.where(cosine > self._th, phi, cosine - self._mm)
        one_hot = F.one_hot(labels, num_classes=self.num_classes).to(dtype=cosine.dtype)
        logits = one_hot * phi + (1.0 - one_hot) * cosine
        return logits * self.s


def build_backbone(name: str, pretrained: bool = True) -> Tuple[nn.Module, int]:
    """构建只输出特征图的骨干 (torchvision)。"""
    import torchvision.models as tvm

    name = str(name).lower().strip()
    if name not in BACKBONE_SPECS:
        raise ValueError(f"不支持的骨干: {name}, 可选: {sorted(BACKBONE_SPECS)}")
    weights = "DEFAULT" if pretrained else None
    if name == "mobilenet_v3_large":
        net = tvm.mobilenet_v3_large(weights=weights)
        return net.features, BACKBONE_SPECS[name]
    if name == "mobilenet_v3_small":
        net = tvm.mobilenet_v3_small(weights=weights)
        return net.features, BACKBONE_SPECS[name]
    if name == "efficientnet_b0":
        net = tvm.efficientnet_b0(weights=weights)
        return net.features, BACKBONE_SPECS[name]
    if name == "resnet18":
        net = tvm.resnet18(weights=weights)
        layers = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4)
        return layers, BACKBONE_SPECS[name]
    raise ValueError(name)


class ArcFaceSlotNet(nn.Module):
    """双输出 ArcFace 槽位分类网络 (兼容 v1 单中心与 v2 Sub-center K=3 + AdaFace)。"""

    def __init__(
        self,
        num_classes: int,
        backbone: str = "mobilenet_v3_large",
        embed_dim: int = 256,
        s: float = 32.0,
        m: float = 0.35,
        pretrained: bool = True,
        dropout: float = 0.2,
        neck_dim: int = 512,
        sub_centers: int = 1,
        adaface: bool = False,
        adaface_h: float = 0.333,
    ):
        super().__init__()
        self.features, in_ch = build_backbone(backbone, pretrained=pretrained)
        self.backbone_name = backbone
        self.num_classes = int(num_classes)
        self.embed_dim = int(embed_dim)
        self.sub_centers = max(1, int(sub_centers))
        self.adaface = bool(adaface)
        self.pool = nn.AdaptiveAvgPool2d(1)
        act = nn.Hardswish if "mobilenet" in backbone else nn.SiLU
        self.neck = nn.Sequential(
            nn.Conv2d(in_ch, neck_dim, 1, bias=False),
            nn.BatchNorm2d(neck_dim),
            act(inplace=True),
            nn.Flatten(),
            nn.Dropout(p=dropout),
        )
        self.embed = nn.Sequential(nn.Linear(neck_dim, embed_dim, bias=False), nn.BatchNorm1d(embed_dim))
        if self.sub_centers > 1 or self.adaface:
            self.head: nn.Module = SubCenterArcMarginProduct(
                embed_dim,
                num_classes,
                sub_centers=self.sub_centers,
                s=s,
                m=m,
                adaface=self.adaface,
                adaface_h=adaface_h,
            )
        else:
            self.head = ArcMarginProduct(embed_dim, num_classes, s=s, m=m)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.features(x))

    def forward_embedding_and_norm(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f = self.neck(self.pool(self.features(x)))
        raw_emb = self.embed(f)
        feat_norm = torch.norm(raw_emb, p=2, dim=1, keepdim=True)
        return F.normalize(raw_emb, dim=1), feat_norm

    def forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        f = self.neck(self.pool(self.features(x)))
        return F.normalize(self.embed(f), dim=1)

    def forward(self, x: torch.Tensor, labels: Optional[torch.Tensor] = None):
        if isinstance(self.head, SubCenterArcMarginProduct):
            emb, feat_norm = self.forward_embedding_and_norm(x)
            logits = self.head(emb, labels, feat_norm=feat_norm)
        else:
            emb = self.forward_embedding(x)
            logits = self.head(emb, labels)
        return logits, emb


class InferenceWrapper(nn.Module):
    """ONNX 导出用包装: 输入图像 -> (logits, L2 归一化 embedding)。"""

    def __init__(self, net: ArcFaceSlotNet):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor):
        emb = self.net.forward_embedding(x)
        logits = self.net.head(emb, None)
        return logits, emb


class _DWBlock(nn.Module):
    """深度可分离卷积块 (供 64x64 空槽二分类头使用, 极低 FLOPs)。"""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.Hardswish(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.dw(x)))
        x = self.act(self.bn2(self.pw(x)))
        return x


class EmptySlotClassifier(nn.Module):
    """独立 64x64 轻量级空槽二分类头 (class 0 = occupied, class 1 = empty, 目标推理 < 0.3ms)。"""

    def __init__(self, in_channels: int = 3, base_channels: int = 16, num_classes: int = 2, dropout: float = 0.1):
        super().__init__()
        c1 = int(base_channels)
        c2 = c1 * 2
        c3 = c1 * 4
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.Hardswish(inplace=True),
        )
        self.blocks = nn.Sequential(
            _DWBlock(c1, c2, stride=2),
            _DWBlock(c2, c3, stride=2),
            _DWBlock(c3, c3, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(c3, int(num_classes)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x)
        return self.classifier(x)


class EmptySlotInferenceWrapper(nn.Module):
    """EmptySlotClassifier ONNX 导出包装: 输入 (N,3,64,64) -> logits (N,2) [occupied, empty]。"""

    def __init__(self, net: EmptySlotClassifier):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def greedy_kcenter_cosine(embeddings: np.ndarray, k: int = 4) -> np.ndarray:
    """在单位超球面上执行贪心 k-center 原型选择 (最小化最大余弦距离覆盖误差)。"""
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros((0, arr.shape[1] if arr.ndim == 2 else 0), dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr = arr / np.maximum(norms, 1e-8)
    n = arr.shape[0]
    target_k = min(max(1, int(k)), n)
    mean_vec = arr.mean(axis=0)
    mean_vec = mean_vec / max(float(np.linalg.norm(mean_vec)), 1e-8)
    first_idx = int(np.argmax(arr @ mean_vec))
    selected = [first_idx]
    min_dist = 1.0 - (arr @ arr[first_idx])
    while len(selected) < target_k:
        next_idx = int(np.argmax(min_dist))
        if next_idx in selected:
            break
        selected.append(next_idx)
        dist_new = 1.0 - (arr @ arr[next_idx])
        min_dist = np.minimum(min_dist, dist_new)
    protos = np.ascontiguousarray(arr[selected], dtype=np.float32)
    return protos


@torch.no_grad()
def extract_kcenter_prototypes(
    net: ArcFaceSlotNet,
    taxonomy: Any,
    *,
    size: int = 192,
    device: Optional[torch.device] = None,
    k: int = 4,
    samples_per_class: int = 24,
    seed: int = 20261129,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """训练后提取每类 K=4 多原型特征向量 (真实视角 + 合成域随机视角联合覆盖)。"""
    from slot_randomizer import SlotRandomizer, preprocess_rgb

    eff_dev = device or torch.device("cpu")
    net_eval = net.to(eff_dev).eval()
    rz = SlotRandomizer(taxonomy, size=int(size), cache_size=96, allow_heldout=False)
    rng = np.random.default_rng(int(seed))

    proto_chunks: List[np.ndarray] = []
    proto_cls_idx: List[int] = []
    proto_cls_codes: List[str] = []

    for cls in taxonomy.classes:
        imgs: List[np.ndarray] = []
        for v in cls.views:
            if v.heldout:
                continue
            imgs.append(rz.sample_ex(cls, rng, strength=0.35, view=v))
        while len(imgs) < max(int(k), int(samples_per_class)):
            imgs.append(rz.sample(cls, rng, strength=0.90))
        xs = np.stack([preprocess_rgb(im, int(size)) for im in imgs]).astype(np.float32)
        embs_list: List[np.ndarray] = []
        for i in range(0, len(xs), max(1, int(batch_size))):
            xb = torch.from_numpy(xs[i : i + batch_size]).to(eff_dev)
            eb = net_eval.forward_embedding(xb).cpu().numpy().astype(np.float32)
            embs_list.append(eb)
        embs = np.vstack(embs_list)
        protos = greedy_kcenter_cosine(embs, k=int(k))
        proto_chunks.append(protos)
        proto_cls_idx.extend([int(cls.index)] * protos.shape[0])
        proto_cls_codes.extend([str(cls.code)] * protos.shape[0])

    proto_matrix = (
        np.ascontiguousarray(np.vstack(proto_chunks), dtype=np.float32)
        if proto_chunks
        else np.zeros((0, net.embed_dim), dtype=np.float32)
    )
    return {
        "prototypes": proto_matrix,
        "class_indices": np.asarray(proto_cls_idx, dtype=np.int64),
        "class_codes": np.asarray(proto_cls_codes),
        "k": int(k),
        "embedding_dim": int(net.embed_dim),
    }


def save_prototypes_npz(proto_bundle: Dict[str, Any], out_path: Path) -> Path:
    """原子写入多原型特征库 (.npz)。"""
    import os

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.stem}.tmp.npz")
    np.savez_compressed(
        tmp,
        prototypes=np.asarray(proto_bundle["prototypes"], dtype=np.float32),
        class_indices=np.asarray(proto_bundle["class_indices"], dtype=np.int64),
        class_codes=np.asarray(proto_bundle["class_codes"]),
        k=np.asarray([int(proto_bundle.get("k", 4))], dtype=np.int64),
    )
    os.replace(str(tmp), str(out_path))
    return out_path


def count_parameters(net: nn.Module) -> int:
    return int(sum(p.numel() for p in net.parameters()))


def freeze_backbone_prefix(net: ArcFaceSlotNet, n_blocks: int) -> List[str]:
    """冻结骨干前 n 个 block (浅层纹理特征), 缓解小样本过拟合。返回被冻结的模块名。"""
    frozen: List[str] = []
    if n_blocks <= 0:
        return frozen
    blocks = list(net.features.children())
    for i, blk in enumerate(blocks):
        if i >= n_blocks:
            break
        for p in blk.parameters():
            p.requires_grad = False
        frozen.append(f"features[{i}]")
    if isinstance(net.features[0], nn.Conv2d):
        for p in net.features[0].parameters():
            p.requires_grad = False
    return frozen
