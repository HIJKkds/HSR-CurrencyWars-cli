# -*- coding: utf-8 -*-
"""
deep_metric/arcface_model.py
============================
L2 闭集高精度 ArcFace 槽位分类网络 (双输出: logits 闭集概率 + embedding 归一化特征)。

设计要点:
  * 骨干: torchvision 预训练 (MobileNetV3-Large 默认, 兼顾 CPU 延迟与精度);
  * Neck: 1x1 Conv 降维 + BN + Hardswish + GAP + Dropout, 参数量极小;
  * Embedding: Linear -> BatchNorm1d -> L2 归一化 (ArcFace 特征, 256 维);
  * ArcFace 头: 仅训练期使用角度间隔 (s/m), 推理期输出 s * cos(theta) 作为校准 logits;
  * 单文件 ONNX 导出双输出, 支持动态 batch。
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "ArcMarginProduct",
    "ArcFaceSlotNet",
    "InferenceWrapper",
    "build_backbone",
    "BACKBONE_SPECS",
]

#: 骨干规格: (feature 输出通道, torchvision 构造函数名)
BACKBONE_SPECS: Dict[str, int] = {
    "mobilenet_v3_large": 960,
    "mobilenet_v3_small": 576,
    "efficientnet_b0": 1280,
    "resnet18": 512,
}


class ArcMarginProduct(nn.Module):
    """ArcFace 角度间隔分类头 (训练期加 margin, 推理期退化为 s*cos)。"""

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
    """双输出 ArcFace 槽位分类网络。"""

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
    ):
        super().__init__()
        self.features, in_ch = build_backbone(backbone, pretrained=pretrained)
        self.backbone_name = backbone
        self.num_classes = int(num_classes)
        self.embed_dim = int(embed_dim)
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
        self.head = ArcMarginProduct(embed_dim, num_classes, s=s, m=m)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.features(x))

    def forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        f = self.neck(self.pool(self.features(x)))
        return F.normalize(self.embed(f), dim=1)

    def forward(self, x: torch.Tensor, labels: Optional[torch.Tensor] = None):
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
