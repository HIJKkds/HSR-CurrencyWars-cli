# -*- coding: utf-8 -*-
"""
A:/YOLO/deep_metric/metric_engine.py - 深度度量对比学习引擎 (Deep Metric Learning Engine)

核心架构与实现特性：
1. 视觉特征嵌入骨干网络 (Default Backbone: DINOv2 ViT-S/14)：
   - 默认采用 Meta 开源的高表征视觉基础模型 DINOv2-Small (dinov2_vits14.onnx)；
   - 提取 384 维 L2 归一化特征向量 (Unit Embedding)，点积即为余弦相似度；
   - 具备自注意力机制与极强的小样本/零样本细粒度纹理泛化能力，输入分辨率 (224, 224)；
   - 兼容保留轻量 MobileNetV3-Small (576 维，128x128) 作为低算力平替备选；
   - 支持 PyTorch CUDA / CPU 与本地独立的 ONNX Runtime 双推理后端。
2. 素材库特征索引管理器 (AssetGallery)：
   - 自动扫描管理 gallery/ 目录（包含 characters/ 角色、items/ 装备物品、bonds/ 羁绊等子库）；
   - 完美兼容 Windows 中文/非 ASCII 文件名路径；
   - 自动提取并缓存素材特征向量 (.npz 缓存)，毫秒级冷启动；
   - 支持动态注册新素材 (零重训增量扩展：放入 1 张参考图即可即时识别新角色/新装备)。
3. 快速相似度检索与度量判决：
   - 批量矩阵并行内积计算，支持 Top-K 候选匹配与阈值判决；
   - 多尺度中心去噪采样 (Multiscale Crop) 与同名多版本聚合投票 (Aggregate Canonical)；
   - 专为自走棋卡牌识别、头像判别与装备比对优化。
"""

import gc
import hashlib
import os
import re
import sys
import time
import json
import logging
import threading
from collections import OrderedDict
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Union, Callable, Set
import numpy as np
import cv2

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.hub
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False

_BaseNNModule = nn.Module if _HAS_TORCH else object


def _cuda_available() -> bool:
    return bool(_HAS_TORCH and torch is not None and torch.cuda.is_available())

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("DeepMetricEngine")

# 全局支持的图像扩展名集合 (严格保持统一，杜绝非图像文件导致的缓存失效 Bug)
VALID_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
CACHE_SCHEMA_VERSION = 2

# 各类别核心主体裁剪比例 (x1, y1, x2, y2)：剥离卡框外缘、星标栏与底部文字栏干扰
CATEGORY_CORE_CROP_RATIOS: Dict[str, Tuple[float, float, float, float]] = {
    "characters": (0.08, 0.06, 0.92, 0.78),
    "characters_high": (0.08, 0.06, 0.92, 0.78),
    "characters_low": (0.12, 0.12, 0.88, 0.82),
    "items": (0.20, 0.20, 0.80, 0.80),
    "partners": (0.10, 0.10, 0.90, 0.90),
}


def crop_core_region(image: np.ndarray, category: Optional[str] = None) -> np.ndarray:
    """按类别裁剪去除外框/星标/名牌栏的核心主体区域。"""
    if image is None or image.size == 0:
        return image
    h, w = image.shape[:2]
    if h < 24 or w < 24:
        return image
    rx1, ry1, rx2, ry2 = CATEGORY_CORE_CROP_RATIOS.get(str(category or ""), (0.10, 0.10, 0.90, 0.90))
    x1 = max(0, min(w - 1, int(round(w * rx1))))
    y1 = max(0, min(h - 1, int(round(h * ry1))))
    x2 = max(x1 + 1, min(w, int(round(w * rx2))))
    y2 = max(y1 + 1, min(h, int(round(h * ry2))))
    if (x2 - x1) < 16 or (y2 - y1) < 16:
        return image
    return image[y1:y2, x1:x2]

# =====================================================================
# 辅助函数：跨平台 / Windows 中文路径图像安全读取 (委托至公共 utils 模块)
# =====================================================================
try:
    from utils.image_io import imread_unicode
except ImportError:
    # 兼容脱离工程根目录独立运行的场景
    def imread_unicode(file_path: Union[str, Path]) -> Optional[np.ndarray]:
        """支持 Windows 含有中文字符路径的图像安全读取 (备用兜底实现)"""
        path_str = str(file_path)
        if not os.path.exists(path_str):
            return None
        try:
            data = np.fromfile(path_str, dtype=np.uint8)
            if data.size == 0:
                return None
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception as e:
            logger.warning(f"读取图片失败 [{file_path}]: {e}")
            return None


# =====================================================================
# 1. 深度度量特征提取网络 (PyTorch 模型定义)
# =====================================================================
class MetricEmbeddingNet(_BaseNNModule):
    """
    轻量级度量学习特征嵌入网络：
    Backbone (MobileNetV3-Small) -> AdaptiveAvgPool2d -> Flatten -> L2 Normalization (576维)
    直接利用 ImageNet 预训练骨干网络的高层语义特征，无需额外未训练投影头破坏表征。
    """
    def __init__(self, embedding_dim: int = 576, pretrained: bool = True):
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch 未安装；纯 ONNX CPU 环境请直接使用 ONNX 权重推理。")
        super().__init__()
        import torchvision.models as models
        local_weights = Path(__file__).resolve().parent / "models" / "mobilenet_v3_small.pth"
        if local_weights.exists():
            base_model = models.mobilenet_v3_small(weights=None)
            # 安全加固：仅允许加载纯权重张量，禁止 pickle 任意对象反序列化
            state_dict = torch.load(local_weights, map_location="cpu", weights_only=True)
            base_model.load_state_dict(state_dict)
            logger.info(f"已加载本地预训练骨干权重: {local_weights}")
        else:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            base_model = models.mobilenet_v3_small(weights=weights)
        
        # 提取骨干卷积特征层与全局自适应平均池化
        self.features = base_model.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.embedding_dim = embedding_dim

    def forward(self, x: Any) -> Any:
        """
        :param x: 输入张量 (B, 3, H, W)
        :return: L2 归一化特征向量 (B, 576)
        """
        feat = self.features(x)
        feat = self.pool(feat)
        feat = torch.flatten(feat, 1)
        # L2 归一化，使得 ||v||_2 = 1.0，点积运算直接等于余弦相似度
        normed = F.normalize(feat, p=2, dim=1)
        return normed


def get_canonical_label(raw_label: str) -> str:
    """
    提取规范的主类别标签，剥离 _v2, _v3, _1, _2 等多版本后缀。
    同名即为相同角色，例如: 'ly_v2' -> 'ly', 'agly' -> 'agly'
    """
    if not raw_label:
        return ""
    clean = re.sub(r'(_v\d+|_\d+)$', '', str(raw_label)).strip()
    return clean if clean else str(raw_label)


try:
    import faiss
    _FAISS_AVAILABLE = True
except ImportError:
    faiss = None
    _FAISS_AVAILABLE = False


class FaissHNSWIndexer:
    """
    Faiss-HNSW / 向量近似最近邻检索器 (支持 GPU/CPU 与高维余弦相似度极速拓扑检索)
    若环境中存在 faiss，则使用 faiss.IndexHNSWFlat 进行图结构微秒级搜索；
    若未安装 faiss，自动无缝回退至矩阵化 BLAS GEMM 余弦相似度全检索。
    """
    def __init__(self, dimension: int = 384, m_links: int = 32, ef_search: int = 64):
        self.dimension = dimension
        self.m_links = m_links
        self.ef_search = ef_search
        self.is_faiss = _FAISS_AVAILABLE
        self._vectors = np.empty((0, dimension), dtype=np.float32)

        if self.is_faiss and faiss is not None:
            self.index = faiss.IndexHNSWFlat(dimension, m_links, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efSearch = ef_search
        else:
            self.index = None

    def add(self, features: np.ndarray) -> None:
        if features is None or features.size == 0:
            return
        feats = np.ascontiguousarray(features, dtype=np.float32)
        if feats.ndim == 1:
            feats = feats.reshape(1, -1)
        if self.is_faiss and self.index is not None:
            self.index.add(feats)
        self._vectors = np.vstack([self._vectors, feats]) if self._vectors.size > 0 else feats

    def search(self, query_feats: np.ndarray, top_k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """检索 Top-K 候选项：返回 (similarities, indices)"""
        if query_feats is None or query_feats.size == 0 or self._vectors.size == 0:
            return np.empty((0, 0), dtype=np.float32), np.empty((0, 0), dtype=np.int64)

        q = np.ascontiguousarray(query_feats, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        k = min(top_k, self._vectors.shape[0])

        if self.is_faiss and self.index is not None:
            sims, idxs = self.index.search(q, k)
            return sims, idxs
        else:
            sims_all = np.matmul(q, self._vectors.T)
            n_vecs = self._vectors.shape[0]
            if k >= n_vecs:
                idxs = np.argsort(-sims_all, axis=1)
                top_sims = np.take_along_axis(sims_all, idxs, axis=1)
            else:
                # O(N + k log k) partial top-k selection instead of full O(N log N) sort
                part_idxs = np.argpartition(-sims_all, k - 1, axis=1)[:, :k]
                part_sims = np.take_along_axis(sims_all, part_idxs, axis=1)
                order = np.argsort(-part_sims, axis=1)
                idxs = np.take_along_axis(part_idxs, order, axis=1)
                top_sims = np.take_along_axis(part_sims, order, axis=1)
            return top_sims, idxs

    def reset(self) -> None:
        self._vectors = np.empty((0, self.dimension), dtype=np.float32)
        if self.is_faiss and faiss is not None:
            self.index = faiss.IndexHNSWFlat(self.dimension, self.m_links, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efSearch = self.ef_search


class AdaptiveClusterColdStart:
    """
    未知目标自适应聚类与冷启动发现器 (默认由引擎 enable_cold_start=False 关闭)：
    当面对赛季新增英雄/皮肤或低置信度未知切片时，在内存特征流中执行增量聚类，
    自动发现未标注的新目标模式，并生成临时聚类中心实现零样本即时冷启动支持。
    簇数与每簇样本数均有严格上限 (LRU/有界容量)，杜绝长局内存单调增长。
    """
    def __init__(
        self,
        cluster_sim_threshold: float = 0.85,
        min_cluster_samples: int = 3,
        max_clusters: int = 64,
        max_samples_per_cluster: int = 32,
    ):
        self.cluster_sim_threshold = cluster_sim_threshold
        self.min_cluster_samples = min_cluster_samples
        self.max_clusters = max(1, int(max_clusters))
        self.max_samples_per_cluster = max(1, int(max_samples_per_cluster))
        self._lock = threading.Lock()
        self.clusters: Dict[str, Dict[str, Any]] = {}
        self._next_id = 1
        self._access_counter = 0

    def observe(
        self,
        feature: Optional[np.ndarray] = None,
        image_crop: Optional[np.ndarray] = None,
        *,
        feat: Optional[np.ndarray] = None,
        crop_img: Optional[np.ndarray] = None,
    ) -> Optional[str]:
        """观察一个低相似度/未知特征，尝试融入现有簇或开创新簇。若簇样本达标则返回自适应伪标签。"""
        eff_feat = feature if feature is not None else feat
        _ = image_crop if image_crop is not None else crop_img
        if eff_feat is None or eff_feat.size == 0:
            return None
        norm = float(np.linalg.norm(eff_feat))
        v = eff_feat / max(norm, 1e-6)

        with self._lock:
            best_cid = None
            best_sim = -1.0
            for cid, info in self.clusters.items():
                sim = float(np.dot(info["centroid"], v))
                if sim > best_sim:
                    best_sim = sim
                    best_cid = cid

            if best_sim >= self.cluster_sim_threshold and best_cid is not None:
                info = self.clusters[best_cid]
                info["count"] += 1
                self._touch(info)
                self._bounded_append_sample(info, v)
                new_c = info["centroid"] * (info["count"] - 1) + v
                info["centroid"] = new_c / max(float(np.linalg.norm(new_c)), 1e-6)
                if info["count"] >= self.min_cluster_samples:
                    return info["label"]
            else:
                self._evict_if_full()
                cid = f"cluster_{self._next_id:03d}"
                self._next_id += 1
                self.clusters[cid] = {
                    "centroid": v.copy(),
                    "count": 1,
                    "samples": [v],
                    "label": f"provisional_{cid}",
                    "last_seen": self._access_counter,
                }
                self._access_counter += 1
            return None

    def add_sample(
        self,
        feature: Optional[np.ndarray] = None,
        image_crop: Optional[np.ndarray] = None,
        *,
        feat: Optional[np.ndarray] = None,
        crop_img: Optional[np.ndarray] = None,
    ) -> Optional[str]:
        """规范化冷启动样本添加接口 (observe 的规范别名)。"""
        return self.observe(feature=feature, image_crop=image_crop, feat=feat, crop_img=crop_img)

    def _touch(self, info: Dict[str, Any]) -> None:
        """更新 LRU 最近访问时间戳。"""
        info["last_seen"] = self._access_counter
        self._access_counter += 1

    def _bounded_append_sample(self, info: Dict[str, Any], v: np.ndarray) -> None:
        """有界追加样本 (仅保留最近 max_samples_per_cluster 个，杜绝无界内存增长)。"""
        samples = info.get("samples")
        if not isinstance(samples, list):
            samples = []
            info["samples"] = samples
        samples.append(v)
        if len(samples) > self.max_samples_per_cluster:
            del samples[0]

    def _evict_if_full(self) -> None:
        """簇数量达到上限时，按 LRU 淘汰最久未访问的簇。"""
        while len(self.clusters) >= self.max_clusters:
            if not self.clusters:
                break
            lru_cid = min(self.clusters, key=lambda c: int(self.clusters[c].get("last_seen", 0)))
            del self.clusters[lru_cid]

    def get_provisional_candidates(self) -> List[Tuple[str, np.ndarray]]:
        """获取已形成稳定模式的候选质心"""
        with self._lock:
            return [
                (info["label"], info["centroid"])
                for info in self.clusters.values()
                if info["count"] >= self.min_cluster_samples
            ]


# =====================================================================
# 2. 素材库特征索引管理器 (AssetGallery)
# =====================================================================
class AssetGallery:
    """
    素材库特征向量索引与缓存管理器：
    负责扫描 gallery/ 目录下的参考图像，并维护特征矩阵。
    """
    def __init__(
        self,
        gallery_dir: Union[str, Path],
        embedding_dim: int = 576,
        cache_prefix: str = "",
        model_sha256: Optional[str] = None,
        input_size: Optional[Tuple[int, int]] = None,
    ):
        self.gallery_dir = Path(gallery_dir)
        self.embedding_dim = embedding_dim
        self.cache_prefix = cache_prefix
        self.model_sha256: str = str(model_sha256 or "").strip()
        self.input_size: Optional[List[int]] = (
            [int(input_size[0]), int(input_size[1])] if input_size is not None else None
        )
        prefix = f"_{cache_prefix}" if cache_prefix else ""
        self.cache_file = self.gallery_dir / f"gallery_features{prefix}.npz"
        self.index_meta_file = self.gallery_dir / f"gallery_meta{prefix}.json"

        # 内存索引
        self.features: np.ndarray = np.empty((0, self.embedding_dim), dtype=np.float32)
        self.core_features: np.ndarray = np.empty((0, self.embedding_dim), dtype=np.float32)
        self.labels: List[str] = []         # 素材名称 (如 '砂金', 'card_sample_01')
        self.canonical_labels: List[str] = [] # 预计算规范主标签列表
        self.categories: List[str] = []     # 类别 (如 'characters', 'items')
        self.file_paths: List[str] = []     # 对应图像绝对路径
        self.mtimes: Dict[str, float] = {}  # 文件最后修改时间戳 (用于感知新增/修改)
        self.skipped_mtimes: Dict[str, float] = {}  # 损坏/无法解码文件的修改时间戳
        self.color_hists: OrderedDict[str, np.ndarray] = OrderedDict()  # 内存 LRU 缓存 HSV 颜色直方图
        self.spatial_hists: OrderedDict[str, np.ndarray] = OrderedDict()  # 2x2 空间核心 HSV 直方图
        self.core_structs: OrderedDict[str, np.ndarray] = OrderedDict()  # 24x24 Lab 核心结构 ZNCC 向量
        self.lab_hists: OrderedDict[str, np.ndarray] = OrderedDict()  # CIELAB a/b 色度直方图
        self.sobel_hogs: OrderedDict[str, np.ndarray] = OrderedDict()  # 8x8 Sobel-HOG 梯度描述子
        self.max_color_hists: int = 1024             # 颜色直方图内存缓存容量上限
        self._hist_lock = threading.Lock()

    def _to_rel_posix(self, p: Path, resolved_root: Optional[Path] = None) -> str:
        """优先转为相对 gallery_dir 的 POSIX 路径，提升跨盘/跨平台可移植性。"""
        root = resolved_root if resolved_root is not None else self.gallery_dir.resolve()
        p_res = p.resolve()
        try:
            return p_res.relative_to(root).as_posix()
        except ValueError:
            return str(p_res)

    def _resolve_stored_path(self, stored_path: str) -> str:
        """将缓存中的相对或绝对路径解析为当前环境下的规范绝对路径。"""
        p = Path(stored_path)
        if not p.is_absolute():
            return str((self.gallery_dir / p).resolve())
        if p.exists():
            return str(p.resolve())
        # 兼容旧缓存中的异机绝对路径：尝试按末两级 (category/filename) 回退定位
        if len(p.parts) >= 2:
            candidate = self.gallery_dir / p.parts[-2] / p.parts[-1]
            if candidate.exists():
                return str(candidate.resolve())
        return str(p)

    def set_color_histogram(self, file_path: str, hist: np.ndarray) -> None:
        """线程安全写入/更新 LRU 颜色直方图缓存。"""
        with self._hist_lock:
            if file_path in self.color_hists:
                self.color_hists.move_to_end(file_path)
            else:
                while len(self.color_hists) >= self.max_color_hists:
                    self.color_hists.popitem(last=False)
            self.color_hists[file_path] = hist

    def get_color_histogram(self, file_path: str) -> Optional[np.ndarray]:
        """获取并缓存指定模板图像的 2D HSV 归一化颜色直方图 (线程安全 LRU)。"""
        with self._hist_lock:
            if file_path in self.color_hists:
                self.color_hists.move_to_end(file_path)
                return self.color_hists[file_path]

        img = imread_unicode(file_path)
        if img is None:
            return None
        hist = DeepMetricEngine.extract_color_histogram(img)
        self.set_color_histogram(file_path, hist)
        return hist

    def set_spatial_histogram(self, file_path: str, hist: np.ndarray) -> None:
        with self._hist_lock:
            if file_path in self.spatial_hists:
                self.spatial_hists.move_to_end(file_path)
            else:
                while len(self.spatial_hists) >= self.max_color_hists:
                    self.spatial_hists.popitem(last=False)
            self.spatial_hists[file_path] = hist

    def get_spatial_histogram(self, file_path: str, category: Optional[str] = None) -> Optional[np.ndarray]:
        with self._hist_lock:
            if file_path in self.spatial_hists:
                self.spatial_hists.move_to_end(file_path)
                return self.spatial_hists[file_path]
        img = imread_unicode(file_path)
        if img is None:
            return None
        hist = DeepMetricEngine.extract_spatial_color_histogram(img, category=category)
        self.set_spatial_histogram(file_path, hist)
        return hist

    def set_core_struct(self, file_path: str, vec: np.ndarray) -> None:
        with self._hist_lock:
            if file_path in self.core_structs:
                self.core_structs.move_to_end(file_path)
            else:
                while len(self.core_structs) >= self.max_color_hists:
                    self.core_structs.popitem(last=False)
            self.core_structs[file_path] = vec

    def get_core_struct(self, file_path: str, category: Optional[str] = None) -> Optional[np.ndarray]:
        with self._hist_lock:
            if file_path in self.core_structs:
                self.core_structs.move_to_end(file_path)
                return self.core_structs[file_path]
        img = imread_unicode(file_path)
        if img is None:
            return None
        vec = DeepMetricEngine.extract_core_structure_vector(img, category=category)
        self.set_core_struct(file_path, vec)
        return vec

    def get_lab_histogram(self, file_path: str, category: Optional[str] = None) -> Optional[np.ndarray]:
        with self._hist_lock:
            if file_path in self.lab_hists:
                self.lab_hists.move_to_end(file_path)
                return self.lab_hists[file_path]
        img = imread_unicode(file_path)
        if img is None:
            return None
        vec = DeepMetricEngine.extract_lab_ab_histogram(img, category=category)
        with self._hist_lock:
            if file_path in self.lab_hists:
                self.lab_hists.move_to_end(file_path)
            else:
                while len(self.lab_hists) >= self.max_color_hists:
                    self.lab_hists.popitem(last=False)
            self.lab_hists[file_path] = vec
        return vec

    def get_sobel_hog(self, file_path: str, category: Optional[str] = None) -> Optional[np.ndarray]:
        with self._hist_lock:
            if file_path in self.sobel_hogs:
                self.sobel_hogs.move_to_end(file_path)
                return self.sobel_hogs[file_path]
        img = imread_unicode(file_path)
        if img is None:
            return None
        vec = DeepMetricEngine.extract_sobel_hog_descriptor(img, category=category)
        with self._hist_lock:
            if file_path in self.sobel_hogs:
                self.sobel_hogs.move_to_end(file_path)
            else:
                while len(self.sobel_hogs) >= self.max_color_hists:
                    self.sobel_hogs.popitem(last=False)
            self.sobel_hogs[file_path] = vec
        return vec

    def is_cache_valid(
        self,
        *,
        expected_model_sha256: Optional[str] = None,
        expected_input_size: Optional[Tuple[int, int]] = None,
    ) -> bool:
        """检查磁盘缓存是否与当前文件夹文件、模型 SHA256 与 input_size 同步。

        兼容旧版 gallery_meta*.json：缺失 model_sha256 / input_size 时温和告警并触发按需刷新，不崩溃。
        """
        if not self.gallery_dir.exists() or not self.cache_file.exists() or not self.index_meta_file.exists():
            return False

        try:
            with open(self.index_meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if int(meta.get("schema_version", 1) or 1) != CACHE_SCHEMA_VERSION:
                return False

            exp_sha = self.model_sha256 if expected_model_sha256 is None else str(expected_model_sha256 or "").strip()
            exp_size = (
                self.input_size
                if expected_input_size is None
                else [int(expected_input_size[0]), int(expected_input_size[1])]
            )
            if exp_sha:
                meta_sha = str(meta.get("model_sha256") or "").strip()
                if not meta_sha:
                    logger.warning(f"旧版缓存元数据缺少 model_sha256 字段 [{self.index_meta_file.name}]，将按需刷新特征索引")
                    return False
                if meta_sha != exp_sha:
                    logger.warning(f"模型 SHA256 指纹已变更 [{self.index_meta_file.name}]，将重建特征索引")
                    return False
            if exp_size is not None:
                raw_size = meta.get("input_size")
                if not isinstance(raw_size, (list, tuple)) or len(raw_size) != 2:
                    logger.warning(f"旧版缓存元数据缺少 input_size 字段 [{self.index_meta_file.name}]，将按需刷新特征索引")
                    return False
                try:
                    meta_size = [int(raw_size[0]), int(raw_size[1])]
                except (TypeError, ValueError):
                    logger.warning(f"缓存元数据 input_size 非法 [{self.index_meta_file.name}]，将按需刷新特征索引")
                    return False
                if meta_size != list(exp_size):
                    logger.warning(f"模型 input_size 已变更 ({meta_size} != {list(exp_size)})，将重建特征索引")
                    return False

            cached_mtimes = meta.get("mtimes", {})
            skipped_mtimes = meta.get("skipped_mtimes", {})

            # 统计当前磁盘上的有效图片文件 (排除 low junction 避免重复计数)
            current_files: List[Path] = []
            for sub_dir in self.gallery_dir.iterdir():
                if not sub_dir.is_dir():
                    continue
                if sub_dir.name == "low" and (self.gallery_dir / "characters_low").exists():
                    continue
                for img_p in sub_dir.iterdir():
                    if img_p.is_file() and img_p.suffix.lower() in VALID_IMAGE_EXTENSIONS:
                        current_files.append(img_p)

            if len(current_files) != len(cached_mtimes) + len(skipped_mtimes):
                return False

            resolved_root = self.gallery_dir.resolve()
            for p in current_files:
                p_res = p.resolve()
                abs_str = str(p_res)
                cur_mtime = p.stat().st_mtime
                if abs_str in cached_mtimes:
                    if cur_mtime != cached_mtimes[abs_str]:
                        return False
                    continue
                if abs_str in skipped_mtimes:
                    if cur_mtime != skipped_mtimes[abs_str]:
                        return False
                    continue
                try:
                    rel_str = p_res.relative_to(resolved_root).as_posix()
                except ValueError:
                    rel_str = abs_str
                if rel_str in cached_mtimes:
                    if cur_mtime != cached_mtimes[rel_str]:
                        return False
                elif rel_str in skipped_mtimes:
                    if cur_mtime != skipped_mtimes[rel_str]:
                        return False
                else:
                    return False
            return True
        except Exception:
            return False

    def load_cache(self) -> bool:
        """从缓存加载特征与元数据（含核心特征、HSV/空间直方图与核心结构向量，消除冷启动磁盘 I/O 抖动）"""
        try:
            with np.load(self.cache_file) as data:
                cached_features = np.array(data["features"], dtype=np.float32)
                cached_core = np.array(data["core_features"], dtype=np.float32) if "core_features" in data else None
                cached_hists = np.array(data["histograms"], dtype=np.float32) if "histograms" in data else None
                cached_spatial = np.array(data["spatial_hists"], dtype=np.float32) if "spatial_hists" in data else None
                cached_structs = np.array(data["core_structs"], dtype=np.float32) if "core_structs" in data else None

            if cached_features.ndim != 2 or cached_features.shape[1] != self.embedding_dim:
                logger.info(f"缓存特征维度 ({cached_features.shape}) 与当前配置 ({self.embedding_dim}) 不符，重新生成")
                return False

            with open(self.index_meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)

            if not meta.get("model_sha256") or not meta.get("input_size"):
                logger.warning(f"加载旧版缓存元数据（缺少 model_sha256/input_size）: {self.index_meta_file.name}")

            labels = meta["labels"]
            categories = meta["categories"]
            raw_paths = meta["file_paths"]
            n_rows = cached_features.shape[0]
            if not (len(labels) == len(categories) == len(raw_paths) == n_rows):
                logger.warning("缓存特征行数与元数据长度不一致，重新生成索引")
                return False

            self.features = np.ascontiguousarray(cached_features, dtype=np.float32)
            if cached_core is not None and cached_core.shape == cached_features.shape:
                self.core_features = np.ascontiguousarray(cached_core, dtype=np.float32)
            else:
                self.core_features = np.empty((0, self.embedding_dim), dtype=np.float32)
            self.labels = labels
            self.canonical_labels = [get_canonical_label(str(x)) for x in self.labels]
            self.categories = categories
            self.file_paths = [self._resolve_stored_path(fp) for fp in raw_paths]
            self.mtimes = meta.get("mtimes", {})
            self.skipped_mtimes = meta.get("skipped_mtimes", {})

            # 载入落盘保存的 HSV/空间直方图与核心结构向量至内存 LRU
            with self._hist_lock:
                if cached_hists is not None and cached_hists.shape[0] == n_rows:
                    for fp, hist in zip(self.file_paths, cached_hists):
                        if len(self.color_hists) >= self.max_color_hists:
                            self.color_hists.popitem(last=False)
                        self.color_hists[fp] = hist
                    logger.info(f"成功预加载 {n_rows} 个模板的 HSV 色彩直方图 (零磁盘 I/O)")
                if cached_spatial is not None and cached_spatial.shape[0] == n_rows:
                    for fp, sh in zip(self.file_paths, cached_spatial):
                        if len(self.spatial_hists) >= self.max_color_hists:
                            self.spatial_hists.popitem(last=False)
                        self.spatial_hists[fp] = sh
                if cached_structs is not None and cached_structs.shape[0] == n_rows:
                    for fp, st in zip(self.file_paths, cached_structs):
                        if len(self.core_structs) >= self.max_color_hists:
                            self.core_structs.popitem(last=False)
                        self.core_structs[fp] = st
                else:
                    for fp, cat in zip(self.file_paths, self.categories):
                        if cat in ("characters_low", "items") and os.path.exists(fp):
                            img_tmp = imread_unicode(fp)
                            if img_tmp is not None:
                                st_vec = DeepMetricEngine.extract_core_structure_vector(img_tmp, category=cat)
                                if len(self.core_structs) >= self.max_color_hists:
                                    self.core_structs.popitem(last=False)
                                self.core_structs[fp] = st_vec

            logger.info(f"成功从缓存加载素材库特征索引: {len(self.labels)} 个模板 (维度: {self.features.shape[1]}, core={'yes' if self.core_features.shape[0] == n_rows else 'no'})")
            return True
        except Exception as e:
            logger.warning(f"读取素材库缓存失败: {e}")
            return False

    def save_cache(
        self,
        precomputed_hists: Optional[Dict[str, np.ndarray]] = None,
        precomputed_spatial: Optional[Dict[str, np.ndarray]] = None,
        precomputed_structs: Optional[Dict[str, np.ndarray]] = None,
    ):
        """持久化特征、核心特征、HSV/空间直方图与核心结构向量至磁盘缓存（使用相对路径与原子替换写盘）"""
        try:
            self.gallery_dir.mkdir(parents=True, exist_ok=True)
            resolved_root = self.gallery_dir.resolve()
            rel_paths = [self._to_rel_posix(Path(p), resolved_root=resolved_root) for p in self.file_paths]
            rel_mtimes = {self._to_rel_posix(Path(k), resolved_root=resolved_root): v for k, v in self.mtimes.items()}
            rel_skipped = {self._to_rel_posix(Path(k), resolved_root=resolved_root): v for k, v in self.skipped_mtimes.items()}

            tmp_npz = self.gallery_dir / f"{self.cache_file.stem}.tmp.npz"
            tmp_meta = self.gallery_dir / f"{self.index_meta_file.stem}.tmp.json"

            # 导出全量模板 HSV/空间直方图与核心结构向量随 .npz 一并持久化
            hists_list = []
            spatial_list = []
            structs_list = []
            for fp, cat in zip(self.file_paths, self.categories):
                h = precomputed_hists.get(fp) if precomputed_hists is not None else None
                if h is None:
                    h = self.get_color_histogram(fp)
                if h is None or h.shape != (18, 8):
                    h = np.zeros((18, 8), dtype=np.float32)
                hists_list.append(h)

                sh = precomputed_spatial.get(fp) if precomputed_spatial is not None else None
                if sh is None:
                    sh = self.get_spatial_histogram(fp, category=cat)
                if sh is None or sh.shape != (288,):
                    sh = np.zeros((288,), dtype=np.float32)
                spatial_list.append(sh)

                st = precomputed_structs.get(fp) if precomputed_structs is not None else None
                if st is None:
                    st = self.get_core_struct(fp, category=cat)
                if st is None or st.shape != (1728,):
                    st = np.zeros((1728,), dtype=np.float32)
                structs_list.append(st)

            hists_arr = np.array(hists_list, dtype=np.float32) if hists_list else np.empty((0, 18, 8), dtype=np.float32)
            spatial_arr = np.array(spatial_list, dtype=np.float32) if spatial_list else np.empty((0, 288), dtype=np.float32)
            structs_arr = np.array(structs_list, dtype=np.float16) if structs_list else np.empty((0, 1728), dtype=np.float16)

            save_kwargs: Dict[str, Any] = {
                "features": self.features,
                "histograms": hists_arr,
                "spatial_hists": spatial_arr,
                "core_structs": structs_arr,
            }
            if self.core_features.shape == self.features.shape and self.features.shape[0] > 0:
                save_kwargs["core_features"] = self.core_features
            np.savez_compressed(tmp_npz, **save_kwargs)
            meta = {
                "schema_version": CACHE_SCHEMA_VERSION,
                "model_sha256": self.model_sha256,
                "input_size": list(self.input_size) if self.input_size else None,
                "labels": self.labels,
                "categories": self.categories,
                "file_paths": rel_paths,
                "mtimes": rel_mtimes,
                "skipped_mtimes": rel_skipped,
            }
            with open(tmp_meta, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

            os.replace(str(tmp_npz), str(self.cache_file))
            os.replace(str(tmp_meta), str(self.index_meta_file))
            logger.info(f"素材库特征与直方图索引缓存已更新: {self.cache_file}")
        except Exception as e:
            logger.error(f"保存素材库缓存失败: {e}")

    def clear_cache(self) -> None:
        """空库时清理磁盘上的旧缓存文件，避免残留脏缓存。"""
        for f_path in (self.cache_file, self.index_meta_file):
            try:
                if f_path.exists():
                    f_path.unlink()
            except Exception as exc:
                logger.warning(f"清理旧缓存文件失败 [{f_path}]: {exc}")


# =====================================================================
# 3. 深度度量对比学习主引擎 (DeepMetricEngine)
# =====================================================================
class DeepMetricEngine:
    """
    深度度量对比学习推理与检索中枢引擎：
    - 支持 PyTorch CUDA/CPU 与 ONNX Runtime 双后端；
    - 快速余弦相似度匹配、Top-K 排序与置信度校准；
    - 素材库热更新与一键扩增。
    """
    def __init__(
        self,
        model_path: Optional[str] = None,
        gallery_dir: Optional[str] = None,
        device: str = "cuda",
        input_size: Optional[Tuple[int, int]] = None,
        backbone_type: str = "dinov2",
        label_resolver: Optional[Callable[[str, Optional[str]], Optional[str]]] = None,
        gemm_accel: bool = True,
        use_hnsw: bool = False,
        hnsw_min_candidates: int = 512,
        cluster_sim_threshold: float = 0.85,
        min_cluster_samples: int = 3,
        fuse_color_score: bool = True,
        color_score_weight: float = 0.25,
        cpu_threads: int = 4,
        active_roster_filter: Optional[Any] = None,
        hnsw_m: int = 32,
        hnsw_ef_search: int = 64,
        enable_color_verification: Optional[bool] = None,
        enable_cold_start: bool = False,
    ):
        """
        :param model_path: 模型权重路径 (.pt 或 .onnx)
        :param gallery_dir: 素材库目录路径 (默认当前目录下 gallery/)
        :param device: 推理设备 ('cuda' 或 'cpu')
        :param input_size: 输入图像尺寸 (宽, 高)
        :param backbone_type: 骨干网络类型 ('mobilenet_v3' 或 'dinov2')
        :param label_resolver: 可选规范标签解析回调 (raw_label, category) -> canonical_name
        :param gemm_accel: 是否启用 BLAS GEMM 批量矩阵相似度计算
        :param use_hnsw: 是否启用 Faiss-HNSW 近似最近邻索引加速
        :param hnsw_min_candidates: 候选数量达到该阈值时切换 HNSW 检索
        :param cluster_sim_threshold: 自适应冷启动聚类余弦相似度阈值
        :param min_cluster_samples: 冷启动簇收敛所需最少样本数
        :param fuse_color_score: 是否启用 HSV 颜色直方图门禁融合
        :param color_score_weight: 颜色门禁在相似度融合中的权重
        :param cpu_threads: CPU 推理线程数 (ONNX intra_op_num_threads)
        :param active_roster_filter: 可选当季有效角色/装备白名单集合 (Pruning 1)
        :param hnsw_m: Faiss-HNSW 图邻接度 M
        :param hnsw_ef_search: Faiss-HNSW 搜索队列深度 efSearch
        :param enable_color_verification: fuse_color_score 的兼容别名
        :param enable_cold_start: 是否启用自适应冷启动增量聚类 (默认关闭，杜绝长局内存单调增长)
        """
        base_dir = Path(__file__).resolve().parent
        self.models_dir = base_dir / "models"
        self.gallery_dir = Path(gallery_dir) if gallery_dir else (base_dir / "gallery")
        dev_raw = str(device or "").strip().lower()
        if dev_raw.startswith("cuda") and _cuda_available():
            self.device = "cuda:0"
        elif dev_raw in ("dml", "directml", "openvino"):
            self.device = dev_raw
        else:
            self.device = "cpu"
        self.cpu_threads = max(1, int(cpu_threads))
        self.label_resolver = label_resolver
        self._season_mgr_cache: Optional[Any] = None
        self._season_mgr_checked: bool = False
        self._explicit_model = model_path is not None
        self._active_roster_filter: Optional[Set[str]] = self._normalize_roster_filter(active_roster_filter)
        self._unfiltered_gallery_state: Optional[Tuple[np.ndarray, List[str], List[str], List[str], List[str]]] = None

        self.gemm_accel = bool(gemm_accel)
        self.use_hnsw = bool(use_hnsw)
        self.hnsw_min_candidates = max(1, int(hnsw_min_candidates))
        self.hnsw_m = max(4, int(hnsw_m))
        self.hnsw_ef_search = max(1, int(hnsw_ef_search))
        eff_fuse = fuse_color_score if enable_color_verification is None else enable_color_verification
        self.fuse_color_score = bool(eff_fuse)
        self.color_score_weight = max(0.0, min(1.0, float(color_score_weight)))
        self.enable_cold_start = bool(enable_cold_start)

        inferred_backbone = backbone_type
        if model_path:
            mp_lower = str(model_path).lower()
            if "mobilenet" in mp_lower and "dino" not in mp_lower:
                inferred_backbone = "mobilenet_v3"
            elif "dino" in mp_lower:
                inferred_backbone = "dinov2"
        self.backbone_type = inferred_backbone

        if self.backbone_type == "dinov2":
            self.embedding_dim = 384
            self.input_size = input_size or (224, 224)
        else:
            self.backbone_type = "mobilenet_v3"
            self.embedding_dim = 576
            self.input_size = input_size or (128, 128)

        # 默认模型路径
        self.pt_model_path = self.models_dir / "metric_mobilenetv3.pt"
        self.onnx_model_path = self.models_dir / "metric_mobilenetv3.onnx"
        self.dinov2_onnx_path = self.models_dir / "dinov2_vits14.onnx"
        if model_path:
            self.model_path = Path(model_path)
        elif self.backbone_type == "dinov2" and self.dinov2_onnx_path.exists():
            self.model_path = self.dinov2_onnx_path
        elif self.backbone_type == "mobilenet_v3" and self.onnx_model_path.exists():
            self.model_path = self.onnx_model_path
        else:
            self.model_path = self.pt_model_path

        # 预处理标准均值与方差 (ImageNet 规格) 及融合后的 float32 仿射系数
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
        self._norm_scale = (1.0 / (255.0 * self.std)).astype(np.float32)
        self._norm_bias = (-self.mean / self.std).astype(np.float32)

        self.model = None
        self.ort_session = None
        self._ort_input_names: Tuple[str, ...] = ()
        self.backend = None
        self._init_model()
        self.model_sha256 = self._compute_model_sha256()

        # 素材库初始化与特征索引构建 (独立前缀缓存，绑定 model_sha256 + input_size)
        cache_prefix = "dinov2" if self.backbone_type == "dinov2" else ""
        self.gallery = AssetGallery(
            self.gallery_dir,
            embedding_dim=self.embedding_dim,
            cache_prefix=cache_prefix,
            model_sha256=self.model_sha256,
            input_size=self.input_size,
        )
        self._category_cache: Dict[Optional[str], Any] = {}
        self._category_centering: Dict[Optional[str], Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]] = {}
        self._category_hnsw: Dict[Optional[str], FaissHNSWIndexer] = {}
        self.hnsw_indexer = FaissHNSWIndexer(
            dimension=self.embedding_dim, m_links=self.hnsw_m, ef_search=self.hnsw_ef_search
        )
        self.cold_start_clusterer = AdaptiveClusterColdStart(
            cluster_sim_threshold=float(cluster_sim_threshold),
            min_cluster_samples=max(1, int(min_cluster_samples)),
        )
        self.last_provisional_labels: Dict[int, Optional[str]] = {}
        self.refresh_gallery(force=False)

    def configure(
        self,
        *,
        gemm_accel: Optional[bool] = None,
        use_hnsw: Optional[bool] = None,
        hnsw_min_candidates: Optional[int] = None,
        cluster_sim_threshold: Optional[float] = None,
        min_cluster_samples: Optional[int] = None,
        fuse_color_score: Optional[bool] = None,
        enable_color_verification: Optional[bool] = None,
        color_score_weight: Optional[float] = None,
        enable_cold_start: Optional[bool] = None,
    ) -> None:
        """动态更新运行时度量检索与冷启动聚类配置。"""
        if gemm_accel is not None:
            self.gemm_accel = bool(gemm_accel)
        if use_hnsw is not None:
            self.use_hnsw = bool(use_hnsw)
        if hnsw_min_candidates is not None:
            self.hnsw_min_candidates = max(1, int(hnsw_min_candidates))
        if cluster_sim_threshold is not None:
            self.cold_start_clusterer.cluster_sim_threshold = float(cluster_sim_threshold)
        if min_cluster_samples is not None:
            self.cold_start_clusterer.min_cluster_samples = max(1, int(min_cluster_samples))
        eff_fuse = fuse_color_score if fuse_color_score is not None else enable_color_verification
        if eff_fuse is not None:
            self.fuse_color_score = bool(eff_fuse)
        if color_score_weight is not None:
            self.color_score_weight = max(0.0, min(1.0, float(color_score_weight)))
        if enable_cold_start is not None:
            self.enable_cold_start = bool(enable_cold_start)

    def _rebuild_hnsw_indexes(self) -> None:
        """同步全库 Faiss-HNSW 索引并清理分类子索引缓存 (仅在 use_hnsw 启用时构建，默认关闭避免白建图)。"""
        self._category_hnsw.clear()
        if not getattr(self, "use_hnsw", False):
            return
        self.hnsw_indexer.reset()
        if self.gallery.features.size > 0:
            self.hnsw_indexer.add(self.gallery.features)

    def _load_dinov2_hub(self):
        """按安全策略加载 torch.hub 的 DINOv2。
        优先从本地已缓存的 Torch Hub 目录加载（离线纯本地，零外网请求）；
        次选检查环境变量 SR_ALLOW_TORCH_HUB=1 允许联网加载；
        否则返回 None。
        """
        local_hub = Path(os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main"))
        if local_hub.exists():
            logger.info(f"从本地 Torch Hub 缓存离线加载 DINOv2: {local_hub}")
            return torch.hub.load(str(local_hub), 'dinov2_vits14', source='local', pretrained=True)

        if os.environ.get("SR_ALLOW_TORCH_HUB", "0") == "1":
            return torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')

        logger.info("未找到本地 Torch Hub 且未设置 SR_ALLOW_TORCH_HUB=1，跳过 DINOv2 远程下载")
        return None

    @staticmethod
    def _compute_file_sha256(file_path: Union[str, Path]) -> str:
        p = Path(file_path)
        if not p.is_file():
            return ""
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    def _compute_model_sha256(self) -> str:
        mp = getattr(self, "model_path", None)
        if mp is not None:
            digest = self._compute_file_sha256(mp)
            if digest:
                return digest
        return f"builtin:{getattr(self, 'backbone_type', 'unknown')}:{getattr(self, 'embedding_dim', 0)}"

    @staticmethod
    def _import_select_ort_providers():
        try:
            from core.infra.ort_providers import select_ort_providers
            return select_ort_providers
        except ImportError:
            from deep_metric.paths import get_app_dir
            app_dir = get_app_dir()
            if app_dir.is_dir() and str(app_dir) not in sys.path:
                sys.path.insert(0, str(app_dir))
                from core.infra.ort_providers import select_ort_providers
                return select_ort_providers
            raise

    def _load_onnx_session(self, onnx_path: Path) -> None:
        """加载 ONNX Runtime 推理会话并设置线程/图优化及 Provider 回退链（统一委托至 core.infra.ort_providers）。"""
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, int(getattr(self, "cpu_threads", 4)))
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        dev_str = str(getattr(self, "device", "cpu")).strip().lower()
        try:
            select_ort_providers = self._import_select_ort_providers()
            providers = list(select_ort_providers(dev_str))
        except Exception:
            providers = ["CPUExecutionProvider"]
        if not providers:
            providers = ["CPUExecutionProvider"]
        if any(p == "DmlExecutionProvider" for p in providers):
            sess_opts.enable_mem_pattern = False

        try:
            self.ort_session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
        except Exception as e:
            logger.warning(f"ONNX Provider 加载回退到 CPU: {e}")
            self.ort_session = ort.InferenceSession(
                str(onnx_path), sess_options=sess_opts, providers=['CPUExecutionProvider']
            )
        self._ort_input_names = tuple(inp.name for inp in self.ort_session.get_inputs())
        self.backend = "onnx"
        active_prov = self.ort_session.get_providers()[0] if self.ort_session.get_providers() else "CPU"
        logger.info(
            f"度量学习引擎初始化成功 [ONNX Runtime ({active_prov}), "
            f"threads={sess_opts.intra_op_num_threads}] - {onnx_path}"
        )

    def switch_device(self, device: str, cpu_threads: Optional[int] = None) -> None:
        """动态切换度量推理设备 ('cpu' / 'cuda:0') 与 CPU 线程数。"""
        dev_str = str(device or "cpu").strip()
        if dev_str.lower().startswith("cuda") and _cuda_available():
            target_device = dev_str if ":" in dev_str else "cuda:0"
        else:
            target_device = "cpu"

        threads_changed = False
        if cpu_threads is not None:
            new_threads = max(1, int(cpu_threads))
            threads_changed = new_threads != getattr(self, "cpu_threads", 4)
            self.cpu_threads = new_threads

        if (
            target_device == getattr(self, "device", "cpu")
            and not threads_changed
            and (self.model is not None or self.ort_session is not None)
        ):
            return

        self.device = target_device
        self.model = None
        self.ort_session = None
        self._ort_input_names = ()
        self.backend = None
        if target_device == "cpu" and _cuda_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        self._init_model()
        logger.info(f"DeepMetricEngine 设备已切换 -> device={self.device}, cpu_threads={self.cpu_threads}, backend={self.backend}")

    @staticmethod
    def _empty_cuda_cache() -> None:
        """清空 PyTorch CUDA 缓存分配器并回收跨进程 IPC 显存句柄（无 CUDA 时静默跳过）。"""
        try:
            if _cuda_available():
                torch.cuda.empty_cache()
                ipc_collect = getattr(torch.cuda, "ipc_collect", None)
                if callable(ipc_collect):
                    try:
                        ipc_collect()
                    except Exception:
                        pass
        except Exception:
            pass

    def release(self) -> None:
        """释放模型 / ONNX 会话 / 素材库特征索引与 CUDA 显存缓存（幂等，可重复调用）。

        供对局停止、识别器热切换或引擎服务清理时彻底归还 DINOv2 常驻显存，
        杜绝「停止后仍被 CUDA 独占」与「双识别器显存翻倍」。
        """
        self.model = None
        self.ort_session = None
        self._ort_input_names = ()
        self.backend = None
        # 断开素材库特征矩阵 / 类别索引引用，让大规模 numpy 缓存可被 GC 立即回收
        self.gallery = None
        for cache_name in (
            "_category_cache",
            "_category_centering",
            "_category_hnsw",
            "last_provisional_labels",
        ):
            cache = getattr(self, cache_name, None)
            clear = getattr(cache, "clear", None)
            if callable(clear):
                try:
                    clear()
                except Exception:
                    pass
        indexer = getattr(self, "hnsw_indexer", None)
        reset = getattr(indexer, "reset", None)
        if callable(reset):
            try:
                reset()
            except Exception:
                pass
        gc.collect()
        self._empty_cuda_cache()
        logger.info("DeepMetricEngine 资源已释放（模型 / ORT 会话 / 特征缓存 / CUDA 缓存）")

    def _init_model(self):
        """初始化推理模型后端 (尊重显式 model_path，支持 DINOv2、MobileNetV3 与 ONNX)"""
        # 0. 若调用方显式指定了 model_path，优先按其格式与权重加载，不被默认路径覆盖
        if self._explicit_model:
            if not self.model_path.exists():
                raise FileNotFoundError(f"显式指定的度量模型路径不存在: {self.model_path}")
            if self.model_path.suffix.lower() == ".onnx":
                self._load_onnx_session(self.model_path)
                return
            if self.backbone_type == "mobilenet_v3":
                net = MetricEmbeddingNet(embedding_dim=self.embedding_dim, pretrained=False)
                state_dict = torch.load(self.model_path, map_location="cpu", weights_only=True)
                net.load_state_dict(state_dict, strict=True)
                net.to(self.device)
                net.eval()
                self.model = net
                self.backend = f"pytorch_{self.device}"
                logger.info(f"已加载显式指定的 PyTorch 度量模型 [{self.backend}]: {self.model_path}")
                return

        # 1. 优先使用原生 PyTorch CUDA 加速 (带 AMP FP16，充分利用 NVIDIA RTX 独显算力，彻底免去 ONNX DLL 依赖隐患)
        if not self._explicit_model and self.device.startswith("cuda") and self.backbone_type == "dinov2":
            logger.info("正在加载 DINOv2-Small 视觉基础模型 (原生 PyTorch CUDA + AMP FP16)...")
            try:
                net = self._load_dinov2_hub()
                if net is not None:
                    net.to(self.device)
                    net.eval()
                    self.model = net
                    self.backend = f"dinov2_{self.device}"
                    logger.info(f"🚀 DINOv2-Small 原生 GPU 深度度量引擎初始化成功 [{self.backend}] - 嵌入维度: {self.embedding_dim}")
                    return
                logger.warning("DINOv2 GPU 加载被跳过，回退至 ONNX/CPU")
            except Exception as e:
                logger.warning(f"PyTorch DINOv2 GPU 加载异常，尝试回退至 ONNX/CPU: {e}")

        # 2. DINOv2 次选使用本地 dinov2_vits14.onnx (仅未显式指定 model_path 时)
        if not self._explicit_model and self.backbone_type == "dinov2" and self.dinov2_onnx_path.exists():
            self.model_path = self.dinov2_onnx_path

        # 2b. MobileNetV3 优先使用本地蒸馏版 metric_mobilenetv3.onnx (CPU/DirectML/GPU 通用高速)
        if not self._explicit_model and self.backbone_type == "mobilenet_v3" and self.onnx_model_path.exists():
            self.model_path = self.onnx_model_path

        # 3. 若指定为 .onnx 模型且存在 (轻量 ONNX 推理)
        if str(self.model_path).endswith(".onnx") and os.path.exists(self.model_path):
            self._load_onnx_session(self.model_path)
            return

        # 4. DINOv2 视觉基础模型 (PyTorch Hub 兜底；默认仅本地 ONNX，联网需显式授权)
        if self.backbone_type == "dinov2":
            logger.info("正在加载 DINOv2-Small 视觉基础模型 (dinov2_vits14)...")
            try:
                net = self._load_dinov2_hub()
                if net is None:
                    raise RuntimeError("torch.hub 联网加载被禁用（未设置 SR_ALLOW_TORCH_HUB=1）")
                net.to(self.device)
                net.eval()
                self.model = net
                self.backend = f"dinov2_{self.device}"
                logger.info(f"DINOv2-Small 度量学习引擎初始化成功 [{self.backend}] - 嵌入维度: {self.embedding_dim}")
                return
            except Exception as e:
                logger.warning(f"加载 DINOv2 失败，降级回退至 MobileNetV3: {e}")
                self.backbone_type = "mobilenet_v3"
                self.embedding_dim = 576
                self.input_size = (128, 128)
                if self.onnx_model_path.exists():
                    self.model_path = self.onnx_model_path
                    self._load_onnx_session(self.model_path)
                    return

        # 5. 默认使用 PyTorch MobileNetV3 模型
        try:
            has_local_pt = self.pt_model_path.exists()
            net = MetricEmbeddingNet(embedding_dim=self.embedding_dim, pretrained=not has_local_pt)
            # BUG-YOLO-02 修复：仅在确无本地权重 (全新初始化) 时允许首次落盘；
            # 严禁因加载异常而覆写原仓库权重路径。
            need_save = not has_local_pt
            if has_local_pt:
                try:
                    # 安全加固：仅允许加载纯权重张量，禁止 pickle 任意对象反序列化
                    state_dict = torch.load(self.pt_model_path, map_location="cpu", weights_only=True)
                    net.load_state_dict(state_dict, strict=True)
                    logger.info(f"已成功加载本地度量模型权重: {self.pt_model_path}")
                except Exception as e:
                    # 异常回退：打印明确错误日志，绝不 torch.save 写回原模型路径，
                    # 改用当前全新初始化网络继续运行。
                    logger.error(
                        f"加载本地度量模型权重失败 (绝不覆写原路径): {self.pt_model_path} - {e}"
                    )
                    need_save = False

            if need_save:
                # 仅首次全新初始化：先写临时文件再原子替换，避免中断写坏原权重。
                self.models_dir.mkdir(parents=True, exist_ok=True)
                tmp_path = self.pt_model_path.with_suffix(self.pt_model_path.suffix + ".tmp")
                try:
                    torch.save(net.state_dict(), tmp_path)
                    os.replace(tmp_path, self.pt_model_path)
                    logger.info(f"度量模型初始权重已落盘: {self.pt_model_path}")
                except Exception as e:
                    logger.warning(f"度量模型初始权重落盘失败 (继续内存运行): {e}")

            net.to(self.device)
            net.eval()
            self.model = net
            self.backend = f"pytorch_{self.device}"
            logger.info(f"度量学习引擎初始化成功 [{self.backend}] - 嵌入维度: {net.embedding_dim}")
        except Exception as e:
            logger.error(f"初始化 PyTorch 度量模型失败: {e}")
            raise

    @staticmethod
    def extract_color_histogram(image: np.ndarray, bins: Tuple[int, int] = (18, 8)) -> np.ndarray:
        """
        方案 4：提取排除暗部背景/纯黑干扰的 2D (H, S) 归一化颜色直方图
        用于辅助特征度量比对，惩罚反差色假阳性匹配。
        """
        if image is None or image.size == 0:
            return np.zeros(bins, dtype=np.float32)
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        # 排除暗部背景与透明底噪点 (V > 25, S > 20) — 单次 C++ SIMD inRange
        mask_u8 = cv2.inRange(hsv, (0, 21, 26), (180, 255, 255))
        eff_mask = mask_u8 if cv2.countNonZero(mask_u8) > 0 else None
        hist = cv2.calcHist([hsv], [0, 1], eff_mask, list(bins), [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
        return hist.astype(np.float32)

    @staticmethod
    def extract_spatial_color_histogram(
        image: np.ndarray,
        category: Optional[str] = None,
        bins: Tuple[int, int] = (12, 6),
    ) -> np.ndarray:
        """提取核心主体区 2x2 空间分块 HSV 直方图并 L2 归一化 (288 维)，区分色彩空间布局。"""
        out_dim = 4 * bins[0] * bins[1]
        if image is None or image.size == 0:
            return np.zeros((out_dim,), dtype=np.float32)
        core = crop_core_region(image, category)
        if core is None or core.size == 0:
            return np.zeros((out_dim,), dtype=np.float32)
        if core.ndim == 2:
            core = cv2.cvtColor(core, cv2.COLOR_GRAY2BGR)
        elif core.shape[2] == 4:
            core = cv2.cvtColor(core, cv2.COLOR_BGRA2BGR)
        hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
        mask_u8 = cv2.inRange(hsv, (0, 20, 24), (180, 255, 255))
        ch, cw = hsv.shape[:2]
        mh, mw = max(1, ch // 2), max(1, cw // 2)
        quads = (
            (hsv[:mh, :mw], mask_u8[:mh, :mw]),
            (hsv[:mh, mw:], mask_u8[:mh, mw:]),
            (hsv[mh:, :mw], mask_u8[mh:, :mw]),
            (hsv[mh:, mw:], mask_u8[mh:, mw:]),
        )
        parts: List[np.ndarray] = []
        for q_hsv, q_mask in quads:
            if q_hsv.size == 0:
                parts.append(np.zeros((bins[0] * bins[1],), dtype=np.float32))
                continue
            eff_m = q_mask if cv2.countNonZero(q_mask) > 0 else None
            h_q = cv2.calcHist([q_hsv], [0, 1], eff_m, list(bins), [0, 180, 0, 256]).reshape(-1)
            s = float(h_q.sum())
            if s > 1e-6:
                h_q = h_q / s
            parts.append(h_q.astype(np.float32))
        vec = np.concatenate(parts, axis=0)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec = vec / norm
        return vec.astype(np.float32)

    @staticmethod
    def extract_core_structure_vector(
        image: np.ndarray,
        category: Optional[str] = None,
        grid_size: int = 24,
    ) -> np.ndarray:
        """提取核心主体区 24x24 CIELAB 零均值单位范数结构向量 (1728 维)，点积即为多通道 ZNCC。"""
        out_dim = grid_size * grid_size * 3
        if image is None or image.size == 0:
            return np.zeros((out_dim,), dtype=np.float32)
        core = crop_core_region(image, category)
        if core is None or core.size == 0:
            return np.zeros((out_dim,), dtype=np.float32)
        if core.ndim == 2:
            core = cv2.cvtColor(core, cv2.COLOR_GRAY2BGR)
        elif core.shape[2] == 4:
            core = cv2.cvtColor(core, cv2.COLOR_BGRA2BGR)
        resized = cv2.resize(core, (grid_size, grid_size), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB).astype(np.float32)
        # 逐通道去均值并统一权重，抵抗亮度偏移同时保留色彩与明暗结构
        ch_weights = (0.55, 0.225, 0.225)
        parts: List[np.ndarray] = []
        for c_idx, cw_val in enumerate(ch_weights):
            ch = lab[:, :, c_idx].reshape(-1)
            ch = ch - float(ch.mean())
            cn = float(np.linalg.norm(ch))
            if cn > 1e-5:
                ch = (ch / cn) * float(np.sqrt(cw_val))
            else:
                ch = np.zeros_like(ch)
            parts.append(ch)
        vec = np.concatenate(parts, axis=0).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec = vec / norm
        return vec

    @staticmethod
    def extract_lab_ab_histogram(
        image: np.ndarray,
        category: Optional[str] = None,
        bins: Tuple[int, int] = (12, 12),
    ) -> np.ndarray:
        """提取核心主体区 CIELAB a/b 2D 色度直方图 (144 维 L2 归一化), 辅助区分同亮异色装备。"""
        out_dim = int(bins[0]) * int(bins[1])
        if image is None or image.size == 0:
            return np.zeros((out_dim,), dtype=np.float32)
        core = crop_core_region(image, category)
        if core is None or core.size == 0:
            return np.zeros((out_dim,), dtype=np.float32)
        if core.ndim == 2:
            core = cv2.cvtColor(core, cv2.COLOR_GRAY2BGR)
        elif core.shape[2] == 4:
            core = cv2.cvtColor(core, cv2.COLOR_BGRA2BGR)
        lab = cv2.cvtColor(core, cv2.COLOR_BGR2LAB)
        l_ch = lab[:, :, 0]
        mask_u8 = (l_ch > 20).astype(np.uint8) * 255
        eff_mask = mask_u8 if cv2.countNonZero(mask_u8) > 0 else None
        hist = cv2.calcHist([lab], [1, 2], eff_mask, list(bins), [0, 256, 0, 256]).reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(hist))
        if norm > 1e-6:
            hist = hist / norm
        return np.ascontiguousarray(hist, dtype=np.float32)

    @staticmethod
    def extract_sobel_hog_descriptor(
        image: np.ndarray,
        category: Optional[str] = None,
        grid: int = 8,
        orient_bins: int = 8,
    ) -> np.ndarray:
        """提取核心主体区 8x8 Sobel-HOG 梯度方向描述子 (512 维 L2 归一化), 区分同色系不同轮廓装备图标。"""
        out_dim = int(grid) * int(grid) * int(orient_bins)
        if image is None or image.size == 0:
            return np.zeros((out_dim,), dtype=np.float32)
        core = crop_core_region(image, category)
        if core is None or core.size == 0:
            return np.zeros((out_dim,), dtype=np.float32)
        if core.ndim == 2:
            gray = core
        elif core.shape[2] == 4:
            gray = cv2.cvtColor(core, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
        cell_px = 4
        side = int(grid) * cell_px
        gray_r = cv2.resize(gray, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32)
        gx = cv2.Sobel(gray_r, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_r, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        ang = np.mod(np.arctan2(gy, gx), np.pi) * (float(orient_bins) / np.pi)
        bin_idx = np.clip(np.floor(ang).astype(np.int32), 0, orient_bins - 1)
        desc = np.zeros((grid, grid, orient_bins), dtype=np.float32)
        for gy_i in range(grid):
            y0, y1 = gy_i * cell_px, (gy_i + 1) * cell_px
            for gx_i in range(grid):
                x0, x1 = gx_i * cell_px, (gx_i + 1) * cell_px
                b_patch = bin_idx[y0:y1, x0:x1].reshape(-1)
                m_patch = mag[y0:y1, x0:x1].reshape(-1)
                np.add.at(desc[gy_i, gx_i], b_patch, m_patch)
        vec = desc.reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec = vec / norm
        return np.ascontiguousarray(vec, dtype=np.float32)

    @staticmethod
    def extract_shifted_core_structure_vectors(
        image: np.ndarray,
        category: Optional[str] = None,
        grid_size: int = 24,
        shifts: Tuple[Tuple[int, int], ...] = (
            (-2, -2), (-2, 0), (-2, 2),
            (0, -2), (0, 0), (0, 2),
            (2, -2), (2, 0), (2, 2),
        ),
    ) -> np.ndarray:
        """批量提取 ±2px 平移抗偏移 24x24 CIELAB 零均值单位结构矩阵 (N_shifts, 1728)。"""
        out_dim = grid_size * grid_size * 3
        if image is None or image.size == 0:
            return np.zeros((0, out_dim), dtype=np.float32)
        h, w = image.shape[:2]
        if h < 24 or w < 24:
            vec = DeepMetricEngine.extract_core_structure_vector(image, category=category, grid_size=grid_size)
            return vec.reshape(1, -1)
        bgr = image
        if bgr.ndim == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        elif bgr.shape[2] == 4:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)

        rx1, ry1, rx2, ry2 = CATEGORY_CORE_CROP_RATIOS.get(str(category or ""), (0.10, 0.10, 0.90, 0.90))
        x1 = max(0, min(w - 1, int(round(w * rx1))))
        y1 = max(0, min(h - 1, int(round(h * ry1))))
        x2 = max(x1 + 1, min(w, int(round(w * rx2))))
        y2 = max(y1 + 1, min(h, int(round(h * ry2))))
        if (x2 - x1) < 16 or (y2 - y1) < 16:
            x1, y1, x2, y2 = 0, 0, w, h

        cw_box = x2 - x1
        ch_box = y2 - y1
        max_dx = max(abs(dx) for dx, _ in shifts) if shifts else 0
        max_dy = max(abs(dy) for _, dy in shifts) if shifts else 0
        px1 = max(0, x1 - max_dx)
        py1 = max(0, y1 - max_dy)
        px2 = min(w, x2 + max_dx)
        py2 = min(h, y2 + max_dy)
        lab_roi = cv2.cvtColor(bgr[py1:py2, px1:px2], cv2.COLOR_BGR2LAB)
        rh, rw = lab_roi.shape[:2]
        rel_x1 = x1 - px1
        rel_y1 = y1 - py1
        patches = np.empty((len(shifts), grid_size * grid_size, 3), dtype=np.float32)
        for idx, (dx, dy) in enumerate(shifts):
            sx1 = max(0, min(rw - cw_box, rel_x1 + dx))
            sy1 = max(0, min(rh - ch_box, rel_y1 + dy))
            resized = cv2.resize(lab_roi[sy1:sy1 + ch_box, sx1:sx1 + cw_box], (grid_size, grid_size), interpolation=cv2.INTER_AREA)
            patches[idx] = resized.reshape(-1, 3)
        patches -= patches.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(patches, axis=1, keepdims=True)
        ch_sqrt = np.array([np.sqrt(0.55), np.sqrt(0.225), np.sqrt(0.225)], dtype=np.float32).reshape(1, 1, 3)
        patches = np.where(norms > 1e-5, (patches / np.maximum(norms, 1e-5)) * ch_sqrt, 0.0)
        out = np.transpose(patches, (0, 2, 1)).reshape(len(shifts), out_dim).astype(np.float32)
        v_norms = np.linalg.norm(out, axis=1, keepdims=True)
        out = np.where(v_norms > 1e-6, out / np.maximum(v_norms, 1e-6), out)
        return np.ascontiguousarray(out, dtype=np.float32)

    def _preprocess_chw(self, image: np.ndarray) -> np.ndarray:
        """图像归一化预处理核心：Resize + BGR->RGB + 融合 float32 仿射缩放 -> CHW。"""
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        target_w, target_h = self.input_size
        src_h, src_w = image.shape[:2]
        if src_h == target_h and src_w == target_w:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif src_h * src_w >= target_h * target_w:
            # 降采样时先缩放再转 RGB，减少无用像素的色彩空间转换
            resized_bgr = cv2.resize(image, self.input_size, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(img_rgb, self.input_size, interpolation=cv2.INTER_AREA)

        scale = getattr(self, "_norm_scale", None)
        bias = getattr(self, "_norm_bias", None)
        if scale is None or bias is None:
            scale = (1.0 / (255.0 * self.std)).astype(np.float32)
            bias = (-self.mean / self.std).astype(np.float32)
            self._norm_scale = scale
            self._norm_bias = bias

        normed = rgb.astype(np.float32)
        normed *= scale
        normed += bias
        return np.ascontiguousarray(normed.transpose(2, 0, 1))

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        图像归一化预处理：BGR -> RGB -> Resize -> 标准化 -> BCHW
        """
        return np.ascontiguousarray(self._preprocess_chw(image)[np.newaxis, ...])

    def _forward_batch(self, batch_arr: np.ndarray) -> np.ndarray:
        """统一执行单/多样本特征前向推理与 L2 归一化，返回 (N, embedding_dim) float32 矩阵。"""
        backend = self.backend or ""
        if backend.startswith("dinov2"):
            with torch.inference_mode():
                tensor = torch.from_numpy(batch_arr).to(self.device)
                if self.device.startswith("cuda"):
                    with torch.amp.autocast("cuda"):
                        raw_feats = self.model(tensor)
                else:
                    raw_feats = self.model(tensor)
                feats = F.normalize(raw_feats.float(), p=2, dim=1).cpu().numpy().astype(np.float32)
                del tensor, raw_feats
                return feats
        elif backend.startswith("pytorch"):
            with torch.inference_mode():
                tensor = torch.from_numpy(batch_arr).to(self.device)
                raw_feats = self.model(tensor)
                feats = raw_feats.cpu().numpy().astype(np.float32)
                del tensor, raw_feats
                return feats
        elif backend == "onnx":
            input_names = getattr(self, "_ort_input_names", ())
            if not input_names:
                input_names = tuple(inp.name for inp in self.ort_session.get_inputs())
                self._ort_input_names = input_names
            feed: Dict[str, Any] = {}
            for name in input_names:
                if name == "input":
                    feed["input"] = batch_arr
                elif name == "masks":
                    # DINOv2 ONNX 包含 masks 掩码输入，传入 False 全零布尔矩阵即可 (N, 1)
                    feed["masks"] = np.zeros((batch_arr.shape[0], 1), dtype=bool)
                else:
                    feed[name] = batch_arr

            raw_out = self.ort_session.run(None, feed)[0]
            # L2 归一化 (余弦相似度必须归一化为单位向量)
            norms = np.linalg.norm(raw_out, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            return (raw_out / norms).astype(np.float32)
        else:
            raise RuntimeError(f"未识别的推理后端: {self.backend}")

    def extract_feature(self, image: Union[str, Path, np.ndarray]) -> np.ndarray:
        """
        提取单张图像的归一化特征向量
        :param image: 图片路径或 numpy ndarray 图像
        :return: (embedding_dim,) numpy float32 特征向量
        """
        if isinstance(image, (str, Path)):
            image = imread_unicode(image)
        if image is None or image.size == 0:
            return np.zeros(self.embedding_dim, dtype=np.float32)

        input_batch = self.preprocess(image)
        return self._forward_batch(input_batch)[0]

    def extract_features_batch(self, images: List[Union[str, Path, np.ndarray]]) -> np.ndarray:
        """批量提取特征矩阵 (N, embedding_dim)，安全跳过空图像与无效路径"""
        if not images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        out = np.zeros((len(images), self.embedding_dim), dtype=np.float32)
        valid_indices: List[int] = []
        valid_imgs: List[np.ndarray] = []

        for idx, img in enumerate(images):
            if isinstance(img, (str, Path)):
                img = imread_unicode(img)
            if img is None or not isinstance(img, np.ndarray) or img.size == 0:
                continue
            valid_indices.append(idx)
            valid_imgs.append(img)

        if not valid_indices:
            return out

        target_w, target_h = self.input_size
        batch_arr = np.empty((len(valid_imgs), 3, target_h, target_w), dtype=np.float32)
        for row_idx, img in enumerate(valid_imgs):
            batch_arr[row_idx] = self._preprocess_chw(img)

        feats = self._forward_batch(batch_arr)
        for out_row, orig_idx in enumerate(valid_indices):
            out[orig_idx] = feats[out_row]
        return out

    def _get_season_manager(self) -> Optional[Any]:
        """缓存获取 core.season.manager.get_season_manager，避免高频重复导入。"""
        if not getattr(self, "_season_mgr_checked", False):
            self._season_mgr_checked = True
            try:
                from core.season.manager import get_season_manager
                self._season_mgr_cache = get_season_manager
            except Exception:
                self._season_mgr_cache = None
        getter = getattr(self, "_season_mgr_cache", None)
        if getter is None:
            return None
        try:
            return getter()
        except Exception:
            return None

    def _resolve_canonical_label(
        self,
        raw_label: str,
        category: Optional[str] = None,
        season_mgr: Optional[Any] = None,
    ) -> Optional[str]:
        """统一通过外部 label_resolver 或赛季管理器解析规范名称。"""
        if self.label_resolver is not None:
            try:
                return self.label_resolver(raw_label, category)
            except Exception:
                return None
        mgr = season_mgr if season_mgr is not None else self._get_season_manager()
        if mgr is None:
            return None
        try:
            if category == "items":
                return mgr.resolve_equipment_name(raw_label)
            return mgr.resolve_character_name(raw_label)
        except Exception:
            return None

    @staticmethod
    def _normalize_roster_filter(valid_labels: Optional[Any]) -> Optional[Set[str]]:
        """规范化当季有效标签集合，支持列表/集合/字典等输入。"""
        if valid_labels is None:
            return None
        items = valid_labels.keys() if isinstance(valid_labels, dict) else valid_labels
        norm: Set[str] = set()
        for raw in items:
            s = str(raw or "").strip()
            if not s:
                continue
            norm.add(s.lower())
            canon = get_canonical_label(s).strip().lower()
            if canon:
                norm.add(canon)
        return norm

    def _snapshot_unfiltered_gallery(self) -> None:
        """保存未裁剪前的全量内存索引视图，供动态切换赛季过滤器恢复。"""
        self._unfiltered_gallery_state = (
            self.gallery.features,
            self.gallery.core_features,
            list(self.gallery.labels),
            list(self.gallery.canonical_labels),
            list(self.gallery.categories),
            list(self.gallery.file_paths),
        )

    def _restore_unfiltered_gallery(self) -> None:
        if self._unfiltered_gallery_state is None:
            return
        if len(self._unfiltered_gallery_state) == 6:
            feats, core_feats, labels, canon_labels, cats, paths = self._unfiltered_gallery_state
        else:
            feats, labels, canon_labels, cats, paths = self._unfiltered_gallery_state
            core_feats = np.empty((0, self.embedding_dim), dtype=np.float32)
        self.gallery.features = feats
        self.gallery.core_features = core_feats
        self.gallery.labels = list(labels)
        self.gallery.canonical_labels = list(canon_labels)
        self.gallery.categories = list(cats)
        self.gallery.file_paths = list(paths)

    @staticmethod
    def _is_empty_template_label(raw_label: str, canonical_label: str) -> bool:
        low_raw = raw_label.lower()
        low_canon = canonical_label.lower()
        return ("empty" in low_raw) or ("empty" in low_canon) or ("空" in raw_label) or ("空" in canonical_label)

    def _apply_active_roster_filter(self) -> None:
        """Pruning 1: 按当前赛季白名单在内存中裁剪过期角色模板，保留 empty/items 与单类零模板安全回退。"""
        roster = getattr(self, "_active_roster_filter", None)
        if not roster or self.gallery.features.shape[0] == 0:
            return

        season_mgr = self._get_season_manager() if self.label_resolver is None else None

        cat_all_indices: Dict[str, List[int]] = {}
        cat_matched_indices: Dict[str, List[int]] = {}
        cat_empty_indices: Dict[str, List[int]] = {}
        cat_nonempty_hits: Dict[str, int] = {}

        for i, (raw_lbl, canon_lbl, cat) in enumerate(
            zip(self.gallery.labels, self.gallery.canonical_labels, self.gallery.categories)
        ):
            cat_str = str(cat or "")
            cat_all_indices.setdefault(cat_str, []).append(i)

            raw_s = str(raw_lbl or "").strip()
            canon_s = str(canon_lbl or "").strip()
            if self._is_empty_template_label(raw_s, canon_s):
                cat_empty_indices.setdefault(cat_str, []).append(i)
                cat_matched_indices.setdefault(cat_str, []).append(i)
                continue

            candidates = {raw_s.lower(), canon_s.lower()}
            resolved = self._resolve_canonical_label(raw_s, cat_str, season_mgr=season_mgr)
            if not resolved and canon_s != raw_s:
                resolved = self._resolve_canonical_label(canon_s, cat_str, season_mgr=season_mgr)

            if resolved:
                res_low = str(resolved).strip().lower()
                if res_low:
                    candidates.add(res_low)
                    candidates.add(get_canonical_label(res_low))

            if any(c in roster for c in candidates if c):
                cat_matched_indices.setdefault(cat_str, []).append(i)
                cat_nonempty_hits[cat_str] = cat_nonempty_hits.get(cat_str, 0) + 1

        keep_set: Set[int] = set()
        for cat_str, all_idxs in cat_all_indices.items():
            matched = cat_matched_indices.get(cat_str, [])
            nonempty_hits = cat_nonempty_hits.get(cat_str, 0)
            # 若某类别过滤后剩余 0 模板，或 items 仅收到角色白名单导致 0 装备命中，则安全保留该类别全量模板
            if not matched or (cat_str == "items" and nonempty_hits == 0):
                keep_set.update(all_idxs)
            else:
                keep_set.update(matched)

        kept_indices = sorted(keep_set)
        total_templates = len(self.gallery.labels)
        if len(kept_indices) == total_templates:
            return

        has_core = self.gallery.core_features.shape[0] == total_templates
        self.gallery.features = np.ascontiguousarray(self.gallery.features[kept_indices], dtype=np.float32)
        if has_core:
            self.gallery.core_features = np.ascontiguousarray(self.gallery.core_features[kept_indices], dtype=np.float32)
        self.gallery.labels = [self.gallery.labels[i] for i in kept_indices]
        self.gallery.canonical_labels = [self.gallery.canonical_labels[i] for i in kept_indices]
        self.gallery.categories = [self.gallery.categories[i] for i in kept_indices]
        self.gallery.file_paths = [self.gallery.file_paths[i] for i in kept_indices]
        logger.info(
            f"Pruning 1 (Active-Season Gallery): 保留 {len(kept_indices)}/{total_templates} 个有效模板"
        )

    def set_active_roster_filter(self, valid_labels: Optional[Any]) -> None:
        """设置当季有效角色/装备白名单并即时刷新内存素材库索引。"""
        self._active_roster_filter = self._normalize_roster_filter(valid_labels)
        if not hasattr(self, "gallery") or self.gallery is None:
            return
        if self._unfiltered_gallery_state is None and self.gallery.features.shape[0] > 0:
            self._snapshot_unfiltered_gallery()
        self._category_cache.clear()
        self._category_centering.clear()
        self._category_hnsw.clear()
        self._restore_unfiltered_gallery()
        self._apply_active_roster_filter()
        self._rebuild_hnsw_indexes()

    def refresh_gallery(self, force: bool = False):
        """
        扫描素材库目录 (gallery/)，重构或增量更新特征索引
        :param force: 是否强制全量重算
        """
        self._category_cache.clear()
        self._category_centering.clear()
        self._category_hnsw.clear()
        if hasattr(self, "model_sha256"):
            self.gallery.model_sha256 = self.model_sha256
        if getattr(self, "input_size", None):
            self.gallery.input_size = [int(self.input_size[0]), int(self.input_size[1])]
        if not force and self.gallery.is_cache_valid():
            if self.gallery.load_cache():
                self._snapshot_unfiltered_gallery()
                self._apply_active_roster_filter()
                self._rebuild_hnsw_indexes()
                return

        if not self.gallery_dir.exists():
            self.gallery.features = np.empty((0, self.embedding_dim), dtype=np.float32)
            self.gallery.core_features = np.empty((0, self.embedding_dim), dtype=np.float32)
            self.gallery.labels = []
            self.gallery.canonical_labels = []
            self.gallery.categories = []
            self.gallery.file_paths = []
            self.gallery.mtimes = {}
            self.gallery.skipped_mtimes = {}
            self._unfiltered_gallery_state = None
            with self.gallery._hist_lock:
                self.gallery.color_hists.clear()
                self.gallery.spatial_hists.clear()
                self.gallery.core_structs.clear()
                self.gallery.lab_hists.clear()
                self.gallery.sobel_hogs.clear()
            self.gallery.clear_cache()
            self._rebuild_hnsw_indexes()
            logger.info(f"素材库目录不存在，已清空索引: {self.gallery_dir}")
            return

        logger.info(f"正在扫描素材库目录构建度量特征索引: {self.gallery_dir}...")
        valid_extensions = VALID_IMAGE_EXTENSIONS
        new_labels = []
        new_categories = []
        new_paths = []
        new_mtimes = {}
        new_skipped_mtimes = {}
        precomputed_hists: Dict[str, np.ndarray] = {}
        precomputed_spatial: Dict[str, np.ndarray] = {}
        precomputed_structs: Dict[str, np.ndarray] = {}
        feat_chunks: List[np.ndarray] = []
        core_feat_chunks: List[np.ndarray] = []
        batch_imgs: List[np.ndarray] = []
        batch_core_imgs: List[np.ndarray] = []
        encode_batch_size = 32

        for sub_dir in sorted(self.gallery_dir.iterdir(), key=lambda p: p.name):
            if not sub_dir.is_dir():
                continue
            # 避免 low 目录联结 (Junction) 与 characters_low 产生重复扫描
            if sub_dir.name == "low" and (self.gallery_dir / "characters_low").exists():
                continue
            category = sub_dir.name
            for img_path in sorted(sub_dir.iterdir(), key=lambda p: p.name):
                if img_path.is_file() and img_path.suffix.lower() in valid_extensions:
                    resolved_str = str(img_path.resolve())
                    mtime_val = img_path.stat().st_mtime
                    img = imread_unicode(img_path)
                    if img is not None:
                        new_labels.append(img_path.stem)
                        new_categories.append(category)
                        new_paths.append(resolved_str)
                        new_mtimes[resolved_str] = mtime_val
                        precomputed_hists[resolved_str] = self.extract_color_histogram(img)
                        precomputed_spatial[resolved_str] = self.extract_spatial_color_histogram(img, category=category)
                        precomputed_structs[resolved_str] = self.extract_core_structure_vector(img, category=category)
                        batch_imgs.append(img)
                        batch_core_imgs.append(crop_core_region(img, category))
                        if len(batch_imgs) >= encode_batch_size:
                            feat_chunks.append(self.extract_features_batch(batch_imgs))
                            core_feat_chunks.append(self.extract_features_batch(batch_core_imgs))
                            batch_imgs.clear()
                            batch_core_imgs.clear()
                    else:
                        new_skipped_mtimes[resolved_str] = mtime_val

        if batch_imgs:
            feat_chunks.append(self.extract_features_batch(batch_imgs))
            core_feat_chunks.append(self.extract_features_batch(batch_core_imgs))
            batch_imgs.clear()
            batch_core_imgs.clear()

        if feat_chunks:
            feats = np.ascontiguousarray(np.vstack(feat_chunks), dtype=np.float32)
            core_feats = np.ascontiguousarray(np.vstack(core_feat_chunks), dtype=np.float32)
            self.gallery.features = feats
            self.gallery.core_features = core_feats
            self.gallery.labels = new_labels
            self.gallery.canonical_labels = [get_canonical_label(str(x)) for x in new_labels]
            self.gallery.categories = new_categories
            self.gallery.file_paths = new_paths
            self.gallery.mtimes = new_mtimes
            self.gallery.skipped_mtimes = new_skipped_mtimes
            with self.gallery._hist_lock:
                self.gallery.color_hists.clear()  # 索引重构时清理旧直方图缓存
                self.gallery.spatial_hists.clear()
                self.gallery.core_structs.clear()
                self.gallery.lab_hists.clear()
                self.gallery.sobel_hogs.clear()
            for fp, hist in precomputed_hists.items():
                self.gallery.set_color_histogram(fp, hist)
            for fp, sh in precomputed_spatial.items():
                self.gallery.set_spatial_histogram(fp, sh)
            for fp, st in precomputed_structs.items():
                self.gallery.set_core_struct(fp, st)
            self.gallery.save_cache(
                precomputed_hists=precomputed_hists,
                precomputed_spatial=precomputed_spatial,
                precomputed_structs=precomputed_structs,
            )
            self._snapshot_unfiltered_gallery()
            self._apply_active_roster_filter()
            self._rebuild_hnsw_indexes()
            logger.info(f"素材库索引构建完成！有效素材总数: {len(self.gallery.labels)} (含核心主体特征与空间结构索引)")
        else:
            # 完整重置空库，消除残留脏状态与旧缓存文件
            self.gallery.features = np.empty((0, self.embedding_dim), dtype=np.float32)
            self.gallery.core_features = np.empty((0, self.embedding_dim), dtype=np.float32)
            self.gallery.labels = []
            self.gallery.canonical_labels = []
            self.gallery.categories = []
            self.gallery.file_paths = []
            self.gallery.mtimes = {}
            self.gallery.skipped_mtimes = new_skipped_mtimes
            self._unfiltered_gallery_state = None
            with self.gallery._hist_lock:
                self.gallery.color_hists.clear()
                self.gallery.spatial_hists.clear()
                self.gallery.core_structs.clear()
                self.gallery.lab_hists.clear()
                self.gallery.sobel_hogs.clear()
            self.gallery.clear_cache()
            self._rebuild_hnsw_indexes()
            logger.info("素材库当前为空，已彻底清空全部特征索引并清理磁盘缓存。")

    def compare(self, imageA: Union[str, Path, np.ndarray], imageB: Union[str, Path, np.ndarray]) -> float:
        """
        计算两张图像的余弦相似度 (度量对比得分)
        :return: 相似度分值，范围 [-1.0, 1.0]，越接近 1.0 表示视觉特征越一致
        """
        fA = self.extract_feature(imageA)
        fB = self.extract_feature(imageB)
        cos_sim = float(np.dot(fA, fB))
        return round(cos_sim, 4)

    @staticmethod
    def _compute_centering_stats(
        feats: Optional[np.ndarray],
        canon_labels: List[str],
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """按类别计算均值向量与中心化 L2 归一化矩阵（抑制 DINOv2 锥体坍缩）。"""
        if feats is None or feats.ndim != 2 or feats.shape[0] < 6:
            return None, None
        if len(set(canon_labels)) < 4:
            return None, None
        mu = np.mean(feats, axis=0, keepdims=True).astype(np.float32)
        cf = feats - mu
        norms = np.linalg.norm(cf, axis=1, keepdims=True)
        if float(np.median(norms)) < 1e-4:
            return None, None
        cf = np.where(norms > 1e-5, cf / np.maximum(norms, 1e-5), feats).astype(np.float32)
        return mu, np.ascontiguousarray(cf, dtype=np.float32)

    def _get_category_centering(self, category: Optional[str]):
        if category in self._category_centering:
            return self._category_centering[category]
        sub_feats, _lbl, _paths, _cats, sub_canon, sub_core = self._get_category_candidates(category)
        mu_full, cen_full = self._compute_centering_stats(sub_feats, sub_canon)
        mu_core, cen_core = self._compute_centering_stats(sub_core, sub_canon)
        stats = (mu_full, cen_full, mu_core, cen_core)
        self._category_centering[category] = stats
        return stats

    @staticmethod
    def _center_queries(q_feats: np.ndarray, mu: np.ndarray) -> np.ndarray:
        qc = q_feats - mu
        norms = np.linalg.norm(qc, axis=1, keepdims=True)
        qc = np.where(norms > 1e-5, qc / np.maximum(norms, 1e-5), q_feats)
        return np.ascontiguousarray(qc, dtype=np.float32)

    @staticmethod
    def _blend_centered_sims(
        raw_sims: np.ndarray,
        cen_sims: np.ndarray,
        cat: Optional[str],
    ) -> np.ndarray:
        """平滑融合原始余弦与中心化余弦，保持既有门槛语义并拉开跨类混淆差距。"""
        alpha = 0.55 if cat == "items" else 0.50
        cen_clipped = np.clip(cen_sims, -0.25, 1.0)
        return ((1.0 - alpha) * raw_sims + alpha * cen_clipped).astype(np.float32)

    def _get_category_candidates(self, category: Optional[str]):
        """根据规范类别名获取候选特征与元数据子集，并按需构建类别 Faiss-HNSW 索引"""
        if category in self._category_cache:
            return self._category_cache[category]

        if not category:
            sub_paths = self.gallery.file_paths
            sub_canon = self.gallery.canonical_labels
            sub_core = (
                self.gallery.core_features
                if self.gallery.core_features.shape == self.gallery.features.shape and self.gallery.features.shape[0] > 0
                else None
            )
            res = (self.gallery.features, self.gallery.labels, sub_paths, self.gallery.categories, sub_canon, sub_core)
            self._category_cache[category] = res
            if self.use_hnsw and self.gallery.features.shape[0] > 0:
                self._category_hnsw[category] = self.hnsw_indexer
            return res

        if category == "characters":
            target_categories = {"characters", "characters_low", "characters_high"}
        elif category == "characters_low":
            target_categories = {"characters_low"}
        elif category == "characters_high":
            target_categories = {"characters_high", "characters"}
        else:
            target_categories = {category}

        indices = [i for i, cat in enumerate(self.gallery.categories) if cat in target_categories]
        if not indices:
            res = (np.empty((0, self.embedding_dim), dtype=np.float32), [], [], [], [], None)
            self._category_cache[category] = res
            return res

        sub_feats = np.ascontiguousarray(self.gallery.features[indices], dtype=np.float32)
        has_core = self.gallery.core_features.shape == self.gallery.features.shape and self.gallery.features.shape[0] > 0
        sub_core = np.ascontiguousarray(self.gallery.core_features[indices], dtype=np.float32) if has_core else None
        sub_paths = [self.gallery.file_paths[i] for i in indices]
        sub_canon = [self.gallery.canonical_labels[i] for i in indices]

        res = (
            sub_feats,
            [self.gallery.labels[i] for i in indices],
            sub_paths,
            [self.gallery.categories[i] for i in indices],
            sub_canon,
            sub_core,
        )
        self._category_cache[category] = res
        if self.use_hnsw and sub_feats.shape[0] > 0:
            sub_idx = FaissHNSWIndexer(
                dimension=self.embedding_dim,
                m_links=getattr(self, "hnsw_m", 32),
                ef_search=getattr(self, "hnsw_ef_search", 64),
            )
            sub_idx.add(sub_feats)
            self._category_hnsw[category] = sub_idx
        return res

    def batch_gemm_similarity(
        self,
        queries: np.ndarray,
        category: Optional[str] = None,
        *,
        cand_features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """使用 BLAS Level-3 GEMM 批量计算查询特征与候选库之间的余弦相似度矩阵 (N_q, N_cand)。"""
        q = np.ascontiguousarray(queries, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.size == 0:
            return np.empty((q.shape[0], 0), dtype=np.float32)

        cands = cand_features if cand_features is not None else self._get_category_candidates(category)[0]
        if cands is None or cands.size == 0:
            return np.empty((q.shape[0], 0), dtype=np.float32)
        cands_c = np.ascontiguousarray(cands, dtype=np.float32)
        return np.matmul(q, cands_c.T)

    def _compute_similarity_rows(
        self,
        q_feats: np.ndarray,
        cat: Optional[str],
        cand_features: np.ndarray,
        top_k: int,
    ) -> np.ndarray:
        """根据运行时配置选择 Faiss-HNSW 检索、BLAS GEMM 矩阵加速或逐行内积检索"""
        n_q = q_feats.shape[0]
        n_cand = cand_features.shape[0]
        if n_q == 0 or n_cand == 0:
            return np.empty((n_q, 0), dtype=np.float32)

        mu_full, cen_full, _mu_core, _cen_core = self._get_category_centering(cat)
        use_center = mu_full is not None and cen_full is not None and cen_full.shape == cand_features.shape

        if self.use_hnsw and (not self.gemm_accel or n_cand >= self.hnsw_min_candidates):
            indexer = self._category_hnsw.get(cat)
            if indexer is None:
                indexer = FaissHNSWIndexer(
                    dimension=self.embedding_dim,
                    m_links=getattr(self, "hnsw_m", 32),
                    ef_search=getattr(self, "hnsw_ef_search", 64),
                )
                indexer.add(cand_features)
                self._category_hnsw[cat] = indexer
            search_k = min(n_cand, max(top_k * 8, 32))
            sims_top, idxs_top = indexer.search(q_feats, top_k=search_k)
            sim_matrix = np.full((n_q, n_cand), -1.0, dtype=np.float32)
            q_cen = self._center_queries(q_feats, mu_full) if use_center else None
            for r in range(n_q):
                valid_mask = idxs_top[r] >= 0
                valid_cols = idxs_top[r][valid_mask]
                if use_center and q_cen is not None and valid_cols.size > 0:
                    cen_r = np.matmul(q_cen[r], cen_full[valid_cols].T)
                    sim_matrix[r, valid_cols] = self._blend_centered_sims(sims_top[r][valid_mask], cen_r, cat)
                else:
                    sim_matrix[r, valid_cols] = sims_top[r][valid_mask]
            return sim_matrix

        if self.gemm_accel:
            raw_matrix = self.batch_gemm_similarity(q_feats, cat, cand_features=cand_features)
        else:
            raw_matrix = np.empty((n_q, n_cand), dtype=np.float32)
            for r in range(n_q):
                raw_matrix[r] = np.dot(cand_features, q_feats[r])
        if use_center:
            q_cen = self._center_queries(q_feats, mu_full)
            cen_matrix = self.batch_gemm_similarity(q_cen, cat, cand_features=cen_full)
            return self._blend_centered_sims(raw_matrix, cen_matrix, cat)
        return raw_matrix

    def query_batch(
        self,
        crop_images: List[Union[str, Path, np.ndarray]],
        categories: Optional[Union[str, List[Optional[str]]]] = None,
        top_k: int = 3,
        min_similarity: float = 0.30,
        multiscale: bool = True,
        early_exit_thresh: float = 0.75,
        aggregate_canonical: bool = True,
        enable_color_verification: Optional[bool] = None,
        *,
        fuse_color_score: Optional[bool] = None,
        category: Optional[Union[str, List[Optional[str]]]] = None,
    ) -> List[List[Dict[str, Any]]]:
        """
        批量在素材库中检索一组卡牌/切片的最佳匹配项
        - 方法 1: Batch 批处理特征提取 (单次 GPU Forward 完成全切片)
        - 方法 2: 级联早停多尺度 (Cascade Early-Exit，高置信度跳过核心区)
        - 方案 4: HSV 颜色直方图空间门禁 (Color Histogram Verification，压制反差色误判)
        :param crop_images: 待识别的切片图像列表
        :param categories: 对应每个切片的类别筛选列表，或单个字符串广播
        :param top_k: 返回前 K 个候选目标
        :param min_similarity: 最小相似度置信度阈值
        :param multiscale: 是否启用多尺度核心区去噪提取
        :param early_exit_thresh: 早停阈值 (全图相似度 >= 此值时直接采纳，跳过核心区推理)
        :param aggregate_canonical: 是否将同名多版本模板聚合至规范主标签
        :param enable_color_verification: fuse_color_score 的兼容别名
        :param fuse_color_score: 是否启用 HSV 色彩直方图联合门禁 (规范参数名)
        :param category: categories 的兼容别名
        :return: 与 crop_images 严格对应的一组匹配结果列表
        """
        if not crop_images or self.gallery.features.shape[0] == 0:
            return [[] for _ in crop_images]

        eff_categories = categories if categories is not None else category
        if eff_categories is None or isinstance(eff_categories, str):
            cat_list = [eff_categories] * len(crop_images)
        else:
            cat_list = list(eff_categories)
            if len(cat_list) != len(crop_images):
                raise ValueError(
                    f"categories 长度 ({len(cat_list)}) 与 crop_images 长度 ({len(crop_images)}) 不匹配"
                )

        eff_color = (
            bool(fuse_color_score)
            if fuse_color_score is not None
            else (True if enable_color_verification is None else bool(enable_color_verification))
        )

        # 1. 规范化并加载图像
        mats = []
        for img in crop_images:
            if isinstance(img, (str, Path)):
                mats.append(imread_unicode(img))
            else:
                mats.append(img)

        valid_indices = [i for i, m in enumerate(mats) if m is not None and m.size > 0]
        if not valid_indices:
            return [[] for _ in crop_images]

        # 2. 批量提取全图特征 (方法 1: Single Batch Forward on GPU)
        valid_mats = [mats[i] for i in valid_indices]
        feats_full = self.extract_features_batch(valid_mats)

        # 3. 类别聚合相似度检索 (Faiss-HNSW / Level-3 BLAS GEMM)
        self.last_provisional_labels.clear()
        cat_to_k_indices: Dict[Optional[str], List[int]] = {}
        for k, orig_idx in enumerate(valid_indices):
            cat = cat_list[orig_idx]
            cat_to_k_indices.setdefault(cat, []).append(k)

        all_sims: List[np.ndarray] = [np.empty(0, dtype=np.float32) for _ in valid_indices]
        cand_meta_list: List[Any] = [None] * len(valid_indices)
        core_crops = []
        needs_core_list = []

        for cat, k_indices in cat_to_k_indices.items():
            cand_tuple = self._get_category_candidates(cat)
            cand_features = cand_tuple[0]
            cand_canon_labels = cand_tuple[4]
            cand_core_features = cand_tuple[5]
            for k in k_indices:
                cand_meta_list[k] = cand_tuple

            if cand_features.shape[0] == 0:
                continue

            q_sub = feats_full[k_indices]
            sim_matrix = self._compute_similarity_rows(q_sub, cat, cand_features, top_k=top_k)
            eff_exit = max(float(early_exit_thresh), 0.94) if cand_core_features is not None else float(early_exit_thresh)
            for row_idx, k in enumerate(k_indices):
                row_sims = sim_matrix[row_idx]
                all_sims[k] = row_sims
                if row_sims.size == 0:
                    continue
                best_j = int(np.argmax(row_sims))
                max_sim = float(row_sims[best_j])
                # 计算与不同规范标签次优项的 Margin，即便 Top-1 分数高，若 Margin 窄也必须进入核心区复核
                margin_12 = 1.0
                if row_sims.size >= 2 and cand_core_features is not None:
                    best_canon = cand_canon_labels[best_j]
                    k_top = min(row_sims.size, 8)
                    top_idxs = np.argpartition(-row_sims, k_top - 1)[:k_top]
                    top_idxs = top_idxs[np.argsort(-row_sims[top_idxs])]
                    for tj in top_idxs:
                        if cand_canon_labels[int(tj)] != best_canon:
                            margin_12 = max_sim - float(row_sims[int(tj)])
                            break

                orig_idx = valid_indices[k]
                m = mats[orig_idx]
                h, w = m.shape[:2]
                need_core = (
                    multiscale
                    and h >= 36
                    and w >= 36
                    and max_sim >= 0.25
                    and (max_sim < eff_exit or margin_12 < 0.08)
                )
                if need_core:
                    core_crop = crop_core_region(m, cat)
                    core_crops.append(core_crop)
                    needs_core_list.append(k)

        # 4. 若存在需要核心区判决的切片，执行第二轮单次 Batch 提取与核心-核心精准比对
        if core_crops:
            feats_core = self.extract_features_batch(core_crops)
            core_cat_groups: Dict[Optional[str], List[Tuple[int, int]]] = {}
            for j, k in enumerate(needs_core_list):
                orig_idx = valid_indices[k]
                cat = cat_list[orig_idx]
                core_cat_groups.setdefault(cat, []).append((j, k))

            for cat, group in core_cat_groups.items():
                cand_tuple = self._get_category_candidates(cat)
                cand_features = cand_tuple[0]
                cand_core_features = cand_tuple[5]
                if cand_features.shape[0] == 0:
                    continue
                j_indices = [g[0] for g in group]
                k_indices = [g[1] for g in group]
                q_core_sub = feats_core[j_indices]
                if cand_core_features is not None and cand_core_features.shape == cand_features.shape:
                    sim_core_matrix = self.batch_gemm_similarity(
                        q_core_sub, cat, cand_features=cand_core_features
                    )
                    _mu_full, _cen_full, mu_core, cen_core = self._get_category_centering(cat)
                    if mu_core is not None and cen_core is not None and cen_core.shape == cand_core_features.shape:
                        q_core_cen = self._center_queries(q_core_sub, mu_core)
                        cen_core_matrix = self.batch_gemm_similarity(q_core_cen, cat, cand_features=cen_core)
                        sim_core_matrix = self._blend_centered_sims(sim_core_matrix, cen_core_matrix, cat)
                    w_core = 0.65 if cat == "items" else 0.55
                    w_full = 1.0 - w_core
                    for row_idx, k in enumerate(k_indices):
                        all_sims[k] = (w_full * all_sims[k]) + (w_core * sim_core_matrix[row_idx])
                else:
                    sim_core_matrix = self._compute_similarity_rows(q_core_sub, cat, cand_features, top_k=top_k)
                    for row_idx, k in enumerate(k_indices):
                        all_sims[k] = np.maximum(all_sims[k], sim_core_matrix[row_idx])

        # 5. 排序、色彩门禁聚合及未知低置信目标冷启动增量聚类
        results: List[List[Dict[str, Any]]] = [[] for _ in crop_images]

        for k, orig_idx in enumerate(valid_indices):
            cand_features, sub_labels, sub_paths, sub_cats, sub_canonical_labels, _sub_core = cand_meta_list[k]
            similarities = all_sims[k]
            if similarities.size > 0:
                results[orig_idx] = self._build_query_results(
                    orig_img=mats[orig_idx],
                    similarities=similarities,
                    sub_labels=sub_labels,
                    sub_paths=sub_paths,
                    sub_cats=sub_cats,
                    sub_canonical_labels=sub_canonical_labels,
                    top_k=top_k,
                    min_similarity=min_similarity,
                    aggregate_canonical=aggregate_canonical,
                    enable_color_verification=eff_color,
                    fuse_color_score=eff_color,
                    query_category=cat_list[orig_idx],
                )

            top_raw = float(np.max(similarities)) if similarities.size > 0 else 0.0
            if not results[orig_idx] or top_raw < min_similarity:
                mat_cur = mats[orig_idx]
                std_sample = mat_cur[::2, ::2] if (mat_cur.shape[0] >= 8 and mat_cur.shape[1] >= 8) else mat_cur
                if self.enable_cold_start and float(np.std(std_sample)) > 8.0:
                    prov = self.cold_start_clusterer.observe(feats_full[k], mat_cur)
                    self.last_provisional_labels[orig_idx] = prov

        return results

    def _fuse_color_score(
        self,
        q_hist: Optional[np.ndarray],
        tpl_path: str,
        raw_sim: float,
        *,
        q_spatial: Optional[np.ndarray] = None,
        q_lab_hist: Optional[np.ndarray] = None,
        category: Optional[str] = None,
    ) -> Tuple[float, float]:
        """有界纯乘性色彩门禁（全局 HSV + 2x2 空间 HSV + CIELAB a/b 色度直方图），严禁高分加性抬升。"""
        w = self.color_score_weight
        if not self.fuse_color_score or w <= 0.0:
            return raw_sim, 1.0
        color_sim = 1.0
        fused_sim = raw_sim
        if q_hist is not None:
            tpl_hist = self.gallery.get_color_histogram(tpl_path)
            if tpl_hist is not None:
                c_correl = float(cv2.compareHist(q_hist, tpl_hist, cv2.HISTCMP_CORREL))
                global_color = max(0.0, c_correl)
                spatial_color = global_color
                if q_spatial is not None:
                    tpl_spatial = self.gallery.get_spatial_histogram(tpl_path, category=category)
                    if tpl_spatial is not None and tpl_spatial.shape == q_spatial.shape:
                        s_dot = float(np.dot(q_spatial, tpl_spatial))
                        if s_dot > 0.0:
                            spatial_color = min(1.0, max(0.0, s_dot))
                lab_color = None
                if q_lab_hist is not None:
                    tpl_lab = self.gallery.get_lab_histogram(tpl_path, category=category)
                    if tpl_lab is not None and tpl_lab.shape == q_lab_hist.shape:
                        l_dot = float(np.dot(q_lab_hist, tpl_lab))
                        lab_color = min(1.0, max(0.0, l_dot))
                if lab_color is not None:
                    color_sim = 0.35 * global_color + 0.40 * spatial_color + 0.25 * lab_color
                else:
                    color_sim = 0.45 * global_color + 0.55 * spatial_color
                # 纯有界乘性重排: 高色相似度仅给微幅乘性 tie-breaker (<=1+0.04*w), 严禁加性抬升低分
                if color_sim < 0.25:
                    mult = (1.0 - w) + w * color_sim
                elif color_sim >= 0.65:
                    mult = 1.0 + 0.16 * w * (color_sim - 0.65)
                else:
                    mid_w = 0.4 * w
                    mult = (1.0 - mid_w) + mid_w * color_sim
                fused_sim = max(0.0, min(1.0, raw_sim * mult))
        return fused_sim, color_sim

    def _fuse_structure_score(
        self,
        q_struct: Optional[np.ndarray],
        tpl_path: str,
        base_sim: float,
        *,
        q_hog: Optional[np.ndarray] = None,
        category: Optional[str] = None,
    ) -> Tuple[float, float]:
        """核心主体 24x24 Lab ZNCC + 8x8 Sobel-HOG 乘性精排，拉开同色系不同轮廓图标差距。"""
        if q_struct is None:
            return base_sim, 0.0
        tpl_struct = self.gallery.get_core_struct(tpl_path, category=category)
        if tpl_struct is None or tpl_struct.shape != q_struct.shape:
            return base_sim, 0.0
        st_dot = float(np.dot(q_struct, tpl_struct.astype(np.float32, copy=False)))
        lab_zncc = max(0.0, min(1.0, st_dot))
        struct_sim = lab_zncc
        if q_hog is not None and float(np.linalg.norm(q_hog)) > 1e-6:
            tpl_hog = self.gallery.get_sobel_hog(tpl_path, category=category)
            if tpl_hog is not None and tpl_hog.shape == q_hog.shape and float(np.linalg.norm(tpl_hog)) > 1e-6:
                hog_sim = max(0.0, min(1.0, float(np.dot(q_hog, tpl_hog))))
                struct_sim = 0.65 * lab_zncc + 0.35 * hog_sim
        struct_adj = self._compute_struct_adjustment(struct_sim, category=category)
        return max(0.0, min(1.0, base_sim * (1.0 + struct_adj))), struct_sim

    @staticmethod
    def _compute_struct_adjustment(struct_sim: float, *, category: Optional[str] = None) -> float:
        if category == "items":
            return max(-0.14, min(0.06, 0.22 * (struct_sim - 0.55)))
        if category == "characters_low":
            return max(-0.10, min(0.05, 0.14 * (struct_sim - 0.50)))
        return max(-0.08, min(0.04, 0.09 * (struct_sim - 0.50)))

    def _build_query_results(
        self,
        orig_img: Optional[np.ndarray],
        similarities: np.ndarray,
        sub_labels: List[str],
        sub_paths: List[str],
        sub_cats: List[str],
        sub_canonical_labels: List[str],
        top_k: int,
        min_similarity: float,
        aggregate_canonical: bool,
        enable_color_verification: Optional[bool] = None,
        *,
        fuse_color_score: Optional[bool] = None,
        query_category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """统一的排序、色彩门禁与核心结构 ZNCC 融合重排逻辑。"""
        sim_floor = min_similarity * 0.85 if min_similarity >= 0 else min_similarity * 1.15
        top_limit = max(top_k * 5, 16)

        valid_idx = np.flatnonzero(similarities >= sim_floor)
        if valid_idx.size == 0:
            return []

        if aggregate_canonical:
            grouped_sim: Dict[str, Tuple[int, float]] = {}
            for j_np in valid_idx:
                j = int(j_np)
                lbl = sub_canonical_labels[j]
                c_sim = float(similarities[j])
                if lbl not in grouped_sim or c_sim > grouped_sim[lbl][1]:
                    grouped_sim[lbl] = (j, c_sim)

            sorted_candidates = sorted(grouped_sim.items(), key=lambda x: x[1][1], reverse=True)
            evaluated = [
                (lbl, best_j, max_c_sim)
                for lbl, (best_j, max_c_sim) in sorted_candidates[:top_limit]
            ]
        else:
            valid_sims = similarities[valid_idx]
            if valid_idx.size > top_limit:
                part = np.argpartition(-valid_sims, top_limit - 1)[:top_limit]
                sub_order = part[np.argsort(-valid_sims[part])]
            else:
                sub_order = np.argsort(-valid_sims)
            evaluated = [
                (sub_labels[int(valid_idx[p])], int(valid_idx[p]), float(valid_sims[p]))
                for p in sub_order
            ]

        eff_color = (
            bool(fuse_color_score)
            if fuse_color_score is not None
            else (True if enable_color_verification is None else bool(enable_color_verification))
        )
        should_verify_color = (
            orig_img is not None
            and eff_color
            and self.fuse_color_score
            and self.color_score_weight > 0.0
            and bool(evaluated)
        )
        eff_q_cat = query_category or (sub_cats[evaluated[0][1]] if evaluated else None)
        q_hist = self.extract_color_histogram(orig_img) if should_verify_color else None
        q_spatial = (
            self.extract_spatial_color_histogram(orig_img, category=eff_q_cat)
            if should_verify_color
            else None
        )
        q_lab_hist = (
            self.extract_lab_ab_histogram(orig_img, category=eff_q_cat)
            if should_verify_color
            else None
        )
        q_struct = (
            self.extract_core_structure_vector(orig_img, category=eff_q_cat)
            if (orig_img is not None and bool(evaluated) and orig_img.shape[0] >= 24 and orig_img.shape[1] >= 24)
            else None
        )
        q_hog = (
            self.extract_sobel_hog_descriptor(orig_img, category=eff_q_cat)
            if (orig_img is not None and bool(evaluated) and orig_img.shape[0] >= 24 and orig_img.shape[1] >= 24)
            else None
        )

        scored_items: List[Dict[str, Any]] = []
        for display_name, best_j, raw_sim in evaluated:
            raw_lbl = sub_labels[best_j]
            tpl_path = sub_paths[best_j]
            tpl_cat = sub_cats[best_j]
            fused_sim, color_sim = self._fuse_color_score(
                q_hist,
                tpl_path,
                raw_sim,
                q_spatial=q_spatial,
                q_lab_hist=q_lab_hist,
                category=tpl_cat or eff_q_cat,
            )
            base_sim = fused_sim
            fused_sim, struct_sim = self._fuse_structure_score(
                q_struct,
                tpl_path,
                base_sim,
                q_hog=q_hog,
                category=tpl_cat or eff_q_cat,
            )
            scored_items.append({
                "name": display_name,
                "canonical_name": sub_canonical_labels[best_j],
                "variant_name": raw_lbl,
                "category": tpl_cat,
                "similarity": fused_sim,
                "_base_sim": base_sim,
                "raw_similarity": round(raw_sim, 4),
                "color_similarity": color_sim,
                "struct_similarity": round(struct_sim, 4),
                "template_path": tpl_path,
            })

        scored_items.sort(key=lambda x: x["similarity"], reverse=True)

        # Top-K ±2px 抗偏移核心区 Lab ZNCC 精排重排（零磁盘热路径 I/O，单帧 <1ms）
        if (
            orig_img is not None
            and orig_img.shape[0] >= 24
            and orig_img.shape[1] >= 24
            and scored_items
        ):
            prelim_top1 = float(scored_items[0]["similarity"])
            prelim_margin = 1.0
            top1_c = scored_items[0]["canonical_name"]
            for nxt in scored_items[1:]:
                if nxt["canonical_name"] != top1_c:
                    prelim_margin = max(0.0, prelim_top1 - float(nxt["similarity"]))
                    break
            should_shift_rerank = (
                eff_q_cat in ("items", "characters_low")
                or prelim_top1 < 0.94
                or prelim_margin < 0.12
            )
            if should_shift_rerank:
                rerank_targets: List[Tuple[Dict[str, Any], np.ndarray]] = []
                seen_canons: Set[str] = set()
                for item in scored_items:
                    c_name = item["canonical_name"]
                    if c_name in seen_canons:
                        continue
                    seen_canons.add(c_name)
                    t_vec = self.gallery.get_core_struct(
                        item["template_path"],
                        category=item["category"] or eff_q_cat,
                    )
                    if t_vec is not None and t_vec.size == 24 * 24 * 3:
                        rerank_targets.append((item, t_vec.astype(np.float32, copy=False)))
                    if len(rerank_targets) >= 5:
                        break
                if rerank_targets:
                    q_shifts = self.extract_shifted_core_structure_vectors(orig_img, category=eff_q_cat)
                    if q_shifts.shape[0] > 0:
                        t_mat = np.vstack([t for _, t in rerank_targets])
                        best_znccs = np.max(np.matmul(q_shifts, t_mat.T), axis=0)
                        for (item, _), zncc_val in zip(rerank_targets, best_znccs):
                            s_sim = max(0.0, min(1.0, float(zncc_val)))
                            s_adj = self._compute_struct_adjustment(
                                s_sim, category=item["category"] or eff_q_cat
                            )
                            item["struct_similarity"] = round(s_sim, 4)
                            item["similarity"] = max(0.0, min(1.0, float(item["_base_sim"]) * (1.0 + s_adj)))
                        scored_items.sort(key=lambda x: x["similarity"], reverse=True)

        top1_margin = 1.0
        if scored_items:
            top1_canon = scored_items[0]["canonical_name"]
            found_other = False
            for nxt in scored_items[1:]:
                if nxt["canonical_name"] != top1_canon:
                    top1_margin = max(0.0, float(scored_items[0]["similarity"]) - float(nxt["similarity"]))
                    found_other = True
                    break
            if not found_other and similarities.size >= 2:
                other_sims = [float(similarities[j]) for j, cl in enumerate(sub_canonical_labels) if cl != top1_canon]
                if other_sims:
                    top1_margin = max(0.0, float(scored_items[0]["similarity"]) - max(other_sims))

        query_res: List[Dict[str, Any]] = []
        for rank, item in enumerate(scored_items[:top_k], 1):
            if item["similarity"] >= min_similarity:
                item_copy = dict(item)
                item_copy.pop("_base_sim", None)
                item_copy["rank"] = rank
                item_copy["similarity"] = round(item["similarity"], 4)
                item_copy["color_similarity"] = round(item["color_similarity"], 4)
                item_copy["margin"] = round(top1_margin, 4) if rank == 1 else 0.0
                query_res.append(item_copy)
        return query_res

    def query(
        self,
        crop_image: Union[str, Path, np.ndarray],
        category: Optional[str] = None,
        top_k: int = 3,
        min_similarity: float = 0.30,
        multiscale: bool = True,
        early_exit_thresh: float = 0.75,
        aggregate_canonical: bool = True,
        enable_color_verification: Optional[bool] = None,
        *,
        fuse_color_score: Optional[bool] = None,
        category_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        在素材库中检索当前卡牌/切片的最佳匹配项 (向下兼容单切片检索)
        """
        eff_cat = category if category is not None else category_filter
        eff_color = (
            bool(fuse_color_score)
            if fuse_color_score is not None
            else (True if enable_color_verification is None else bool(enable_color_verification))
        )
        batch_res = self.query_batch(
            crop_images=[crop_image],
            categories=[eff_cat] if eff_cat else None,
            top_k=top_k,
            min_similarity=min_similarity,
            multiscale=multiscale,
            early_exit_thresh=early_exit_thresh,
            aggregate_canonical=aggregate_canonical,
            enable_color_verification=eff_color,
            fuse_color_score=eff_color,
        )
        return batch_res[0] if batch_res else []

    def recognize_crop(
        self,
        crop_image: np.ndarray,
        category: Optional[str] = None,
        top_k: int = 1,
        center_roi_ratio: Optional[Tuple[float, float, float, float]] = None,
        mask: Optional[np.ndarray] = None,
        min_similarity: float = 0.30,
        fuse_color_score: Optional[bool] = None,
        *,
        category_filter: Optional[str] = None,
        enable_color_verification: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        单张切片识别接口 (供 Stage-2 卡槽正交识别器使用)：
        支持 center_roi_ratio 中心立绘裁剪 (x1_r, y1_r, x2_r, y2_r) 屏蔽星级/装备/框边金光干扰，
        并返回最佳匹配项字典 (label, canonical_name, similarity)
        """
        if crop_image is None or crop_image.size == 0:
            return None

        eff_cat = category if category is not None else category_filter
        eff_color = (
            bool(fuse_color_score)
            if fuse_color_score is not None
            else (True if enable_color_verification is None else bool(enable_color_verification))
        )

        img = crop_image
        orig_h, orig_w = crop_image.shape[:2]
        roi_slice: Optional[Tuple[int, int, int, int]] = None

        if center_roi_ratio is not None and len(center_roi_ratio) == 4:
            rx1 = max(0.0, min(1.0, float(center_roi_ratio[0])))
            ry1 = max(0.0, min(1.0, float(center_roi_ratio[1])))
            rx2 = max(0.0, min(1.0, float(center_roi_ratio[2])))
            ry2 = max(0.0, min(1.0, float(center_roi_ratio[3])))
            x1, y1 = int(round(orig_w * rx1)), int(round(orig_h * ry1))
            x2, y2 = int(round(orig_w * rx2)), int(round(orig_h * ry2))
            if x2 > x1 and y2 > y1:
                img = img[y1:y2, x1:x2]
                roi_slice = (x1, y1, x2, y2)

        if mask is not None and isinstance(mask, np.ndarray) and mask.size > 0:
            eff_mask = mask
            if roi_slice is not None and eff_mask.shape[:2] == (orig_h, orig_w):
                mx1, my1, mx2, my2 = roi_slice
                eff_mask = eff_mask[my1:my2, mx1:mx2]
            if eff_mask.shape[:2] == img.shape[:2]:
                if eff_mask.ndim == 3:
                    eff_mask = eff_mask[:, :, 0]
                if eff_mask.dtype != np.uint8:
                    eff_mask = (eff_mask > 0).astype(np.uint8) * 255
                img = cv2.bitwise_and(img, img, mask=eff_mask)

        matches = self.query(
            crop_image=img,
            category=eff_cat,
            top_k=top_k,
            min_similarity=min_similarity,
            enable_color_verification=eff_color,
            fuse_color_score=eff_color,
        )
        if matches:
            best = matches[0]
            raw_lbl = best.get("variant_name") or best.get("name") or best.get("canonical_name") or best.get("label") or ""
            best["label"] = raw_lbl
            matched_cat = best.get("category") or eff_cat
            resolved = self._resolve_canonical_label(raw_lbl, matched_cat)

            if resolved:
                best["canonical_name"] = resolved
            elif not best.get("canonical_name"):
                best["canonical_name"] = raw_lbl
            return best
        return None

    def export_onnx(self, output_path: Optional[str] = None) -> str:
        """将 PyTorch 度量模型一键导出为 ONNX 模型 (供纯 CPU/DirectML 端侧部署)。
        
        若当前后端已为 ONNX 或未挂载 PyTorch 模型实例，将校验 self.model_path 并按需复制，
        彻底消除 'NoneType' object has no attribute 'eval' 崩溃。
        """
        default_onnx = self.dinov2_onnx_path if self.backbone_type == "dinov2" else self.onnx_model_path
        out_p = Path(output_path) if output_path else default_onnx
        out_p.parent.mkdir(parents=True, exist_ok=True)

        # 针对当前处于纯 ONNX 运行时或无 PyTorch 模型的安全处理
        if self.backend == "onnx" or self.model is None:
            if self.model_path and Path(self.model_path).exists() and Path(self.model_path).suffix.lower() == ".onnx":
                src_onnx = Path(self.model_path).resolve()
                if src_onnx != out_p.resolve():
                    import shutil
                    shutil.copy2(str(src_onnx), str(out_p))
                    logger.info(f"当前后端为 ONNX，已复制已有模型至目标路径: {out_p}")
                else:
                    logger.info(f"当前 ONNX 模型已位于目标输出路径: {out_p}")
                return str(out_p.resolve())
            raise RuntimeError(
                f"无法导出 ONNX 模型：当前推理后端为 '{self.backend}'，未加载 PyTorch 模型实例 (self.model is None)，"
                f"且当前模型路径 [{self.model_path}] 不是有效的 ONNX 文件。"
            )

        logger.info(f"正在导出 PyTorch 度量模型为 ONNX 格式: {out_p}...")
        dummy_input = torch.randn(1, 3, self.input_size[1], self.input_size[0]).to(self.device)
        self.model.eval()

        torch.onnx.export(
            self.model,
            dummy_input,
            str(out_p),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['embedding'],
            dynamic_axes={'input': {0: 'batch_size'}, 'embedding': {0: 'batch_size'}}
        )

        # 尝试用 onnxslim 优化剪裁
        try:
            import onnxslim
            onnxslim.slim(str(out_p), str(out_p))
            logger.info("已完成 onnxslim 结构剪裁加速优化！")
        except Exception:
            pass

        logger.info(f"ONNX 度量模型导出完成: {out_p} (大小: {out_p.stat().st_size / 1024 / 1024:.2f} MB)")
        return str(out_p)


__all__ = [
    "DeepMetricEngine",
    "AssetGallery",
    "imread_unicode",
    "get_canonical_label",
    "VALID_IMAGE_EXTENSIONS",
]
