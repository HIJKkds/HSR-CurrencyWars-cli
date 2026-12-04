# -*- coding: utf-8 -*-
"""A:/YOLO/deep_metric/metric_engine.py - 深度度量对比学习检索引擎。

* 骨干: DINOv2 ViT-S/14 (384 维, 224x224) 或蒸馏 MobileNetV3-Small (576 维, 128x128)，
  全部 L2 归一化 -> 点积即余弦; 支持 PyTorch CUDA/AMP 与 ONNX Runtime 双后端。
* AssetGallery: 扫描 gallery/ 参考图, 维护特征矩阵 + HSV/空间/Lab/Sobel-HOG 低层描述子 LRU,
  .npz 特征缓存 + json 元数据 (绑定 model_sha256 + input_size) 毫秒级冷启动。
* 检索: Faiss-HNSW 或 BLAS GEMM, 级联多尺度核心区复核, 有界色彩/结构 tie-breaker,
  以及按赛季白名单的内存裁剪。
"""

import gc
import hashlib; import json; import logging; import os; import re; import sys; import threading; from collections import OrderedDict
from pathlib import Path; from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import cv2
import numpy as np

try:
    import torch; import torch.hub; import torch.nn as nn; import torch.nn.functional as F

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
    if image is None or image.size == 0: return image
    h, w = image.shape[:2]
    if h < 24 or w < 24: return image
    rx1, ry1, rx2, ry2 = CATEGORY_CORE_CROP_RATIOS.get(str(category or ""), (0.10, 0.10, 0.90, 0.90)); x1 = max(0, min(w - 1, int(round(w * rx1))))
    y1 = max(0, min(h - 1, int(round(h * ry1)))); x2 = max(x1 + 1, min(w, int(round(w * rx2)))); y2 = max(y1 + 1, min(h, int(round(h * ry2))))
    if (x2 - x1) < 16 or (y2 - y1) < 16: return image
    return image[y1:y2, x1:x2]

# 中文/Unicode 路径安全读取 (委托公共 utils；脱离工程根目录时内联兜底)
try:
    from utils.image_io import imread_unicode
except ImportError:

    def imread_unicode(file_path: Union[str, Path]) -> Optional[np.ndarray]:  # type: ignore[misc]
        path_str = str(file_path)
        if not os.path.exists(path_str): return None
        try: data = np.fromfile(path_str, dtype=np.uint8); return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        except Exception as e: logger.warning(f"读取图片失败 [{file_path}]: {e}"); return None

try:
    from deep_metric.preprocess import resize_slot_rgb
except ImportError:  # 兼容 sys.path 直接指向 deep_metric/ 的场景
    from preprocess import resize_slot_rgb

def _as_float(value: Any, default: float = 0.0) -> float:
    """把可能为 None/非数值的字段安全转为 float（None 不得引发 TypeError）。"""
    if value is None: return float(default)
    try: out = float(value)
    except (TypeError, ValueError): return float(default)
    return out if np.isfinite(out) else float(default)

# 身份分 (embedding 余弦) 是唯一门禁依据；色彩/结构只允许在下列有界窗口内做同分重排，
# 防止"颜色偏了一点点但确实是同一张卡"被融合分压低到门禁之下从而被判为未知。
IDENTITY_TIE_BREAK_DOWN = 0.10
IDENTITY_TIE_BREAK_UP = 0.06

def _bound_to_identity(fused_sim: float, identity_sim: float) -> float:
    """把色彩/结构融合分钳制在 [identity-DOWN, identity+UP] 内，再收敛到 [0, 1]。"""; identity = max(0.0, min(1.0, _as_float(identity_sim, 0.0)))
    fused = _as_float(fused_sim, identity); return max(0.0, min(1.0, min(identity + IDENTITY_TIE_BREAK_UP, max(identity - IDENTITY_TIE_BREAK_DOWN, fused))))

class MetricEmbeddingNet(_BaseNNModule):
    """MobileNetV3-Small 骨干 -> 全局平均池化 -> Flatten -> L2 归一化 (默认 576 维)。"""

    def __init__(self, embedding_dim: int = 576, pretrained: bool = True):
        if not _HAS_TORCH: raise RuntimeError("PyTorch 未安装；纯 ONNX CPU 环境请直接使用 ONNX 权重推理。")
        super().__init__(); import torchvision.models as models

        local_weights = Path(__file__).resolve().parent / "models" / "mobilenet_v3_small.pth"
        if local_weights.exists():
            base_model = models.mobilenet_v3_small(weights=None)
            # 安全加固：仅允许加载纯权重张量，禁止 pickle 任意对象反序列化
            base_model.load_state_dict(torch.load(local_weights, map_location="cpu", weights_only=True))
            logger.info(f"已加载本地预训练骨干权重: {local_weights}")
        else: weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None; base_model = models.mobilenet_v3_small(weights=weights)
        self.features = base_model.features; self.pool = nn.AdaptiveAvgPool2d((1, 1)); self.embedding_dim = embedding_dim

    def forward(self, x: Any) -> Any:
        feat = self.pool(self.features(x))
        # L2 归一化，使得 ||v||_2 = 1.0，点积运算直接等于余弦相似度
        return F.normalize(torch.flatten(feat, 1), p=2, dim=1)

def get_canonical_label(raw_label: str) -> str:
    """剥离 _v2 / _v3 / _1 等多版本后缀得到规范主类别标签 ('ly_v2' -> 'ly')。"""
    if not raw_label: return ""
    clean = re.sub(r"(_v\d+|_\d+)$", "", str(raw_label)).strip(); return clean if clean else str(raw_label)

try:
    import faiss

    _FAISS_AVAILABLE = True
except ImportError: faiss = None; _FAISS_AVAILABLE = False

class FaissHNSWIndexer:
    """Faiss-HNSW 近似最近邻检索器；无 faiss 时无缝回退矩阵化 BLAS GEMM 全检索。"""

    def __init__(self, dimension: int = 384, m_links: int = 32, ef_search: int = 64):
        self.dimension = dimension; self.m_links = m_links; self.ef_search = ef_search; self.is_faiss = _FAISS_AVAILABLE; self._vectors = np.empty((0, dimension), dtype=np.float32)
        if self.is_faiss and faiss is not None: self.index = faiss.IndexHNSWFlat(dimension, m_links, faiss.METRIC_INNER_PRODUCT); self.index.hnsw.efSearch = ef_search
        else: self.index = None

    def add(self, features: np.ndarray) -> None:
        if features is None or features.size == 0: return
        feats = np.ascontiguousarray(features, dtype=np.float32)
        if feats.ndim == 1: feats = feats.reshape(1, -1)
        if self.is_faiss and self.index is not None: self.index.add(feats)
        self._vectors = np.vstack([self._vectors, feats]) if self._vectors.size > 0 else feats

    def search(self, query_feats: np.ndarray, top_k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """检索 Top-K 候选项：返回 (similarities, indices)。"""
        if query_feats is None or query_feats.size == 0 or self._vectors.size == 0: return np.empty((0, 0), dtype=np.float32), np.empty((0, 0), dtype=np.int64)
        q = np.ascontiguousarray(query_feats, dtype=np.float32)
        if q.ndim == 1: q = q.reshape(1, -1)
        k = min(top_k, self._vectors.shape[0])
        if self.is_faiss and self.index is not None: return self.index.search(q, k)
        sims_all = np.matmul(q, self._vectors.T)
        if k >= self._vectors.shape[0]: idxs = np.argsort(-sims_all, axis=1); return np.take_along_axis(sims_all, idxs, axis=1), idxs
        # O(N + k log k) partial top-k selection instead of full O(N log N) sort
        part_idxs = np.argpartition(-sims_all, k - 1, axis=1)[:, :k]
        part_sims = np.take_along_axis(sims_all, part_idxs, axis=1); order = np.argsort(-part_sims, axis=1)
        return np.take_along_axis(part_sims, order, axis=1), np.take_along_axis(part_idxs, order, axis=1)

    def reset(self) -> None:
        self._vectors = np.empty((0, self.dimension), dtype=np.float32)
        if self.is_faiss and faiss is not None: self.index = faiss.IndexHNSWFlat(self.dimension, self.m_links, faiss.METRIC_INNER_PRODUCT); self.index.hnsw.efSearch = self.ef_search

class AdaptiveClusterColdStart:
    """未知目标自适应增量聚类 (默认由引擎 enable_cold_start=False 关闭)；簇数与样本数均有界。"""

    def __init__(
        self,
        cluster_sim_threshold: float = 0.85,
        min_cluster_samples: int = 3,
        max_clusters: int = 64,
        max_samples_per_cluster: int = 32,
    ):
        self.cluster_sim_threshold = cluster_sim_threshold
        self.min_cluster_samples = min_cluster_samples; self.max_clusters = max(1, int(max_clusters))
        self.max_samples_per_cluster = max(1, int(max_samples_per_cluster)); self._lock = threading.Lock(); self.clusters: Dict[str, Dict[str, Any]] = {}; self._next_id = 1; self._access_counter = 0

    def observe(
        self,
        feature: Optional[np.ndarray] = None,
        image_crop: Optional[np.ndarray] = None,
        *,
        feat: Optional[np.ndarray] = None,
        crop_img: Optional[np.ndarray] = None,
    ) -> Optional[str]:
        """观察一个低相似度/未知特征，融入现有簇或开创新簇；簇样本达标时返回自适应伪标签。"""
        eff_feat = feature if feature is not None else feat; _ = image_crop if image_crop is not None else crop_img
        if eff_feat is None or eff_feat.size == 0: return None
        v = eff_feat / max(float(np.linalg.norm(eff_feat)), 1e-6)

        with self._lock:
            best_cid, best_sim = None, -1.0
            for cid, info in self.clusters.items():
                sim = float(np.dot(info["centroid"], v))
                if sim > best_sim: best_sim, best_cid = sim, cid
            if best_sim >= self.cluster_sim_threshold and best_cid is not None:
                info = self.clusters[best_cid]; info["count"] += 1; self._touch(info); self._bounded_append_sample(info, v)
                new_c = info["centroid"] * (info["count"] - 1) + v; info["centroid"] = new_c / max(float(np.linalg.norm(new_c)), 1e-6)
                if info["count"] >= self.min_cluster_samples: return info["label"]
            else:
                self._evict_if_full(); cid = f"cluster_{self._next_id:03d}"; self._next_id += 1; self.clusters[cid] = {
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
        info["last_seen"] = self._access_counter; self._access_counter += 1

    def _bounded_append_sample(self, info: Dict[str, Any], v: np.ndarray) -> None:
        """有界追加样本 (仅保留最近 max_samples_per_cluster 个)。"""; samples = info.get("samples")
        if not isinstance(samples, list): samples = info["samples"] = []
        samples.append(v)
        if len(samples) > self.max_samples_per_cluster: del samples[0]

    def _evict_if_full(self) -> None:
        """簇数量达到上限时按 LRU 淘汰最久未访问的簇。"""
        while len(self.clusters) >= self.max_clusters:
            if not self.clusters: break
            lru_cid = min(self.clusters, key=lambda c: int(self.clusters[c].get("last_seen", 0))); del self.clusters[lru_cid]

    def get_provisional_candidates(self) -> List[Tuple[str, np.ndarray]]:
        with self._lock:
            return [
                (info["label"], info["centroid"])
                for info in self.clusters.values()
                if info["count"] >= self.min_cluster_samples
            ]

class AssetGallery:
    """素材库特征向量索引 + 低层描述子 LRU 缓存 + 原子落盘缓存管理器。"""

    def __init__(
        self,
        gallery_dir: Union[str, Path],
        embedding_dim: int = 576,
        cache_prefix: str = "",
        model_sha256: Optional[str] = None,
        input_size: Optional[Tuple[int, int]] = None,
    ):
        self.gallery_dir = Path(gallery_dir)
        self.embedding_dim = embedding_dim; self.cache_prefix = cache_prefix; self.model_sha256: str = str(model_sha256 or "").strip(); self.input_size: Optional[List[int]] = (
            [int(input_size[0]), int(input_size[1])] if input_size is not None else None
        )
        prefix = f"_{cache_prefix}" if cache_prefix else ""
        self.cache_file = self.gallery_dir / f"gallery_features{prefix}.npz"; self.index_meta_file = self.gallery_dir / f"gallery_meta{prefix}.json"

        self.features: np.ndarray = np.empty((0, self.embedding_dim), dtype=np.float32)
        self.core_features: np.ndarray = np.empty((0, self.embedding_dim), dtype=np.float32); self.labels: List[str] = []; self.canonical_labels: List[str] = []; self.categories: List[str] = []
        self.file_paths: List[str] = []; self.mtimes: Dict[str, float] = {}; self.skipped_mtimes: Dict[str, float] = {}; self.color_hists: OrderedDict = OrderedDict()  # 18x8 HSV 全局直方图
        self.spatial_hists: OrderedDict = OrderedDict()  # 2x2 空间核心 HSV 直方图 (288)
        self.core_structs: OrderedDict = OrderedDict()  # 24x24 Lab 核心结构 ZNCC 向量 (1728)
        self.lab_hists: OrderedDict = OrderedDict()  # CIELAB a/b 色度直方图
        self.sobel_hogs: OrderedDict = OrderedDict()  # 8x8 Sobel-HOG 梯度描述子
        self.max_color_hists: int = 1024; self._hist_lock = threading.Lock()

    # ---- 通用有界 LRU 描述子缓存 (取代 5 份重复的 set/get 样板) ---- #
    def _lru_set(self, store: OrderedDict, key: str, value: np.ndarray) -> None:
        with self._hist_lock:
            if key not in store:
                while len(store) >= self.max_color_hists: store.popitem(last=False)
            store[key] = value; store.move_to_end(key)

    def _lru_get(self, store: OrderedDict, key: str, builder: Callable[[np.ndarray], Optional[np.ndarray]]):
        with self._hist_lock:
            if key in store: store.move_to_end(key); return store[key]
        img = imread_unicode(key)
        if img is None: return None
        value = builder(img)
        if value is None: return None
        self._lru_set(store, key, value); return value

    def set_color_histogram(self, file_path: str, hist: np.ndarray) -> None:
        self._lru_set(self.color_hists, file_path, hist)

    def get_color_histogram(self, file_path: str) -> Optional[np.ndarray]:
        return self._lru_get(self.color_hists, file_path, DeepMetricEngine.extract_color_histogram)

    def set_spatial_histogram(self, file_path: str, hist: np.ndarray) -> None:
        self._lru_set(self.spatial_hists, file_path, hist)

    def get_spatial_histogram(self, file_path: str, category: Optional[str] = None) -> Optional[np.ndarray]:
        return self._lru_get(
            self.spatial_hists, file_path, lambda im: DeepMetricEngine.extract_spatial_color_histogram(im, category=category)
        )

    def set_core_struct(self, file_path: str, vec: np.ndarray) -> None:
        self._lru_set(self.core_structs, file_path, vec)

    def get_core_struct(self, file_path: str, category: Optional[str] = None) -> Optional[np.ndarray]:
        return self._lru_get(
            self.core_structs, file_path, lambda im: DeepMetricEngine.extract_core_structure_vector(im, category=category)
        )

    def get_lab_histogram(self, file_path: str, category: Optional[str] = None) -> Optional[np.ndarray]:
        return self._lru_get(
            self.lab_hists, file_path, lambda im: DeepMetricEngine.extract_lab_ab_histogram(im, category=category)
        )

    def get_sobel_hog(self, file_path: str, category: Optional[str] = None) -> Optional[np.ndarray]:
        return self._lru_get(
            self.sobel_hogs, file_path, lambda im: DeepMetricEngine.extract_sobel_hog_descriptor(im, category=category)
        )

    def _to_rel_posix(self, p: Path, resolved_root: Optional[Path] = None) -> str:
        """优先转为相对 gallery_dir 的 POSIX 路径，提升跨盘/跨平台可移植性。"""; root = resolved_root if resolved_root is not None else self.gallery_dir.resolve(); p_res = p.resolve()
        try: return p_res.relative_to(root).as_posix()
        except ValueError: return str(p_res)

    def _resolve_stored_path(self, stored_path: str) -> str:
        """将缓存中的相对或绝对路径解析为当前环境下的规范绝对路径。"""; p = Path(stored_path)
        if not p.is_absolute(): return str((self.gallery_dir / p).resolve())
        if p.exists(): return str(p.resolve())
        # 兼容旧缓存中的异机绝对路径：按末两级 (category/filename) 回退定位
        if len(p.parts) >= 2:
            candidate = self.gallery_dir / p.parts[-2] / p.parts[-1]
            if candidate.exists(): return str(candidate.resolve())
        return str(p)

    def _iter_image_files(self):
        """枚举 gallery/ 下的有效图片 (跳过 low 目录联结，避免与 characters_low 重复)。"""
        for sub_dir in self.gallery_dir.iterdir():
            if not sub_dir.is_dir(): continue
            if sub_dir.name == "low" and (self.gallery_dir / "characters_low").exists(): continue
            for img_p in sub_dir.iterdir():
                if img_p.is_file() and img_p.suffix.lower() in VALID_IMAGE_EXTENSIONS: yield img_p

    def is_cache_valid(
        self,
        *,
        expected_model_sha256: Optional[str] = None,
        expected_input_size: Optional[Tuple[int, int]] = None,
    ) -> bool:
        """检查磁盘缓存是否与当前文件 mtime、模型 SHA256 与 input_size 同步 (旧版元数据温和失败)。"""
        if not self.gallery_dir.exists() or not self.cache_file.exists() or not self.index_meta_file.exists(): return False
        try:
            meta = json.loads(self.index_meta_file.read_text(encoding="utf-8"))
            if int(meta.get("schema_version", 1) or 1) != CACHE_SCHEMA_VERSION: return False

            exp_sha = self.model_sha256 if expected_model_sha256 is None else str(expected_model_sha256 or "").strip()
            exp_size = (
                self.input_size
                if expected_input_size is None
                else [int(expected_input_size[0]), int(expected_input_size[1])]
            )
            if exp_sha:
                meta_sha = str(meta.get("model_sha256") or "").strip()
                if not meta_sha: logger.warning(f"旧版缓存元数据缺少 model_sha256 字段 [{self.index_meta_file.name}]，将按需刷新特征索引"); return False
                if meta_sha != exp_sha: logger.warning(f"模型 SHA256 指纹已变更 [{self.index_meta_file.name}]，将重建特征索引"); return False
            if exp_size is not None:
                raw_size = meta.get("input_size")
                if not isinstance(raw_size, (list, tuple)) or len(raw_size) != 2: logger.warning(f"旧版缓存元数据缺少 input_size 字段 [{self.index_meta_file.name}]，将按需刷新特征索引"); return False
                try: meta_size = [int(raw_size[0]), int(raw_size[1])]
                except (TypeError, ValueError): logger.warning(f"缓存元数据 input_size 非法 [{self.index_meta_file.name}]，将按需刷新特征索引"); return False
                if meta_size != list(exp_size): logger.warning(f"模型 input_size 已变更 ({meta_size} != {list(exp_size)})，将重建特征索引"); return False

            cached_mtimes = meta.get("mtimes", {})
            skipped_mtimes = meta.get("skipped_mtimes", {}); current_files = list(self._iter_image_files())
            if len(current_files) != len(cached_mtimes) + len(skipped_mtimes): return False

            resolved_root = self.gallery_dir.resolve()
            for p in current_files:
                p_res = p.resolve(); abs_str = str(p_res); cur_mtime = p.stat().st_mtime
                if abs_str in cached_mtimes:
                    if cur_mtime != cached_mtimes[abs_str]: return False
                    continue
                if abs_str in skipped_mtimes:
                    if cur_mtime != skipped_mtimes[abs_str]: return False
                    continue
                try: rel_str = p_res.relative_to(resolved_root).as_posix()
                except ValueError: rel_str = abs_str
                if rel_str in cached_mtimes:
                    if cur_mtime != cached_mtimes[rel_str]: return False
                elif rel_str in skipped_mtimes:
                    if cur_mtime != skipped_mtimes[rel_str]: return False
                else: return False
            return True
        except Exception: return False

    def load_cache(self) -> bool:
        """从缓存加载特征、核心特征与 HSV/空间/结构描述子 (消除冷启动磁盘 I/O 抖动)。"""
        try:
            with np.load(self.cache_file) as data:
                cached_features = np.array(data["features"], dtype=np.float32); cached_core = np.array(data["core_features"], dtype=np.float32) if "core_features" in data else None
                cached_hists = np.array(data["histograms"], dtype=np.float32) if "histograms" in data else None
                cached_spatial = np.array(data["spatial_hists"], dtype=np.float32) if "spatial_hists" in data else None
                cached_structs = np.array(data["core_structs"], dtype=np.float32) if "core_structs" in data else None

            if cached_features.ndim != 2 or cached_features.shape[1] != self.embedding_dim:
                logger.info(f"缓存特征维度 ({cached_features.shape}) 与当前配置 ({self.embedding_dim}) 不符，重新生成"); return False

            meta = json.loads(self.index_meta_file.read_text(encoding="utf-8"))
            if not meta.get("model_sha256") or not meta.get("input_size"): logger.warning(f"加载旧版缓存元数据（缺少 model_sha256/input_size）: {self.index_meta_file.name}")

            labels, categories, raw_paths = meta["labels"], meta["categories"], meta["file_paths"]
            n_rows = cached_features.shape[0]
            if not (len(labels) == len(categories) == len(raw_paths) == n_rows): logger.warning("缓存特征行数与元数据长度不一致，重新生成索引"); return False

            self.features = np.ascontiguousarray(cached_features, dtype=np.float32)
            if cached_core is not None and cached_core.shape == cached_features.shape: self.core_features = np.ascontiguousarray(cached_core, dtype=np.float32)
            else: self.core_features = np.empty((0, self.embedding_dim), dtype=np.float32)
            self.labels = labels; self.canonical_labels = [get_canonical_label(str(x)) for x in self.labels]
            self.categories = categories; self.file_paths = [self._resolve_stored_path(fp) for fp in raw_paths]
            self.mtimes = meta.get("mtimes", {}); self.skipped_mtimes = meta.get("skipped_mtimes", {})

            # 载入落盘描述子至内存 LRU
            with self._hist_lock:
                for store, arr in (
                    (self.color_hists, cached_hists),
                    (self.spatial_hists, cached_spatial),
                    (self.core_structs, cached_structs),
                ):
                    if arr is not None and arr.shape[0] == n_rows:
                        for fp, vec in zip(self.file_paths, arr):
                            if len(store) >= self.max_color_hists: store.popitem(last=False)
                            store[fp] = vec
                if cached_hists is not None and cached_hists.shape[0] == n_rows: logger.info(f"成功预加载 {n_rows} 个模板的 HSV 色彩直方图 (零磁盘 I/O)")
                if cached_structs is None or cached_structs.shape[0] != n_rows:
                    # 结构描述子缺失时仅对低成本类别现场补齐
                    for fp, cat in zip(self.file_paths, self.categories):
                        if cat not in ("characters_low", "items") or not os.path.exists(fp): continue
                        img_tmp = imread_unicode(fp)
                        if img_tmp is None: continue
                        if len(self.core_structs) >= self.max_color_hists: self.core_structs.popitem(last=False)
                        self.core_structs[fp] = DeepMetricEngine.extract_core_structure_vector(img_tmp, category=cat)

            logger.info(
                f"成功从缓存加载素材库特征索引: {len(self.labels)} 个模板 "
                f"(维度: {self.features.shape[1]}, core={'yes' if self.core_features.shape[0] == n_rows else 'no'})"
            )
            return True
        except Exception as e: logger.warning(f"读取素材库缓存失败: {e}"); return False

    def save_cache(
        self,
        precomputed_hists: Optional[Dict[str, np.ndarray]] = None,
        precomputed_spatial: Optional[Dict[str, np.ndarray]] = None,
        precomputed_structs: Optional[Dict[str, np.ndarray]] = None,
    ):
        """持久化特征与描述子 (相对路径 + 原子替换写盘)。"""
        try:
            self.gallery_dir.mkdir(parents=True, exist_ok=True); resolved_root = self.gallery_dir.resolve()
            rel_paths = [self._to_rel_posix(Path(p), resolved_root=resolved_root) for p in self.file_paths]
            rel_mtimes = {self._to_rel_posix(Path(k), resolved_root=resolved_root): v for k, v in self.mtimes.items()}; rel_skipped = {
                self._to_rel_posix(Path(k), resolved_root=resolved_root): v for k, v in self.skipped_mtimes.items()
            }
            tmp_npz = self.gallery_dir / f"{self.cache_file.stem}.tmp.npz"
            tmp_meta = self.gallery_dir / f"{self.index_meta_file.stem}.tmp.json"

            hists_list, spatial_list, structs_list = [], [], []
            for fp, cat in zip(self.file_paths, self.categories):
                h = precomputed_hists.get(fp) if precomputed_hists is not None else None; h = self.get_color_histogram(fp) if h is None else h
                hists_list.append(h if (h is not None and h.shape == (18, 8)) else np.zeros((18, 8), dtype=np.float32))

                sh = precomputed_spatial.get(fp) if precomputed_spatial is not None else None
                sh = self.get_spatial_histogram(fp, category=cat) if sh is None else sh; spatial_list.append(
                    sh if (sh is not None and sh.shape == (288,)) else np.zeros((288,), dtype=np.float32)
                )

                st = precomputed_structs.get(fp) if precomputed_structs is not None else None
                st = self.get_core_struct(fp, category=cat) if st is None else st; structs_list.append(
                    st if (st is not None and st.shape == (1728,)) else np.zeros((1728,), dtype=np.float32)
                )

            save_kwargs: Dict[str, Any] = {
                "features": self.features,
                "histograms": np.array(hists_list, dtype=np.float32)
                if hists_list
                else np.empty((0, 18, 8), dtype=np.float32),
                "spatial_hists": np.array(spatial_list, dtype=np.float32)
                if spatial_list
                else np.empty((0, 288), dtype=np.float32),
                "core_structs": np.array(structs_list, dtype=np.float16)
                if structs_list
                else np.empty((0, 1728), dtype=np.float16),
            }
            if self.core_features.shape == self.features.shape and self.features.shape[0] > 0:
                save_kwargs["core_features"] = self.core_features
            np.savez_compressed(tmp_npz, **save_kwargs); meta = {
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
            os.replace(str(tmp_npz), str(self.cache_file)); os.replace(str(tmp_meta), str(self.index_meta_file)); logger.info(f"素材库特征与直方图索引缓存已更新: {self.cache_file}")
        except Exception as e: logger.error(f"保存素材库缓存失败: {e}")

    def clear_cache(self) -> None:
        """空库时清理磁盘上的旧缓存文件，避免残留脏缓存。"""
        for f_path in (self.cache_file, self.index_meta_file):
            try:
                if f_path.exists(): f_path.unlink()
            except Exception as exc: logger.warning(f"清理旧缓存文件失败 [{f_path}]: {exc}")

class DeepMetricEngine:
    """深度度量对比学习推理与检索中枢：双后端、Top-K 检索、素材库热更新与一键扩增。"""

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
        """enable_color_verification 为 fuse_color_score 的兼容别名；active_roster_filter 为当季白名单。"""
        base_dir = Path(__file__).resolve().parent; self.models_dir = base_dir / "models"
        self.gallery_dir = Path(gallery_dir) if gallery_dir else (base_dir / "gallery"); dev_raw = str(device or "").strip().lower()
        if dev_raw.startswith("cuda") and _cuda_available(): self.device = "cuda:0"
        elif dev_raw in ("dml", "directml", "openvino"): self.device = dev_raw
        else: self.device = "cpu"
        self.cpu_threads = max(1, int(cpu_threads)); self.label_resolver = label_resolver; self._season_mgr_cache: Optional[Any] = None; self._season_mgr_checked: bool = False
        self._explicit_model = model_path is not None; self._active_roster_filter: Optional[Set[str]] = self._normalize_roster_filter(active_roster_filter)
        self._unfiltered_gallery_state: Optional[Tuple] = None

        self.gemm_accel = bool(gemm_accel)
        self.use_hnsw = bool(use_hnsw); self.hnsw_min_candidates = max(1, int(hnsw_min_candidates)); self.hnsw_m = max(4, int(hnsw_m)); self.hnsw_ef_search = max(1, int(hnsw_ef_search))
        self.fuse_color_score = bool(
            fuse_color_score if enable_color_verification is None else enable_color_verification
        )
        self.color_score_weight = max(0.0, min(1.0, float(color_score_weight)))
        self.enable_cold_start = bool(enable_cold_start)

        inferred_backbone = backbone_type
        if model_path:
            mp_lower = str(model_path).lower()
            if "mobilenet" in mp_lower and "dino" not in mp_lower: inferred_backbone = "mobilenet_v3"
            elif "dino" in mp_lower: inferred_backbone = "dinov2"
        self.backbone_type = inferred_backbone

        if self.backbone_type == "dinov2":
            self.embedding_dim = 384; self.input_size = input_size or (224, 224)
        else: self.backbone_type = "mobilenet_v3"; self.embedding_dim = 576; self.input_size = input_size or (128, 128)

        self.pt_model_path = self.models_dir / "metric_mobilenetv3.pt"
        self.onnx_model_path = self.models_dir / "metric_mobilenetv3.onnx"; self.dinov2_onnx_path = self.models_dir / "dinov2_vits14.onnx"
        if model_path: self.model_path = Path(model_path)
        elif self.backbone_type == "dinov2" and self.dinov2_onnx_path.exists(): self.model_path = self.dinov2_onnx_path
        elif self.backbone_type == "mobilenet_v3" and self.onnx_model_path.exists(): self.model_path = self.onnx_model_path
        else: self.model_path = self.pt_model_path

        # ImageNet 规格均值/方差与融合后的 float32 仿射系数
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3); self._norm_scale = (1.0 / (255.0 * self.std)).astype(np.float32)
        self._norm_bias = (-self.mean / self.std).astype(np.float32)

        self.model = None
        self.ort_session = None; self._ort_input_names: Tuple[str, ...] = (); self.backend = None; self._init_model(); self.model_sha256 = self._compute_model_sha256()

        # 素材库初始化与特征索引构建 (独立前缀缓存，绑定 model_sha256 + input_size)
        self.gallery = AssetGallery(
            self.gallery_dir,
            embedding_dim=self.embedding_dim,
            cache_prefix="dinov2" if self.backbone_type == "dinov2" else "",
            model_sha256=self.model_sha256,
            input_size=self.input_size,
        )
        self._category_cache: Dict[Optional[str], Any] = {}
        self._category_centering: Dict[Optional[str], Any] = {}; self._category_hnsw: Dict[Optional[str], FaissHNSWIndexer] = {}; self.hnsw_indexer = FaissHNSWIndexer(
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
        if gemm_accel is not None: self.gemm_accel = bool(gemm_accel)
        if use_hnsw is not None: self.use_hnsw = bool(use_hnsw)
        if hnsw_min_candidates is not None: self.hnsw_min_candidates = max(1, int(hnsw_min_candidates))
        if cluster_sim_threshold is not None: self.cold_start_clusterer.cluster_sim_threshold = float(cluster_sim_threshold)
        if min_cluster_samples is not None: self.cold_start_clusterer.min_cluster_samples = max(1, int(min_cluster_samples))
        eff_fuse = fuse_color_score if fuse_color_score is not None else enable_color_verification
        if eff_fuse is not None: self.fuse_color_score = bool(eff_fuse)
        if color_score_weight is not None: self.color_score_weight = max(0.0, min(1.0, float(color_score_weight)))
        if enable_cold_start is not None: self.enable_cold_start = bool(enable_cold_start)

    def _rebuild_hnsw_indexes(self) -> None:
        """同步全库 Faiss-HNSW 索引并清理分类子索引缓存 (仅 use_hnsw 启用时构建)。"""; self._category_hnsw.clear()
        if not getattr(self, "use_hnsw", False): return
        self.hnsw_indexer.reset()
        if self.gallery.features.size > 0: self.hnsw_indexer.add(self.gallery.features)

    def _load_dinov2_hub(self):
        """离线优先加载 torch.hub DINOv2；仅 SR_ALLOW_TORCH_HUB=1 时允许联网。"""; local_hub = Path(os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main"))
        if local_hub.exists(): logger.info(f"从本地 Torch Hub 缓存离线加载 DINOv2: {local_hub}"); return torch.hub.load(str(local_hub), "dinov2_vits14", source="local", pretrained=True)
        if os.environ.get("SR_ALLOW_TORCH_HUB", "0") == "1": return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        logger.info("未找到本地 Torch Hub 且未设置 SR_ALLOW_TORCH_HUB=1，跳过 DINOv2 远程下载"); return None

    @staticmethod
    def _compute_file_sha256(file_path: Union[str, Path]) -> str:
        p = Path(file_path)
        if not p.is_file(): return ""
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
        return h.hexdigest()

    def _compute_model_sha256(self) -> str:
        mp = getattr(self, "model_path", None)
        if mp is not None:
            digest = self._compute_file_sha256(mp)
            if digest: return digest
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
                sys.path.insert(0, str(app_dir)); from core.infra.ort_providers import select_ort_providers

                return select_ort_providers
            raise

    def _load_onnx_session(self, onnx_path: Path) -> None:
        """加载 ONNX 会话 (线程/图优化 + Provider 回退链，统一委托 core.infra.ort_providers)。"""; import onnxruntime as ort

        ort.set_default_logger_severity(3)
        sess_opts = ort.SessionOptions(); sess_opts.intra_op_num_threads = max(1, int(getattr(self, "cpu_threads", 4)))
        sess_opts.inter_op_num_threads = 1; sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL; sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        try:
            providers = list(self._import_select_ort_providers()(str(getattr(self, "device", "cpu")).strip().lower()))
        except Exception: providers = ["CPUExecutionProvider"]
        if not providers: providers = ["CPUExecutionProvider"]
        if any(p == "DmlExecutionProvider" for p in providers): sess_opts.enable_mem_pattern = False

        try:
            self.ort_session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
        except Exception as e:
            logger.warning(f"ONNX Provider 加载回退到 CPU: {e}"); self.ort_session = ort.InferenceSession(
                str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )
        self._ort_input_names = tuple(inp.name for inp in self.ort_session.get_inputs())
        self.backend = "onnx"; active_provs = self.ort_session.get_providers(); logger.info(
            f"度量学习引擎初始化成功 [ONNX Runtime ({active_provs[0] if active_provs else 'CPU'}), "
            f"threads={sess_opts.intra_op_num_threads}] - {onnx_path}"
        )

    def switch_device(self, device: str, cpu_threads: Optional[int] = None) -> None:
        """动态切换度量推理设备 ('cpu' / 'cuda:0') 与 CPU 线程数。"""; dev_str = str(device or "cpu").strip()
        if dev_str.lower().startswith("cuda") and _cuda_available(): target_device = dev_str if ":" in dev_str else "cuda:0"
        else: target_device = "cpu"

        threads_changed = False
        if cpu_threads is not None: new_threads = max(1, int(cpu_threads)); threads_changed = new_threads != getattr(self, "cpu_threads", 4); self.cpu_threads = new_threads

        if (
            target_device == getattr(self, "device", "cpu")
            and not threads_changed
            and (self.model is not None or self.ort_session is not None)
        ):
            return

        self.device = target_device
        self.model = None; self.ort_session = None; self._ort_input_names = (); self.backend = None
        if target_device == "cpu" and _cuda_available():
            try: torch.cuda.empty_cache()
            except Exception: pass
        self._init_model(); logger.info(
            f"DeepMetricEngine 设备已切换 -> device={self.device}, cpu_threads={self.cpu_threads}, "
            f"backend={self.backend}"
        )

    @staticmethod
    def _empty_cuda_cache() -> None:
        """清空 PyTorch CUDA 缓存分配器并回收跨进程 IPC 显存句柄（无 CUDA 时静默跳过）。"""
        try:
            if _cuda_available():
                torch.cuda.empty_cache(); ipc_collect = getattr(torch.cuda, "ipc_collect", None)
                if callable(ipc_collect):
                    try: ipc_collect()
                    except Exception: pass
        except Exception: pass

    def release(self) -> None:
        """释放模型 / ORT 会话 / 素材库索引与 CUDA 显存缓存（幂等，可重复调用）。"""; self.model = None; self.ort_session = None; self._ort_input_names = ()
        self.backend = None; self.gallery = None  # 断开特征矩阵引用，让大块 numpy 缓存可被 GC 立即回收
        for cache_name in ("_category_cache", "_category_centering", "_category_hnsw", "last_provisional_labels"):
            clear = getattr(getattr(self, cache_name, None), "clear", None)
            if callable(clear):
                try: clear()
                except Exception: pass
        reset = getattr(getattr(self, "hnsw_indexer", None), "reset", None)
        if callable(reset):
            try: reset()
            except Exception: pass
        gc.collect(); self._empty_cuda_cache(); logger.info("DeepMetricEngine 资源已释放（模型 / ORT 会话 / 特征缓存 / CUDA 缓存）")

    def _init_model(self):
        """初始化推理后端 (尊重显式 model_path，支持 DINOv2、MobileNetV3 与 ONNX)。"""
        # 0. 显式 model_path 优先按其格式与权重加载，不被默认路径覆盖
        if self._explicit_model:
            if not self.model_path.exists(): raise FileNotFoundError(f"显式指定的度量模型路径不存在: {self.model_path}")
            if self.model_path.suffix.lower() == ".onnx": self._load_onnx_session(self.model_path); return
            if self.backbone_type == "mobilenet_v3":
                net = MetricEmbeddingNet(embedding_dim=self.embedding_dim, pretrained=False); net.load_state_dict(torch.load(self.model_path, map_location="cpu", weights_only=True), strict=True)
                net.to(self.device).eval(); self.model = net; self.backend = f"pytorch_{self.device}"; logger.info(f"已加载显式指定的 PyTorch 度量模型 [{self.backend}]: {self.model_path}"); return

        # 1. DINOv2 优先原生 PyTorch CUDA + AMP FP16
        if not self._explicit_model and self.device.startswith("cuda") and self.backbone_type == "dinov2":
            logger.info("正在加载 DINOv2-Small 视觉基础模型 (原生 PyTorch CUDA + AMP FP16)...")
            try:
                net = self._load_dinov2_hub()
                if net is not None:
                    net.to(self.device).eval(); self.model = net; self.backend = f"dinov2_{self.device}"; logger.info(
                        f"🚀 DINOv2-Small 原生 GPU 深度度量引擎初始化成功 [{self.backend}] "
                        f"- 嵌入维度: {self.embedding_dim}"
                    )
                    return
                logger.warning("DINOv2 GPU 加载被跳过，回退至 ONNX/CPU")
            except Exception as e: logger.warning(f"PyTorch DINOv2 GPU 加载异常，尝试回退至 ONNX/CPU: {e}")

        # 2. 次选本地 ONNX 权重 (DINOv2 / 蒸馏 MobileNetV3)，仅未显式指定 model_path 时
        if not self._explicit_model:
            if self.backbone_type == "dinov2" and self.dinov2_onnx_path.exists(): self.model_path = self.dinov2_onnx_path
            elif self.backbone_type == "mobilenet_v3" and self.onnx_model_path.exists(): self.model_path = self.onnx_model_path

        if str(self.model_path).endswith(".onnx") and os.path.exists(self.model_path):
            self._load_onnx_session(self.model_path); return

        # 3. DINOv2 PyTorch Hub 兜底 (默认仅本地，联网需显式授权)，失败降级 MobileNetV3
        if self.backbone_type == "dinov2":
            logger.info("正在加载 DINOv2-Small 视觉基础模型 (dinov2_vits14)...")
            try:
                net = self._load_dinov2_hub()
                if net is None: raise RuntimeError("torch.hub 联网加载被禁用（未设置 SR_ALLOW_TORCH_HUB=1）")
                net.to(self.device).eval(); self.model = net; self.backend = f"dinov2_{self.device}"; logger.info(f"DINOv2-Small 度量学习引擎初始化成功 [{self.backend}] - 嵌入维度: {self.embedding_dim}"); return
            except Exception as e:
                logger.warning(f"加载 DINOv2 失败，降级回退至 MobileNetV3: {e}"); self.backbone_type = "mobilenet_v3"; self.embedding_dim = 576; self.input_size = (128, 128)
                if self.onnx_model_path.exists(): self.model_path = self.onnx_model_path; self._load_onnx_session(self.model_path); return

        # 4. 默认 PyTorch MobileNetV3
        try:
            has_local_pt = self.pt_model_path.exists(); net = MetricEmbeddingNet(embedding_dim=self.embedding_dim, pretrained=not has_local_pt)
            # BUG-YOLO-02: 仅在确无本地权重 (全新初始化) 时允许首次落盘，严禁异常时覆写仓库权重
            need_save = not has_local_pt
            if has_local_pt:
                try: net.load_state_dict(torch.load(self.pt_model_path, map_location="cpu", weights_only=True), strict=True); logger.info(f"已成功加载本地度量模型权重: {self.pt_model_path}")
                except Exception as e: logger.error(f"加载本地度量模型权重失败 (绝不覆写原路径): {self.pt_model_path} - {e}"); need_save = False

            if need_save:
                # 先写临时文件再原子替换，避免中断写坏原权重
                self.models_dir.mkdir(parents=True, exist_ok=True)
                tmp_path = self.pt_model_path.with_suffix(self.pt_model_path.suffix + ".tmp")
                try: torch.save(net.state_dict(), tmp_path); os.replace(tmp_path, self.pt_model_path); logger.info(f"度量模型初始权重已落盘: {self.pt_model_path}")
                except Exception as e: logger.warning(f"度量模型初始权重落盘失败 (继续内存运行): {e}")

            net.to(self.device).eval()
            self.model = net; self.backend = f"pytorch_{self.device}"; logger.info(f"度量学习引擎初始化成功 [{self.backend}] - 嵌入维度: {net.embedding_dim}")
        except Exception as e: logger.error(f"初始化 PyTorch 度量模型失败: {e}"); raise

    # ------------------------------------------------------------------ #
    # 低层描述子提取 (均为 L2 归一化 float32，点积即余弦)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_bgr3(image: np.ndarray) -> Optional[np.ndarray]:
        if image is None or image.size == 0: return None
        if image.ndim == 2: return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 3 and image.shape[2] == 4: return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return image

    @staticmethod
    def extract_color_histogram(image: np.ndarray, bins: Tuple[int, int] = (18, 8)) -> np.ndarray:
        """排除暗部背景/纯黑干扰的 2D (H, S) L1 归一化颜色直方图，惩罚反差色假阳性。"""
        if image is None or image.size == 0: return np.zeros(bins, dtype=np.float32)
        if image.ndim == 2: image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4: image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        # 排除暗部背景与透明底噪点 (V > 25, S > 20) — 单次 C++ SIMD inRange
        mask_u8 = cv2.inRange(hsv, (0, 21, 26), (180, 255, 255))
        hist = cv2.calcHist(
            [hsv], [0, 1], mask_u8 if cv2.countNonZero(mask_u8) > 0 else None, list(bins), [0, 180, 0, 256]
        )
        cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
        return hist.astype(np.float32)

    @staticmethod
    def extract_spatial_color_histogram(
        image: np.ndarray, category: Optional[str] = None, bins: Tuple[int, int] = (12, 6)
    ) -> np.ndarray:
        """核心主体区 2x2 空间分块 HSV 直方图并 L2 归一化 (默认 288 维)，区分色彩空间布局。"""
        out_dim = 4 * bins[0] * bins[1]; core = DeepMetricEngine._to_bgr3(crop_core_region(image, category)) if image is not None else None
        if core is None or core.size == 0: return np.zeros((out_dim,), dtype=np.float32)
        hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV); mask_u8 = cv2.inRange(hsv, (0, 20, 24), (180, 255, 255))
        mh, mw = max(1, hsv.shape[0] // 2), max(1, hsv.shape[1] // 2); parts: List[np.ndarray] = []
        for q_hsv, q_mask in (
            (hsv[:mh, :mw], mask_u8[:mh, :mw]),
            (hsv[:mh, mw:], mask_u8[:mh, mw:]),
            (hsv[mh:, :mw], mask_u8[mh:, :mw]),
            (hsv[mh:, mw:], mask_u8[mh:, mw:]),
        ):
            if q_hsv.size == 0:
                parts.append(np.zeros((bins[0] * bins[1],), dtype=np.float32)); continue
            h_q = cv2.calcHist(
                [q_hsv], [0, 1], q_mask if cv2.countNonZero(q_mask) > 0 else None, list(bins), [0, 180, 0, 256]
            ).reshape(-1)
            s = float(h_q.sum())
            if s > 1e-6: h_q = h_q / s
            parts.append(h_q.astype(np.float32))
        vec = np.concatenate(parts, axis=0); norm = float(np.linalg.norm(vec)); return (vec / norm if norm > 1e-6 else vec).astype(np.float32)

    @staticmethod
    def extract_core_structure_vector(
        image: np.ndarray, category: Optional[str] = None, grid_size: int = 24
    ) -> np.ndarray:
        """核心主体区 grid x grid CIELAB 零均值单位范数结构向量 (默认 1728 维)，点积即多通道 ZNCC。"""
        out_dim = grid_size * grid_size * 3; core = DeepMetricEngine._to_bgr3(crop_core_region(image, category)) if image is not None else None
        if core is None or core.size == 0: return np.zeros((out_dim,), dtype=np.float32)
        lab = cv2.cvtColor(
            cv2.resize(core, (grid_size, grid_size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB
        ).astype(np.float32)
        # 逐通道去均值并统一权重，抵抗亮度偏移同时保留色彩与明暗结构
        parts: List[np.ndarray] = []
        for c_idx, cw_val in enumerate((0.55, 0.225, 0.225)):
            ch = lab[:, :, c_idx].reshape(-1); ch = ch - float(ch.mean()); cn = float(np.linalg.norm(ch)); parts.append((ch / cn) * float(np.sqrt(cw_val)) if cn > 1e-5 else np.zeros_like(ch))
        vec = np.concatenate(parts, axis=0).astype(np.float32); norm = float(np.linalg.norm(vec)); return vec / norm if norm > 1e-6 else vec

    @staticmethod
    def extract_lab_ab_histogram(
        image: np.ndarray, category: Optional[str] = None, bins: Tuple[int, int] = (12, 12)
    ) -> np.ndarray:
        """核心主体区 CIELAB a/b 2D 色度直方图 (默认 144 维 L2 归一化)，区分同亮异色装备。"""
        out_dim = int(bins[0]) * int(bins[1]); core = DeepMetricEngine._to_bgr3(crop_core_region(image, category)) if image is not None else None
        if core is None or core.size == 0: return np.zeros((out_dim,), dtype=np.float32)
        lab = cv2.cvtColor(core, cv2.COLOR_BGR2LAB); mask_u8 = (lab[:, :, 0] > 20).astype(np.uint8) * 255; hist = (
            cv2.calcHist(
                [lab], [1, 2], mask_u8 if cv2.countNonZero(mask_u8) > 0 else None, list(bins), [0, 256, 0, 256]
            )
            .reshape(-1)
            .astype(np.float32)
        )
        norm = float(np.linalg.norm(hist))
        if norm > 1e-6: hist = hist / norm
        return np.ascontiguousarray(hist, dtype=np.float32)

    @staticmethod
    def extract_sobel_hog_descriptor(
        image: np.ndarray, category: Optional[str] = None, grid: int = 8, orient_bins: int = 8
    ) -> np.ndarray:
        """核心主体区 grid x grid Sobel-HOG 梯度方向描述子 (默认 512 维 L2 归一化)。"""
        out_dim = int(grid) * int(grid) * int(orient_bins); core = crop_core_region(image, category) if image is not None else None
        if core is None or core.size == 0: return np.zeros((out_dim,), dtype=np.float32)
        if core.ndim == 2: gray = core
        elif core.shape[2] == 4: gray = cv2.cvtColor(core, cv2.COLOR_BGRA2GRAY)
        else: gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
        cell_px = 4; side = int(grid) * cell_px; gray_r = cv2.resize(gray, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32); gx = cv2.Sobel(gray_r, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_r, cv2.CV_32F, 0, 1, ksize=3); mag = np.hypot(gx, gy)
        ang = np.mod(np.arctan2(gy, gx), np.pi) * (float(orient_bins) / np.pi); bin_idx = np.clip(np.floor(ang).astype(np.int32), 0, orient_bins - 1)
        desc = np.zeros((grid, grid, orient_bins), dtype=np.float32)
        for gy_i in range(grid):
            for gx_i in range(grid):
                patch = bin_idx[gy_i * cell_px : (gy_i + 1) * cell_px, gx_i * cell_px : (gx_i + 1) * cell_px]; np.add.at(
                    desc[gy_i, gx_i],
                    patch.reshape(-1),
                    mag[gy_i * cell_px : (gy_i + 1) * cell_px, gx_i * cell_px : (gx_i + 1) * cell_px].reshape(-1),
                )
        vec = desc.reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6: vec = vec / norm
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
        """批量提取 ±2px 平移抗偏移 CIELAB 零均值单位结构矩阵 (N_shifts, grid*grid*3)。"""
        out_dim = grid_size * grid_size * 3
        if image is None or image.size == 0: return np.zeros((0, out_dim), dtype=np.float32)
        h, w = image.shape[:2]
        if h < 24 or w < 24:
            return DeepMetricEngine.extract_core_structure_vector(
                image, category=category, grid_size=grid_size
            ).reshape(1, -1)
        bgr = image
        if bgr.ndim == 2: bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        elif bgr.shape[2] == 4: bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)

        rx1, ry1, rx2, ry2 = CATEGORY_CORE_CROP_RATIOS.get(str(category or ""), (0.10, 0.10, 0.90, 0.90))
        x1 = max(0, min(w - 1, int(round(w * rx1)))); y1 = max(0, min(h - 1, int(round(h * ry1)))); x2 = max(x1 + 1, min(w, int(round(w * rx2)))); y2 = max(y1 + 1, min(h, int(round(h * ry2))))
        if (x2 - x1) < 16 or (y2 - y1) < 16: x1, y1, x2, y2 = 0, 0, w, h

        cw_box, ch_box = x2 - x1, y2 - y1
        max_dx = max((abs(dx) for dx, _ in shifts), default=0); max_dy = max((abs(dy) for _, dy in shifts), default=0)
        px1, py1 = max(0, x1 - max_dx), max(0, y1 - max_dy); px2, py2 = min(w, x2 + max_dx), min(h, y2 + max_dy)
        lab_roi = cv2.cvtColor(bgr[py1:py2, px1:px2], cv2.COLOR_BGR2LAB); rh, rw = lab_roi.shape[:2]
        rel_x1, rel_y1 = x1 - px1, y1 - py1; patches = np.empty((len(shifts), grid_size * grid_size, 3), dtype=np.float32)
        for idx, (dx, dy) in enumerate(shifts):
            sx1 = max(0, min(rw - cw_box, rel_x1 + dx)); sy1 = max(0, min(rh - ch_box, rel_y1 + dy)); patches[idx] = cv2.resize(
                lab_roi[sy1 : sy1 + ch_box, sx1 : sx1 + cw_box], (grid_size, grid_size), interpolation=cv2.INTER_AREA
            ).reshape(-1, 3)
        patches -= patches.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(patches, axis=1, keepdims=True); ch_sqrt = np.array([np.sqrt(0.55), np.sqrt(0.225), np.sqrt(0.225)], dtype=np.float32).reshape(1, 1, 3)
        patches = np.where(norms > 1e-5, (patches / np.maximum(norms, 1e-5)) * ch_sqrt, 0.0); out = np.transpose(patches, (0, 2, 1)).reshape(len(shifts), out_dim).astype(np.float32)
        v_norms = np.linalg.norm(out, axis=1, keepdims=True); out = np.where(v_norms > 1e-6, out / np.maximum(v_norms, 1e-6), out); return np.ascontiguousarray(out, dtype=np.float32)

    # ------------------------------------------------------------------ #
    # 前向与特征提取
    # ------------------------------------------------------------------ #
    def _preprocess_chw(self, image: np.ndarray) -> np.ndarray:
        """空输入返回全零 BGR；否则走统一 preprocess 语义 resize + BGR->RGB + 仿射缩放 -> CHW。"""; target_w, target_h = self.input_size
        if image is None or int(np.size(image)) == 0: resized_bgr = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        else: resized_bgr = resize_slot_rgb(image, self.input_size)
        normed = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB).astype(np.float32); scale = getattr(self, "_norm_scale", None); bias = getattr(self, "_norm_bias", None)
        if scale is None or bias is None: scale = self._norm_scale = (1.0 / (255.0 * self.std)).astype(np.float32); bias = self._norm_bias = (-self.mean / self.std).astype(np.float32)
        normed *= scale; normed += bias; return np.ascontiguousarray(normed.transpose(2, 0, 1))

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """图像归一化预处理：Resize -> BGR->RGB -> 标准化 -> BCHW。"""; return np.ascontiguousarray(self._preprocess_chw(image)[np.newaxis, ...])

    def _forward_batch(self, batch_arr: np.ndarray) -> np.ndarray:
        """统一执行批量前向推理与 L2 归一化，返回 (N, embedding_dim) float32 矩阵。"""; backend = self.backend or ""
        if backend.startswith("dinov2"):
            with torch.inference_mode():
                tensor = torch.from_numpy(batch_arr).to(self.device)
                if self.device.startswith("cuda"):
                    with torch.amp.autocast("cuda"): raw_feats = self.model(tensor)
                else: raw_feats = self.model(tensor)
                feats = F.normalize(raw_feats.float(), p=2, dim=1).cpu().numpy().astype(np.float32); del tensor, raw_feats; return feats
        if backend.startswith("pytorch"):
            with torch.inference_mode():
                tensor = torch.from_numpy(batch_arr).to(self.device); raw_feats = self.model(tensor); feats = raw_feats.cpu().numpy().astype(np.float32); del tensor, raw_feats; return feats
        if backend == "onnx":
            input_names = getattr(self, "_ort_input_names", ())
            if not input_names: input_names = tuple(inp.name for inp in self.ort_session.get_inputs()); self._ort_input_names = input_names
            feed: Dict[str, Any] = {}
            for name in input_names:
                if name == "masks":
                    # DINOv2 ONNX 含 masks 掩码输入，传全零布尔矩阵即可 (N, 1)
                    feed["masks"] = np.zeros((batch_arr.shape[0], 1), dtype=bool)
                else: feed[name] = batch_arr
            raw_out = self.ort_session.run(None, feed)[0]; norms = np.linalg.norm(raw_out, axis=1, keepdims=True); return (raw_out / np.where(norms > 1e-12, norms, 1.0)).astype(np.float32)
        raise RuntimeError(f"未识别的推理后端: {self.backend}")

    def extract_feature(self, image: Union[str, Path, np.ndarray]) -> np.ndarray:
        """提取单张图像/路径的 L2 归一化特征向量 (embedding_dim,)。"""
        if isinstance(image, (str, Path)): image = imread_unicode(image)
        if image is None or image.size == 0: return np.zeros(self.embedding_dim, dtype=np.float32)
        return self._forward_batch(self.preprocess(image))[0]

    def extract_features_batch(self, images: List[Union[str, Path, np.ndarray]]) -> np.ndarray:
        """批量提取特征矩阵 (N, embedding_dim)，安全跳过空图像与无效路径。"""
        if not images: return np.empty((0, self.embedding_dim), dtype=np.float32)
        out = np.zeros((len(images), self.embedding_dim), dtype=np.float32); valid_indices: List[int] = []; valid_imgs: List[np.ndarray] = []
        for idx, img in enumerate(images):
            if isinstance(img, (str, Path)): img = imread_unicode(img)
            if img is None or not isinstance(img, np.ndarray) or img.size == 0: continue
            valid_indices.append(idx); valid_imgs.append(img)
        if not valid_indices: return out
        target_w, target_h = self.input_size; batch_arr = np.empty((len(valid_imgs), 3, target_h, target_w), dtype=np.float32)
        for row_idx, img in enumerate(valid_imgs): batch_arr[row_idx] = self._preprocess_chw(img)
        feats = self._forward_batch(batch_arr)
        for out_row, orig_idx in enumerate(valid_indices): out[orig_idx] = feats[out_row]
        return out

    # ------------------------------------------------------------------ #
    # 标签解析与赛季白名单
    # ------------------------------------------------------------------ #
    def _get_season_manager(self) -> Optional[Any]:
        """缓存获取 core.season.manager.get_season_manager，避免高频重复导入。"""
        if not getattr(self, "_season_mgr_checked", False):
            self._season_mgr_checked = True
            try:
                from core.season.manager import get_season_manager

                self._season_mgr_cache = get_season_manager
            except Exception: self._season_mgr_cache = None
        getter = getattr(self, "_season_mgr_cache", None)
        if getter is None: return None
        try: return getter()
        except Exception: return None

    def _resolve_canonical_label(
        self, raw_label: str, category: Optional[str] = None, season_mgr: Optional[Any] = None
    ) -> Optional[str]:
        """统一通过外部 label_resolver 或赛季管理器解析规范名称。"""
        if self.label_resolver is not None:
            try: return self.label_resolver(raw_label, category)
            except Exception: return None
        mgr = season_mgr if season_mgr is not None else self._get_season_manager()
        if mgr is None: return None
        try:
            if category == "items": return mgr.resolve_equipment_name(raw_label)
            return mgr.resolve_character_name(raw_label)
        except Exception: return None

    @staticmethod
    def _normalize_roster_filter(valid_labels: Optional[Any]) -> Optional[Set[str]]:
        """规范化当季有效标签集合 (支持列表/集合/字典输入，同时收录原标签与规范标签)。"""
        if valid_labels is None: return None
        items = valid_labels.keys() if isinstance(valid_labels, dict) else valid_labels; norm: Set[str] = set()
        for raw in items:
            s = str(raw or "").strip()
            if not s: continue
            norm.add(s.lower()); canon = get_canonical_label(s).strip().lower()
            if canon: norm.add(canon)
        return norm

    def _snapshot_unfiltered_gallery(self) -> None:
        """保存未裁剪前的全量内存索引视图，供动态切换赛季过滤器恢复。"""; self._unfiltered_gallery_state = (
            self.gallery.features,
            self.gallery.core_features,
            list(self.gallery.labels),
            list(self.gallery.canonical_labels),
            list(self.gallery.categories),
            list(self.gallery.file_paths),
        )

    def _restore_unfiltered_gallery(self) -> None:
        if self._unfiltered_gallery_state is None: return
        state = self._unfiltered_gallery_state
        if len(state) == 6: feats, core_feats, labels, canon_labels, cats, paths = state
        else:  # 兼容 5 元组旧快照
            feats, labels, canon_labels, cats, paths = state; core_feats = np.empty((0, self.embedding_dim), dtype=np.float32)
        self.gallery.features = feats; self.gallery.core_features = core_feats; self.gallery.labels = list(labels); self.gallery.canonical_labels = list(canon_labels)
        self.gallery.categories = list(cats); self.gallery.file_paths = list(paths)

    @staticmethod
    def _is_empty_template_label(raw_label: str, canonical_label: str) -> bool:
        return (
            "empty" in raw_label.lower()
            or "empty" in canonical_label.lower()
            or "空" in raw_label
            or "空" in canonical_label
        )

    def _apply_active_roster_filter(self) -> None:
        """Pruning 1: 按当季白名单裁剪过期模板，保留 empty/items 与单类零模板安全回退。"""; roster = getattr(self, "_active_roster_filter", None)
        if not roster or self.gallery.features.shape[0] == 0: return
        season_mgr = self._get_season_manager() if self.label_resolver is None else None

        cat_all_indices: Dict[str, List[int]] = {}
        cat_matched_indices: Dict[str, List[int]] = {}; cat_nonempty_hits: Dict[str, int] = {}
        for i, (raw_lbl, canon_lbl, cat) in enumerate(
            zip(self.gallery.labels, self.gallery.canonical_labels, self.gallery.categories)
        ):
            cat_str = str(cat or "")
            cat_all_indices.setdefault(cat_str, []).append(i); raw_s, canon_s = str(raw_lbl or "").strip(), str(canon_lbl or "").strip()
            if self._is_empty_template_label(raw_s, canon_s): cat_matched_indices.setdefault(cat_str, []).append(i); continue

            candidates = {raw_s.lower(), canon_s.lower()}
            resolved = self._resolve_canonical_label(raw_s, cat_str, season_mgr=season_mgr)
            if not resolved and canon_s != raw_s: resolved = self._resolve_canonical_label(canon_s, cat_str, season_mgr=season_mgr)
            if resolved:
                res_low = str(resolved).strip().lower()
                if res_low: candidates.add(res_low); candidates.add(get_canonical_label(res_low))
            if any(c in roster for c in candidates if c): cat_matched_indices.setdefault(cat_str, []).append(i); cat_nonempty_hits[cat_str] = cat_nonempty_hits.get(cat_str, 0) + 1

        keep_set: Set[int] = set()
        for cat_str, all_idxs in cat_all_indices.items():
            matched = cat_matched_indices.get(cat_str, [])
            # 类别过滤后剩余 0 模板，或 items 仅收到角色白名单导致 0 装备命中 -> 安全保留全量
            if not matched or (cat_str == "items" and cat_nonempty_hits.get(cat_str, 0) == 0):
                keep_set.update(all_idxs)
            else: keep_set.update(matched)

        kept_indices = sorted(keep_set)
        total_templates = len(self.gallery.labels)
        if len(kept_indices) == total_templates: return
        if self.gallery.core_features.shape[0] == total_templates:
            self.gallery.core_features = np.ascontiguousarray(
                self.gallery.core_features[kept_indices], dtype=np.float32
            )
        self.gallery.features = np.ascontiguousarray(self.gallery.features[kept_indices], dtype=np.float32)
        self.gallery.labels = [self.gallery.labels[i] for i in kept_indices]; self.gallery.canonical_labels = [self.gallery.canonical_labels[i] for i in kept_indices]
        self.gallery.categories = [self.gallery.categories[i] for i in kept_indices]; self.gallery.file_paths = [self.gallery.file_paths[i] for i in kept_indices]
        logger.info(f"Pruning 1 (Active-Season Gallery): 保留 {len(kept_indices)}/{total_templates} 个有效模板")

    def set_active_roster_filter(self, valid_labels: Optional[Any]) -> None:
        """设置当季有效角色/装备白名单并即时刷新内存素材库索引。"""; self._active_roster_filter = self._normalize_roster_filter(valid_labels)
        if not hasattr(self, "gallery") or self.gallery is None: return
        if self._unfiltered_gallery_state is None and self.gallery.features.shape[0] > 0: self._snapshot_unfiltered_gallery()
        self._category_cache.clear(); self._category_centering.clear(); self._category_hnsw.clear(); self._restore_unfiltered_gallery()
        self._apply_active_roster_filter(); self._rebuild_hnsw_indexes()

    def _reset_gallery_state(self, cleared_skipped: Optional[Dict[str, float]] = None) -> None:
        """彻底重置空库内存索引、描述子 LRU 与磁盘缓存。"""; self.gallery.features = np.empty((0, self.embedding_dim), dtype=np.float32)
        self.gallery.core_features = np.empty((0, self.embedding_dim), dtype=np.float32); self.gallery.labels = []; self.gallery.canonical_labels = []; self.gallery.categories = []
        self.gallery.file_paths = []; self.gallery.mtimes = {}; self.gallery.skipped_mtimes = cleared_skipped or {}; self._unfiltered_gallery_state = None
        with self.gallery._hist_lock:
            for store in (
                self.gallery.color_hists,
                self.gallery.spatial_hists,
                self.gallery.core_structs,
                self.gallery.lab_hists,
                self.gallery.sobel_hogs,
            ):
                store.clear()
        self.gallery.clear_cache(); self._rebuild_hnsw_indexes()

    def refresh_gallery(self, force: bool = False):
        """扫描 gallery/ 重构或增量复用特征索引；force=True 强制全量重算。"""; self._category_cache.clear(); self._category_centering.clear(); self._category_hnsw.clear()
        if hasattr(self, "model_sha256"): self.gallery.model_sha256 = self.model_sha256
        if getattr(self, "input_size", None): self.gallery.input_size = [int(self.input_size[0]), int(self.input_size[1])]
        if not force and self.gallery.is_cache_valid() and self.gallery.load_cache(): self._snapshot_unfiltered_gallery(); self._apply_active_roster_filter(); self._rebuild_hnsw_indexes(); return

        if not self.gallery_dir.exists():
            self._reset_gallery_state(); logger.info(f"素材库目录不存在，已清空索引: {self.gallery_dir}"); return

        logger.info(f"正在扫描素材库目录构建度量特征索引: {self.gallery_dir}...")
        new_labels: List[str] = []; new_categories: List[str] = []; new_paths: List[str] = []; new_mtimes: Dict[str, float] = {}
        new_skipped_mtimes: Dict[str, float] = {}; pre_hists: Dict[str, np.ndarray] = {}; pre_spatial: Dict[str, np.ndarray] = {}; pre_structs: Dict[str, np.ndarray] = {}
        feat_chunks: List[np.ndarray] = []; core_chunks: List[np.ndarray] = []; batch_imgs: List[np.ndarray] = []; batch_core: List[np.ndarray] = []; encode_batch_size = 32

        for sub_dir in sorted(self.gallery_dir.iterdir(), key=lambda p: p.name):
            if not sub_dir.is_dir(): continue
            # 避免 low 目录联结 (Junction) 与 characters_low 重复扫描
            if sub_dir.name == "low" and (self.gallery_dir / "characters_low").exists():
                continue
            category = sub_dir.name
            for img_path in sorted(sub_dir.iterdir(), key=lambda p: p.name):
                if not (img_path.is_file() and img_path.suffix.lower() in VALID_IMAGE_EXTENSIONS): continue
                resolved_str = str(img_path.resolve()); mtime_val = img_path.stat().st_mtime; img = imread_unicode(img_path)
                if img is None: new_skipped_mtimes[resolved_str] = mtime_val; continue
                new_labels.append(img_path.stem); new_categories.append(category); new_paths.append(resolved_str); new_mtimes[resolved_str] = mtime_val
                pre_hists[resolved_str] = self.extract_color_histogram(img); pre_spatial[resolved_str] = self.extract_spatial_color_histogram(img, category=category)
                pre_structs[resolved_str] = self.extract_core_structure_vector(img, category=category); batch_imgs.append(img); batch_core.append(crop_core_region(img, category))
                if len(batch_imgs) >= encode_batch_size:
                    feat_chunks.append(self.extract_features_batch(batch_imgs)); core_chunks.append(self.extract_features_batch(batch_core)); batch_imgs.clear(); batch_core.clear()

        if batch_imgs:
            feat_chunks.append(self.extract_features_batch(batch_imgs)); core_chunks.append(self.extract_features_batch(batch_core))

        if not feat_chunks:
            self._reset_gallery_state(cleared_skipped=new_skipped_mtimes); logger.info("素材库当前为空，已彻底清空全部特征索引并清理磁盘缓存。"); return

        self.gallery.features = np.ascontiguousarray(np.vstack(feat_chunks), dtype=np.float32)
        self.gallery.core_features = np.ascontiguousarray(np.vstack(core_chunks), dtype=np.float32); self.gallery.labels = new_labels
        self.gallery.canonical_labels = [get_canonical_label(str(x)) for x in new_labels]; self.gallery.categories = new_categories
        self.gallery.file_paths = new_paths; self.gallery.mtimes = new_mtimes; self.gallery.skipped_mtimes = new_skipped_mtimes
        with self.gallery._hist_lock:
            for store in (
                self.gallery.color_hists,
                self.gallery.spatial_hists,
                self.gallery.core_structs,
                self.gallery.lab_hists,
                self.gallery.sobel_hogs,
            ):
                store.clear()  # 索引重构时清理旧描述子缓存
        for fp, hist in pre_hists.items(): self.gallery.set_color_histogram(fp, hist)
        for fp, sh in pre_spatial.items(): self.gallery.set_spatial_histogram(fp, sh)
        for fp, st in pre_structs.items(): self.gallery.set_core_struct(fp, st)
        self.gallery.save_cache(
            precomputed_hists=pre_hists, precomputed_spatial=pre_spatial, precomputed_structs=pre_structs
        )
        self._snapshot_unfiltered_gallery()
        self._apply_active_roster_filter(); self._rebuild_hnsw_indexes(); logger.info(
            f"素材库索引构建完成！有效素材总数: {len(self.gallery.labels)} (含核心主体特征与空间结构索引)"
        )

    def compare(self, imageA: Union[str, Path, np.ndarray], imageB: Union[str, Path, np.ndarray]) -> float:
        """计算两张图像的余弦相似度，范围 [-1.0, 1.0]。"""; return round(float(np.dot(self.extract_feature(imageA), self.extract_feature(imageB))), 4)

    # ------------------------------------------------------------------ #
    # 相似度矩阵与检索
    # ------------------------------------------------------------------ #
    @staticmethod
    def _compute_centering_stats(
        feats: Optional[np.ndarray], canon_labels: List[str]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """按类别计算均值向量与中心化 L2 归一化矩阵（抑制 DINOv2 锥体坍缩）。"""
        if feats is None or feats.ndim != 2 or feats.shape[0] < 6 or len(set(canon_labels)) < 4: return None, None
        mu = np.mean(feats, axis=0, keepdims=True).astype(np.float32); cf = feats - mu; norms = np.linalg.norm(cf, axis=1, keepdims=True)
        if float(np.median(norms)) < 1e-4: return None, None
        cf = np.where(norms > 1e-5, cf / np.maximum(norms, 1e-5), feats).astype(np.float32); return mu, np.ascontiguousarray(cf, dtype=np.float32)

    def _get_category_centering(self, category: Optional[str]):
        if category in self._category_centering: return self._category_centering[category]
        sub_feats, _lbl, _paths, _cats, sub_canon, sub_core = self._get_category_candidates(category); mu_full, cen_full = self._compute_centering_stats(sub_feats, sub_canon)
        mu_core, cen_core = self._compute_centering_stats(sub_core, sub_canon); stats = (mu_full, cen_full, mu_core, cen_core); self._category_centering[category] = stats; return stats

    @staticmethod
    def _center_queries(q_feats: np.ndarray, mu: np.ndarray) -> np.ndarray:
        qc = q_feats - mu; norms = np.linalg.norm(qc, axis=1, keepdims=True); qc = np.where(norms > 1e-5, qc / np.maximum(norms, 1e-5), q_feats); return np.ascontiguousarray(qc, dtype=np.float32)

    @staticmethod
    def _blend_centered_sims(raw_sims: np.ndarray, cen_sims: np.ndarray, cat: Optional[str]) -> np.ndarray:
        """平滑融合原始余弦与中心化余弦，保持既有门槛语义并拉开跨类混淆差距。"""; alpha = 0.55 if cat == "items" else 0.50; return ((1.0 - alpha) * raw_sims + alpha * np.clip(cen_sims, -0.25, 1.0)).astype(np.float32)

    def _get_category_candidates(self, category: Optional[str]):
        """获取规范类别名对应的候选特征/元数据子集，并按需构建类别 Faiss-HNSW 索引。"""
        if category in self._category_cache: return self._category_cache[category]

        has_core = (
            self.gallery.core_features.shape == self.gallery.features.shape and self.gallery.features.shape[0] > 0
        )
        if not category:
            sub_core = self.gallery.core_features if has_core else None; res = (
                self.gallery.features,
                self.gallery.labels,
                self.gallery.file_paths,
                self.gallery.categories,
                self.gallery.canonical_labels,
                sub_core,
            )
            self._category_cache[category] = res
            if self.use_hnsw and self.gallery.features.shape[0] > 0: self._category_hnsw[category] = self.hnsw_indexer
            return res

        if category == "characters":
            target_categories = {"characters", "characters_low", "characters_high"}
        elif category == "characters_low": target_categories = {"characters_low"}
        elif category == "characters_high": target_categories = {"characters_high", "characters"}
        else: target_categories = {category}

        indices = [i for i, cat in enumerate(self.gallery.categories) if cat in target_categories]
        if not indices: res = (np.empty((0, self.embedding_dim), dtype=np.float32), [], [], [], [], None); self._category_cache[category] = res; return res

        sub_feats = np.ascontiguousarray(self.gallery.features[indices], dtype=np.float32)
        sub_core = np.ascontiguousarray(self.gallery.core_features[indices], dtype=np.float32) if has_core else None; res = (
            sub_feats,
            [self.gallery.labels[i] for i in indices],
            [self.gallery.file_paths[i] for i in indices],
            [self.gallery.categories[i] for i in indices],
            [self.gallery.canonical_labels[i] for i in indices],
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
        self, queries: np.ndarray, category: Optional[str] = None, *, cand_features: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """BLAS Level-3 GEMM 批量余弦相似度矩阵 (N_q, N_cand)。"""
        q = np.ascontiguousarray(queries, dtype=np.float32)
        if q.ndim == 1: q = q.reshape(1, -1)
        if q.size == 0: return np.empty((q.shape[0], 0), dtype=np.float32)
        cands = cand_features if cand_features is not None else self._get_category_candidates(category)[0]
        if cands is None or cands.size == 0: return np.empty((q.shape[0], 0), dtype=np.float32)
        return np.matmul(q, np.ascontiguousarray(cands, dtype=np.float32).T)

    def _compute_similarity_rows(
        self, q_feats: np.ndarray, cat: Optional[str], cand_features: np.ndarray, top_k: int
    ) -> np.ndarray:
        """按运行时配置选择 Faiss-HNSW、BLAS GEMM 或逐行内积检索。"""
        n_q, n_cand = q_feats.shape[0], cand_features.shape[0]
        if n_q == 0 or n_cand == 0: return np.empty((n_q, 0), dtype=np.float32)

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
            sims_top, idxs_top = indexer.search(q_feats, top_k=min(n_cand, max(top_k * 8, 32))); sim_matrix = np.full((n_q, n_cand), -1.0, dtype=np.float32)
            q_cen = self._center_queries(q_feats, mu_full) if use_center else None
            for r in range(n_q):
                valid_mask = idxs_top[r] >= 0; valid_cols = idxs_top[r][valid_mask]
                if use_center and q_cen is not None and valid_cols.size > 0:
                    cen_r = np.matmul(q_cen[r], cen_full[valid_cols].T); sim_matrix[r, valid_cols] = self._blend_centered_sims(sims_top[r][valid_mask], cen_r, cat)
                else: sim_matrix[r, valid_cols] = sims_top[r][valid_mask]
            return sim_matrix

        if self.gemm_accel:
            raw_matrix = self.batch_gemm_similarity(q_feats, cat, cand_features=cand_features)
        else:
            raw_matrix = np.empty((n_q, n_cand), dtype=np.float32)
            for r in range(n_q): raw_matrix[r] = np.dot(cand_features, q_feats[r])
        if use_center:
            q_cen = self._center_queries(q_feats, mu_full); return self._blend_centered_sims(
                raw_matrix, self.batch_gemm_similarity(q_cen, cat, cand_features=cen_full), cat
            )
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
        """批量检索一组卡牌切片：单次 Batch Forward + 级联多尺度早停 + HSV 色彩门禁。

        category / enable_color_verification 分别为 categories / fuse_color_score 的兼容别名。
        """
        if not crop_images or self.gallery.features.shape[0] == 0:
            return [[] for _ in crop_images]

        eff_categories = categories if categories is not None else category
        if eff_categories is None or isinstance(eff_categories, str): cat_list = [eff_categories] * len(crop_images)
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

        mats = [imread_unicode(img) if isinstance(img, (str, Path)) else img for img in crop_images]
        valid_indices = [i for i, m in enumerate(mats) if m is not None and m.size > 0]
        if not valid_indices: return [[] for _ in crop_images]

        feats_full = self.extract_features_batch([mats[i] for i in valid_indices])

        self.last_provisional_labels.clear()
        cat_to_k_indices: Dict[Optional[str], List[int]] = {}
        for k, orig_idx in enumerate(valid_indices): cat_to_k_indices.setdefault(cat_list[orig_idx], []).append(k)

        all_sims: List[np.ndarray] = [np.empty(0, dtype=np.float32) for _ in valid_indices]
        cand_meta_list: List[Any] = [None] * len(valid_indices); core_crops: List[np.ndarray] = []; needs_core_list: List[int] = []

        # 3. 类别聚合相似度检索 (Faiss-HNSW / Level-3 BLAS GEMM)
        for cat, k_indices in cat_to_k_indices.items():
            cand_tuple = self._get_category_candidates(cat); cand_features, cand_canon_labels, cand_core_features = cand_tuple[0], cand_tuple[4], cand_tuple[5]
            for k in k_indices: cand_meta_list[k] = cand_tuple
            if cand_features.shape[0] == 0: continue

            sim_matrix = self._compute_similarity_rows(feats_full[k_indices], cat, cand_features, top_k=top_k)
            eff_exit = max(float(early_exit_thresh), 0.94) if cand_core_features is not None else float(early_exit_thresh)
            for row_idx, k in enumerate(k_indices):
                row_sims = sim_matrix[row_idx]; all_sims[k] = row_sims
                if row_sims.size == 0: continue
                best_j = int(np.argmax(row_sims)); max_sim = float(row_sims[best_j])
                # 即便 Top-1 分数高，若与不同规范标签的 Margin 窄也必须进入核心区复核
                margin_12 = 1.0
                if row_sims.size >= 2 and cand_core_features is not None:
                    best_canon = cand_canon_labels[best_j]; k_top = min(row_sims.size, 8)
                    top_idxs = np.argpartition(-row_sims, k_top - 1)[:k_top]; top_idxs = top_idxs[np.argsort(-row_sims[top_idxs])]
                    for tj in top_idxs:
                        if cand_canon_labels[int(tj)] != best_canon: margin_12 = max_sim - float(row_sims[int(tj)]); break
                m = mats[valid_indices[k]]; h, w = m.shape[:2]
                if multiscale and h >= 36 and w >= 36 and max_sim >= 0.25 and (max_sim < eff_exit or margin_12 < 0.08): core_crops.append(crop_core_region(m, cat)); needs_core_list.append(k)

        # 4. 第二轮：核心区单次 Batch 提取与核心-核心精准比对
        if core_crops:
            feats_core = self.extract_features_batch(core_crops); core_cat_groups: Dict[Optional[str], List[Tuple[int, int]]] = {}
            for j, k in enumerate(needs_core_list): core_cat_groups.setdefault(cat_list[valid_indices[k]], []).append((j, k))

            for cat, group in core_cat_groups.items():
                cand_tuple = self._get_category_candidates(cat); cand_features, cand_core_features = cand_tuple[0], cand_tuple[5]
                if cand_features.shape[0] == 0: continue
                j_indices = [g[0] for g in group]; k_indices = [g[1] for g in group]; q_core_sub = feats_core[j_indices]
                if cand_core_features is not None and cand_core_features.shape == cand_features.shape:
                    sim_core_matrix = self.batch_gemm_similarity(q_core_sub, cat, cand_features=cand_core_features); _mu_full, _cen_full, mu_core, cen_core = self._get_category_centering(cat)
                    if mu_core is not None and cen_core is not None and cen_core.shape == cand_core_features.shape:
                        sim_core_matrix = self._blend_centered_sims(
                            sim_core_matrix,
                            self.batch_gemm_similarity(
                                self._center_queries(q_core_sub, mu_core), cat, cand_features=cen_core
                            ),
                            cat,
                        )
                    w_core = 0.65 if cat == "items" else 0.55
                    for row_idx, k in enumerate(k_indices): all_sims[k] = ((1.0 - w_core) * all_sims[k]) + (w_core * sim_core_matrix[row_idx])
                else:
                    sim_core_matrix = self._compute_similarity_rows(q_core_sub, cat, cand_features, top_k=top_k)
                    for row_idx, k in enumerate(k_indices): all_sims[k] = np.maximum(all_sims[k], sim_core_matrix[row_idx])

        # 5. 排序、色彩门禁聚合及未知低置信目标冷启动增量聚类
        results: List[List[Dict[str, Any]]] = [[] for _ in crop_images]
        for k, orig_idx in enumerate(valid_indices):
            cand_features, sub_labels, sub_paths, sub_cats, sub_canonical_labels, _sub_core = cand_meta_list[k]; similarities = all_sims[k]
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
                mat_cur = mats[orig_idx]; std_sample = mat_cur[::2, ::2] if (mat_cur.shape[0] >= 8 and mat_cur.shape[1] >= 8) else mat_cur
                if self.enable_cold_start and float(np.std(std_sample)) > 8.0: self.last_provisional_labels[orig_idx] = self.cold_start_clusterer.observe(feats_full[k], mat_cur)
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
        """有界纯乘性色彩门禁 (全局 HSV + 2x2 空间 HSV + CIELAB a/b)，严禁高分加性抬升。"""
        w = self.color_score_weight
        if not self.fuse_color_score or w <= 0.0 or q_hist is None: return raw_sim, 1.0
        tpl_hist = self.gallery.get_color_histogram(tpl_path)
        if tpl_hist is None: return raw_sim, 1.0

        global_color = max(0.0, float(cv2.compareHist(q_hist, tpl_hist, cv2.HISTCMP_CORREL)))
        spatial_color = global_color
        if q_spatial is not None:
            tpl_spatial = self.gallery.get_spatial_histogram(tpl_path, category=category)
            if tpl_spatial is not None and tpl_spatial.shape == q_spatial.shape:
                s_dot = float(np.dot(q_spatial, tpl_spatial))
                if s_dot > 0.0: spatial_color = min(1.0, max(0.0, s_dot))
        lab_color = None
        if q_lab_hist is not None:
            tpl_lab = self.gallery.get_lab_histogram(tpl_path, category=category)
            if tpl_lab is not None and tpl_lab.shape == q_lab_hist.shape: lab_color = min(1.0, max(0.0, float(np.dot(q_lab_hist, tpl_lab))))
        color_sim = (
            0.35 * global_color + 0.40 * spatial_color + 0.25 * lab_color
            if lab_color is not None
            else 0.45 * global_color + 0.55 * spatial_color
        )
        # 纯有界乘性重排: 高色相似度仅给微幅乘性 tie-breaker (<=1+0.04*w)，严禁加性抬升低分
        if color_sim < 0.25:
            mult = (1.0 - w) + w * color_sim
        elif color_sim >= 0.65: mult = 1.0 + 0.16 * w * (color_sim - 0.65)
        else: mid_w = 0.4 * w; mult = (1.0 - mid_w) + mid_w * color_sim
        return max(0.0, min(1.0, raw_sim * mult)), color_sim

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
        if q_struct is None: return base_sim, 0.0
        tpl_struct = self.gallery.get_core_struct(tpl_path, category=category)
        if tpl_struct is None or tpl_struct.shape != q_struct.shape: return base_sim, 0.0
        lab_zncc = max(0.0, min(1.0, float(np.dot(q_struct, tpl_struct.astype(np.float32, copy=False))))); struct_sim = lab_zncc
        if q_hog is not None and float(np.linalg.norm(q_hog)) > 1e-6:
            tpl_hog = self.gallery.get_sobel_hog(tpl_path, category=category)
            if tpl_hog is not None and tpl_hog.shape == q_hog.shape and float(np.linalg.norm(tpl_hog)) > 1e-6:
                hog_sim = max(0.0, min(1.0, float(np.dot(q_hog, tpl_hog)))); struct_sim = 0.65 * lab_zncc + 0.35 * hog_sim
        struct_adj = self._compute_struct_adjustment(struct_sim, category=category); return max(0.0, min(1.0, base_sim * (1.0 + struct_adj))), struct_sim

    @staticmethod
    def _compute_struct_adjustment(struct_sim: float, *, category: Optional[str] = None) -> float:
        if category == "items": return max(-0.14, min(0.06, 0.22 * (struct_sim - 0.55)))
        if category == "characters_low": return max(-0.10, min(0.05, 0.14 * (struct_sim - 0.50)))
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
        """统一排序、色彩门禁与核心结构 ZNCC 融合重排逻辑。"""
        sim_floor = min_similarity * 0.85 if min_similarity >= 0 else min_similarity * 1.15; top_limit = max(top_k * 5, 16)

        valid_idx = np.flatnonzero(similarities >= sim_floor)
        if valid_idx.size == 0: return []

        if aggregate_canonical:
            grouped_sim: Dict[str, Tuple[int, float]] = {}
            for j_np in valid_idx:
                j = int(j_np); lbl, c_sim = sub_canonical_labels[j], float(similarities[j])
                if lbl not in grouped_sim or c_sim > grouped_sim[lbl][1]: grouped_sim[lbl] = (j, c_sim)
            sorted_candidates = sorted(grouped_sim.items(), key=lambda x: x[1][1], reverse=True); evaluated = [
                (lbl, best_j, max_c_sim) for lbl, (best_j, max_c_sim) in sorted_candidates[:top_limit]
            ]
        else:
            valid_sims = similarities[valid_idx]
            if valid_idx.size > top_limit: part = np.argpartition(-valid_sims, top_limit - 1)[:top_limit]; sub_order = part[np.argsort(-valid_sims[part])]
            else: sub_order = np.argsort(-valid_sims)
            evaluated = [
                (sub_labels[int(valid_idx[p])], int(valid_idx[p]), float(valid_sims[p])) for p in sub_order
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
        has_geom = bool(evaluated) and orig_img is not None and orig_img.shape[0] >= 24 and orig_img.shape[1] >= 24; q_hist = self.extract_color_histogram(orig_img) if should_verify_color else None
        q_spatial = self.extract_spatial_color_histogram(orig_img, category=eff_q_cat) if should_verify_color else None
        q_lab_hist = self.extract_lab_ab_histogram(orig_img, category=eff_q_cat) if should_verify_color else None
        q_struct = self.extract_core_structure_vector(orig_img, category=eff_q_cat) if has_geom else None; q_hog = self.extract_sobel_hog_descriptor(orig_img, category=eff_q_cat) if has_geom else None

        scored_items: List[Dict[str, Any]] = []
        for display_name, best_j, raw_sim in evaluated:
            raw_lbl, tpl_path, tpl_cat = sub_labels[best_j], sub_paths[best_j], sub_cats[best_j]; fused_sim, color_sim = self._fuse_color_score(
                q_hist, tpl_path, raw_sim, q_spatial=q_spatial, q_lab_hist=q_lab_hist, category=tpl_cat or eff_q_cat
            )
            base_sim = fused_sim
            fused_sim, struct_sim = self._fuse_structure_score(
                q_struct, tpl_path, base_sim, q_hog=q_hog, category=tpl_cat or eff_q_cat
            )
            # 身份分 = 纯 embedding 余弦 (不看颜色/结构)；门禁与置信度只认它
            identity_sim = max(0.0, min(1.0, _as_float(raw_sim, 0.0)))
            # 色彩/结构只作为有界 tie-breaker：不得把同身份候选挤出 [id-0.10, id+0.06]
            fused_sim = _bound_to_identity(fused_sim, identity_sim)
            base_sim = _bound_to_identity(base_sim, identity_sim); scored_items.append(
                {
                    "name": display_name,
                    "canonical_name": sub_canonical_labels[best_j],
                    "variant_name": raw_lbl,
                    "category": tpl_cat,
                    "similarity": fused_sim,
                    "identity_similarity": round(identity_sim, 4),
                    "_identity_sim": identity_sim,
                    "_base_sim": base_sim,
                    "raw_similarity": round(raw_sim, 4),
                    "color_similarity": color_sim,
                    "struct_similarity": round(struct_sim, 4),
                    "template_path": tpl_path,
                }
            )

        scored_items.sort(key=lambda x: x["similarity"], reverse=True)

        # Top-K ±2px 抗偏移核心区 Lab ZNCC 精排 (零磁盘热路径 I/O，单帧 <1ms)
        if has_geom and scored_items:
            prelim_top1 = float(scored_items[0]["similarity"]); prelim_margin = 1.0; top1_c = scored_items[0]["canonical_name"]
            for nxt in scored_items[1:]:
                if nxt["canonical_name"] != top1_c: prelim_margin = max(0.0, prelim_top1 - float(nxt["similarity"])); break
            if eff_q_cat in ("items", "characters_low") or prelim_top1 < 0.94 or prelim_margin < 0.12:
                rerank_targets: List[Tuple[Dict[str, Any], np.ndarray]] = []; seen_canons: Set[str] = set()
                for item in scored_items:
                    c_name = item["canonical_name"]
                    if c_name in seen_canons: continue
                    seen_canons.add(c_name); t_vec = self.gallery.get_core_struct(item["template_path"], category=item["category"] or eff_q_cat)
                    if t_vec is not None and t_vec.size == 24 * 24 * 3: rerank_targets.append((item, t_vec.astype(np.float32, copy=False)))
                    if len(rerank_targets) >= 5: break
                if rerank_targets:
                    q_shifts = self.extract_shifted_core_structure_vectors(orig_img, category=eff_q_cat)
                    if q_shifts.shape[0] > 0:
                        t_mat = np.vstack([t for _, t in rerank_targets]); best_znccs = np.max(np.matmul(q_shifts, t_mat.T), axis=0)
                        for (item, _), zncc_val in zip(rerank_targets, best_znccs):
                            s_sim = max(0.0, min(1.0, float(zncc_val))); s_adj = self._compute_struct_adjustment(s_sim, category=item["category"] or eff_q_cat)
                            item["struct_similarity"] = round(s_sim, 4); item["similarity"] = _bound_to_identity(
                                _as_float(item.get("_base_sim"), 0.0) * (1.0 + s_adj),
                                _as_float(item.get("_identity_sim"), 0.0),
                            )
                        scored_items.sort(key=lambda x: x["similarity"], reverse=True)

        # Margin 语义：只统计"真正被打分"的不同规范候选；仅一个候选时显式 margin=None + degenerate=True
        degenerate = len({str(it.get("canonical_name") or "") for it in scored_items}) < 2
        top1_margin: Optional[float] = None
        if not degenerate:
            top1_margin = 1.0; top1_canon = scored_items[0]["canonical_name"]; found_other = False
            for nxt in scored_items[1:]:
                if nxt["canonical_name"] != top1_canon:
                    top1_margin = max(
                        0.0,
                        _as_float(scored_items[0].get("similarity"), 0.0) - _as_float(nxt.get("similarity"), 0.0),
                    )
                    found_other = True
                    break
            if not found_other and similarities.size >= 2:
                other_sims = [
                    float(similarities[j]) for j, cl in enumerate(sub_canonical_labels) if cl != top1_canon
                ]
                if other_sims:
                    top1_margin = max(0.0, _as_float(scored_items[0].get("similarity"), 0.0) - max(other_sims))

        query_res: List[Dict[str, Any]] = []
        for rank, item in enumerate(scored_items[:top_k], 1):
            # 验收门禁只看身份分 (纯 embedding 余弦)：色彩/结构融合分不得把同身份候选判成未知
            if _as_float(item.get("_identity_sim"), 0.0) < min_similarity:
                continue
            item_copy = dict(item); item_copy.pop("_base_sim", None); item_copy.pop("_identity_sim", None); item_copy["rank"] = rank
            item_copy["similarity"] = round(_as_float(item.get("similarity"), 0.0), 4); item_copy["identity_similarity"] = round(_as_float(item.get("identity_similarity"), 0.0), 4)
            item_copy["color_similarity"] = round(_as_float(item.get("color_similarity"), 1.0), 4); item_copy["struct_similarity"] = round(_as_float(item.get("struct_similarity"), 0.0), 4)
            item_copy["raw_similarity"] = round(_as_float(item.get("raw_similarity"), 0.0), 4); item_copy["degenerate"] = bool(degenerate)
            item_copy["margin"] = (round(float(top1_margin), 4) if top1_margin is not None else None) if rank == 1 else 0.0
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
        """在素材库中检索单张切片的最佳匹配项 (向下兼容单切片检索)。"""
        eff_cat = category if category is not None else category_filter; eff_color = (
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
        """单张切片识别 (供 Stage-2 卡槽正交识别器)：支持 center_roi_ratio 中心立绘裁剪与 mask。"""
        if crop_image is None or crop_image.size == 0: return None

        eff_cat = category if category is not None else category_filter
        eff_color = (
            bool(fuse_color_score)
            if fuse_color_score is not None
            else (True if enable_color_verification is None else bool(enable_color_verification))
        )

        img = crop_image
        orig_h, orig_w = crop_image.shape[:2]; roi_slice: Optional[Tuple[int, int, int, int]] = None
        if center_roi_ratio is not None and len(center_roi_ratio) == 4:
            rx1, ry1, rx2, ry2 = (max(0.0, min(1.0, float(v))) for v in center_roi_ratio); x1, y1 = int(round(orig_w * rx1)), int(round(orig_h * ry1))
            x2, y2 = int(round(orig_w * rx2)), int(round(orig_h * ry2))
            if x2 > x1 and y2 > y1: img = img[y1:y2, x1:x2]; roi_slice = (x1, y1, x2, y2)

        if mask is not None and isinstance(mask, np.ndarray) and mask.size > 0:
            eff_mask = mask
            if roi_slice is not None and eff_mask.shape[:2] == (orig_h, orig_w): mx1, my1, mx2, my2 = roi_slice; eff_mask = eff_mask[my1:my2, mx1:mx2]
            if eff_mask.shape[:2] == img.shape[:2]:
                if eff_mask.ndim == 3: eff_mask = eff_mask[:, :, 0]
                if eff_mask.dtype != np.uint8: eff_mask = (eff_mask > 0).astype(np.uint8) * 255
                img = cv2.bitwise_and(img, img, mask=eff_mask)

        matches = self.query(
            crop_image=img,
            category=eff_cat,
            top_k=top_k,
            min_similarity=min_similarity,
            enable_color_verification=eff_color,
            fuse_color_score=eff_color,
        )
        if not matches:
            return None
        best = matches[0]; raw_lbl = (
            best.get("variant_name") or best.get("name") or best.get("canonical_name") or best.get("label") or ""
        )
        best["label"] = raw_lbl
        resolved = self._resolve_canonical_label(raw_lbl, best.get("category") or eff_cat)
        if resolved: best["canonical_name"] = resolved
        elif not best.get("canonical_name"): best["canonical_name"] = raw_lbl
        return best

    def export_onnx(self, output_path: Optional[str] = None) -> str:
        """PyTorch 度量模型一键导出 ONNX (供纯 CPU/DirectML 端侧部署)；ONNX 后端时仅复制校验。"""; out_p = Path(output_path) if output_path else (
            self.dinov2_onnx_path if self.backbone_type == "dinov2" else self.onnx_model_path
        )
        out_p.parent.mkdir(parents=True, exist_ok=True)

        # 纯 ONNX 运行时或无 PyTorch 模型的安全处理 (消除 'NoneType'.eval 崩溃)
        if self.backend == "onnx" or self.model is None:
            if self.model_path and Path(self.model_path).exists() and Path(self.model_path).suffix.lower() == ".onnx":
                src_onnx = Path(self.model_path).resolve()
                if src_onnx != out_p.resolve():
                    import shutil

                    shutil.copy2(str(src_onnx), str(out_p))
                    logger.info(f"当前后端为 ONNX，已复制已有模型至目标路径: {out_p}")
                else: logger.info(f"当前 ONNX 模型已位于目标输出路径: {out_p}")
                return str(out_p.resolve())
            raise RuntimeError(
                f"无法导出 ONNX 模型：当前推理后端为 '{self.backend}'，未加载 PyTorch 模型实例 (self.model is None)，"
                f"且当前模型路径 [{self.model_path}] 不是有效的 ONNX 文件。"
            )

        logger.info(f"正在导出 PyTorch 度量模型为 ONNX 格式: {out_p}...")
        dummy_input = torch.randn(1, 3, self.input_size[1], self.input_size[0]).to(self.device); self.model.eval(); torch.onnx.export(
            self.model,
            dummy_input,
            str(out_p),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["embedding"],
            dynamic_axes={"input": {0: "batch_size"}, "embedding": {0: "batch_size"}},
        )
        try:
            import onnxslim

            onnxslim.slim(str(out_p), str(out_p))
            logger.info("已完成 onnxslim 结构剪裁加速优化！")
        except Exception: pass
        logger.info(f"ONNX 度量模型导出完成: {out_p} (大小: {out_p.stat().st_size / 1024 / 1024:.2f} MB)"); return str(out_p)

__all__ = [
    "DeepMetricEngine",
    "AssetGallery",
    "imread_unicode",
    "get_canonical_label",
    "VALID_IMAGE_EXTENSIONS",
]
