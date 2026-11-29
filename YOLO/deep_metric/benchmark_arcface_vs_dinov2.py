# -*- coding: utf-8 -*-
"""
deep_metric/benchmark_arcface_vs_dinov2.py
==========================================
独立基准对比脚本: 【新 ArcFace ONNX】 vs 【冻结零样本 DINOv2】 vs 【旧 MobileNetV3 度量】。

评测集:
  (A) 合成极端压测集: 强透视斜切 + 3★ 换星 + 左上绿拇指 + 半透明横幅遮挡 + 分辨率退化,
      覆盖全部 179 类, 统计 Top-1 / Top-5 / Margin, 以及易混组 (zgnqg/kldl/bl/zgn/syq/fj、
      jy/shen/jq、wet/dh/dhyy) 的最小 Margin。
  (B) 真实游戏截图: 用当前 YOLO (runs/my_model/weights/best.onnx, imgsz=1280) 检测槽位,
      逐槽位输出 Top-1/Top-2 概率、Margin, 并统计三个模型的 CPU/GPU 批推理耗时。

用法:
  python benchmark_arcface_vs_dinov2.py                      # 全量 (A)+(B)
  python benchmark_arcface_vs_dinov2.py --fast                # 每类 3 张压测
  python benchmark_arcface_vs_dinov2.py --shots shot_0020_135952.png
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from arcface_taxonomy import (  # noqa: E402
    DEEP_METRIC_DIR,
    GALLERY_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    Taxonomy,
    load_or_build_taxonomy,
)
try:  # noqa: E402
    from deep_metric.paths import APP_DIR
except ImportError:
    from paths import APP_DIR
from slot_randomizer import build_stress_images  # noqa: E402

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

ARCFACE_ONNX = MODELS_DIR / "arcface_slot_classifier.onnx"
ARCFACE_META = MODELS_DIR / "arcface_slot_classifier_meta.json"
DINOV2_ONNX = MODELS_DIR / "dinov2_vits14.onnx"
MNV3_ONNX = MODELS_DIR / "metric_mobilenetv3.onnx"
GALLERY_DINO_NPZ = GALLERY_DIR / "gallery_features_dinov2.npz"
GALLERY_MNV3_NPZ = GALLERY_DIR / "gallery_features.npz"
GALLERY_META = GALLERY_DIR / "gallery_meta.json"
YOLO_ONNX = PROJECT_ROOT / "YOLO" / "runs" / "my_model" / "weights" / "best.onnx"
SHOT_DIR = APP_DIR / "captures" / "interval_20261128_135852"

SLOT_CLASSES = {"slot_front", "slot_bench", "slot_shop", "slot_item", "slot_partner"}

#: 易混组 (以类目账本中的主码表示; 别名会在运行时解析到主码)
CONFUSION_GROUPS = {
    "同色系二次元 (zgnqg/kldl/bl/zgn/syq/fj)": ["zgnqg", "kldl", "bl", "zgn", "syq", "fj"],
    "景元系 (jy/shen/jq)": ["jy", "shen", "jq"],
    "丹恒/瓦尔特系 (wet/dh/dhyy)": ["wet", "dh", "dhyy"],
}


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# 预处理 / 推理封装
# --------------------------------------------------------------------------- #
def _resize_bgr_to_chw(img_bgr: np.ndarray, size: int) -> np.ndarray:
    """与 metric_engine 一致的语义: 直接拉伸到 (size,size), BGR->RGB, ImageNet 归一化。"""
    if img_bgr.shape[0] != size or img_bgr.shape[1] != size:
        interp = cv2.INTER_AREA if img_bgr.shape[0] > size else cv2.INTER_LINEAR
        img_bgr = cv2.resize(img_bgr, (size, size), interpolation=interp)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)


class OrdinalModel:
    """统一接口: batch_predict(list[ndarray BGR]) -> (probs[N,C], embs[N,D])。"""

    name = "base"
    input_size = 224

    def __init__(self, taxonomy: Taxonomy):
        self.tax = taxonomy
        self.sess = None
        self.providers: List[str] = []
        self.latency: Dict[str, Optional[float]] = {}

    def _make_session(self, path: Path, provider: str = "cpu", threads: int = 8):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if provider == "cuda" else ["CPUExecutionProvider"]
        sess = ort.InferenceSession(str(path), so, providers=provs)
        return sess, list(sess.get_providers())

    def preprocess_batch(self, imgs: Sequence[np.ndarray]) -> np.ndarray:
        arr = np.empty((len(imgs), 3, self.input_size, self.input_size), dtype=np.float32)
        for i, img in enumerate(imgs):
            arr[i] = _resize_bgr_to_chw(img, self.input_size)
        return arr

    def _feed(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        return {self.input_name: x}

    def bench(self, batch: int = 10, runs: int = 30) -> float:
        x = np.random.randn(batch, 3, self.input_size, self.input_size).astype(np.float32)
        feed = self._feed(x)
        for _ in range(5):
            self.sess.run(None, feed)
        t0 = time.perf_counter()
        for _ in range(runs):
            self.sess.run(None, feed)
        return (time.perf_counter() - t0) / runs * 1000.0


class ArcFaceModel(OrdinalModel):
    """闭集 ArcFace 分类器: logits -> 校准概率, embedding -> 归一化特征。"""

    name = "ArcFace(新)"

    def __init__(self, taxonomy: Taxonomy, onnx_path: Path = ARCFACE_ONNX, meta_path: Path = ARCFACE_META):
        super().__init__(taxonomy)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.meta = meta
        self.input_size = int(meta["input_size"][0])
        self.sess, self.providers = self._make_session(onnx_path)
        self.input_name = self.sess.get_inputs()[0].name
        self.empty_index = meta.get("empty_index")
        self.num_classes = int(meta["num_classes"])
        self.embed_dim = int(meta["embedding_dim"])
        self.slices = {k: list(v) for k, v in meta["category_slices"].items()}
        # 校验类序与账本一致
        assert meta["class_names"] == [c.code for c in taxonomy.classes], "ArcFace meta 与 class_index 类序不一致"

    def infer(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        logits, emb = self.sess.run(None, {"input": x})
        return logits.astype(np.float32), emb.astype(np.float32)

    def masked_probs(self, logits: np.ndarray, allowed: np.ndarray) -> np.ndarray:
        """把 logits 限制在允许的类目切片上再做 softmax (与运行时白名单语义一致)。"""
        z = logits.copy()
        mask = np.zeros(z.shape[1], dtype=bool)
        mask[allowed] = True
        z[:, ~mask] = -1e9
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


class GalleryEmbeddingModel(OrdinalModel):
    """DINOv2 / MobileNetV3: 特征 -> 与 gallery 特征做余弦检索 (AggregateCanonical=max)。"""

    def __init__(self, taxonomy: Taxonomy, onnx_path: Path, npz_path: Path, input_size: int, name: str, inputs_extra: bool = False):
        super().__init__(taxonomy)
        self.name = name
        self.input_size = int(input_size)
        self.sess, self.providers = self._make_session(onnx_path)
        self.input_name = "input"
        self.inputs_extra = inputs_extra
        z = np.load(npz_path, allow_pickle=True)
        self._need_masks = inputs_extra
        feats = np.asarray(z["features"], dtype=np.float32)
        meta = json.loads(GALLERY_META.read_text(encoding="utf-8"))
        labels = list(meta["labels"])
        paths = list(meta["file_paths"])
        assert len(labels) == feats.shape[0] == len(paths), "gallery npz 与 meta 行数不一致"
        # 每一行 gallery 特征映射到闭集类索引 (归并 _v2 别名 / empty1..9)
        idx_map = self._build_row_class_map(labels, paths)
        keep = [i for i, c in enumerate(idx_map) if c >= 0]
        self.gallery = self._l2(feats[keep])
        self.gallery_cls = np.array([idx_map[i] for i in keep], dtype=np.int64)
        self.num_classes = taxonomy.num_classes
        self.embed_dim = int(self.gallery.shape[1])

    @staticmethod
    def _l2(x: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(x, axis=1, keepdims=True)
        return (x / np.maximum(n, 1e-12)).astype(np.float32)

    def _build_row_class_map(self, labels: Sequence[str], paths: Sequence[str]) -> List[int]:
        alias_cn: Dict[str, str] = {}
        alias_path = GALLERY_DIR / "character_alias.json"
        if alias_path.is_file():
            alias_cn = json.loads(alias_path.read_text(encoding="utf-8"))
        roster_by_name: Dict[str, str] = {}
        chars_path = APP_DIR / "data" / "characters.json"
        for c in json.loads(chars_path.read_text(encoding="utf-8")):
            roster_by_name[str(c["name"])] = str(c["id"])
        rid_to_code = {c.roster_id: c.code for c in self.tax.classes if c.roster_id}
        code_set = {c.code for c in self.tax.classes}
        out: List[int] = []
        import re

        for i, (lab, p) in enumerate(zip(labels, paths)):
            base = re.sub(r"_v\d+$", "", str(lab))
            if base.startswith("empty"):
                cls = next((c.index for c in self.tax.classes if c.category == "empty"), -1)
            elif base in code_set:
                cls = next(c.index for c in self.tax.classes if c.code == base)
            else:
                cn = alias_cn.get(base)
                rid = roster_by_name.get(cn) if cn else None
                if rid and rid in rid_to_code:
                    cls = next(c.index for c in self.tax.classes if c.code == rid_to_code[rid])
                else:
                    cls = -1
            out.append(cls)
        return out

    def _feed(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        if self.inputs_extra:
            return {"input": x, "masks": np.zeros((x.shape[0], 1), dtype=bool)}
        return {self.input_name: x}

    def infer(self, x: np.ndarray) -> np.ndarray:
        raw = self.sess.run(None, self._feed(x))[0]
        return self._l2(np.asarray(raw, dtype=np.float32))

    def sims(self, emb: np.ndarray) -> np.ndarray:
        sim = emb @ self.gallery.T
        out = np.full((emb.shape[0], self.num_classes), -1.0, dtype=np.float32)
        for r in range(emb.shape[0]):
            for c in range(self.num_classes):
                sel = self.gallery_cls == c
                if sel.any():
                    out[r, c] = float(sim[r][sel].max())
        return out

    def masked_probs(self, sims: np.ndarray, allowed: np.ndarray) -> np.ndarray:
        """把余弦相似度按温度 softmax 成概率 (温度 0.07 与度量学习检索的常规标定一致)。"""
        z = np.full_like(sims, -1e4)
        idx = np.asarray(allowed, dtype=np.int64)
        z[:, idx] = sims[:, idx]
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z / 0.07)
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


# --------------------------------------------------------------------------- #
# YOLO 检测 (复用项目现有 runs/my_model/weights/best.onnx, 只读)
# --------------------------------------------------------------------------- #
class YoloDetector:
    def __init__(self, onnx_path: Path = YOLO_ONNX, imgsz: int = 1280, conf: float = 0.25, iou: float = 0.5):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 8
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        mm = self.sess.get_modelmeta().custom_metadata_map
        names = mm.get("names", "")
        self.names = self._parse_names(names)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)

    @staticmethod
    def _parse_names(raw: str) -> Dict[int, str]:
        try:
            import ast

            return {int(k): str(v) for k, v in ast.literal_eval(raw).items()}
        except Exception:
            return {}

    def _letterbox(self, img: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        h, w = img.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        dw, dh = (self.imgsz - nw) // 2, (self.imgsz - nh) // 2
        canvas[dh : dh + nh, dw : dw + nw] = resized
        return canvas, r, (dw, dh)

    def detect(self, img_bgr: np.ndarray) -> List[Dict[str, object]]:
        canvas, r, (dw, dh) = self._letterbox(img_bgr)
        x = canvas[:, :, ::-1].astype(np.float32) / 255.0
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        out = self.sess.run(None, {"images": x})[0]
        if out.ndim == 3:
            out = out[0]
        if out.shape[0] < out.shape[1]:
            out = out.T          # (8400, 4+nc)
        boxes = out[:, :4]
        scores = out[:, 4:]
        cls_ids = scores.argmax(axis=1)
        confs = scores[np.arange(len(scores)), cls_ids]
        keep = confs >= self.conf
        boxes, confs, cls_ids = boxes[keep], confs[keep], cls_ids[keep]
        if len(boxes) == 0:
            return []
        xyxy = self._xywh2xyxy(boxes)
        # 逐类 NMS (torchvision, 与 ultralytics 行为一致)
        import torch
        from torchvision.ops import batched_nms

        keep = batched_nms(
            torch.from_numpy(xyxy.astype(np.float32)),
            torch.from_numpy(confs.astype(np.float32)),
            torch.from_numpy(cls_ids.astype(np.int64)),
            float(self.iou),
        )
        final: List[int] = keep.tolist()
        dets: List[Dict[str, object]] = []
        for i in final:
            x1, y1, x2, y2 = xyxy[i]
            x1 = (x1 - dw) / r
            y1 = (y1 - dh) / r
            x2 = (x2 - dw) / r
            y2 = (y2 - dh) / r
            h, w = img_bgr.shape[:2]
            x1, y1 = max(0.0, min(w - 1, x1)), max(0.0, min(h - 1, y1))
            x2, y2 = max(0.0, min(w, x2)), max(0.0, min(h, y2))
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            cid = int(cls_ids[i])
            dets.append(
                {
                    "class_id": cid,
                    "class_name": self.names.get(cid, str(cid)),
                    "conf": float(confs[i]),
                    "box": [float(x1), float(y1), float(x2), float(y2)],
                    "center": (float((x1 + x2) / 2), float((y1 + y2) / 2)),
                }
            )
        dets.sort(key=lambda d: (d["class_name"], d["box"][1], d["box"][0]))
        return dets

    @staticmethod
    def _xywh2xyxy(boxes: np.ndarray) -> np.ndarray:
        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)

    @staticmethod
    def _iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
        x1 = np.maximum(box[0], others[:, 0])
        y1 = np.maximum(box[1], others[:, 1])
        x2 = np.minimum(box[2], others[:, 2])
        y2 = np.minimum(box[3], others[:, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        a1 = (box[2] - box[0]) * (box[3] - box[1])
        a2 = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
        return inter / np.maximum(a1 + a2 - inter, 1e-9)


# --------------------------------------------------------------------------- #
# 评测逻辑
# --------------------------------------------------------------------------- #
def allowed_indices(tax: Taxonomy, cls_idx: int, slices: Dict[str, List[int]]) -> np.ndarray:
    """候选切片 = 该类目的 gallery 类目 + empty (运行时的 gallery/characters_low 与 items 都含 empty1..9)。

    empty 样本本身用全类目作为最难候选集。
    """
    cat = tax.classes[cls_idx].category
    empty = list(slices.get("empty", []))
    if cat == "characters":
        return np.asarray(sorted(set(slices["characters"]) | set(empty)), dtype=np.int64)
    if cat == "items":
        return np.asarray(sorted(set(slices["items"]) | set(empty)), dtype=np.int64)
    if cat == "partners":
        return np.asarray(sorted(set(slices["partners"]) | set(empty)), dtype=np.int64)
    return np.asarray(slices["all"], dtype=np.int64)


def display_scores(model: "OrdinalModel", raw_row: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """把单样本原始输出映射成"可比较的打分矩阵"。

    ArcFace: mask 后的 softmax 概率; 度量检索模型: mask 后的余弦相似度(与运行时 matcher 的
    similarity / margin 语义一致, 避免温度 softmax 带来的伪概率)。
    """
    n = model.num_classes
    if isinstance(model, ArcFaceModel):
        return model.masked_probs(raw_row[None], allowed)[0]
    sims = np.full(n, -1e4, dtype=np.float32)
    idx = np.asarray(allowed, dtype=np.int64)
    sims[idx] = raw_row[idx]
    return sims


def score_kind(model: "OrdinalModel") -> str:
    return "prob" if isinstance(model, ArcFaceModel) else "sim"


def resolve_group_codes(tax: Taxonomy, codes: Sequence[str]) -> List[int]:
    out: List[int] = []
    for code in codes:
        hit = next((c.index for c in tax.classes if c.code == code), None)
        if hit is None:
            hit = next((c.index for c in tax.classes if code in c.aliases), None)
        if hit is not None and hit not in out:
            out.append(hit)
    return out


def _topk_metrics(prob: np.ndarray, y: np.ndarray, allowed: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (top1_idx, top2_idx, top1_prob, top2_prob) 的便捷元组。"""
    k = min(2, prob.shape[1])
    idx = np.argpartition(-prob, kth=k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(prob, idx, axis=1)
    order = np.argsort(-vals, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    vals = np.take_along_axis(vals, order, axis=1)
    top1 = idx[:, 0]
    top2 = idx[:, 1] if k > 1 else np.full_like(top1, -1)
    p1 = vals[:, 0]
    p2 = vals[:, 1] if k > 1 else np.zeros_like(p1)
    return top1, top2, p1, p2


def run_batches(model, imgs: Sequence[np.ndarray], batch: int = 64) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """批量推理, 返回 (probs_or_sims[N,C], embeddings[N,D] or None)。"""
    outs_probs: List[np.ndarray] = []
    outs_emb: List[np.ndarray] = []
    for i in range(0, len(imgs), batch):
        x = model.preprocess_batch(imgs[i : i + batch])
        if isinstance(model, ArcFaceModel):
            logits, emb = model.infer(x)
            outs_probs.append(logits)
            outs_emb.append(emb)
        else:
            emb = model.infer(x)
            outs_probs.append(model.sims(emb))
            outs_emb.append(emb)
    return np.concatenate(outs_probs, axis=0), np.concatenate(outs_emb, axis=0)


def evaluate_stress(models: Sequence[OrdinalModel], tax: Taxonomy, imgs_bgr: Sequence[np.ndarray], y: np.ndarray, batch: int = 64) -> Dict[str, object]:
    """合成极端压测集评测 (所有模型用同一候选切片与同一批原图, 保证公平)。"""
    slices = {k: list(v) for k, v in tax.slices().items()}
    group_idx = {g: resolve_group_codes(tax, codes) for g, codes in CONFUSION_GROUPS.items()}
    results: Dict[str, object] = {}
    for model in models:
        t0 = time.time()
        raw, _ = run_batches(model, imgs_bgr, batch=batch)
        probs = np.zeros(raw.shape, dtype=np.float32)
        for i in range(len(imgs_bgr)):
            a = allowed_indices(tax, int(y[i]), slices)
            probs[i] = display_scores(model, raw[i], a)
        raw = probs
        top1, top2, p1, p2 = _topk_metrics(probs, y, None)
        correct = top1 == y
        # Top-5
        k5 = min(5, probs.shape[1])
        top5_idx = np.argpartition(-probs, kth=k5 - 1, axis=1)[:, :k5]
        correct5 = np.array([y[i] in top5_idx[i] for i in range(len(y))])
        margin = p1 - p2
        per_cat: Dict[str, object] = {}
        for cat in ("characters", "items", "partners", "empty"):
            sel = np.array([tax.classes[int(t)].category == cat for t in y])
            if sel.any():
                per_cat[cat] = {
                    "n": int(sel.sum()),
                    "top1": round(float(correct[sel].mean()), 4),
                    "margin_mean": round(float(margin[sel].mean()), 4),
                }
        groups: Dict[str, object] = {}
        for gname, gidx in group_idx.items():
            sel = np.isin(y, gidx)
            if sel.sum() == 0:
                continue
            wrong_pairs: Dict[str, int] = defaultdict(int)
            for i in np.where(sel)[0]:
                if top1[i] != y[i]:
                    wrong_pairs[f"{tax.classes[int(y[i])].code}->{tax.classes[int(top1[i])].code}"] += 1
            groups[gname] = {
                "codes": [tax.classes[i].code for i in gidx],
                "n": int(sel.sum()),
                "top1": round(float(correct[sel].mean()), 4),
                "margin_min": round(float(margin[sel].min()), 4),
                "margin_mean": round(float(margin[sel].mean()), 4),
                "errors": dict(sorted(wrong_pairs.items(), key=lambda kv: -kv[1])[:6]),
            }
        # 逐类最低准确率 (暴露最差类别)
        worst = []
        for c in range(tax.num_classes):
            sel = y == c
            if sel.sum() >= 2:
                worst.append((round(float(correct[sel].mean()), 3), tax.classes[c].code, int(sel.sum())))
        worst.sort()
        results[model.name] = {
            "top1": round(float(correct.mean()), 4),
            "top5": round(float(correct5.mean()), 4),
            "margin_mean": round(float(margin.mean()), 4),
            "n": int(len(y)),
            "seconds": round(time.time() - t0, 2),
            "per_category": per_cat,
            "groups": groups,
            "worst_classes": worst[:10],
        }
        log(f"  [压力集] {model.name}: Top-1={correct.mean()*100:.2f}% Top-5={correct5.mean()*100:.2f}% margin={margin.mean():.3f}")
    return results


def evaluate_shots(
    models: Sequence[OrdinalModel],
    tax: Taxonomy,
    detector: YoloDetector,
    shots: Sequence[Path],
    out_dir: Path,
) -> Dict[str, object]:
    """真实截图逐槽位对比 + 可视化拼图。"""
    slices = {k: list(v) for k, v in tax.slices().items()}
    payload: Dict[str, object] = {"shots": []}
    montage_cells: List[Tuple[np.ndarray, str]] = []
    for shot in shots:
        img = cv2.imread(str(shot), cv2.IMREAD_COLOR)
        if img is None:
            log(f"跳过无法读取的截图: {shot}")
            continue
        t0 = time.time()
        dets = [d for d in detector.detect(img) if d["class_name"] in SLOT_CLASSES]
        det_ms = (time.time() - t0) * 1000
        crops: List[np.ndarray] = []
        cats: List[str] = []
        for d in dets:
            x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crops.append(np.ascontiguousarray(crop))
            cats.append("items" if d["class_name"] == "slot_item" else ("partners" if d["class_name"] == "slot_partner" else "characters"))
        shot_payload: Dict[str, object] = {
            "file": shot.name,
            "size": [int(img.shape[1]), int(img.shape[0])],
            "yolo_ms": round(det_ms, 1),
            "slots": [],
        }
        if not crops:
            payload["shots"].append(shot_payload)
            continue
        per_model_probs: Dict[str, np.ndarray] = {}
        per_model_ms: Dict[str, float] = {}
        for model in models:
            t_start = time.time()
            raw, _ = run_batches(model, crops, batch=32)
            per_model_ms[model.name] = round((time.time() - t_start) * 1000, 1)
            probs = np.zeros((len(crops), model.num_classes), dtype=np.float32)
            for j, cat in enumerate(cats):
                a = np.asarray(sorted(set(slices.get(cat, slices["all"])) | set(slices.get("empty", []))), dtype=np.int64)
                probs[j] = display_scores(model, raw[j], a)
            per_model_probs[model.name] = probs
        for j, (d, crop) in enumerate(zip(dets, crops)):
            row: Dict[str, object] = {
                "slot": d["class_name"],
                "yolo_conf": round(float(d["conf"]), 3),
                "box": [int(round(v)) for v in d["box"]],
                "wh": [int(crop.shape[1]), int(crop.shape[0])],
                "models": {},
            }
            for model in models:
                p = per_model_probs[model.name][j]
                order = np.argsort(-p)[:2]
                row["models"][model.name] = {
                    "top1": tax.classes[int(order[0])].code,
                    "top1_name": tax.classes[int(order[0])].name,
                    "p1": round(float(p[order[0]]), 4),
                    "top2": tax.classes[int(order[1])].code,
                    "p2": round(float(p[order[1]]), 4),
                    "margin": round(float(p[order[0]] - p[order[1]]), 4),
                    "score_kind": score_kind(model),
                }
            shot_payload["slots"].append(row)
        shot_payload["infer_ms"] = per_model_ms
        payload["shots"].append(shot_payload)
        log(f"  [实机] {shot.name}: {len(crops)} 个槽位, YOLO {det_ms:.0f}ms, ArcFace {per_model_ms.get(models[0].name)}ms")
        # 拼图 (按槽位顺序, 顶部标注三个模型的预测)
        for j, crop in enumerate(crops):
            cell = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
            lines = []
            for model in models:
                m = payload["shots"][-1]["slots"][j]["models"][model.name]
                tag = {"ArcFace(新)": "A", "DINOv2(旧)": "D", "MobileNetV3(旧)": "M"}.get(model.name, "?")
                lines.append(f"{tag}:{m['top1']} {m['p1']:.2f}")
            canvas = np.full((168, 128, 3), 24, dtype=np.uint8)
            canvas[40:168, :] = cell
            for k, line in enumerate(lines):
                cv2.putText(canvas, line, (2, 12 + k * 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 255, 200), 1, cv2.LINE_AA)
            montage_cells.append((canvas, f"{shot.stem}_{j}"))
        # 全图带框
        vis = img.copy()
        for d in dets:
            x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        vis_path = out_dir / f"detect_{shot.stem}.jpg"
        cv2.imwrite(str(vis_path), cv2.resize(vis, (vis.shape[1] // 2, vis.shape[0] // 2)))
    if montage_cells:
        cols = 10
        rows = int(math.ceil(len(montage_cells) / cols))
        sheet = np.full((rows * 168, cols * 128, 3), 16, dtype=np.uint8)
        for i, (cell, _) in enumerate(montage_cells):
            r, c = divmod(i, cols)
            sheet[r * 168 : (r + 1) * 168, c * 128 : (c + 1) * 128] = cell
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / "slot_predictions.png"), sheet)
    return payload


# --------------------------------------------------------------------------- #
# 延迟基准
# --------------------------------------------------------------------------- #
def bench_latency(models: Sequence[OrdinalModel], meta: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    out: Dict[str, object] = {"cpu_threads": 8, "models": {}}
    for model in models:
        entry: Dict[str, object] = {"input_size": model.input_size, "providers": model.providers}
        entry["cpu_batch10_ms"] = round(model.bench(10, 30), 2)
        entry["cpu_batch1_ms"] = round(model.bench(1, 50), 2)
        out["models"][model.name] = entry
        log(f"  [延迟] {model.name}: CPU b10={entry['cpu_batch10_ms']}ms b1={entry['cpu_batch1_ms']}ms")
    # ONNX Runtime CUDA EP (若环境提供)
    try:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        sess = ort.InferenceSession(str(ARCFACE_ONNX), so, providers=["CUDAExecutionProvider"])
        provs = list(sess.get_providers())
        if "CUDAExecutionProvider" in provs:
            m = models[0]
            x = np.random.randn(10, 3, m.input_size, m.input_size).astype(np.float32)
            for _ in range(5):
                sess.run(None, {"input": x})
            t0 = time.perf_counter()
            for _ in range(50):
                sess.run(None, {"input": x})
            out["models"][models[0].name]["cuda_batch10_ms"] = round((time.perf_counter() - t0) / 50 * 1000, 2)
            x1 = x[:1].copy()
            for _ in range(5):
                sess.run(None, {"input": x1})
            t0 = time.perf_counter()
            for _ in range(50):
                sess.run(None, {"input": x1})
            out["models"][models[0].name]["cuda_batch1_ms"] = round((time.perf_counter() - t0) / 50 * 1000, 2)
        else:
            out["cuda_ep_note"] = (
                "onnxruntime 的 CUDAExecutionProvider 加载失败(本机 onnxruntime 1.30 需要 CUDA 13 + cuDNN 9.7, "
                "而 torch 环境为 CUDA 12.4), 已回退 CPU EP; GPU 延迟改用 PyTorch CUDA 实测作为参照。"
            )
    except Exception as exc:
        out["cuda_ep_note"] = f"CUDA EP 不可用: {exc}"
    # PyTorch CUDA 实测 (fp32 / fp16)
    try:
        import torch
        from arcface_model import ArcFaceSlotNet

        if meta and torch.cuda.is_available():
            run_dir = Path(str(meta["training"]["run_dir"]))
            ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
            net = ArcFaceSlotNet(
                num_classes=int(meta["num_classes"]),
                backbone=str(meta["backbone"]),
                embed_dim=int(meta["embedding_dim"]),
                pretrained=False,
            )
            net.load_state_dict(ckpt["state_dict"])
            net = net.cuda().eval()
            size = int(meta["input_size"][0])
            for tag, use_amp in (("fp32", False), ("fp16", True)):
                x = torch.randn(10, 3, size, size, device="cuda")
                with torch.inference_mode():
                    for _ in range(10):
                        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            net(x)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(50):
                        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            net(x)
                    torch.cuda.synchronize()
                    b10 = (time.perf_counter() - t0) / 50 * 1000
                    x1 = x[:1]
                    for _ in range(10):
                        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            net(x1)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(50):
                        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            net(x1)
                    torch.cuda.synchronize()
                    b1 = (time.perf_counter() - t0) / 50 * 1000
                out["torch_cuda"] = out.get("torch_cuda", {})
                out["torch_cuda"][tag] = {"batch10_ms": round(b10, 2), "batch1_ms": round(b1, 2)}
                log(f"  [延迟] torch-CUDA {tag}: b10={b10:.2f}ms b1={b1:.2f}ms")
    except Exception as exc:
        out["torch_cuda_error"] = str(exc)
    return out


# --------------------------------------------------------------------------- #
# 报告
# --------------------------------------------------------------------------- #
def render_markdown(report: Dict[str, object]) -> str:
    lines: List[str] = []
    lines.append("## 合成极端压测集 (强透视 + 3★ 换星 + 绿拇指 + 横幅遮挡)")
    lines.append("")
    lines.append("| 模型 | Top-1 | Top-5 | 平均 Margin | 样本 |")
    lines.append("|---|---|---|---|---|")
    for name, r in report["stress"]["models"].items():
        lines.append(f"| {name} | {r['top1']*100:.2f}% | {r['top5']*100:.2f}% | {r['margin_mean']:.4f} | {r['n']} |")
    lines.append("")
    lines.append("### 易混组最小 Margin (同一候选切片)")
    lines.append("")
    lines.append("| 易混组 | 模型 | Top-1 | 最小 Margin | 平均 Margin |")
    lines.append("|---|---|---|---|---|")
    for gname in report["stress"]["models"][next(iter(report["stress"]["models"]))]["groups"].keys():
        for name, r in report["stress"]["models"].items():
            g = r["groups"].get(gname)
            if not g:
                continue
            lines.append(f"| {gname} ({g['n']} 样本) | {name} | {g['top1']*100:.2f}% | {g['margin_min']:.4f} | {g['margin_mean']:.4f} |")
    lines.append("")
    lines.append("## 真实截图槽位推理 (shot_0020_135952.png)")
    lines.append("")
    for shot in report["shots"]["shots"]:
        lines.append(f"**{shot['file']}** — {len(shot['slots'])} 槽位, YOLO {shot['yolo_ms']}ms, 推理耗时 {shot.get('infer_ms')}")
        lines.append("")
        lines.append("> ArcFace 给出的是校准闭集概率(softmax); 旧度量模型给出的是余弦相似度(与运行时 matcher 语义一致)。")
        lines.append("")
        lines.append("| 槽位 | 尺寸 | ArcFace Top-1 (p1/p2) | 旧 DINOv2 Top-1 (sim1/sim2) | 旧 MobileNetV3 Top-1 (sim1/sim2) |")
        lines.append("|---|---|---|---|---|")
        for s in shot["slots"]:
            cells = []
            for m in ("ArcFace(新)", "DINOv2(旧)", "MobileNetV3(旧)"):
                mm = s["models"].get(m)
                cells.append(f"{mm['top1']} ({mm['p1']:.3f}/{mm['p2']:.3f})" if mm else "-")
            lines.append(f"| {s['slot']} | {s['wh'][0]}x{s['wh'][1]} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append("## 延迟 (batch=10 / batch=1)")
    lines.append("")
    lines.append("| 模型 | 输入 | CPU b10 | CPU b1 | GPU |")
    lines.append("|---|---|---|---|---|")
    for name, r in report["latency"]["models"].items():
        gpu = "-"
        if "cuda_batch10_ms" in r:
            gpu = f"ORT-CUDA b10={r['cuda_batch10_ms']}ms"
        lines.append(f"| {name} | {r['input_size']} | {r['cpu_batch10_ms']}ms | {r['cpu_batch1_ms']}ms | {gpu} |")
    tc = report["latency"].get("torch_cuda")
    if tc:
        lines.append("")
        lines.append(f"PyTorch CUDA 实测 (ArcFace): fp32 b10={tc['fp32']['batch10_ms']}ms / b1={tc['fp32']['batch1_ms']}ms, "
                     f"fp16 b10={tc['fp16']['batch10_ms']}ms / b1={tc['fp16']['batch1_ms']}ms")
    if report["latency"].get("cuda_ep_note"):
        lines.append("")
        lines.append(f"> {report['latency']['cuda_ep_note']}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="ArcFace vs DINOv2 vs MobileNetV3 槽位识别基准")
    ap.add_argument("--fast", action="store_true", help="每类 3 张压测样本")
    ap.add_argument("--stress-n", type=int, default=6)
    ap.add_argument("--stress-size", type=int, default=224)
    ap.add_argument("--stress-strength", type=float, default=1.5)
    ap.add_argument("--skip-stress", action="store_true")
    ap.add_argument("--skip-shots", action="store_true")
    ap.add_argument("--shots", nargs="*", default=None)
    ap.add_argument("--out-dir", default=str(HERE / "reports"))
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tax = load_or_build_taxonomy(MODELS_DIR / "class_index.json")
    meta = json.loads(ARCFACE_META.read_text(encoding="utf-8")) if ARCFACE_META.is_file() else None
    log(f"闭集类别数: {tax.num_classes}")

    models: List[OrdinalModel] = [ArcFaceModel(tax)]
    if DINOV2_ONNX.is_file() and GALLERY_DINO_NPZ.is_file():
        models.append(GalleryEmbeddingModel(tax, DINOV2_ONNX, GALLERY_DINO_NPZ, 224, "DINOv2(旧)", inputs_extra=True))
    if MNV3_ONNX.is_file() and GALLERY_MNV3_NPZ.is_file():
        models.append(GalleryEmbeddingModel(tax, MNV3_ONNX, GALLERY_MNV3_NPZ, 128, "MobileNetV3(旧)"))
    log(f"参与对比的模型: {[m.name for m in models]}")

    report: Dict[str, object] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "num_classes": tax.num_classes,
        "arcface_meta": {
            "backbone": meta.get("backbone"),
            "input_size": meta.get("input_size"),
            "embedding_dim": meta.get("embedding_dim"),
            "metrics": meta.get("metrics"),
            "size_mb": meta.get("onnx", {}).get("size_mb"),
        } if meta else None,
    }

    if not args.skip_stress:
        n = 3 if args.fast else args.stress_n
        log(f"生成合成极端压测集 (每类 {n} 张, strength={args.stress_strength}) ...")
        imgs_rgb, ys = build_stress_images(tax, size=args.stress_size, n_per_class=n, seed=20261128, strength=args.stress_strength, extreme=True)
        imgs_bgr = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in imgs_rgb]
        log(f"压测集: {len(imgs_bgr)} 张 (每类 {n})")
        report["stress"] = {
            "n": int(len(ys)),
            "size": args.stress_size,
            "strength": args.stress_strength,
            "models": evaluate_stress(models, tax, imgs_bgr, ys),
        }

    shots_arg = args.shots
    if shots_arg is None:
        default = ["shot_0020_135952.png", "shot_0001_135855.png", "shot_0015_135937.png"]
        shots = [SHOT_DIR / f for f in default if (SHOT_DIR / f).is_file()]
    else:
        shots = [Path(s) if Path(s).is_absolute() else SHOT_DIR / s for s in shots_arg]
    if not args.skip_shots and shots:
        log(f"真实截图评测: {[s.name for s in shots]}")
        detector = YoloDetector()
        report["shots"] = evaluate_shots(models, tax, detector, shots, out_dir)
    elif not args.skip_shots:
        log("警告: 未找到实机截图, 跳过 (B) 评测")

    log("延迟基准 ...")
    report["latency"] = bench_latency(models, meta)

    (out_dir / "benchmark_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    md = render_markdown(report) if "stress" in report and "shots" in report else json.dumps(report, ensure_ascii=False, indent=1)
    (out_dir / "benchmark_tables.md").write_text(md + "\n", encoding="utf-8")
    log(f"报告已写入: {out_dir / 'benchmark_report.json'}")
    return 0


if __name__ == "__main__":
    # onnxruntime 在进程退出阶段探测 CUDA EP 失败时会污染退出码, 这里强制干净退出
    import traceback

    try:
        _rc = main()
    except Exception:
        traceback.print_exc()
        _rc = 2
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(_rc or 0))
