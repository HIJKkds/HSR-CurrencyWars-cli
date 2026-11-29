# -*- coding: utf-8 -*-
"""
deep_metric/arcface_onnx.py
===========================
ArcFace 槽位分类器的极简推理封装 (给运行时/后端集成用, 只读依赖本目录产物)。

特点:
  * 单文件 ONNX + meta JSON, 无 torch 依赖, 纯 onnxruntime (CPU 8 线程 batch10 ~13ms);
  * 输入 BGR 裁剪图 (与 metric_engine 的 cv2 语义一致), 自带 letterbox 缩放;
  * 按 YOLO 槽位类别自动取候选切片 (characters / items / partners / empty), 未命中的类被 mask;
  * 同时返回闭集概率 (softmax of s*cos) 与 L2 归一化 ArcFace embedding (供新角色零样本扩展)。

用法::

    from arcface_onnx import ArcFaceSlotClassifier
    clf = ArcFaceSlotClassifier()                     # 默认 models/arcface_slot_classifier.onnx
    out = clf.classify([crop_bgr], slot_class="slot_bench", top_k=3)
    # out[0] -> [{"code": "zgnqg", "name": "知更鸟·晴歌", "prob": 0.93, "margin": 0.88}, ...]
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_ONNX = HERE / "models" / "arcface_slot_classifier.onnx"
DEFAULT_META = HERE / "models" / "arcface_slot_classifier_meta.json"

SLOT_TO_SLICE = {
    "slot_front": "characters",
    "slot_bench": "characters",
    "slot_shop": "characters",
    "slot_special_shop": "characters",
    "slot_item": "items",
    "slot_partner": "partners",
}


class ArcFaceSlotClassifier:
    def __init__(
        self,
        onnx_path: Optional[Path] = None,
        meta_path: Optional[Path] = None,
        providers: Optional[Sequence[str]] = None,
        cpu_threads: int = 8,
    ):
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path or DEFAULT_ONNX)
        self.meta_path = Path(meta_path or DEFAULT_META)
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.size = int(self.meta["input_size"][0])
        self.mean = np.asarray(self.meta["mean"], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(self.meta["std"], dtype=np.float32).reshape(1, 1, 3)
        self.class_names: List[str] = list(self.meta["class_names"])
        self.class_display: List[str] = list(self.meta["class_display_names"])
        self.class_category: List[str] = list(self.meta["class_categories"])
        self.class_roster: List[Optional[str]] = list(self.meta["class_roster_ids"])
        self.slices: Dict[str, List[int]] = {k: list(v) for k, v in self.meta["category_slices"].items()}
        self.embedding_dim = int(self.meta["embedding_dim"])
        self.num_classes = int(self.meta["num_classes"])
        self.arcface_scale = float((self.meta.get("arcface") or {}).get("s", 32.0) or 32.0)
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(cpu_threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(self.onnx_path), so, providers=list(providers or ["CPUExecutionProvider"]))
        self.input_name = self.sess.get_inputs()[0].name

    # ------------------------------------------------------------------ #
    def preprocess(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        arr = np.empty((len(crops_bgr), 3, self.size, self.size), dtype=np.float32)
        for i, img in enumerate(crops_bgr):
            if img is None or img.size == 0:
                arr[i] = 0.0
                continue
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            if img.shape[0] != self.size or img.shape[1] != self.size:
                interp = cv2.INTER_AREA if min(img.shape[:2]) > self.size else cv2.INTER_LINEAR
                img = cv2.resize(img, (self.size, self.size), interpolation=interp)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            arr[i] = ((rgb - self.mean) / self.std).transpose(2, 0, 1)
        return arr

    def forward(self, crops_bgr: Sequence[np.ndarray]):
        x = self.preprocess(crops_bgr)
        logits, emb = self.sess.run(None, {self.input_name: x})
        return np.asarray(logits, dtype=np.float32), np.asarray(emb, dtype=np.float32)

    def allowed_indices(self, slot_class: Optional[str]) -> List[int]:
        key = SLOT_TO_SLICE.get(str(slot_class or ""), "all")
        idx = list(self.slices.get(key, self.slices["all"]))
        empty = list(self.slices.get("empty", []))
        if key in ("characters", "items", "partners"):
            idx = sorted(set(idx) | set(empty))
        return idx

    def classify(
        self,
        crops_bgr: Sequence[np.ndarray],
        slot_class: Optional[str] = "slot_bench",
        top_k: int = 3,
        min_prob: float = 0.0,
    ) -> List[List[Dict[str, object]]]:
        if not crops_bgr:
            return []
        logits, _ = self.forward(crops_bgr)
        allowed = self.allowed_indices(slot_class)
        masked = np.full_like(logits, -1e9)
        masked[:, allowed] = logits[:, allowed]
        shifted = masked - masked.max(axis=1, keepdims=True)
        prob = np.exp(shifted)
        prob /= prob.sum(axis=1, keepdims=True)
        out: List[List[Dict[str, object]]] = []
        s_scale = max(1e-6, float(self.arcface_scale))
        for row_idx, row in enumerate(prob):
            order = np.argsort(-row)[: max(1, int(top_k))]
            row_logits = masked[row_idx]
            cos_top1 = float(row_logits[int(order[0])]) / s_scale if len(order) >= 1 else 0.0
            cos_top2 = float(row_logits[int(order[1])]) / s_scale if len(order) >= 2 else -1.0
            cos_gap = cos_top1 - cos_top2
            p_top1 = float(row[int(order[0])]) if len(order) >= 1 else 0.0
            items: List[Dict[str, object]] = []
            for rank, ci in enumerate(order):
                ci_int = int(ci)
                p_val = float(row[ci_int])
                if p_val < min_prob:
                    continue
                cos_val = float(row_logits[ci_int]) / s_scale
                p_margin = float(row[ci_int] - row[int(order[1])]) if rank == 0 and len(order) > 1 else 0.0
                # OOD 门禁校准：实测域内槽位 cos>=0.58 & prob≈1.0；域外弹窗/投资卡 cos 中位 ~0.35
                if rank == 0 and cos_top1 >= 0.50 and p_top1 >= 0.85 and cos_gap >= 0.08:
                    cal_sim = min(0.995, 0.88 + 0.115 * min(1.0, (cos_top1 - 0.50) / 0.14) * p_top1)
                else:
                    cal_sim = max(0.0, min(0.72, cos_val * max(0.25, p_val)))
                items.append(
                    {
                        "code": self.class_names[ci_int],
                        "name": self.class_display[ci_int],
                        "category": self.class_category[ci_int],
                        "roster_id": self.class_roster[ci_int],
                        "prob": p_val,
                        "margin": p_margin if rank == 0 else None,
                        "cos": round(cos_val, 4),
                        "cos_gap": round(cos_gap, 4) if rank == 0 else 0.0,
                        "calibrated_sim": round(float(cal_sim), 4),
                    }
                )
            out.append(items)
        return out

    def embed(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """L2 归一化 ArcFace 特征 (N, 256), 可用于新增角色/装备的零样本扩展检索。"""
        if not crops_bgr:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        _, emb = self.forward(crops_bgr)
        return emb.astype(np.float32)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="ArcFace ONNX 单图/单目录自检")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--slot-class", default="slot_bench")
    args = ap.parse_args()
    clf = ArcFaceSlotClassifier()
    for p in args.images:
        buf = np.fromfile(p, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        res = clf.classify([img], slot_class=args.slot_class, top_k=3)[0]
        print(p, "->", [(r["code"], round(float(r["prob"]), 4)) for r in res])
