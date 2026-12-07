# -*- coding: utf-8 -*-
"""deep_metric/arcface_onnx.py - ArcFace 槽位分类器纯 ONNX Runtime 推理封装 (v1 / v2 权重 100% 向下兼容)。

单次 Batch Forward (+可选 IOBinding) 联合推理异构槽位，后处理按槽位掩码切片向量化 Softmax；
specials 闭集直接打标 is_clickable_box；可选 64x64 空槽二分类头；可选 Open-Set 逻辑回归校准输出
calibrated_prob 与三级决策 accept/uncertain/reject，同时始终透出 cos_top1 / cos_gap / softmax_prob。
"""
from __future__ import annotations

import json
import math; import os; from pathlib import Path; from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from deep_metric.preprocess import resize_slot_rgb
except ImportError:  # 兼容 sys.path 直接指向 deep_metric/ 的独立运行/训练脚本场景
    from preprocess import resize_slot_rgb

HERE = Path(__file__).resolve().parent
DEFAULT_ONNX = HERE / "models" / "arcface_slot_classifier.onnx"; DEFAULT_META = HERE / "models" / "arcface_slot_classifier_meta.json"
DEFAULT_CALIB = HERE / "models" / "arcface_calibration.json"; DEFAULT_EMPTY_ONNX = HERE / "models" / "empty_slot_head.onnx"; DEFAULT_EMPTY_META = HERE / "models" / "empty_slot_head_meta.json"

SLOT_TO_SLICES: Dict[str, Tuple[str, ...]] = {
    "slot_front": ("characters", "specials"), "slot_bench": ("characters", "specials"),
    "slot_shop": ("characters",), "slot_special_shop": ("characters",),
    "slot_item": ("items", "specials"), "slot_partner": ("partners",),
}
SLOT_TO_SLICE: Dict[str, str] = {
    "slot_front": "characters", "slot_bench": "characters", "slot_shop": "characters",
    "slot_special_shop": "characters", "slot_item": "items", "slot_partner": "partners",
}
_SPECIAL_CODE_FALLBACK = frozenset({
    "jywzx", "jjwzx", "jrwzx", "gjwzx", "tqwzx", "ahajywzx", "wzx",
    "xhmd", "yqmh", "jywqx", "1fpys", "2fpys", "3fpys", "4fpys", "5fpys",
})

def _is_special_code(code: str, category: str) -> bool:
    if str(category or "").strip().lower() == "specials": return True
    low = str(code or "").strip().lower()
    if not low: return False
    for suf in ("_v2", "_v3", "_v4"):
        if low.endswith(suf): low = low[: -len(suf)]; break
    return low in _SPECIAL_CODE_FALLBACK

def _adaptive_cpu_threads(requested: Optional[int]) -> int:
    if requested is not None and int(requested) > 0: return max(1, int(requested))
    cores = os.cpu_count() or 4; return max(4, min(8, cores // 2 if cores >= 8 else cores))

def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, float(z)))))

class ArcFaceSlotClassifier:
    """ArcFace ONNX 槽位分类器：批量联合分类 + 可选空槽头 + 可选 Open-Set 校准 + k-center 原型。"""

    def __init__(
        self,
        onnx_path: Optional[Path] = None,
        meta_path: Optional[Path] = None,
        providers: Optional[Sequence[str]] = None,
        cpu_threads: Optional[int] = None,
        calibration_path: Optional[Path] = None,
        empty_head_onnx_path: Optional[Path] = None,
        empty_head_meta_path: Optional[Path] = None,
        use_iobinding: Optional[bool] = None,
    ):
        import onnxruntime as ort

        self.onnx_path, self.meta_path = Path(onnx_path or DEFAULT_ONNX), Path(meta_path or DEFAULT_META)
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8")); m = self.meta; self.size = int(m["input_size"][0]); self.mean = np.asarray(m["mean"], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(m["std"], dtype=np.float32).reshape(1, 1, 3); self.class_names: List[str] = list(m["class_names"])
        self.class_display: List[str] = list(m["class_display_names"]); self.class_category: List[str] = list(m["class_categories"])
        self.class_roster: List[Optional[str]] = list(m["class_roster_ids"]); self.slices: Dict[str, List[int]] = {k: list(v) for k, v in m["category_slices"].items()}
        self.embedding_dim, self.num_classes = int(m["embedding_dim"]), int(m["num_classes"]); self.arcface_scale = float((m.get("arcface") or {}).get("s", 32.0) or 32.0)

        eff_threads = _adaptive_cpu_threads(cpu_threads)
        eff_providers = list(providers or ["CPUExecutionProvider"]); so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = eff_threads, 1; so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if any(p == "DmlExecutionProvider" for p in eff_providers): so.enable_mem_pattern = False; so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.sess = ort.InferenceSession(str(self.onnx_path), so, providers=eff_providers); self.input_name = self.sess.get_inputs()[0].name
        self.output_names = [o.name for o in self.sess.get_outputs()]; provs = self.sess.get_providers() if hasattr(self.sess, "get_providers") else eff_providers
        self.active_provider = provs[0] if provs else "CPUExecutionProvider"
        # 默认走 sess.run()，避免每帧新建 CPU 端 IOBinding 对象造成无收益拷贝与缓冲滞留
        self.use_iobinding = bool(use_iobinding) if use_iobinding is not None else False
        self._allowed_cache: Dict[str, List[int]] = {}
        self._mask_cache: Dict[str, np.ndarray] = {}; self.calibration_params: Optional[Dict[str, float]] = self._load_calibration_params(calibration_path)

        # 独立 64x64 空槽二分类头 (存在即启用，缺失时兼容旧版权重)
        self.empty_sess, self.empty_input_name, self.empty_size = None, "input", 64
        self.empty_mean, self.empty_std, self.empty_index, self.empty_threshold = self.mean, self.std, 1, 0.50
        self._init_empty_head(ort, eff_providers, eff_threads, empty_head_onnx_path, empty_head_meta_path); self.prototypes: Optional[np.ndarray] = None
        self.proto_class_indices: Optional[np.ndarray] = None; self._init_prototypes()

    def _load_calibration_params(self, calibration_path: Optional[Path]) -> Optional[Dict[str, float]]:
        cand_paths: List[Path] = [Path(calibration_path)] if calibration_path is not None else []; cand_paths.append(self.onnx_path.parent / "arcface_calibration.json")
        if DEFAULT_CALIB not in cand_paths and self.onnx_path == DEFAULT_ONNX: cand_paths.append(DEFAULT_CALIB)
        raw_cfg = None
        for p in cand_paths:
            if p.is_file():
                try: raw_cfg = json.loads(p.read_text(encoding="utf-8")); break
                except Exception: raw_cfg = None
        if raw_cfg is None and isinstance(self.meta.get("calibration_params"), dict): raw_cfg = self.meta.get("calibration_params")
        if not isinstance(raw_cfg, dict) or not all(k in raw_cfg for k in ("a", "b", "c", "d")): return None
        return {
            "a": float(raw_cfg["a"]), "b": float(raw_cfg["b"]),
            "c": float(raw_cfg["c"]), "d": float(raw_cfg["d"]),
            "accept_prob": float(raw_cfg.get("accept_prob", 0.85)),
            "reject_prob": float(raw_cfg.get("reject_prob", 0.40)),
            "reject_cos_floor": float(raw_cfg.get("reject_cos_floor", 0.38)),
        }

    def _init_empty_head(self, ort: Any, providers: Sequence[str], threads: int,
                         empty_head_onnx_path: Optional[Path], empty_head_meta_path: Optional[Path]) -> None:
        cand_onnx = Path(empty_head_onnx_path) if empty_head_onnx_path else None
        if cand_onnx is None:
            meta_rel = self.meta.get("empty_head_file")
            if meta_rel: cand_onnx = self.onnx_path.parent / str(meta_rel)
            elif (self.onnx_path.parent / "empty_slot_head.onnx").is_file(): cand_onnx = self.onnx_path.parent / "empty_slot_head.onnx"
        if cand_onnx is None or not cand_onnx.is_file(): return
        cand_meta = Path(empty_head_meta_path) if empty_head_meta_path else (
            cand_onnx.parent / str(self.meta.get("empty_head_meta_file") or "empty_slot_head_meta.json")
        )
        if cand_meta.is_file():
            try:
                em = json.loads(cand_meta.read_text(encoding="utf-8")); self.empty_size = int((em.get("input_size") or [64, 64])[0])
                if isinstance(em.get("mean"), list): self.empty_mean = np.asarray(em["mean"], dtype=np.float32).reshape(1, 1, 3)
                if isinstance(em.get("std"), list): self.empty_std = np.asarray(em["std"], dtype=np.float32).reshape(1, 1, 3)
                self.empty_index = int(em.get("empty_index", 1)); self.empty_threshold = float(em.get("empty_threshold", 0.50))
            except Exception: pass
        try:
            # 40KB 64x64 空槽二分类头极轻量，固定运行在 CPUExecutionProvider（避免 GPU 拷贝与额外显存上下文开销）
            so = ort.SessionOptions(); so.intra_op_num_threads, so.inter_op_num_threads = min(4, max(1, int(threads))), 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if any((p[0] if isinstance(p, tuple) else p) == "DmlExecutionProvider" for p in providers):
                so.enable_mem_pattern = False; so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self.empty_sess = ort.InferenceSession(str(cand_onnx), so, providers=["CPUExecutionProvider"])
            self.empty_input_name = self.empty_sess.get_inputs()[0].name
        except Exception: self.empty_sess = None

    def _init_prototypes(self) -> None:
        proto_path = self.onnx_path.parent / str(self.meta.get("prototypes_file") or "arcface_prototypes.npz")
        if not proto_path.is_file(): return
        try:
            with np.load(proto_path) as data: p = np.asarray(data["prototypes"], dtype=np.float32); idx = np.asarray(data["class_indices"], dtype=np.int64)
            if p.ndim == 2 and p.shape[1] == self.embedding_dim and p.shape[0] == idx.shape[0]: self.prototypes, self.proto_class_indices = np.ascontiguousarray(p, dtype=np.float32), idx
        except Exception: self.prototypes = self.proto_class_indices = None

    @staticmethod
    def _preprocess_batch(crops_bgr: Sequence[np.ndarray], size: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        arr = np.empty((len(crops_bgr), 3, size, size), dtype=np.float32); scale, bias = (1.0 / (255.0 * std)).astype(np.float32), (-mean / std).astype(np.float32)
        for i, img in enumerate(crops_bgr):
            if img is None or img.size == 0: arr[i] = 0.0; continue
            # 唯一 resize 语义 (deep_metric.preprocess)，与 metric_engine 训练-推理完全一致
            rgb = cv2.cvtColor(resize_slot_rgb(img, (size, size)), cv2.COLOR_BGR2RGB).astype(np.float32)
            rgb *= scale; rgb += bias; arr[i] = rgb.transpose(2, 0, 1)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def preprocess(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        return self._preprocess_batch(crops_bgr, self.size, self.mean, self.std)

    def _run_sess(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.use_iobinding and hasattr(self.sess, "io_binding"):
            try:
                import onnxruntime as ort

                io_binding = self.sess.io_binding()
                io_binding.bind_ortvalue_input(
                    self.input_name, ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(x, dtype=np.float32)))
                for out_name in self.output_names:
                    io_binding.bind_output(out_name)
                self.sess.run_with_iobinding(io_binding); outs = io_binding.copy_outputs_to_cpu(); return np.asarray(outs[0], dtype=np.float32), np.asarray(outs[1], dtype=np.float32)
            except Exception: pass
        logits, emb = self.sess.run(None, {self.input_name: x}); return np.asarray(logits, dtype=np.float32), np.asarray(emb, dtype=np.float32)

    def forward(self, crops_bgr: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        if not crops_bgr:
            return (np.zeros((0, self.num_classes), dtype=np.float32),
                    np.zeros((0, self.embedding_dim), dtype=np.float32))
        return self._run_sess(self.preprocess(crops_bgr))

    def predict_empty_probs(self, crops_bgr: Sequence[np.ndarray]) -> Optional[np.ndarray]:
        """使用 64x64 独立空槽二分类头预测 P(empty) (N,)；未加载空槽头时返回 None。"""
        if self.empty_sess is None or not crops_bgr: return None
        x = self._preprocess_batch(crops_bgr, self.empty_size, self.empty_mean, self.empty_std); logits = np.asarray(self.empty_sess.run(None, {self.empty_input_name: x})[0], dtype=np.float32)
        if logits.ndim == 1 or logits.shape[1] == 1: return 1.0 / (1.0 + np.exp(-np.clip(logits.reshape(-1), -60.0, 60.0)))
        exp_l = np.exp(logits - logits.max(axis=1, keepdims=True)); probs = exp_l / exp_l.sum(axis=1, keepdims=True); return probs[:, min(self.empty_index, probs.shape[1] - 1)].astype(np.float32)

    def allowed_indices(self, slot_class: Optional[str]) -> List[int]:
        key_sc = str(slot_class or ""); cached = self._allowed_cache.get(key_sc)
        if cached is not None: return list(cached)
        slice_keys = SLOT_TO_SLICES.get(key_sc)
        if slice_keys is None: single = SLOT_TO_SLICE.get(key_sc, "all"); slice_keys = (single,) if single != "all" else ("all",)
        idx_set: set = set()
        for sk in slice_keys: idx_set.update(self.slices.get(sk, []))
        if not idx_set: idx_set.update(self.slices.get("all", range(self.num_classes)))
        if any(sk in ("characters", "items", "partners", "specials") for sk in slice_keys): idx_set.update(self.slices.get("empty", []))
        res = sorted(idx_set); self._allowed_cache[key_sc] = res; return list(res)

    def _allowed_bool_mask(self, slot_class: Optional[str]) -> np.ndarray:
        key_sc = str(slot_class or ""); cached = self._mask_cache.get(key_sc)
        if cached is not None: return cached
        mask = np.zeros((self.num_classes,), dtype=bool); idx = self.allowed_indices(slot_class)
        if idx: mask[idx] = True
        else: mask[:] = True
        self._mask_cache[key_sc] = mask; return mask

    def compute_calibrated_prob(self, cos_top1: float, cos_gap: float, softmax_prob: float) -> Optional[float]:
        cfg = self.calibration_params
        if cfg is None: return None
        log_p = math.log(max(1e-8, min(1.0, float(softmax_prob)))); z = cfg["a"] * float(cos_top1) + cfg["b"] * float(cos_gap) + cfg["c"] * log_p + cfg["d"]; return float(_sigmoid(z))

    def compute_decision(self, *, cos_top1: float, cos_gap: float,
                         softmax_prob: float, calibrated_prob: Optional[float]) -> str:
        """三级 Open-Set 决策: accept / uncertain / reject。"""
        cfg = self.calibration_params
        if cfg is not None and calibrated_prob is not None:
            if calibrated_prob >= cfg["accept_prob"] and cos_top1 >= cfg["reject_cos_floor"]: return "accept"
            return "uncertain" if calibrated_prob >= cfg["reject_prob"] else "reject"
        # 无校准参数时 (兼容未校准 v1 权重) 按原始 cos_top1 / cos_gap / softmax_prob 划分
        if cos_top1 >= 0.52 and cos_gap >= 0.10 and softmax_prob >= 0.90:
            return "accept"
        return "uncertain" if (cos_top1 >= 0.38 and softmax_prob >= 0.55) else "reject"

    def _postprocess_rows(self, logits: np.ndarray, slot_classes: Sequence[Optional[str]], *,
                          top_k: int = 3, min_prob: float = 0.0,
                          empty_probs: Optional[np.ndarray] = None) -> List[List[Dict[str, object]]]:
        n = logits.shape[0]
        mask_mat = np.stack([self._allowed_bool_mask(sc) for sc in slot_classes], axis=0); masked = np.where(mask_mat, logits, np.float32(-1e9))
        exp_m = np.exp(masked - masked.max(axis=1, keepdims=True)); prob = exp_m / exp_m.sum(axis=1, keepdims=True)
        out: List[List[Dict[str, object]]] = []; s_scale, k_eff = max(1e-6, float(self.arcface_scale)), max(1, int(top_k))
        for row_idx in range(n):
            row, row_logits = prob[row_idx], masked[row_idx]; order = np.argsort(-row)[:k_eff]
            cos_top1 = float(row_logits[int(order[0])]) / s_scale if len(order) >= 1 else 0.0; cos_top2 = float(row_logits[int(order[1])]) / s_scale if len(order) >= 2 else -1.0
            cos_gap = cos_top1 - cos_top2; p_top1 = float(row[int(order[0])]) if len(order) >= 1 else 0.0
            cal_top1 = self.compute_calibrated_prob(cos_top1, cos_gap, p_top1); dec_top1 = self.compute_decision(cos_top1=cos_top1, cos_gap=cos_gap,
                                             softmax_prob=p_top1, calibrated_prob=cal_top1)
            emp_p = (float(empty_probs[row_idx])
                     if (empty_probs is not None and row_idx < len(empty_probs)) else None)
            emp_flag = bool(emp_p >= self.empty_threshold) if emp_p is not None else None
            items: List[Dict[str, object]] = []
            for rank, ci in enumerate(order):
                ci_int = int(ci); p_val = float(row[ci_int])
                if p_val < min_prob: continue
                cos_val = float(row_logits[ci_int]) / s_scale; p_margin = float(row[ci_int] - row[int(order[1])]) if rank == 0 and len(order) > 1 else 0.0
                code, cat = self.class_names[ci_int], self.class_category[ci_int]; is_special = _is_special_code(code, cat)
                row_cal = cal_top1 if rank == 0 else self.compute_calibrated_prob(cos_val, 0.0, p_val); row_dec = dec_top1 if rank == 0 else self.compute_decision(
                    cos_top1=cos_val, cos_gap=0.0, softmax_prob=p_val, calibrated_prob=row_cal)
                if row_cal is not None:
                    compat_sim = float(row_cal)
                elif row_dec == "reject": compat_sim = max(0.0, min(0.72, cos_val * max(0.25, p_val)))
                else: compat_sim = float(p_val)
                items.append({
                    "code": code, "name": self.class_display[ci_int],
                    "category": "specials" if is_special else cat, "roster_id": self.class_roster[ci_int],
                    "is_clickable_box": is_special, "prob": p_val, "softmax_prob": round(p_val, 4),
                    "margin": p_margin if rank == 0 else None, "cos": round(cos_val, 4),
                    "cos_top1": round(cos_top1 if rank == 0 else cos_val, 4),
                    "cos_gap": round(cos_gap, 4) if rank == 0 else 0.0,
                    "calibrated_prob": round(float(row_cal), 4) if row_cal is not None else None,
                    "decision": row_dec, "calibrated_sim": round(float(compat_sim), 4),
                    "empty_prob": round(emp_p, 4) if emp_p is not None else None,
                    "empty_head_empty": emp_flag,
                })
            out.append(items)
        return out

    def classify_batch_mixed(self, crops_bgr: Sequence[np.ndarray], slot_classes: Sequence[Optional[str]],
                             top_k: int = 3, min_prob: float = 0.0) -> List[List[Dict[str, object]]]:
        """单次 Batch Forward 异构槽位联合分类 (消除按槽位分桶的多次 session.run 往返)。"""
        if not crops_bgr: return []
        if len(slot_classes) != len(crops_bgr):
            raise ValueError(
                f"slot_classes 长度 ({len(slot_classes)}) 与 crops_bgr 长度 ({len(crops_bgr)}) 不匹配")
        logits, _ = self.forward(crops_bgr)
        return self._postprocess_rows(logits, slot_classes, top_k=top_k, min_prob=min_prob,
                                      empty_probs=self.predict_empty_probs(crops_bgr))

    def classify(self, crops_bgr: Sequence[np.ndarray], slot_class: Optional[str] = "slot_bench",
                 top_k: int = 3, min_prob: float = 0.0) -> List[List[Dict[str, object]]]:
        if not crops_bgr:
            return []
        return self.classify_batch_mixed(crops_bgr, [slot_class] * len(crops_bgr), top_k=top_k, min_prob=min_prob)

    def embed(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """L2 归一化 ArcFace 特征 (N, 256)，用于新增角色/装备的零样本扩展检索。"""
        if not crops_bgr: return np.zeros((0, self.embedding_dim), dtype=np.float32)
        return self.forward(crops_bgr)[1].astype(np.float32)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="ArcFace ONNX 单图/单目录自检")
    ap.add_argument("images", nargs="+"); ap.add_argument("--slot-class", default="slot_bench"); args = ap.parse_args(); clf = ArcFaceSlotClassifier()
    for p in args.images:
        img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR); res = clf.classify([img], slot_class=args.slot_class, top_k=3)[0]
        print(p, "->", [(r["code"], r["decision"], r["cos_top1"], r["cos_gap"],
                         r["softmax_prob"], r["calibrated_prob"]) for r in res])
