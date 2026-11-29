# -*- coding: utf-8 -*-
"""
deep_metric/fit_openset_calibration.py
======================================
Open-Set 逻辑回归概率校准拟合脚本 (§3.2.3):

  p_in = sigmoid(a * cos_1 + b * (cos_1 - cos_2) + c * log(p_1) + d)

基于实机留出帧/闭集留出图 (正样本 y=1) 与 OOD 弹窗/投资卡/纯背景帧 (负样本 y=0) 拟合 (a, b, c, d),
输出 ECE / AUROC / Brier 评测报告, 并原子写入 arcface_calibration.json (可选同步写入候选 meta JSON)。

典型用法:
  python fit_openset_calibration.py --onnx runs/arcface_v2_candidate/arcface_slot_classifier.onnx \
      --meta runs/arcface_v2_candidate/arcface_slot_classifier_meta.json \
      --in-dir <实机留出切片目录> --ood-dir <OOD弹窗切片目录> \
      --out runs/arcface_v2_candidate/arcface_calibration.json --update-meta
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

VALID_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def sigmoid_stable(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(np.asarray(z, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z_c))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """计算 Expected Calibration Error (ECE)。"""
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if p.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    ece = 0.0
    n = float(p.size)
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        if i == len(bins) - 2:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if not np.any(mask):
            continue
        conf_bin = float(p[mask].mean())
        acc_bin = float(y[mask].mean())
        ece += (float(np.sum(mask)) / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """计算精确 ROC AUC (支持并列秩平均)。"""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = (np.asarray(labels, dtype=np.float64).reshape(-1) > 0.5).astype(np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[y_sorted == 1]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def build_feature_matrix(cos_top1: np.ndarray, cos_gap: np.ndarray, softmax_prob: np.ndarray) -> np.ndarray:
    """构造 [cos_1, cos_1 - cos_2, log(p_1)] 3 维特征矩阵。"""
    c1 = np.asarray(cos_top1, dtype=np.float64).reshape(-1)
    cg = np.asarray(cos_gap, dtype=np.float64).reshape(-1)
    p1 = np.clip(np.asarray(softmax_prob, dtype=np.float64).reshape(-1), 1e-8, 1.0)
    log_p = np.log(p1)
    return np.column_stack([c1, cg, log_p])


def fit_logistic_calibration(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    l2_reg: float = 1e-4,
    max_iter: int = 120,
    tol: float = 1e-7,
    accept_target_precision: float = 0.98,
    reject_target_tpr: float = 0.97,
) -> Dict[str, Any]:
    """使用带 L2 正则的 Newton-IRLS 拟合 4 参数逻辑回归 (a, b, c, d), 返回参数与评估报告。"""
    X = np.asarray(features, dtype=np.float64)
    y = (np.asarray(labels, dtype=np.float64).reshape(-1) > 0.5).astype(np.float64)
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError(f"features 必须为 (N, 3) [cos_1, cos_gap, log_p1], 实际: {X.shape}")
    if X.shape[0] < 4:
        raise ValueError(f"校准样本过少 ({X.shape[0]}), 至少需要正负样本")
    if np.sum(y == 1) == 0 or np.sum(y == 0) == 0:
        raise ValueError("校准数据集必须同时包含闭集正样本 (y=1) 与 OOD 负样本 (y=0)")

    n = X.shape[0]
    Xb = np.column_stack([X, np.ones(n, dtype=np.float64)])  # [cos1, cos_gap, log_p1, 1]
    w = np.array([4.0, 2.0, 0.2, -2.0], dtype=np.float64)
    reg_diag = np.array([float(l2_reg), float(l2_reg), float(l2_reg), 0.0], dtype=np.float64)

    for _ in range(max_iter):
        z = Xb @ w
        p = sigmoid_stable(z)
        grad = (Xb.T @ (p - y)) / float(n) + reg_diag * w
        wt = np.maximum(p * (1.0 - p), 1e-6)
        H = (Xb.T * wt) @ Xb / float(n) + np.diag(reg_diag) + np.eye(4) * 1e-6
        step = np.linalg.solve(H, grad)
        w_new = w - step
        if float(np.max(np.abs(step))) < tol:
            w = w_new
            break
        w = w_new

    probs = sigmoid_stable(Xb @ w)
    ece = compute_ece(probs, y, n_bins=10)
    auroc = compute_auroc(probs, y)
    brier = float(np.mean((probs - y) ** 2))
    acc = float(np.mean((probs >= 0.5) == (y > 0.5)))

    # 基于拟合概率与真实标签自动推荐三级决策阈值 (accept / uncertain / reject)
    accept_prob = 0.85
    for cand in np.linspace(0.75, 0.95, 21):
        sel = probs >= cand
        if np.any(sel) and float(np.mean(y[sel])) >= accept_target_precision:
            accept_prob = round(float(cand), 3)
            break

    pos_probs = probs[y == 1]
    reject_prob = 0.40
    if pos_probs.size > 0:
        q_thr = float(np.quantile(pos_probs, max(0.0, 1.0 - reject_target_tpr)))
        reject_prob = round(float(np.clip(q_thr, 0.25, min(0.55, accept_prob - 0.15))), 3)

    return {
        "schema_version": "1.0",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "formula": "sigmoid(a*cos_top1 + b*cos_gap + c*log(p_top1) + d)",
        "a": round(float(w[0]), 6),
        "b": round(float(w[1]), 6),
        "c": round(float(w[2]), 6),
        "d": round(float(w[3]), 6),
        "accept_prob": float(accept_prob),
        "reject_prob": float(reject_prob),
        "reject_cos_floor": 0.38,
        "metrics": {
            "n_total": int(n),
            "n_in": int(np.sum(y == 1)),
            "n_ood": int(np.sum(y == 0)),
            "auroc": round(auroc, 4),
            "ece": round(ece, 4),
            "brier": round(brier, 4),
            "acc_at_0_5": round(acc, 4),
        },
    }


def atomic_write_calibration(calib_dict: Dict[str, Any], out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.name}.tmp")
    tmp.write_text(json.dumps(calib_dict, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(out_path))
    return out_path


def _iter_images(dir_path: Path) -> List[Path]:
    if not dir_path.is_dir():
        return []
    return sorted(p for p in dir_path.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS)


def _load_bgr(path: Path) -> Optional[np.ndarray]:
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        return None


def extract_features_from_crops(
    classifier: Any,
    crops_bgr: Sequence[np.ndarray],
    slot_classes: Sequence[str],
) -> np.ndarray:
    """对一批图像切片调用 ArcFaceSlotClassifier 并抽取 (cos_1, cos_gap, log p_1)。"""
    if not crops_bgr:
        return np.zeros((0, 3), dtype=np.float64)
    if hasattr(classifier, "classify_batch_mixed"):
        batch_res = classifier.classify_batch_mixed(crops_bgr, slot_classes, top_k=2, min_prob=0.0)
    else:
        batch_res = [
            classifier.classify([img], slot_class=sc, top_k=2, min_prob=0.0)[0]
            for img, sc in zip(crops_bgr, slot_classes)
        ]
    rows: List[Tuple[float, float, float]] = []
    for cands in batch_res:
        if not cands:
            rows.append((0.0, 0.0, math.log(1e-8)))
            continue
        top = cands[0]
        cos1 = float(top.get("cos_top1", top.get("cos", 0.0)) or 0.0)
        gap = float(top.get("cos_gap", 0.0) or 0.0)
        p1 = max(1e-8, float(top.get("softmax_prob", top.get("prob", 1e-8)) or 1e-8))
        rows.append((cos1, gap, math.log(p1)))
    return np.asarray(rows, dtype=np.float64)


def _build_synthetic_ood_crops(n: int = 96, seed: int = 20261129) -> List[np.ndarray]:
    """当用户尚未采集足够 OOD 弹窗截屏时, 生成仅作辅助兜底的高对比度文字/弹窗 OOD 切片。"""
    rng = np.random.default_rng(seed)
    crops: List[np.ndarray] = []
    words = ["INVEST", "STRATEGY", "BUFF", "EVENT", "NEXT", "GOLD", "CONFIRM", "HP"]
    for i in range(n):
        h, w = int(rng.integers(120, 220)), int(rng.integers(120, 220))
        bg = rng.integers(15, 70, size=(1, 1, 3), dtype=np.uint8)
        img = np.broadcast_to(bg, (h, w, 3)).copy()
        col = tuple(int(x) for x in rng.integers(130, 245, size=3))
        cv2.rectangle(img, (8, 8), (w - 9, h - 9), col, int(rng.integers(2, 5)))
        cv2.putText(
            img,
            words[i % len(words)],
            (14, h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            float(rng.uniform(0.55, 0.95)),
            (235, 235, 235),
            2,
        )
        crops.append(img)
    return crops


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="拟合 ArcFace Open-Set 逻辑回归概率校准参数")
    ap.add_argument("--onnx", required=True, help="候选或生产 arcface_slot_classifier.onnx 路径")
    ap.add_argument("--meta", required=True, help="对应 arcface_slot_classifier_meta.json 路径")
    ap.add_argument("--in-dir", default="", help="实机闭集正样本切片目录 (可留空配合 --use-heldout)")
    ap.add_argument("--ood-dir", default="", help="实机 OOD 弹窗/文字/非闭集切片目录")
    ap.add_argument("--slot-class", default="slot_bench", help="in-dir/ood-dir 默认槽位类别")
    ap.add_argument("--use-heldout", action="store_true", help="补充 taxonomy 真实留出 _v2 样本作为域内正样本")
    ap.add_argument("--out", default="", help="输出校准 JSON 路径 (默认写到 --onnx 同目录 arcface_calibration.json)")
    ap.add_argument("--update-meta", action="store_true", help="同步把 calibration_params 原子写入 --meta JSON")
    ap.add_argument("--l2-reg", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args(list(argv) if argv is not None else None)

    from arcface_onnx import ArcFaceSlotClassifier

    onnx_path = Path(args.onnx)
    meta_path = Path(args.meta)
    out_path = Path(args.out) if args.out else (onnx_path.parent / "arcface_calibration.json")
    clf = ArcFaceSlotClassifier(onnx_path=onnx_path, meta_path=meta_path)

    in_crops: List[np.ndarray] = []
    in_classes: List[str] = []
    if args.in_dir:
        for p in _iter_images(Path(args.in_dir)):
            img = _load_bgr(p)
            if img is not None:
                in_crops.append(img)
                in_classes.append(args.slot_class)

    if args.use_heldout or not in_crops:
        from arcface_taxonomy import load_or_build_taxonomy
        from slot_randomizer import SlotRandomizer

        class_idx_cand = onnx_path.parent / "class_index.json"
        tax = load_or_build_taxonomy(class_idx_cand if class_idx_cand.is_file() else None)
        rz = SlotRandomizer(tax, size=clf.size, allow_heldout=True)
        rng = np.random.default_rng(args.seed)
        for cls in tax.classes:
            if cls.category == "empty":
                continue
            sc = "slot_item" if cls.category == "items" else ("slot_partner" if cls.category == "partners" else "slot_bench")
            for v in cls.views:
                if v.heldout or not args.in_dir:
                    rgb = rz.sample_ex(cls, rng, strength=0.35, view=v)
                    in_crops.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    in_classes.append(sc)

    ood_crops: List[np.ndarray] = []
    ood_classes: List[str] = []
    if args.ood_dir:
        for p in _iter_images(Path(args.ood_dir)):
            img = _load_bgr(p)
            if img is not None:
                ood_crops.append(img)
                ood_classes.append("slot_shop")
    if not ood_crops:
        ood_crops = _build_synthetic_ood_crops(n=max(48, min(160, len(in_crops))), seed=args.seed)
        ood_classes = ["slot_shop"] * len(ood_crops)

    f_in = extract_features_from_crops(clf, in_crops, in_classes)
    f_ood = extract_features_from_crops(clf, ood_crops, ood_classes)
    features = np.vstack([f_in, f_ood])
    labels = np.concatenate([np.ones(len(f_in)), np.zeros(len(f_ood))])

    calib = fit_logistic_calibration(features, labels, l2_reg=float(args.l2_reg))
    atomic_write_calibration(calib, out_path)
    print(json.dumps(calib, ensure_ascii=False, indent=2))

    if args.update_meta:
        meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_obj["calibration_params"] = {
            k: calib[k]
            for k in ("a", "b", "c", "d", "accept_prob", "reject_prob", "reject_cos_floor", "metrics")
            if k in calib
        }
        tmp_meta = meta_path.with_name(f"{meta_path.name}.tmp")
        tmp_meta.write_text(json.dumps(meta_obj, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(str(tmp_meta), str(meta_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
