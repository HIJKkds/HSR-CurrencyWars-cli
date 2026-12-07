#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train and export the dual-head ScreenStateRouter ONNX model.

Reads:
  - autochess/data/ml/screen_state_seed.jsonl (built by build_screen_router_dataset.py)
  - autochess/data/ml/screen_state_distill.jsonl (optional live Agent/Shadow distillation)

Writes:
  - autochess/data/ml/models/screen_state_router.onnx
  - autochess/data/ml/models/screen_state_router.meta.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTOCHESS_DIR = REPO_ROOT / "autochess"
if str(AUTOCHESS_DIR) not in sys.path:
    sys.path.insert(0, str(AUTOCHESS_DIR))

from core.state_machine.scene_features import (  # noqa: E402
    AFFORDANCE_LABELS,
    AFFORDANCE_TO_INDEX,
    OCR_BLOCK_SLICE,
    SCENE_FEATURE_DIM,
    SCENE_FEATURE_NAMES,
    SCENE_FEATURE_SCHEMA_VERSION,
    STATE_LABELS,
    STATE_TO_INDEX,
    VISUAL_BLOCK_SLICE,
    state_to_affordance,
)


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        return x + h


class ScreenStateRouterNet(nn.Module):
    def __init__(
        self,
        in_dim: int = SCENE_FEATURE_DIM,
        hidden_dim: int = 128,
        num_blocks: int = 2,
        num_states: int = len(STATE_LABELS),
        num_affordances: int = len(AFFORDANCE_LABELS),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.state_head = nn.Linear(hidden_dim, num_states)
        self.affordance_head = nn.Linear(hidden_dim, num_affordances)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        return self.state_head(h), self.affordance_head(h)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def load_training_samples(
    seed_path: Path,
    distill_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    for row in _load_jsonl(seed_path):
        feats = row.get("features")
        st = str(row.get("state_id") or "").strip().lower()
        if not isinstance(feats, list) or len(feats) != SCENE_FEATURE_DIM or st not in STATE_TO_INDEX:
            continue
        aff = str(row.get("affordance") or state_to_affordance(st)).strip().lower()
        if aff not in AFFORDANCE_TO_INDEX:
            aff = state_to_affordance(st)
        samples.append(
            {
                "features": np.asarray(feats, dtype=np.float32),
                "state_idx": STATE_TO_INDEX[st],
                "aff_idx": AFFORDANCE_TO_INDEX[aff],
                "weight": float(row.get("sample_weight", 1.0)),
                "group": str(row.get("group_id") or row.get("image_hash") or row.get("id") or len(samples)),
                "source": str(row.get("source") or "seed"),
                "state_name": st,
                "aff_name": aff,
            }
        )

    if distill_path is not None and distill_path.exists():
        seen_shadow_sigs: set[str] = set()
        for row in _load_jsonl(distill_path):
            kind = str(row.get("kind") or "")
            feats = row.get("features")
            if not isinstance(feats, list) or len(feats) != SCENE_FEATURE_DIM:
                continue
            st = str(row.get("rule_state") or "unknown").strip().lower()
            if st not in STATE_TO_INDEX:
                st = "unknown"
            if kind == "shadow_disagreement":
                # Include high-confidence rule-verified hard negatives (deduplicated by sig) for rare/modal classes
                rule_score = float(row.get("rule_score") or 0.0)
                sig_s = str(row.get("sig") or "")
                if rule_score >= 0.95 and st != "unknown" and (not sig_s or sig_s not in seen_shadow_sigs):
                    if sig_s:
                        seen_shadow_sigs.add(sig_s)
                    aff_s = state_to_affordance(st)
                    samples.append(
                        {
                            "features": np.asarray(feats, dtype=np.float32),
                            "state_idx": STATE_TO_INDEX[st],
                            "aff_idx": AFFORDANCE_TO_INDEX[aff_s],
                            "weight": 0.85,
                            "group": f"shadow_{sig_s or len(samples)}",
                            "source": "shadow_hard_negative",
                            "state_name": st,
                            "aff_name": aff_s,
                        }
                    )
                continue
            if kind not in ("agent_action_verified", "agent_unknown_resolution"):
                continue
            act_name = str(row.get("agent_action") or "").strip().lower().replace("-", "_")
            aff = str(row.get("inferred_affordance") or "").strip().lower()
            # Clean legacy affordance label noise on settlement/lobby/boss_preview battle & modal confirm & non-combat wait_until
            if act_name == "battle" and st in ("lobby", "settlement", "boss_preview"):
                aff = "confirm_advance"
            elif act_name == "confirm" and st in (
                "env_select", "strategy_select", "supply", "encounter", "protagonist_select", "special_multi_select",
            ):
                aff = "card_modal_pick"
            elif act_name == "wait_until" and st not in ("combat", "unknown"):
                continue
            if aff not in AFFORDANCE_TO_INDEX:
                continue
            # Only trust rule_state label if consistent with agent-verified affordance
            use_state = state_to_affordance(st) == aff
            samples.append(
                {
                    "features": np.asarray(feats, dtype=np.float32),
                    "state_idx": STATE_TO_INDEX[st] if use_state else -100,
                    "aff_idx": AFFORDANCE_TO_INDEX[aff],
                    "weight": 3.0 if kind == "agent_unknown_resolution" else 1.5,
                    "group": f"distill_{row.get('sig', len(samples))}",
                    "source": kind,
                    "state_name": st if use_state else "unlabeled_state",
                    "aff_name": aff,
                }
            )
    return samples


def stratified_group_split(
    samples: List[Dict[str, Any]],
    val_ratio: float = 0.20,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in samples:
        by_group[s["group"]].append(s)

    groups_by_label: Dict[int, List[str]] = defaultdict(list)
    for g, items in by_group.items():
        lbl = items[0]["state_idx"]
        groups_by_label[lbl].append(g)

    train_groups: set[str] = set()
    val_groups: set[str] = set()
    for lbl, gids in sorted(groups_by_label.items()):
        rng.shuffle(gids)
        if len(gids) <= 1:
            train_groups.update(gids)
            continue
        n_val = max(1, int(round(len(gids) * val_ratio)))
        if n_val >= len(gids):
            n_val = len(gids) - 1
        val_groups.update(gids[:n_val])
        train_groups.update(gids[n_val:])

    train = [s for s in samples if s["group"] in train_groups]
    val = [s for s in samples if s["group"] in val_groups]
    return train, val


def _apply_train_augmentation(
    x: torch.Tensor,
    *,
    ocr_drop_p: float = 0.20,
    vis_drop_p: float = 0.25,
    noise_std: float = 0.012,
) -> torch.Tensor:
    out = x.clone()
    bsz = out.shape[0]
    if noise_std > 0:
        out = out + torch.randn_like(out) * noise_std
    if ocr_drop_p > 0:
        mask_o = torch.rand(bsz, device=out.device) < ocr_drop_p
        out[mask_o, OCR_BLOCK_SLICE] = 0.0
    if vis_drop_p > 0:
        mask_v = torch.rand(bsz, device=out.device) < vis_drop_p
        out[mask_v, VISUAL_BLOCK_SLICE] = 0.0
    return out.clamp_(0.0, 1.0)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    valid = labels >= 0
    if not np.any(valid):
        return 1.0
    t_logits = torch.tensor(logits[valid], dtype=torch.float32)
    t_labels = torch.tensor(labels[valid], dtype=torch.long)
    best_t = 1.0
    best_nll = float("inf")
    for cand in np.linspace(0.5, 3.0, 51):
        nll = float(F.cross_entropy(t_logits / float(cand), t_labels).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(cand)
    return round(best_t, 4)


def compute_metrics(
    state_logits: np.ndarray,
    aff_logits: np.ndarray,
    state_y: np.ndarray,
    aff_y: np.ndarray,
    temperature: float = 1.0,
) -> Dict[str, Any]:
    valid_st = state_y >= 0
    st_acc = 0.0
    macro_f1 = 0.0
    per_class: Dict[str, Dict[str, Any]] = {}
    if np.any(valid_st):
        pred_st = np.argmax(state_logits[valid_st], axis=1)
        true_st = state_y[valid_st]
        st_acc = float(np.mean(pred_st == true_st))
        f1s: List[float] = []
        for idx, name in enumerate(STATE_LABELS):
            tp = int(np.sum((pred_st == idx) & (true_st == idx)))
            fp = int(np.sum((pred_st == idx) & (true_st != idx)))
            fn = int(np.sum((pred_st != idx) & (true_st == idx)))
            sup = tp + fn
            if sup > 0:
                prec = tp / max(1, tp + fp)
                rec = tp / max(1, sup)
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                f1s.append(f1)
                per_class[name] = {
                    "support": sup,
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "f1": round(f1, 4),
                }
        macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    pred_aff = np.argmax(aff_logits, axis=1)
    aff_acc = float(np.mean(pred_aff == aff_y)) if len(aff_y) > 0 else 0.0

    # Expected Calibration Error (10 bins) after temperature scaling
    ece = 0.0
    if np.any(valid_st):
        scaled = state_logits[valid_st] / max(0.05, float(temperature))
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        probs = np.exp(scaled) / np.sum(np.exp(scaled), axis=1, keepdims=True)
        confs = np.max(probs, axis=1)
        preds = np.argmax(probs, axis=1)
        correct = (preds == state_y[valid_st]).astype(np.float64)
        bins = np.linspace(0.0, 1.0, 11)
        for i in range(10):
            lo, hi = bins[i], bins[i + 1]
            mask = (confs >= lo) & (confs <= hi if i == 9 else confs < hi)
            if np.any(mask):
                ece += float(np.mean(mask)) * abs(float(np.mean(correct[mask])) - float(np.mean(confs[mask])))

    return {
        "state_acc": round(st_acc, 4),
        "state_macro_f1": round(macro_f1, 4),
        "affordance_acc": round(aff_acc, 4),
        "ece": round(ece, 4),
        "per_class": per_class,
    }


def export_and_verify_onnx(
    model: ScreenStateRouterNet,
    val_x: np.ndarray,
    onnx_path: Path,
) -> Dict[str, Any]:
    import onnxruntime as ort

    model_cpu = model.to("cpu").eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((1, SCENE_FEATURE_DIM), dtype=torch.float32)

    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["features"],
        output_names=["state_logits", "affordance_logits"],
        dynamic_axes={
            "features": {0: "batch"},
            "state_logits": {0: "batch"},
            "affordance_logits": {0: "batch"},
        },
        dynamo=False,
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    probe = val_x[: min(64, len(val_x))].astype(np.float32)
    with torch.no_grad():
        pt_s, pt_a = model_cpu(torch.from_numpy(probe))
    ort_s, ort_a = sess.run(None, {"features": probe})
    max_diff = max(
        float(np.max(np.abs(pt_s.numpy() - ort_s))),
        float(np.max(np.abs(pt_a.numpy() - ort_a))),
    )

    # Extreme input finite test
    ext = np.stack(
        [
            np.zeros(SCENE_FEATURE_DIM, dtype=np.float32),
            np.ones(SCENE_FEATURE_DIM, dtype=np.float32),
            np.full(SCENE_FEATURE_DIM, 5.0, dtype=np.float32),
        ]
    )
    es, ea = sess.run(None, {"features": ext})
    extreme_finite = bool(np.all(np.isfinite(es)) and np.all(np.isfinite(ea)))

    # CPU single-frame latency benchmark (200 runs after 20 warmup)
    x1 = probe[:1]
    for _ in range(20):
        sess.run(None, {"features": x1})
    t0 = time.perf_counter()
    runs = 200
    for _ in range(runs):
        sess.run(None, {"features": x1})
    cpu_ms = ((time.perf_counter() - t0) * 1000.0) / runs

    return {
        "onnx_size_bytes": onnx_path.stat().st_size,
        "onnx_max_abs_diff": round(max_diff, 8),
        "extreme_input_finite": extreme_finite,
        "cpu_latency_ms_b1": round(cpu_ms, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train dual-head ScreenStateRouter ONNX")
    parser.add_argument(
        "--seed-data",
        type=Path,
        default=REPO_ROOT / "autochess" / "data" / "ml" / "screen_state_seed.jsonl",
    )
    parser.add_argument(
        "--distill-data",
        type=Path,
        default=REPO_ROOT / "autochess" / "data" / "ml" / "screen_state_distill.jsonl",
    )
    parser.add_argument(
        "--out-onnx",
        type=Path,
        default=REPO_ROOT / "autochess" / "data" / "ml" / "models" / "screen_state_router.onnx",
    )
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    samples = load_training_samples(args.seed_data, args.distill_data)
    if len(samples) < 20:
        print(f"[ERROR] Too few training samples ({len(samples)}) in {args.seed_data}", file=sys.stderr)
        return 1

    train_s, val_s = stratified_group_split(samples, val_ratio=0.20, seed=args.seed)
    print(f"Loaded {len(samples)} samples -> train={len(train_s)}, val={len(val_s)}")
    print("Train label dist:", dict(Counter(s["state_name"] for s in train_s)))
    print("Val label dist:  ", dict(Counter(s["state_name"] for s in val_s)))

    x_tr = np.stack([s["features"] for s in train_s])
    y_st_tr = np.asarray([s["state_idx"] for s in train_s], dtype=np.int64)
    y_af_tr = np.asarray([s["aff_idx"] for s in train_s], dtype=np.int64)
    w_tr = np.asarray([s["weight"] for s in train_s], dtype=np.float32)

    x_va = np.stack([s["features"] for s in val_s])
    y_st_va = np.asarray([s["state_idx"] for s in val_s], dtype=np.int64)
    y_af_va = np.asarray([s["aff_idx"] for s in val_s], dtype=np.int64)

    # Balanced class weights (capped sqrt inverse frequency)
    st_counts = Counter(int(y) for y in y_st_tr if y >= 0)
    n_valid = max(1, sum(st_counts.values()))
    st_cls_w = np.ones(len(STATE_LABELS), dtype=np.float32)
    for idx in range(len(STATE_LABELS)):
        c = st_counts.get(idx, 0)
        if c > 0:
            st_cls_w[idx] = min(4.0, math.sqrt(n_valid / (len(st_counts) * c)))

    af_counts = Counter(int(y) for y in y_af_tr)
    n_af = max(1, sum(af_counts.values()))
    af_cls_w = np.ones(len(AFFORDANCE_LABELS), dtype=np.float32)
    for idx in range(len(AFFORDANCE_LABELS)):
        c = af_counts.get(idx, 0)
        if c > 0:
            af_cls_w[idx] = min(3.0, math.sqrt(n_af / (len(af_counts) * c)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ScreenStateRouterNet(
        in_dim=SCENE_FEATURE_DIM,
        hidden_dim=args.hidden_dim,
        num_blocks=2,
        dropout=0.25,
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    t_x_tr = torch.from_numpy(x_tr).to(device)
    t_st_tr = torch.from_numpy(y_st_tr).to(device)
    t_af_tr = torch.from_numpy(y_af_tr).to(device)
    t_w_tr = torch.from_numpy(w_tr).to(device)
    t_st_cw = torch.from_numpy(st_cls_w).to(device)
    t_af_cw = torch.from_numpy(af_cls_w).to(device)

    t_x_va = torch.from_numpy(x_va).to(device)

    best_score = -1.0
    best_epoch = 0
    best_state_dict = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr), device=device)
        for i in range(0, len(x_tr), args.batch_size):
            idx = perm[i : i + args.batch_size]
            bx = _apply_train_augmentation(t_x_tr[idx])
            bst = t_st_tr[idx]
            baf = t_af_tr[idx]
            bw = t_w_tr[idx]

            st_logits, af_logits = model(bx)
            valid_mask = bst >= 0
            if torch.any(valid_mask):
                per_st = F.cross_entropy(
                    st_logits[valid_mask],
                    bst[valid_mask],
                    weight=t_st_cw,
                    label_smoothing=0.04,
                    reduction="none",
                )
                loss_st = torch.mean(per_st * bw[valid_mask])
            else:
                loss_st = torch.tensor(0.0, device=device)

            per_af = F.cross_entropy(
                af_logits,
                baf,
                weight=t_af_cw,
                label_smoothing=0.03,
                reduction="none",
            )
            loss_af = torch.mean(per_af * bw)
            loss = loss_st + 0.55 * loss_af

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_st, va_af = model(t_x_va)
        m_val = compute_metrics(va_st.cpu().numpy(), va_af.cpu().numpy(), y_st_va, y_af_va)
        composite = 0.55 * m_val["state_macro_f1"] + 0.25 * m_val["state_acc"] + 0.20 * m_val["affordance_acc"]
        if composite > best_score:
            best_score = composite
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state_dict is not None
    model.load_state_dict(best_state_dict)
    model.eval()
    with torch.no_grad():
        tr_st, tr_af = model(t_x_tr)
        va_st, va_af = model(t_x_va)
        # Also evaluate modality-dropped val (no visual frame) to confirm unit-test / frame-less robustness
        x_va_novis = x_va.copy()
        x_va_novis[:, VISUAL_BLOCK_SLICE] = 0.0
        vn_st, vn_af = model(torch.from_numpy(x_va_novis).to(device))

    va_st_np = va_st.cpu().numpy()
    va_af_np = va_af.cpu().numpy()
    temperature = fit_temperature(va_st_np, y_st_va)

    train_metrics = compute_metrics(tr_st.cpu().numpy(), tr_af.cpu().numpy(), y_st_tr, y_af_tr, temperature)
    val_metrics = compute_metrics(va_st_np, va_af_np, y_st_va, y_af_va, temperature)
    val_novis_metrics = compute_metrics(vn_st.cpu().numpy(), vn_af.cpu().numpy(), y_st_va, y_af_va, temperature)

    onnx_info = export_and_verify_onnx(model, x_va, args.out_onnx)
    elapsed_sec = round(time.perf_counter() - t_start, 2)

    meta = {
        "schema_version": SCENE_FEATURE_SCHEMA_VERSION,
        "model_type": "ScreenStateRouterNet_DualHead_ResMLP",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "feature_dim": SCENE_FEATURE_DIM,
        "feature_names": list(SCENE_FEATURE_NAMES),
        "state_labels": list(STATE_LABELS),
        "affordance_labels": list(AFFORDANCE_LABELS),
        "hidden_dim": args.hidden_dim,
        "num_blocks": 2,
        "param_count": param_count,
        "temperature": temperature,
        "abstain_confidence": 0.45,
        "max_entropy": 0.72,
        "device_used": str(device),
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "elapsed_sec": elapsed_sec,
        "train_samples": len(train_s),
        "val_samples": len(val_s),
        "train_sources": dict(Counter(s["source"] for s in train_s)),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "val_no_visual_metrics": {
            "state_acc": val_novis_metrics["state_acc"],
            "state_macro_f1": val_novis_metrics["state_macro_f1"],
            "affordance_acc": val_novis_metrics["affordance_acc"],
        },
        **onnx_info,
    }
    meta_path = args.out_onnx.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== ScreenStateRouter v1 Training Complete ===")
    print(f"Params: {param_count:,} | ONNX: {onnx_info['onnx_size_bytes'] / 1024:.1f} KB | CPU b1: {onnx_info['cpu_latency_ms_b1']:.3f} ms | MaxDiff: {onnx_info['onnx_max_abs_diff']:.2e}")
    print(f"Elapsed: {elapsed_sec:.2f}s (device={device}, best_epoch={best_epoch}, T={temperature})")
    print(f"Val: state_acc={val_metrics['state_acc']:.4f}, macro_f1={val_metrics['state_macro_f1']:.4f}, aff_acc={val_metrics['affordance_acc']:.4f}, ece={val_metrics['ece']:.4f}")
    print(f"Val (no-visual): state_acc={val_novis_metrics['state_acc']:.4f}, aff_acc={val_novis_metrics['affordance_acc']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
