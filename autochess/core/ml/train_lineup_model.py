# -*- coding: utf-8 -*-
"""core/ml/train_lineup_model.py - v2.0 轻量 PyTorch 阵容排序小模型训练、Modality Dropout 与 ONNX 导出管线。"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.ml.dataset_builder import LineupDatasetBuilder, LineupRankingDataset, RankingGroup
from core.ml.feature_extractor import (
    CONTEXT_DROPOUT_INDICES,
    ECONOMY_ACTIONS,
    ECONOMY_FEATURE_NAMES,
    FEATURE_NAMES,
)
from core.ml.schema import GuideLineupRecord, load_lineup_records_jsonl

logger = logging.getLogger("TrainLineupModel")
DEFAULT_CURATED_OFFICIAL_PATH = PROJECT_ROOT / "data" / "ml" / "official_curated_lineups.jsonl"
DEFAULT_DISTILLED_LINEUPS_PATH = PROJECT_ROOT / "data" / "ml" / "llm_distilled_lineups.jsonl"
DEFAULT_DISTILLED_KNOWLEDGE_PATH = PROJECT_ROOT / "data" / "ml" / "models" / "llm_distilled_knowledge.json"
DEFAULT_SELF_PLAY_PAIRS_PATH = PROJECT_ROOT / "data" / "ml" / "self_play_ranking_pairs.jsonl"
DEFAULT_ECONOMY_DATASET_PATH = PROJECT_ROOT / "data" / "ml" / "economy_trajectories.npz"
DEFAULT_MODEL_OUT_PATH = PROJECT_ROOT / "data" / "ml" / "models" / "lineup_ranker.onnx"
DEFAULT_META_OUT_PATH = PROJECT_ROOT / "data" / "ml" / "models" / "lineup_ranker.meta.json"


class _PreLNResBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.Dropout(dropout * 0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class _PreLNGatedResBlock(nn.Module):
    """Pre-LayerNorm SwiGLU 门控残差块（100% 标准 ONNX opset 17 算子）。"""

    def __init__(self, hidden_dim: int, expand_ratio: int = 2, dropout: float = 0.25) -> None:
        super().__init__()
        inner = max(hidden_dim, int(hidden_dim * max(1, expand_ratio)))
        self.norm = nn.LayerNorm(hidden_dim)
        self.w_val = nn.Linear(hidden_dim, inner)
        self.w_gate = nn.Linear(hidden_dim, inner)
        self.act = nn.SiLU()
        self.drop1 = nn.Dropout(dropout)
        self.w_out = nn.Linear(inner, hidden_dim)
        self.drop2 = nn.Dropout(dropout * 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.act(self.w_gate(h)) * self.w_val(h)
        return x + self.drop2(self.w_out(self.drop1(h)))


class LineupRankerNet(nn.Module):
    """Unified Wide&Deep SwiGLU ResMLP for card ranking (v2.0) and optional macro economy head (v2.1)."""

    def __init__(
        self, in_dim: int, hidden_dim: int = 192, num_blocks: int = 3, dropout: float = 0.25,
        mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None,
        *, arch: str = "gated_wide_deep", expand_ratio: int = 2,
        macro_dim: int = 0, economy_actions: int = len(ECONOMY_ACTIONS),
        macro_hidden_dim: int = 128, macro_num_blocks: int = 2,
        macro_mean: Optional[np.ndarray] = None, macro_std: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        self.arch = str(arch or "gated_wide_deep").strip().lower()
        self.in_dim = int(in_dim)
        self.macro_dim = max(0, int(macro_dim))
        self.economy_actions = int(economy_actions)
        m_arr = np.zeros((in_dim,), dtype=np.float32) if mean is None else np.asarray(mean, dtype=np.float32)
        s_arr = np.ones((in_dim,), dtype=np.float32) if std is None else np.asarray(std, dtype=np.float32)
        s_arr = np.where(s_arr < 1e-5, 1.0, s_arr)
        self.register_buffer("feat_mean", torch.from_numpy(m_arr))
        self.register_buffer("feat_std", torch.from_numpy(s_arr))
        self.input_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        if self.arch == "gated_wide_deep":
            self.blocks = nn.ModuleList([
                _PreLNGatedResBlock(hidden_dim, expand_ratio=expand_ratio, dropout=dropout)
                for _ in range(max(1, int(num_blocks)))
            ])
            self.wide_head: Optional[nn.Linear] = nn.Linear(in_dim, 1)
        else:
            self.blocks = nn.ModuleList([_PreLNResBlock(hidden_dim, dropout=dropout) for _ in range(max(1, int(num_blocks)))])
            self.wide_head = None
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, 1),
        )

        if self.macro_dim > 0:
            mm_arr = np.zeros((self.macro_dim,), dtype=np.float32) if macro_mean is None else np.asarray(macro_mean, dtype=np.float32)
            ms_arr = np.ones((self.macro_dim,), dtype=np.float32) if macro_std is None else np.asarray(macro_std, dtype=np.float32)
            ms_arr = np.where(ms_arr < 1e-5, 1.0, ms_arr)
            self.register_buffer("macro_mean", torch.from_numpy(mm_arr))
            self.register_buffer("macro_std", torch.from_numpy(ms_arr))
            mh = max(32, int(macro_hidden_dim))
            self.macro_input_proj = nn.Sequential(nn.Linear(self.macro_dim, mh), nn.LayerNorm(mh), nn.SiLU())
            self.macro_blocks = nn.ModuleList([
                _PreLNGatedResBlock(mh, expand_ratio=2, dropout=min(0.25, float(dropout)))
                for _ in range(max(1, int(macro_num_blocks)))
            ])
            self.macro_final_norm = nn.LayerNorm(mh)
            self.economy_head = nn.Sequential(
                nn.Linear(mh, mh // 2), nn.SiLU(), nn.Dropout(min(0.15, float(dropout) * 0.5)),
                nn.Linear(mh // 2, self.economy_actions),
            )
            self.macro_wide_head: Optional[nn.Linear] = nn.Linear(self.macro_dim, self.economy_actions)
        else:
            self.macro_input_proj = None
            self.macro_blocks = None
            self.macro_final_norm = None
            self.economy_head = None
            self.macro_wide_head = None

    def forward_card(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.feat_mean) / self.feat_std
        h = self.input_proj(x_norm)
        for blk in self.blocks:
            h = blk(h)
        out = self.head(self.final_norm(h)).squeeze(-1)
        if self.wide_head is not None:
            out = out + self.wide_head(x_norm).squeeze(-1)
        return out

    def forward_economy(self, macro_x: torch.Tensor) -> torch.Tensor:
        if self.macro_dim <= 0 or self.macro_input_proj is None or self.economy_head is None:
            raise RuntimeError("economy head is not enabled on this LineupRankerNet instance")
        mx_norm = (macro_x - self.macro_mean) / self.macro_std
        mh = self.macro_input_proj(mx_norm)
        for blk in self.macro_blocks:
            mh = blk(mh)
        logits = self.economy_head(self.macro_final_norm(mh))
        if self.macro_wide_head is not None:
            logits = logits + self.macro_wide_head(mx_norm)
        return logits

    def forward(self, x: torch.Tensor, macro_x: Optional[torch.Tensor] = None) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        scores = self.forward_card(x)
        if macro_x is None:
            return scores
        return scores, self.forward_economy(macro_x)


class _MultiHeadOnnxWrapper(nn.Module):
    """Explicit 2-input / 2-output wrapper for clean ONNX opset-17 export."""

    def __init__(self, core_model: LineupRankerNet) -> None:
        super().__init__()
        self.core = core_model

    def forward(self, features: torch.Tensor, macro_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.core.forward_card(features), self.core.forward_economy(macro_features)


def load_card_weights_from_onnx(model: LineupRankerNet, onnx_path: Path) -> int:
    """Load card-ranking trunk weights verbatim from an existing v2.0/v2.1 ONNX model."""
    import onnx
    from onnx import numpy_helper

    om = onnx.load(str(onnx_path))
    init_map: Dict[str, np.ndarray] = {}
    for t in om.graph.initializer:
        arr = numpy_helper.to_array(t)
        name = str(t.name)
        if name.startswith("core."):
            name = name[len("core."):]
        init_map[name] = arr
    state = model.state_dict()
    loaded = 0
    for k, tensor in list(state.items()):
        if k.startswith(("macro_", "economy_")):
            continue
        if k not in init_map:
            continue
        arr = init_map[k]
        if tuple(arr.shape) != tuple(tensor.shape):
            continue
        state[k] = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True)).to(tensor.dtype)
        loaded += 1
    model.load_state_dict(state, strict=False)
    return loaded


def evaluate_economy_metrics(
    logits: np.ndarray, y: np.ndarray, valid_mask: np.ndarray,
) -> Dict[str, Any]:
    """Compute masked accuracy, macro-F1, and per-action recall/accuracy for the economy head."""
    n = int(len(y))
    if n == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "per_action_acc": {}, "samples": 0}
    masked = np.where(valid_mask > 0.5, logits, -1e9)
    preds = np.argmax(masked, axis=1)
    acc = float(np.mean(preds == y))
    f1s: List[float] = []
    per_action: Dict[str, Dict[str, Any]] = {}
    for cid, cname in enumerate(ECONOMY_ACTIONS):
        tp = int(np.sum((preds == cid) & (y == cid)))
        fp = int(np.sum((preds == cid) & (y != cid)))
        fn = int(np.sum((preds != cid) & (y == cid)))
        support = tp + fn
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(support) if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if support > 0:
            f1s.append(f1)
        per_action[cname] = {"support": support, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "per_action": per_action,
        "samples": n,
    }


def train_economy_branch(
    model: LineupRankerNet,
    econ_data: Mapping[str, np.ndarray],
    *,
    device: torch.device,
    epochs: int = 60,
    lr: float = 1.5e-3,
    weight_decay: float = 1.5e-2,
    batch_size: int = 512,
    patience: int = 12,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train the macro economy head on masked advantage-weighted self-play trajectories."""
    X_tr = np.asarray(econ_data["X_train"], dtype=np.float32)
    y_tr = np.asarray(econ_data["y_train"], dtype=np.int64)
    m_tr = np.asarray(econ_data["mask_train"], dtype=np.float32)
    w_tr = np.asarray(econ_data["w_train"], dtype=np.float32)
    X_va = np.asarray(econ_data["X_val"], dtype=np.float32)
    y_va = np.asarray(econ_data["y_val"], dtype=np.int64)
    m_va = np.asarray(econ_data["mask_val"], dtype=np.float32)

    macro_params = [
        p for n, p in model.named_parameters()
        if n.startswith(("macro_", "economy_")) and p.requires_grad
    ]
    optimizer = torch.optim.AdamW(macro_params, lr=lr, weight_decay=weight_decay)
    total_ep = max(1, int(epochs))
    warmup = max(2, int(round(total_ep * 0.06)))

    def _lr_fn(ep_idx: int) -> float:
        if ep_idx < warmup:
            return float(ep_idx + 1) / float(warmup)
        prog = float(ep_idx - warmup) / float(max(1, total_ep - warmup))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_fn)
    X_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    m_tr_t = torch.from_numpy(m_tr > 0.5).to(device)
    w_tr_t = torch.from_numpy(w_tr).to(device)
    X_va_t = torch.from_numpy(X_va).to(device)

    rng = np.random.default_rng(seed + 101)
    n_tr = len(X_tr)
    bs = max(64, int(batch_size))
    best_score = -1.0
    best_ep = 0
    stale = 0
    best_econ_state: Optional[Dict[str, torch.Tensor]] = None

    for ep in range(1, total_ep + 1):
        model.train()
        perm = rng.permutation(n_tr)
        for st in range(0, n_tr, bs):
            idx = torch.from_numpy(perm[st: st + bs]).to(device)
            xb = X_tr_t[idx]
            yb = y_tr_t[idx]
            mb = m_tr_t[idx]
            wb = w_tr_t[idx]
            wb = wb / wb.mean().clamp_min(1e-6)
            xb = xb + torch.randn_like(xb) * 0.008
            optimizer.zero_grad()
            logits = model.forward_economy(xb)
            masked_logits = logits.masked_fill(~mb, -1e4)
            per_loss = F.cross_entropy(masked_logits, yb, reduction="none")
            loss = (per_loss * wb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(macro_params, 1.0)
            optimizer.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits = model.forward_economy(X_va_t).detach().cpu().numpy()
        vm = evaluate_economy_metrics(va_logits, y_va, m_va)
        score = 0.55 * float(vm["macro_f1"]) + 0.45 * float(vm["accuracy"])
        if score > best_score + 1e-5:
            best_score = score
            best_ep = ep
            stale = 0
            best_econ_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if k.startswith(("macro_", "economy_"))
            }
        else:
            stale += 1
        if ep == 1 or ep % 10 == 0 or ep == total_ep:
            logger.info("[Econ Ep %3d/%d] val_acc=%.4f val_macro_f1=%.4f score=%.4f (best=%d)",
                        ep, total_ep, vm["accuracy"], vm["macro_f1"], score, best_ep)
        if patience > 0 and ep >= max(12, warmup + patience) and stale >= patience:
            break

    if best_econ_state is not None:
        full_state = model.state_dict()
        for k, v in best_econ_state.items():
            full_state[k] = v.to(full_state[k].device)
        model.load_state_dict(full_state)

    model.eval()
    with torch.no_grad():
        tr_logits = model.forward_economy(X_tr_t).detach().cpu().numpy()
        va_logits_f = model.forward_economy(X_va_t).detach().cpu().numpy()
    return {
        "best_epoch": int(best_ep),
        "train_metrics": evaluate_economy_metrics(tr_logits, y_tr, m_tr),
        "val_metrics": evaluate_economy_metrics(va_logits_f, y_va, m_va),
    }


def _build_pairwise_indices(
    groups: Sequence[RankingGroup], relevances: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos_list: List[int] = []; neg_list: List[int] = []; pair_w_list: List[float] = []
    for g in groups:
        if g.is_pass_group or not g.pos_indices:
            continue
        if relevances is not None and len(relevances) > 0:
            idxs = g.row_indices
            for ia in idxs:
                ra = float(relevances[ia])
                for ib in idxs:
                    if ia == ib:
                        continue
                    gap = ra - float(relevances[ib])
                    if gap < 0.30:
                        continue
                    pos_list.append(ia); neg_list.append(ib); pair_w_list.append(min(3.5, max(0.5, gap * 0.55)))
        else:
            for pi in g.pos_indices:
                for ni in g.neg_indices:
                    pos_list.append(pi); neg_list.append(ni); pair_w_list.append(1.0)
    if not pos_list:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float32)
    return np.array(pos_list, dtype=np.int64), np.array(neg_list, dtype=np.int64), np.array(pair_w_list, dtype=np.float32)


def _pack_listnet_tensors(groups: Sequence[RankingGroup], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    valid = [g.row_indices for g in groups if (not g.is_pass_group) and len(g.pos_indices) > 0 and len(g.row_indices) >= 2]
    if not valid:
        return torch.zeros((0, 0), dtype=torch.long, device=device), torch.zeros((0, 0), dtype=torch.bool, device=device)
    max_len = max(len(r) for r in valid)
    idx_np = np.zeros((len(valid), max_len), dtype=np.int64)
    mask_np = np.zeros((len(valid), max_len), dtype=np.bool_)
    for gi, rows in enumerate(valid):
        idx_np[gi, :len(rows)] = rows
        mask_np[gi, :len(rows)] = True
    return torch.from_numpy(idx_np).to(device), torch.from_numpy(mask_np).to(device)


def _listnet_padded_loss(
    logits: torch.Tensor, rels: torch.Tensor, idx_mat: torch.Tensor, mask_mat: torch.Tensor, temp: float = 1.0,
) -> torch.Tensor:
    if idx_mat.numel() == 0:
        return logits.new_zeros(())
    g_logits = logits[idx_mat].masked_fill(~mask_mat, -1e9)
    g_rels = (rels[idx_mat] / max(0.25, float(temp))).masked_fill(~mask_mat, -1e9)
    target_p = F.softmax(g_rels, dim=1)
    log_pred_p = F.log_softmax(g_logits, dim=1)
    per_group = -(target_p * log_pred_p).masked_fill(~mask_mat, 0.0).sum(dim=1)
    return per_group.mean()


def evaluate_ranking_metrics(scores: np.ndarray, y: np.ndarray, groups: Sequence[RankingGroup]) -> Dict[str, float]:
    eval_groups = [g for g in groups if (not g.is_pass_group) and g.row_indices and g.pos_indices]
    if not eval_groups:
        return {"top1_hit": 0.0, "top3_hit": 0.0, "ndcg3": 0.0, "mrr": 0.0, "trap_avoid_rate": 1.0}
    top1_hits = top3_hits = ndcg3_sum = mrr_sum = 0.0
    trap_total = trap_avoided = 0
    for g in eval_groups:
        idxs = g.row_indices
        g_scores = scores[idxs]; g_labels = y[idxs]; order = np.argsort(-g_scores); ranked_labels = g_labels[order]
        if ranked_labels[0] >= 0.5:
            top1_hits += 1.0
        if np.any(ranked_labels[:3] >= 0.5):
            top3_hits += 1.0
        pos_positions = np.where(ranked_labels >= 0.5)[0]
        if len(pos_positions) > 0:
            mrr_sum += 1.0 / float(pos_positions[0] + 1)
        dcg = sum(float(ranked_labels[k]) / math.log2(k + 2) for k in range(min(3, len(ranked_labels))))
        ideal = np.sort(g_labels)[::-1]
        idcg = sum(float(ideal[k]) / math.log2(k + 2) for k in range(min(3, len(ideal))))
        ndcg3_sum += (dcg / idcg) if idcg > 0 else 0.0
        if g.trap_neg_indices:
            trap_total += 1
            trap_avoided += 0 if idxs[int(order[0])] in g.trap_neg_indices else 1
    n = float(len(eval_groups))
    return {
        "top1_hit": round(top1_hits / n, 4), "top3_hit": round(top3_hits / n, 4),
        "ndcg3": round(ndcg3_sum / n, 4), "mrr": round(mrr_sum / n, 4),
        "trap_avoid_rate": round(trap_avoided / float(trap_total), 4) if trap_total > 0 else 1.0,
    }


def _apply_modality_dropout(x: torch.Tensor, drop_prob: float, ctx_idx_t: torch.Tensor) -> torch.Tensor:
    if drop_prob <= 0.0 or ctx_idx_t.numel() == 0:
        return x
    mask = (torch.rand((x.shape[0], 1), device=x.device) < drop_prob)
    out = x.clone()
    out[:, ctx_idx_t] = out[:, ctx_idx_t].masked_fill(mask, 0.0)
    return out


def _build_batch_packed(
    X_all: np.ndarray, y_all: np.ndarray, w_all: np.ndarray, rel_all: np.ndarray,
    batch_groups: Sequence[RankingGroup], device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[RankingGroup]]:
    local_rows: List[int] = []; local_groups: List[RankingGroup] = []
    for g in batch_groups:
        base = len(local_rows)
        local_rows.extend(g.row_indices)
        idx_map = {orig: base + k for k, orig in enumerate(g.row_indices)}
        local_groups.append(RankingGroup(
            group_id=g.group_id, source_post_id=g.source_post_id, stage_plane=g.stage_plane,
            row_indices=list(range(base, base + len(g.row_indices))),
            pos_indices=[idx_map[i] for i in g.pos_indices if i in idx_map],
            neg_indices=[idx_map[i] for i in g.neg_indices if i in idx_map],
            trap_neg_indices=[idx_map[i] for i in g.trap_neg_indices if i in idx_map],
            is_pass_group=g.is_pass_group,
        ))
    row_arr = np.asarray(local_rows, dtype=np.int64)
    Xb = torch.from_numpy(X_all[row_arr]).to(device)
    yb = torch.from_numpy(y_all[row_arr]).to(device)
    wb = torch.from_numpy(w_all[row_arr]).to(device)
    wb = wb / wb.mean().clamp_min(1e-6)
    rel_np = rel_all[row_arr]
    relb = torch.from_numpy(rel_np).to(device)
    p_np, n_np, pw_np = _build_pairwise_indices(local_groups, relevances=rel_np)
    pt = torch.from_numpy(p_np).to(device); nt = torch.from_numpy(n_np).to(device); pwt = torch.from_numpy(pw_np).to(device)
    if len(pwt) > 0:
        pwt = pwt / pwt.mean().clamp_min(1e-6)
    return Xb, yb, wb, relb, pt, nt, pwt, local_groups


def train_and_export_lineup_model(
    guides: Sequence[GuideLineupRecord], *, policy_engine: Optional[Any] = None,
    model_out_path: Path = DEFAULT_MODEL_OUT_PATH, meta_out_path: Path = DEFAULT_META_OUT_PATH,
    epochs: int = 80, lr: float = 1e-3, weight_decay: float = 2e-2, dropout: float = 0.25,
    hidden_dim: int = 192, num_blocks: int = 3, samples_per_stage: int = 10, negatives_per_group: int = 6,
    seed: int = 42, arch: str = "gated_wide_deep", expand_ratio: int = 2,
    knowledge_path: Optional[Path] = None,
    self_play_pairs_path: Optional[Union[Path, Sequence[Path]]] = None,
    pass_groups_path: Optional[Union[Path, Sequence[Path]]] = None,
    self_play_pair_weight: float = 1.15, batch_groups: int = 128,
    feat_noise_std: float = 0.01, modality_dropout: float = 0.18,
    label_smoothing: float = 0.0, patience: int = 15, data_source_label: str = "",
    prebuilt_dataset: Optional[LineupRankingDataset] = None,
) -> Dict[str, Any]:
    """端到端训练 v2.0 阵容排序模型、按 0.6*sp_val + 0.4*guide_val 选模、导出 ONNX 并执行全量校验。"""
    t0 = time.perf_counter()
    torch.manual_seed(seed); np.random.seed(seed)
    knowledge_payload: Optional[Dict[str, Any]] = None
    if knowledge_path is not None and Path(knowledge_path).is_file():
        knowledge_payload = json.loads(Path(knowledge_path).read_text(encoding="utf-8"))
    if prebuilt_dataset is not None:
        ds = prebuilt_dataset
    else:
        builder = LineupDatasetBuilder(
            policy_engine=policy_engine, seed=seed, samples_per_stage=samples_per_stage,
            negatives_per_group=negatives_per_group, distilled_knowledge=knowledge_payload,
        )
        ds = builder.build(
            guides, val_ratio=0.2, self_play_pairs_path=self_play_pairs_path,
            pass_groups_path=pass_groups_path, self_play_pair_weight=self_play_pair_weight,
        )

    in_dim = ds.X_train.shape[1]
    feat_mean = ds.X_train.mean(axis=0).astype(np.float32)
    raw_std = ds.X_train.std(axis=0).astype(np.float32)
    # 防止极稀疏但幅值在 [-1, 1] 的条件特征（如 plane2_hp_pivot_urgency, std≈0.03）在推理期产生 25σ 级爆炸或被特征噪声淹没
    feat_std = np.where(raw_std < 1e-5, 1.0, np.where(raw_std < 0.10, 0.25, raw_std)).astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LineupRankerNet(
        in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, dropout=float(dropout),
        mean=feat_mean, std=feat_std, arch=arch, expand_ratio=expand_ratio,
    ).to(device)
    param_count = int(sum(p.numel() for p in model.parameters()))
    logger.info(
        "v2.0 模型初始化: arch=%s hidden=%d blocks=%d params=%d device=%s train_rows=%d train_groups=%d val_groups=%d sp_val_groups=%d",
        arch, hidden_dim, num_blocks, param_count, device, len(ds.X_train), len(ds.groups_train),
        len(ds.groups_val), len(ds.sp_groups_val),
    )

    rel_tr_np = ds.rel_train if ds.rel_train is not None else ds.y_train
    X_va = torch.from_numpy(ds.X_val).to(device)
    has_sp_val = ds.sp_X_val is not None and len(ds.sp_X_val) > 0 and bool(ds.sp_groups_val)
    X_sp_va = torch.from_numpy(ds.sp_X_val).to(device) if has_sp_val else None
    ctx_idx_t = torch.tensor(CONTEXT_DROPOUT_INDICES, dtype=torch.long, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_epochs = max(1, int(epochs))
    warmup_epochs = max(2, int(round(total_epochs * 0.05)))
    min_lr_ratio = max(1e-4, 1e-5 / max(1e-6, float(lr)))

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(warmup_epochs)
        progress = float(ep_idx - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    bce_none = nn.BCEWithLogitsLoss(reduction="none")
    bce_pair_none = nn.BCEWithLogitsLoss(reduction="none")

    bg = max(32, int(batch_groups)) if int(batch_groups) > 0 else len(ds.groups_train)
    prepacked_batches = []
    rng_pack = np.random.default_rng(seed)
    perm_init = rng_pack.permutation(len(ds.groups_train))
    for start in range(0, len(perm_init), bg):
        chunk = [ds.groups_train[int(i)] for i in perm_init[start: start + bg]]
        Xb, yb, wb, relb, pt, nt, pwt, local_grps = _build_batch_packed(
            ds.X_train, ds.y_train, ds.w_train, rel_tr_np, chunk, device,
        )
        idx_m, mask_m = _pack_listnet_tensors(local_grps, device)
        prepacked_batches.append((Xb, yb, wb, relb, pt, nt, pwt, idx_m, mask_m))

    eps_ls = float(np.clip(label_smoothing, 0.0, 0.2))
    noise_s = max(0.0, float(feat_noise_std))
    mod_drop = float(np.clip(modality_dropout, 0.0, 0.5))
    rng_ep = np.random.default_rng(seed + 7)
    best_composite = -1.0; best_state: Optional[Dict[str, torch.Tensor]] = None; best_epoch = 0; stale_epochs = 0

    for ep in range(1, total_epochs + 1):
        model.train()
        for bi in rng_ep.permutation(len(prepacked_batches)):
            Xb, yb, wb, relb, pt, nt, pwt, idx_m, mask_m = prepacked_batches[int(bi)]
            optimizer.zero_grad()
            Xin = _apply_modality_dropout(Xb, mod_drop, ctx_idx_t)
            if noise_s > 0.0:
                Xin = Xin + torch.randn_like(Xin) * noise_s
            logits = model(Xin)
            y_tgt = yb * (1.0 - eps_ls) + 0.5 * eps_ls if eps_ls > 0.0 else yb
            loss_point = (bce_none(logits, y_tgt) * wb).mean()
            if len(pt) > 0:
                diff = logits[pt] - logits[nt]
                p_tgt = torch.full_like(diff, 1.0 - 0.5 * eps_ls) if eps_ls > 0.0 else torch.ones_like(diff)
                loss_pair = (bce_pair_none(diff, p_tgt) * pwt).mean()
                loss_list = _listnet_padded_loss(logits, relb, idx_m, mask_m, temp=1.0)
                loss = 0.50 * loss_pair + 0.30 * loss_list + 0.20 * loss_point
            else:
                loss = loss_point
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_scores = model(X_va).detach().cpu().numpy()
            sp_scores = model(X_sp_va).detach().cpu().numpy() if X_sp_va is not None else None
        val_m = evaluate_ranking_metrics(va_scores, ds.y_val, ds.groups_val)
        sp_m = evaluate_ranking_metrics(sp_scores, ds.sp_y_val, ds.sp_groups_val) if (sp_scores is not None and ds.sp_y_val is not None) else None
        if sp_m is not None:
            composite = 0.60 * sp_m["ndcg3"] + 0.40 * val_m["ndcg3"]
        else:
            composite = 0.60 * val_m["ndcg3"] + 0.25 * val_m["top1_hit"] + 0.15 * val_m["trap_avoid_rate"]
        if composite > best_composite + 1e-6:
            best_composite = composite; best_epoch = ep; stale_epochs = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale_epochs += 1
        if ep == 1 or ep % 10 == 0 or ep == total_epochs:
            sp_str = f" sp_ndcg3={sp_m['ndcg3']:.4f} sp_top1={sp_m['top1_hit']:.4f}" if sp_m else ""
            logger.info("[Ep %3d/%d] g_ndcg3=%.4f g_top1=%.4f%s comp=%.4f (best=%d)",
                        ep, total_epochs, val_m["ndcg3"], val_m["top1_hit"], sp_str, composite, best_epoch)
        if int(patience) > 0 and ep >= max(15, warmup_epochs + int(patience)) and stale_epochs >= int(patience):
            logger.info("早停触发于 Epoch %d（best_ep=%d, best_comp=%.4f）", ep, best_epoch, best_composite)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.to("cpu").eval()
    with torch.no_grad():
        tr_scores = model(torch.from_numpy(ds.X_train)).numpy()
        va_scores_cpu = model(torch.from_numpy(ds.X_val)).numpy()
        sp_scores_cpu = model(torch.from_numpy(ds.sp_X_val)).numpy() if has_sp_val and ds.sp_X_val is not None else None
    train_metrics = evaluate_ranking_metrics(tr_scores, ds.y_train, ds.groups_train)
    val_metrics = evaluate_ranking_metrics(va_scores_cpu, ds.y_val, ds.groups_val)
    sp_val_metrics = evaluate_ranking_metrics(sp_scores_cpu, ds.sp_y_val, ds.sp_groups_val) if (sp_scores_cpu is not None and ds.sp_y_val is not None) else None

    out_onnx = Path(model_out_path); out_meta = Path(meta_out_path)
    out_onnx.parent.mkdir(parents=True, exist_ok=True); out_meta.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.zeros((5, in_dim), dtype=torch.float32)
    export_kwargs: Dict[str, Any] = {
        "input_names": ["features"], "output_names": ["scores"],
        "dynamic_axes": {"features": {0: "batch"}, "scores": {0: "batch"}}, "opset_version": 17,
    }
    try:
        torch.onnx.export(model, dummy_input, str(out_onnx), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_input, str(out_onnx), **export_kwargs)

    import onnxruntime as ort
    sess_opts = ort.SessionOptions(); sess_opts.intra_op_num_threads = 1; sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    probe_x = ds.X_val[: min(32, len(ds.X_val))].astype(np.float32)
    ort_out = sess.run(["scores"], {"features": probe_x})[0]
    max_abs_diff = float(np.max(np.abs(ort_out - va_scores_cpu[: len(probe_x)]))) if len(probe_x) > 0 else 0.0
    # 单条 vs 批量一致性 + 极端输入无 NaN/Inf 校验
    single_diffs = [float(abs(sess.run(["scores"], {"features": probe_x[i:i+1]})[0][0] - ort_out[i])) for i in range(min(8, len(probe_x)))]
    single_vs_batch_diff = max(single_diffs) if single_diffs else 0.0
    extreme_x = np.array([np.zeros(in_dim), np.ones(in_dim) * 10.0, np.ones(in_dim) * -10.0], dtype=np.float32)
    extreme_out = sess.run(["scores"], {"features": extreme_x})[0]
    extreme_finite = bool(np.all(np.isfinite(extreme_out)))

    bench_x = np.zeros((10, in_dim), dtype=np.float32)
    for _ in range(5):
        sess.run(["scores"], {"features": bench_x})
    tb = time.perf_counter()
    for _ in range(50):
        sess.run(["scores"], {"features": bench_x})
    cpu_latency_ms = round((time.perf_counter() - tb) * 1000.0 / 50.0, 3)

    meta: Dict[str, Any] = {
        "schema_version": "2.0",
        "model_type": "LineupRankerNet_WideDeep_SwiGLU_ResMLP" if arch == "gated_wide_deep" else "LineupRankerNet_PreLN_ResMLP",
        "arch": arch, "expand_ratio": int(expand_ratio),
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "feature_names": list(FEATURE_NAMES), "feature_dim": int(in_dim),
        "hidden_dim": int(hidden_dim), "num_blocks": int(num_blocks), "dropout": float(dropout),
        "modality_dropout": float(mod_drop), "feat_noise_std": float(noise_s),
        "samples_per_stage": int(samples_per_stage), "negatives_per_group": int(negatives_per_group),
        "param_count": param_count, "onnx_size_bytes": int(out_onnx.stat().st_size),
        "cpu_latency_ms_b10": cpu_latency_ms, "device_used": str(device),
        "epochs": int(total_epochs), "best_epoch": int(best_epoch),
        "best_composite_ndcg3": round(float(best_composite), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "data_source": data_source_label or "guides+scout_v2",
        "ssot_priors_v2_used": True,
        "distilled_knowledge_used": bool(knowledge_payload is not None),
        "self_play_pairs_used": bool(has_sp_val),
        "pass_groups_used": bool(pass_groups_path is not None),
        "train_guides": len(ds.train_guide_ids), "val_guides": len(ds.val_guide_ids),
        "train_samples": int(len(ds.X_train)), "val_samples": int(len(ds.X_val)),
        "train_groups": len(ds.groups_train), "val_groups": len(ds.groups_val),
        "train_metrics": train_metrics, "val_metrics": val_metrics,
        "onnx_max_abs_diff": round(max_abs_diff, 7),
        "single_vs_batch_diff": round(single_vs_batch_diff, 7),
        "extreme_input_finite": extreme_finite,
    }
    if sp_val_metrics is not None:
        meta["self_play_val_groups"] = len(ds.sp_groups_val)
        meta["self_play_val_metrics"] = sp_val_metrics
    out_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"model_path": str(out_onnx), "meta_path": str(out_meta), **meta}


def _export_and_verify_onnx(
    model: LineupRankerNet,
    *,
    out_onnx: Path,
    probe_x: np.ndarray,
    ref_scores: np.ndarray,
    probe_macro: Optional[np.ndarray] = None,
    ref_econ_logits: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Export single-head (v2.0) or multi-head (v2.1) ONNX and verify ORT parity, stability, and latency."""
    import onnxruntime as ort

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    in_dim = int(model.in_dim)
    macro_dim = int(model.macro_dim)
    is_multi = macro_dim > 0

    if is_multi:
        wrapper = _MultiHeadOnnxWrapper(model).eval()
        dummy_inputs: Any = (
            torch.zeros((5, in_dim), dtype=torch.float32),
            torch.zeros((1, macro_dim), dtype=torch.float32),
        )
        export_kwargs: Dict[str, Any] = {
            "input_names": ["features", "macro_features"],
            "output_names": ["scores", "economy_logits"],
            "dynamic_axes": {
                "features": {0: "batch"},
                "macro_features": {0: "macro_batch"},
                "scores": {0: "batch"},
                "economy_logits": {0: "macro_batch"},
            },
            "opset_version": 17,
        }
        try:
            torch.onnx.export(wrapper, dummy_inputs, str(out_onnx), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(wrapper, dummy_inputs, str(out_onnx), **export_kwargs)
    else:
        dummy_input = torch.zeros((5, in_dim), dtype=torch.float32)
        export_kwargs = {
            "input_names": ["features"],
            "output_names": ["scores"],
            "dynamic_axes": {"features": {0: "batch"}, "scores": {0: "batch"}},
            "opset_version": 17,
        }
        try:
            torch.onnx.export(model, dummy_input, str(out_onnx), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(model, dummy_input, str(out_onnx), **export_kwargs)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    def _run_scores(arr: np.ndarray) -> np.ndarray:
        feeds: Dict[str, np.ndarray] = {"features": arr.astype(np.float32, copy=False)}
        if is_multi:
            feeds["macro_features"] = np.zeros((1, macro_dim), dtype=np.float32)
        return sess.run(["scores"], feeds)[0]

    ort_out = _run_scores(probe_x)
    max_abs_diff = float(np.max(np.abs(ort_out - ref_scores[: len(probe_x)]))) if len(probe_x) > 0 else 0.0
    single_diffs = [float(abs(_run_scores(probe_x[i:i + 1])[0] - ort_out[i])) for i in range(min(8, len(probe_x)))]
    single_vs_batch_diff = max(single_diffs) if single_diffs else 0.0
    extreme_x = np.array([np.zeros(in_dim), np.ones(in_dim) * 10.0, np.ones(in_dim) * -10.0], dtype=np.float32)
    extreme_finite = bool(np.all(np.isfinite(_run_scores(extreme_x))))

    econ_max_diff = 0.0
    econ_extreme_finite = True
    if is_multi:
        pm = probe_macro if (probe_macro is not None and len(probe_macro) > 0) else np.zeros((4, macro_dim), dtype=np.float32)
        ort_econ = sess.run(["economy_logits"], {"features": np.zeros((1, in_dim), dtype=np.float32), "macro_features": pm.astype(np.float32)})[0]
        if ref_econ_logits is not None and len(pm) > 0:
            econ_max_diff = float(np.max(np.abs(ort_econ - ref_econ_logits[: len(pm)])))
        ext_m = np.array([np.zeros(macro_dim), np.ones(macro_dim) * 10.0, np.ones(macro_dim) * -10.0], dtype=np.float32)
        ext_m_out = sess.run(["economy_logits"], {"features": np.zeros((1, in_dim), dtype=np.float32), "macro_features": ext_m})[0]
        econ_extreme_finite = bool(np.all(np.isfinite(ext_m_out)))

    bench_x = np.zeros((10, in_dim), dtype=np.float32)
    bench_feeds: Dict[str, np.ndarray] = {"features": bench_x}
    bench_outs = ["scores"]
    if is_multi:
        bench_feeds["macro_features"] = np.zeros((1, macro_dim), dtype=np.float32)
        bench_outs = ["scores", "economy_logits"]
    for _ in range(5):
        sess.run(bench_outs, bench_feeds)
    tb = time.perf_counter()
    for _ in range(50):
        sess.run(bench_outs, bench_feeds)
    cpu_latency_ms = round((time.perf_counter() - tb) * 1000.0 / 50.0, 3)

    return {
        "onnx_size_bytes": int(out_onnx.stat().st_size),
        "cpu_latency_ms_b10": cpu_latency_ms,
        "onnx_max_abs_diff": round(max_abs_diff, 7),
        "single_vs_batch_diff": round(single_vs_batch_diff, 7),
        "extreme_input_finite": bool(extreme_finite and econ_extreme_finite),
        "economy_onnx_max_abs_diff": round(econ_max_diff, 7),
    }


def train_and_export_v21_from_card_onnx(
    *,
    init_card_onnx_path: Path,
    economy_dataset_path: Path,
    model_out_path: Path = DEFAULT_MODEL_OUT_PATH,
    meta_out_path: Path = DEFAULT_META_OUT_PATH,
    init_meta_path: Optional[Path] = None,
    economy_epochs: int = 60,
    economy_lr: float = 1.5e-3,
    macro_hidden_dim: int = 128,
    macro_num_blocks: int = 2,
    dropout: float = 0.20,
    patience: int = 12,
    seed: int = 42,
) -> Dict[str, Any]:
    """Upgrade an existing v2.0 card-ranker ONNX to a unified v2.1 multi-head ONNX (bit-exact card parity)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    base_meta_p = Path(init_meta_path) if init_meta_path is not None else init_card_onnx_path.with_suffix(".meta.json")
    base_meta: Dict[str, Any] = json.loads(base_meta_p.read_text(encoding="utf-8")) if base_meta_p.is_file() else {}
    in_dim = int(base_meta.get("feature_dim", len(FEATURE_NAMES)))
    hidden_dim = int(base_meta.get("hidden_dim", 192))
    num_blocks = int(base_meta.get("num_blocks", 2))
    expand_ratio = int(base_meta.get("expand_ratio", 2))
    arch = str(base_meta.get("arch", "gated_wide_deep"))

    econ_npz = np.load(str(economy_dataset_path), allow_pickle=False)
    econ_data = {k: econ_npz[k] for k in econ_npz.files}
    X_tr = np.asarray(econ_data["X_train"], dtype=np.float32)
    macro_dim = int(X_tr.shape[1])
    if macro_dim != len(ECONOMY_FEATURE_NAMES):
        raise ValueError(f"economy feature dim mismatch: got {macro_dim}, expected {len(ECONOMY_FEATURE_NAMES)}")
    macro_mean = X_tr.mean(axis=0).astype(np.float32)
    macro_std = np.where(X_tr.std(axis=0).astype(np.float32) < 1e-5, 1.0, X_tr.std(axis=0).astype(np.float32))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LineupRankerNet(
        in_dim=in_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, dropout=float(dropout),
        arch=arch, expand_ratio=expand_ratio,
        macro_dim=macro_dim, economy_actions=len(ECONOMY_ACTIONS),
        macro_hidden_dim=int(macro_hidden_dim), macro_num_blocks=int(macro_num_blocks),
        macro_mean=macro_mean, macro_std=macro_std,
    )
    loaded_tensors = load_card_weights_from_onnx(model, init_card_onnx_path)
    logger.info("Loaded %d card-ranker tensors verbatim from %s", loaded_tensors, init_card_onnx_path.name)

    # Verify card branch matches the original ONNX before training economy branch
    import onnxruntime as ort
    orig_sess = ort.InferenceSession(str(init_card_onnx_path), providers=["CPUExecutionProvider"])
    rng_p = np.random.default_rng(seed)
    probe_x = rng_p.normal(0.0, 1.0, size=(32, in_dim)).astype(np.float32)
    orig_feeds: Dict[str, np.ndarray] = {"features": probe_x}
    if len(orig_sess.get_inputs()) >= 2:
        orig_feeds[orig_sess.get_inputs()[1].name] = np.zeros((1, macro_dim), dtype=np.float32)
    orig_scores = orig_sess.run(["scores"], orig_feeds)[0]

    model.eval()
    with torch.no_grad():
        init_scores = model.forward_card(torch.from_numpy(probe_x)).numpy()
    card_init_diff = float(np.max(np.abs(init_scores - orig_scores)))
    if card_init_diff > 1e-4:
        raise RuntimeError(f"Card weight transfer parity mismatch: max_abs_diff={card_init_diff}")

    # Freeze card branch and train economy branch
    for name, p in model.named_parameters():
        if not name.startswith(("macro_", "economy_")):
            p.requires_grad_(False)
    model = model.to(device)
    econ_report = train_economy_branch(
        model, econ_data, device=device, epochs=economy_epochs, lr=economy_lr, patience=patience, seed=seed,
    )

    model = model.to("cpu").eval()
    X_va_econ = np.asarray(econ_data["X_val"], dtype=np.float32)
    probe_macro = X_va_econ[: min(64, len(X_va_econ))]
    with torch.no_grad():
        ref_scores = model.forward_card(torch.from_numpy(probe_x)).numpy()
        ref_econ = model.forward_economy(torch.from_numpy(probe_macro)).numpy()

    out_onnx = Path(model_out_path)
    out_meta = Path(meta_out_path)
    verify = _export_and_verify_onnx(
        model, out_onnx=out_onnx, probe_x=probe_x, ref_scores=ref_scores,
        probe_macro=probe_macro, ref_econ_logits=ref_econ,
    )

    param_count = int(sum(p.numel() for p in model.parameters()))
    meta: Dict[str, Any] = dict(base_meta)
    meta.update({
        "schema_version": "2.2",
        "model_type": "LineupRankerNet_v22_MultiHead_SwiGLU_ResMLP",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "feature_names": list(FEATURE_NAMES),
        "feature_dim": int(in_dim),
        "macro_feature_names": list(ECONOMY_FEATURE_NAMES),
        "macro_feature_dim": int(macro_dim),
        "economy_actions": list(ECONOMY_ACTIONS),
        "macro_hidden_dim": int(macro_hidden_dim),
        "macro_num_blocks": int(macro_num_blocks),
        "supports_economy_head": True,
        "param_count": param_count,
        "onnx_size_bytes": verify["onnx_size_bytes"],
        "cpu_latency_ms_b10": verify["cpu_latency_ms_b10"],
        "device_used": str(device),
        "onnx_max_abs_diff": verify["onnx_max_abs_diff"],
        "single_vs_batch_diff": verify["single_vs_batch_diff"],
        "extreme_input_finite": verify["extreme_input_finite"],
        "economy_onnx_max_abs_diff": verify["economy_onnx_max_abs_diff"],
        "card_transfer_max_abs_diff": round(card_init_diff, 7),
        "economy_train_samples": int(len(X_tr)),
        "economy_val_samples": int(len(X_va_econ)),
        "economy_best_epoch": int(econ_report["best_epoch"]),
        "economy_train_metrics": econ_report["train_metrics"],
        "economy_val_metrics": econ_report["val_metrics"],
        "economy_elapsed_sec": round(time.perf_counter() - t0, 2),
    })
    out_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"model_path": str(out_onnx), "meta_path": str(out_meta), **meta}


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")
    p = argparse.ArgumentParser(description="Train Currency Wars Lineup Ranker (v2.0 / v2.1 Multi-Head) and export ONNX")
    p.add_argument("--data", type=str, default=str(DEFAULT_DISTILLED_LINEUPS_PATH))
    p.add_argument("--knowledge", type=str, default=str(DEFAULT_DISTILLED_KNOWLEDGE_PATH))
    p.add_argument("--self-play-pairs", type=str, nargs="*", default=[str(DEFAULT_SELF_PLAY_PAIRS_PATH)])
    p.add_argument("--pass-groups", type=str, default="")
    p.add_argument("--self-play-pair-weight", type=float, default=1.15)
    p.add_argument("--economy-dataset", type=str, default="")
    p.add_argument("--init-card-onnx", type=str, default="")
    p.add_argument("--economy-epochs", type=int, default=60)
    p.add_argument("--economy-lr", type=float, default=1.5e-3)
    p.add_argument("--macro-hidden-dim", type=int, default=128)
    p.add_argument("--macro-num-blocks", type=int, default=2)
    p.add_argument("--model-out", type=str, default=str(DEFAULT_MODEL_OUT_PATH))
    p.add_argument("--meta-out", type=str, default=str(DEFAULT_META_OUT_PATH))
    p.add_argument("--arch", type=str, default="gated_wide_deep", choices=["resmlp", "gated_wide_deep"])
    p.add_argument("--expand-ratio", type=int, default=2)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--num-blocks", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--weight-decay", type=float, default=2e-2)
    p.add_argument("--samples-per-stage", type=int, default=10)
    p.add_argument("--negatives-per-group", type=int, default=6)
    p.add_argument("--batch-groups", type=int, default=128)
    p.add_argument("--feat-noise-std", type=float, default=0.01)
    p.add_argument("--modality-dropout", type=float, default=0.18)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    if str(args.init_card_onnx or "").strip() and str(args.economy_dataset or "").strip():
        report = train_and_export_v21_from_card_onnx(
            init_card_onnx_path=Path(args.init_card_onnx),
            economy_dataset_path=Path(args.economy_dataset),
            model_out_path=Path(args.model_out),
            meta_out_path=Path(args.meta_out),
            economy_epochs=args.economy_epochs,
            economy_lr=args.economy_lr,
            macro_hidden_dim=args.macro_hidden_dim,
            macro_num_blocks=args.macro_num_blocks,
            dropout=min(0.25, args.dropout),
            patience=args.patience,
            seed=args.seed,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    guides = load_lineup_records_jsonl(Path(args.data))
    if not guides:
        print(f"ERROR: no valid guide records found in {args.data}")
        return 1
    k_path = Path(args.knowledge) if str(args.knowledge or "").strip() else None
    sp_paths = [Path(s) for s in (args.self_play_pairs or []) if str(s).strip()]
    pg_path = Path(args.pass_groups) if str(args.pass_groups or "").strip() else None
    report = train_and_export_lineup_model(
        guides, model_out_path=Path(args.model_out), meta_out_path=Path(args.meta_out),
        epochs=args.epochs, lr=args.lr, hidden_dim=args.hidden_dim, num_blocks=args.num_blocks,
        dropout=args.dropout, weight_decay=args.weight_decay, samples_per_stage=args.samples_per_stage,
        negatives_per_group=args.negatives_per_group, seed=args.seed, arch=args.arch,
        expand_ratio=args.expand_ratio, knowledge_path=k_path, self_play_pairs_path=sp_paths or None,
        pass_groups_path=pg_path, self_play_pair_weight=args.self_play_pair_weight,
        batch_groups=args.batch_groups, feat_noise_std=args.feat_noise_std,
        modality_dropout=args.modality_dropout, label_smoothing=args.label_smoothing,
        patience=args.patience, data_source_label=Path(args.data).name,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
