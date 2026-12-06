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
from core.ml.feature_extractor import CONTEXT_DROPOUT_INDICES, FEATURE_NAMES
from core.ml.schema import GuideLineupRecord, load_lineup_records_jsonl

logger = logging.getLogger("TrainLineupModel")
DEFAULT_CURATED_OFFICIAL_PATH = PROJECT_ROOT / "data" / "ml" / "official_curated_lineups.jsonl"
DEFAULT_DISTILLED_LINEUPS_PATH = PROJECT_ROOT / "data" / "ml" / "llm_distilled_lineups.jsonl"
DEFAULT_DISTILLED_KNOWLEDGE_PATH = PROJECT_ROOT / "data" / "ml" / "models" / "llm_distilled_knowledge.json"
DEFAULT_SELF_PLAY_PAIRS_PATH = PROJECT_ROOT / "data" / "ml" / "self_play_ranking_pairs.jsonl"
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
    """带内置输入标准化的 Wide&Deep SwiGLU ResMLP 排序网络。"""

    def __init__(
        self, in_dim: int, hidden_dim: int = 192, num_blocks: int = 3, dropout: float = 0.25,
        mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None,
        *, arch: str = "gated_wide_deep", expand_ratio: int = 2,
    ) -> None:
        super().__init__()
        self.arch = str(arch or "gated_wide_deep").strip().lower()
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.feat_mean) / self.feat_std
        h = self.input_proj(x_norm)
        for blk in self.blocks:
            h = blk(h)
        out = self.head(self.final_norm(h)).squeeze(-1)
        if self.wide_head is not None:
            out = out + self.wide_head(x_norm).squeeze(-1)
        return out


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
    feat_std = np.where(ds.X_train.std(axis=0).astype(np.float32) < 1e-5, 1.0, ds.X_train.std(axis=0).astype(np.float32))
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")
    p = argparse.ArgumentParser(description="训练货币战争 v2.0 阵容排序模型并导出 ONNX")
    p.add_argument("--data", type=str, default=str(DEFAULT_DISTILLED_LINEUPS_PATH))
    p.add_argument("--knowledge", type=str, default=str(DEFAULT_DISTILLED_KNOWLEDGE_PATH))
    p.add_argument("--self-play-pairs", type=str, nargs="*", default=[str(DEFAULT_SELF_PLAY_PAIRS_PATH)])
    p.add_argument("--pass-groups", type=str, default="")
    p.add_argument("--self-play-pair-weight", type=float, default=1.15)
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
    guides = load_lineup_records_jsonl(Path(args.data))
    if not guides:
        print(f"ERROR: 未在 {args.data} 找到有效攻略记录")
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
