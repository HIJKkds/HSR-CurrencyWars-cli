# -*- coding: utf-8 -*-
"""
core/ml/train_lineup_model.py - 轻量级 PyTorch 阵容排序小模型训练与 ONNX 导出管线

特性：
1. 零新增依赖：直接使用环境内已有 `torch 2.6.0+cu124`、`onnx` 与 `onnxruntime`。
2. 架构极轻量：Standardized Residual-MLP（输入 40 维 -> 128 -> ResBlock(128)×2 -> 64 -> 1，80,641 参数），
   将训练集均值/标准差直接烘焙进 ONNX 计算图，推理端零预处理漂移、单次 CPU 延迟 < 0.5 ms。
3. 联合损失：Pairwise RankNet Loss（优化同一商店内正负样本相对排序）+ 加权 Pointwise BCE（校准打分幅度）。
4. 自动输出离线验证集 Top-1 命中率、Top-3 命中率、NDCG@3、MRR 与陷阱规避率，并执行 ONNX 数值对齐自检。
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.ml.dataset_builder import LineupDatasetBuilder, LineupRankingDataset, RankingGroup
from core.ml.feature_extractor import FEATURE_NAMES
from core.ml.schema import GuideLineupRecord, load_lineup_records_jsonl

logger = logging.getLogger("TrainLineupModel")

DEFAULT_CURATED_OFFICIAL_PATH = PROJECT_ROOT / "data" / "ml" / "official_curated_lineups.jsonl"
DEFAULT_MODEL_OUT_PATH = PROJECT_ROOT / "data" / "ml" / "models" / "lineup_ranker.onnx"
DEFAULT_META_OUT_PATH = PROJECT_ROOT / "data" / "ml" / "models" / "lineup_ranker.meta.json"


class _PreLNResBlock(nn.Module):
    """Pre-LayerNorm Residual MLP 块，提升深层特征交互表达力并保持稳定收敛。"""

    def __init__(self, hidden_dim: int, dropout: float = 0.16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class LineupRankerNet(nn.Module):
    """带内置输入标准化的轻量 Residual-MLP 排序打分网络（支持多块堆叠扩容）。"""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        num_blocks: int = 2,
        dropout: float = 0.18,
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        m_arr = np.zeros((in_dim,), dtype=np.float32) if mean is None else np.asarray(mean, dtype=np.float32)
        s_arr = np.ones((in_dim,), dtype=np.float32) if std is None else np.asarray(std, dtype=np.float32)
        s_arr = np.where(s_arr < 1e-5, 1.0, s_arr)

        self.register_buffer("feat_mean", torch.from_numpy(m_arr))
        self.register_buffer("feat_std", torch.from_numpy(s_arr))

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [_PreLNResBlock(hidden_dim, dropout=dropout) for _ in range(max(1, int(num_blocks)))]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.feat_mean) / self.feat_std
        h = self.input_proj(x_norm)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        return self.head(h).squeeze(-1)


def _build_pairwise_indices(
    groups: Sequence[RankingGroup],
    relevances: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos_list: List[int] = []
    neg_list: List[int] = []
    pair_w_list: List[float] = []
    if relevances is not None and len(relevances) > 0:
        for g in groups:
            idxs = g.row_indices
            n = len(idxs)
            for a in range(n):
                ia = idxs[a]
                ra = float(relevances[ia])
                for b in range(n):
                    if a == b:
                        continue
                    ib = idxs[b]
                    rb = float(relevances[ib])
                    gap = ra - rb
                    if gap >= 0.30:
                        pos_list.append(ia)
                        neg_list.append(ib)
                        # 分层相关性差值作为成对权重：主C > 功能辅助 > 普通终局卡 > 冗余凑羁绊挂件 > 陷阱
                        pair_w_list.append(min(3.0, max(0.5, gap * 0.55)))
    else:
        for g in groups:
            for pi in g.pos_indices:
                for ni in g.neg_indices:
                    pos_list.append(pi)
                    neg_list.append(ni)
                    pair_w_list.append(1.0)
    if not pos_list:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
        )
    return (
        np.array(pos_list, dtype=np.int64),
        np.array(neg_list, dtype=np.int64),
        np.array(pair_w_list, dtype=np.float32),
    )


def evaluate_ranking_metrics(
    scores: np.ndarray,
    y: np.ndarray,
    groups: Sequence[RankingGroup],
) -> Dict[str, float]:
    """计算验证集排序核心指标：Top-1 命中率、Top-3 命中率、NDCG@3、MRR 与陷阱规避率。"""
    if not groups:
        return {"top1_hit": 0.0, "top3_hit": 0.0, "ndcg3": 0.0, "mrr": 0.0, "trap_avoid_rate": 1.0}

    top1_hits = 0.0
    top3_hits = 0.0
    ndcg3_sum = 0.0
    mrr_sum = 0.0
    trap_total = 0
    trap_avoided = 0

    for g in groups:
        idxs = g.row_indices
        if not idxs:
            continue
        g_scores = scores[idxs]
        g_labels = y[idxs]
        order = np.argsort(-g_scores)
        ranked_labels = g_labels[order]

        if ranked_labels[0] >= 0.5:
            top1_hits += 1.0
        if np.any(ranked_labels[:3] >= 0.5):
            top3_hits += 1.0

        # MRR
        pos_positions = np.where(ranked_labels >= 0.5)[0]
        if len(pos_positions) > 0:
            mrr_sum += 1.0 / float(pos_positions[0] + 1)

        # NDCG@3
        dcg = sum(float(ranked_labels[k]) / math.log2(k + 2) for k in range(min(3, len(ranked_labels))))
        ideal_labels = np.sort(g_labels)[::-1]
        idcg = sum(float(ideal_labels[k]) / math.log2(k + 2) for k in range(min(3, len(ideal_labels))))
        ndcg3_sum += (dcg / idcg) if idcg > 0 else 0.0

        # 陷阱规避率：Top-1 推荐绝不命中标注为陷阱羁绊的负样本
        if g.trap_neg_indices:
            trap_total += 1
            top1_global_idx = idxs[int(order[0])]
            if top1_global_idx not in g.trap_neg_indices:
                trap_avoided += 1

    n = float(len(groups))
    return {
        "top1_hit": round(top1_hits / n, 4),
        "top3_hit": round(top3_hits / n, 4),
        "ndcg3": round(ndcg3_sum / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "trap_avoid_rate": round(trap_avoided / float(trap_total), 4) if trap_total > 0 else 1.0,
    }


def train_and_export_lineup_model(
    guides: Sequence[GuideLineupRecord],
    *,
    policy_engine: Optional[Any] = None,
    model_out_path: Path = DEFAULT_MODEL_OUT_PATH,
    meta_out_path: Path = DEFAULT_META_OUT_PATH,
    epochs: int = 45,
    lr: float = 2e-3,
    weight_decay: float = 2e-3,
    dropout: float = 0.18,
    hidden_dim: int = 128,
    num_blocks: int = 2,
    samples_per_stage: int = 8,
    negatives_per_group: int = 6,
    seed: int = 42,
) -> Dict[str, Any]:
    """端到端构造样本、训练 PyTorch 排序小模型、导出 ONNX 并执行 ONNX Runtime 数值对齐校验。"""
    torch.manual_seed(seed)
    np.random.seed(seed)

    builder = LineupDatasetBuilder(
        policy_engine=policy_engine,
        seed=seed,
        samples_per_stage=samples_per_stage,
        negatives_per_group=negatives_per_group,
    )
    ds: LineupRankingDataset = builder.build(guides, val_ratio=0.2)
    in_dim = ds.X_train.shape[1]

    feat_mean = ds.X_train.mean(axis=0).astype(np.float32)
    feat_std = ds.X_train.std(axis=0).astype(np.float32)
    feat_std = np.where(feat_std < 1e-5, 1.0, feat_std)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LineupRankerNet(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        dropout=float(dropout),
        mean=feat_mean,
        std=feat_std,
    ).to(device)

    X_tr = torch.from_numpy(ds.X_train).to(device)
    y_tr = torch.from_numpy(ds.y_train).to(device)
    w_tr = torch.from_numpy(ds.w_train).to(device)
    w_tr = w_tr / (w_tr.mean().clamp_min(1e-6))

    X_va = torch.from_numpy(ds.X_val).to(device)
    pos_idx_np, neg_idx_np, pair_w_np = _build_pairwise_indices(ds.groups_train, relevances=ds.rel_train)
    pos_idx_t = torch.from_numpy(pos_idx_np).to(device)
    neg_idx_t = torch.from_numpy(neg_idx_np).to(device)
    pair_w_t = torch.from_numpy(pair_w_np).to(device)
    if len(pair_w_t) > 0:
        pair_w_t = pair_w_t / pair_w_t.mean().clamp_min(1e-6)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_epochs = max(1, int(epochs))
    warmup_epochs = max(1, min(8, total_epochs // 10))

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(warmup_epochs)
        progress = float(ep_idx - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    bce_none = nn.BCEWithLogitsLoss(reduction="none")
    bce_pair_none = nn.BCEWithLogitsLoss(reduction="none")

    best_ndcg = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_metrics: Dict[str, float] = {}

    for ep in range(1, total_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(X_tr)
        loss_point = (bce_none(logits, y_tr) * w_tr).mean()
        if len(pos_idx_t) > 0:
            diff = logits[pos_idx_t] - logits[neg_idx_t]
            loss_pair = (bce_pair_none(diff, torch.ones_like(diff)) * pair_w_t).mean()
            loss = 0.68 * loss_pair + 0.32 * loss_point
        else:
            loss = loss_point
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_scores = model(X_va).detach().cpu().numpy()
        val_m = evaluate_ranking_metrics(va_scores, ds.y_val, ds.groups_val)
        if val_m["ndcg3"] >= best_ndcg:
            best_ndcg = val_m["ndcg3"]
            best_val_metrics = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.to("cpu").eval()

    # 计算训练集最终指标
    with torch.no_grad():
        tr_scores = model(torch.from_numpy(ds.X_train)).numpy()
        va_scores_cpu = model(torch.from_numpy(ds.X_val)).numpy()
    train_metrics = evaluate_ranking_metrics(tr_scores, ds.y_train, ds.groups_train)
    val_metrics = evaluate_ranking_metrics(va_scores_cpu, ds.y_val, ds.groups_val)

    # 导出 ONNX（动态 batch 维度）
    out_onnx = Path(model_out_path)
    out_meta = Path(meta_out_path)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    out_meta.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.zeros((5, in_dim), dtype=torch.float32)
    export_kwargs: Dict[str, Any] = {
        "input_names": ["features"],
        "output_names": ["scores"],
        "dynamic_axes": {"features": {0: "batch"}, "scores": {0: "batch"}},
        "opset_version": 17,
    }
    try:
        # 优先使用经典稳定 ONNX 导出器（兼容性最佳且单文件无 external data）
        torch.onnx.export(model, dummy_input, str(out_onnx), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_input, str(out_onnx), **export_kwargs)

    # ONNX Runtime 数值对齐自检
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    probe_x = ds.X_val[: min(16, len(ds.X_val))].astype(np.float32)
    ort_out = sess.run(["scores"], {"features": probe_x})[0]
    torch_out = va_scores_cpu[: len(probe_x)]
    max_abs_diff = float(np.max(np.abs(ort_out - torch_out))) if len(probe_x) > 0 else 0.0

    meta = {
        "schema_version": "1.2",
        "model_type": "LineupRankerNet_PreLN_ResMLP",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "feature_names": list(FEATURE_NAMES),
        "feature_dim": int(in_dim),
        "hidden_dim": int(hidden_dim),
        "num_blocks": int(num_blocks),
        "dropout": float(dropout),
        "samples_per_stage": int(samples_per_stage),
        "negatives_per_group": int(negatives_per_group),
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "device_used": str(device),
        "train_guides": len(ds.train_guide_ids),
        "val_guides": len(ds.val_guide_ids),
        "train_samples": int(len(ds.X_train)),
        "val_samples": int(len(ds.X_val)),
        "train_groups": len(ds.groups_train),
        "val_groups": len(ds.groups_val),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "onnx_max_abs_diff": round(max_abs_diff, 7),
    }
    out_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "model_path": str(out_onnx),
        "meta_path": str(out_meta),
        **meta,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")
    p = argparse.ArgumentParser(description="训练货币战争轻量阵容排序模型并导出 ONNX")
    p.add_argument("--data", type=str, default=str(DEFAULT_CURATED_OFFICIAL_PATH), help="结构化官方攻略 JSONL 路径")
    p.add_argument("--model-out", type=str, default=str(DEFAULT_MODEL_OUT_PATH), help="ONNX 输出路径")
    p.add_argument("--meta-out", type=str, default=str(DEFAULT_META_OUT_PATH), help="模型元数据 JSON 路径")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--num-blocks", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.18)
    p.add_argument("--weight-decay", type=float, default=2e-3)
    p.add_argument("--samples-per-stage", type=int, default=10)
    p.add_argument("--negatives-per-group", type=int, default=6)
    args = p.parse_args(argv)

    guides = load_lineup_records_jsonl(Path(args.data))
    if not guides:
        print(f"ERROR: 未在 {args.data} 找到有效攻略记录")
        return 1
    report = train_and_export_lineup_model(
        guides,
        model_out_path=Path(args.model_out),
        meta_out_path=Path(args.meta_out),
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        samples_per_stage=args.samples_per_stage,
        negatives_per_group=args.negatives_per_group,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
