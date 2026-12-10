# -*- coding: utf-8 -*-
"""core/ml/train_unified_policy_v3.py - 货币战争 3.0 统一序列化策略 AWR + 偏好对比训练与 ONNX 导出管线。"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    DataLoader = TensorDataset = None  # type: ignore[assignment]

from core.decision.unified_v3_guard import UNIFIED_ACTION_DIM, decode_unified_action
from core.ml.unified_policy_v3 import (
    ENTITY_FEAT_DIM,
    GLOBAL_FEAT_DIM,
    HISTORY_FEAT_DIM,
    HISTORY_LEN,
    UnifiedPolicyV3OnnxRunner,
    UnifiedSequentialPolicyV3,
    encode_observation_to_v3_tensors,
    export_unified_policy_v3_onnx,
)


def load_distill_tensors(jsonl_path: Path, *, max_samples: int = 0) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """加载合并蒸馏 JSONL 或 .npz 张量池并预编码为连续 float32/int64 张量字典。"""
    if jsonl_path.suffix.lower() == ".npz":
        npz = np.load(jsonl_path)
        keys = (
            "global_feat", "entity_feat", "entity_present", "history_feat", "action_mask",
            "chosen_idx", "rejected_idx", "adv_weight", "value_target", "hp_delta_target",
        )
        n_all = int(len(npz["chosen_idx"]))
        n_take = min(n_all, max_samples) if max_samples > 0 else n_all
        data = {k: np.asarray(npz[k][:n_take]) for k in keys}
        rej_arr = data["rejected_idx"]
        meta = {
            "count": n_take,
            "source": str(jsonl_path),
            "pairwise_count": int((rej_arr >= 0).sum()),
        }
        return data, meta

    g_list: List[np.ndarray] = []
    e_list: List[np.ndarray] = []
    p_list: List[np.ndarray] = []
    h_list: List[np.ndarray] = []
    m_list: List[np.ndarray] = []
    act_list: List[int] = []
    rej_list: List[int] = []
    wt_list: List[float] = []
    val_list: List[float] = []
    hp_list: List[float] = []
    dom_cnt: Counter[str] = Counter()

    with jsonl_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            obs = rec.get("obs") or {}
            chosen_idx = int(rec.get("chosen_action_idx", -1))
            if not (0 <= chosen_idx < UNIFIED_ACTION_DIM):
                continue
            feed = encode_observation_to_v3_tensors(
                obs,
                objective_rule_vec=rec.get("objective_rule_vec"),
                boss_feature_vec=rec.get("boss_feature_vec"),
            )
            if feed["action_mask"][0, chosen_idx] < 0.5:
                continue
            rej_idx = int(rec.get("rejected_action_idx", -1))
            if not (0 <= rej_idx < UNIFIED_ACTION_DIM) or rej_idx == chosen_idx or feed["action_mask"][0, rej_idx] < 0.5:
                rej_idx = -1

            g_list.append(feed["global_feat"][0])
            e_list.append(feed["entity_feat"][0])
            p_list.append(feed["entity_present"][0])
            h_list.append(feed["history_feat"][0])
            m_list.append(feed["action_mask"][0])
            act_list.append(chosen_idx)
            rej_list.append(rej_idx)
            wt_list.append(float(np.clip(float(rec.get("advantage_weight", 1.0) or 1.0), 0.2, 5.0)))
            val_list.append(float(np.clip(float(rec.get("value_target", 0.0) or 0.0), -1.0, 1.0)))
            hp_list.append(float(np.clip(float(rec.get("hp_delta_target", 0.0) or 0.0), -40.0, 20.0)))
            dom_cnt[str(rec.get("domain") or "unknown")] += 1
            if max_samples > 0 and len(act_list) >= max_samples:
                break

    data = {
        "global_feat": np.stack(g_list, axis=0).astype(np.float32),
        "entity_feat": np.stack(e_list, axis=0).astype(np.float32),
        "entity_present": np.stack(p_list, axis=0).astype(np.float32),
        "history_feat": np.stack(h_list, axis=0).astype(np.float32),
        "action_mask": np.stack(m_list, axis=0).astype(np.float32),
        "chosen_idx": np.asarray(act_list, dtype=np.int64),
        "rejected_idx": np.asarray(rej_list, dtype=np.int64),
        "adv_weight": np.asarray(wt_list, dtype=np.float32),
        "value_target": np.asarray(val_list, dtype=np.float32),
        "hp_delta_target": np.asarray(hp_list, dtype=np.float32),
    }
    meta = {"count": len(act_list), "domains": dict(dom_cnt), "pairwise_count": sum(1 for r in rej_list if r >= 0)}
    return data, meta


def _compute_batch_loss(
    model: UnifiedSequentialPolicyV3,
    batch: Tuple[torch.Tensor, ...],
    *,
    pref_coef: float = 0.35,
    val_coef: float = 0.25,
    hp_coef: float = 0.02,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    g, e, p, h, m, act, rej, wt, val_t, hp_t = batch
    probs, val_p, hp_p = model(g, e, p, h, m)
    log_p = torch.log(probs.clamp_min(1e-7))

    # 1. AWR weighted NLL on chosen action
    chosen_lp = log_p.gather(1, act.unsqueeze(1)).squeeze(1)
    awr_loss = -(wt * chosen_lp).mean()

    # 2. Pairwise preference margin loss: log_p(chosen) - log_p(rejected) > 0
    has_rej = rej >= 0
    if has_rej.any():
        safe_rej = torch.where(has_rej, rej, torch.zeros_like(rej))
        rej_lp = log_p.gather(1, safe_rej.unsqueeze(1)).squeeze(1)
        pref_terms = -F.logsigmoid(chosen_lp - rej_lp)
        pref_loss = (pref_terms * has_rej.float()).sum() / has_rej.float().sum().clamp_min(1.0)
    else:
        pref_loss = torch.zeros((), device=g.device)

    # 3. Auxiliary value & HP delta losses
    val_loss = F.mse_loss(val_p.squeeze(1), val_t)
    hp_loss = F.smooth_l1_loss(hp_p.squeeze(1), hp_t)

    total = awr_loss + pref_coef * pref_loss + val_coef * val_loss + hp_coef * hp_loss
    with torch.no_grad():
        top1 = (probs.argmax(dim=-1) == act).float().mean().item()
        top3 = (probs.topk(min(3, probs.shape[-1]), dim=-1).indices == act.unsqueeze(1)).any(dim=-1).float().mean().item()
    return total, {
        "loss": float(total.item()),
        "awr": float(awr_loss.item()),
        "pref": float(pref_loss.item()),
        "val": float(val_loss.item()),
        "top1": float(top1),
        "top3": float(top3),
    }


def evaluate_cw_sim_rollout(
    onnx_path: Path,
    *,
    seeds: Tuple[int, ...] = tuple(range(101, 113)),
    difficulty: str = "standard",
    account_preset: str = "trial_only",
    max_steps_per_episode: int = 700,
) -> Dict[str, Any]:
    """在 cw_sim 顺序接口上执行多局闭环评测（验证通关率、推进回合、卡池守恒与延迟）。"""
    from cw_sim.data_loader import load_sim_data
    from cw_sim.environment import SimConfig, StandaloneCurrencyWarEnv

    bundle = load_sim_data()
    runner = UnifiedPolicyV3OnnxRunner(onnx_path)
    cleared = 0
    rounds_list: List[int] = []
    hp_list: List[int] = []
    pool_deltas: List[int] = []
    step_ms: List[float] = []

    for sd in seeds:
        env = StandaloneCurrencyWarEnv(SimConfig(difficulty=difficulty, seed=sd, account_profile={"preset": account_preset}), bundle=bundle)
        obs = env.start_episode(seed=sd)
        steps = 0
        same_round_steps = 0
        last_round = env.round_index
        while not env.done and steps < max_steps_per_episode:
            feed = encode_observation_to_v3_tensors(obs)
            t0 = time.perf_counter()
            probs, _, _ = runner.predict(feed)
            step_ms.append((time.perf_counter() - t0) * 1000.0)
            # Guard against infinite prep loops in early pretraining: cap prep actions per round at 18
            if env.round_index == last_round:
                same_round_steps += 1
            else:
                last_round = env.round_index
                same_round_steps = 0
            if same_round_steps >= 28 and obs.get("affordance") == "board_prep" and feed["action_mask"][0, 4] > 0.5:
                act_idx = 4
            else:
                act_idx = int(np.argmax(probs[0]))
            obs, _, _, _ = env.step(decode_unified_action(act_idx))
            steps += 1
        if env.cleared:
            cleared += 1
        rounds_list.append(int(env.round_index))
        hp_list.append(int(env.hp))
        pool_deltas.append(int(env.pool_accounting()["delta"]))

    return {
        "episodes": len(seeds),
        "difficulty": difficulty,
        "account_preset": account_preset,
        "clear_rate": round(cleared / max(1, len(seeds)), 4),
        "avg_rounds": round(float(np.mean(rounds_list)), 2),
        "avg_final_hp": round(float(np.mean(hp_list)), 2),
        "all_pool_conserved": all(d == 0 for d in pool_deltas),
        "avg_step_ms": round(float(np.mean(step_ms)) if step_ms else 0.0, 3),
    }


def train_and_export(
    *,
    data_path: Path,
    onnx_out: Path,
    ckpt_out: Optional[Path] = None,
    init_ckpt: Optional[Path] = None,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    seed: int = 42,
    max_samples: int = 0,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_load0 = time.perf_counter()
    data, meta = load_distill_tensors(data_path, max_samples=max_samples)
    n_total = meta["count"]
    perm = np.random.permutation(n_total)
    n_val = max(1, int(round(n_total * 0.10)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    def _make_ds(indices: np.ndarray) -> TensorDataset:
        return TensorDataset(
            torch.from_numpy(data["global_feat"][indices]),
            torch.from_numpy(data["entity_feat"][indices]),
            torch.from_numpy(data["entity_present"][indices]),
            torch.from_numpy(data["history_feat"][indices]),
            torch.from_numpy(data["action_mask"][indices]),
            torch.from_numpy(data["chosen_idx"][indices]),
            torch.from_numpy(data["rejected_idx"][indices]),
            torch.from_numpy(data["adv_weight"][indices]),
            torch.from_numpy(data["value_target"][indices]),
            torch.from_numpy(data["hp_delta_target"][indices]),
        )

    tr_loader = DataLoader(_make_ds(tr_idx), batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(_make_ds(val_idx), batch_size=batch_size, shuffle=False, drop_last=False)

    model = UnifiedSequentialPolicyV3().to(device)
    if init_ckpt is not None and init_ckpt.exists():
        ck = torch.load(init_ckpt, map_location=device)
        sd = ck.get("state_dict") if isinstance(ck, dict) else ck
        if isinstance(sd, dict):
            model.load_state_dict(sd, strict=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_top1 = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, Any]] = []
    t_train0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_stats: List[Dict[str, float]] = []
        for batch in tr_loader:
            batch = tuple(x.to(device) for x in batch)
            optimizer.zero_grad(set_to_none=True)
            loss, st = _compute_batch_loss(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_stats.append(st)
        scheduler.step()

        model.eval()
        val_stats: List[Dict[str, float]] = []
        with torch.no_grad():
            for batch in val_loader:
                batch = tuple(x.to(device) for x in batch)
                _, st = _compute_batch_loss(model, batch)
                val_stats.append(st)

        ep_rec = {
            "epoch": ep,
            "train_loss": round(float(np.mean([s["loss"] for s in tr_stats])), 4),
            "train_top1": round(float(np.mean([s["top1"] for s in tr_stats])), 4),
            "val_loss": round(float(np.mean([s["loss"] for s in val_stats])), 4),
            "val_top1": round(float(np.mean([s["top1"] for s in val_stats])), 4),
            "val_top3": round(float(np.mean([s["top3"] for s in val_stats])), 4),
        }
        history.append(ep_rec)
        print(
            f"[Epoch {ep:02d}/{epochs}] train_loss={ep_rec['train_loss']:.4f} train_top1={ep_rec['train_top1']:.4f} "
            f"| val_loss={ep_rec['val_loss']:.4f} val_top1={ep_rec['val_top1']:.4f} val_top3={ep_rec['val_top3']:.4f}",
            flush=True,
        )
        if ep_rec["val_top1"] >= best_val_top1:
            best_val_top1 = ep_rec["val_top1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model_cpu = model.to("cpu").eval()

    if ckpt_out is not None:
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model_cpu.state_dict(), "meta": meta, "history": history}, ckpt_out)

    export_unified_policy_v3_onnx(model_cpu, onnx_out)
    runner = UnifiedPolicyV3OnnxRunner(onnx_out)

    # Parity check on first 8 validation samples
    s_idx = val_idx[: min(8, len(val_idx))]
    feed_val = {
        "global_feat": data["global_feat"][s_idx],
        "entity_feat": data["entity_feat"][s_idx],
        "entity_present": data["entity_present"][s_idx],
        "history_feat": data["history_feat"][s_idx],
        "action_mask": data["action_mask"][s_idx],
    }
    with torch.no_grad():
        pt_p, pt_v, pt_hp = model_cpu(
            torch.from_numpy(feed_val["global_feat"]),
            torch.from_numpy(feed_val["entity_feat"]),
            torch.from_numpy(feed_val["entity_present"]),
            torch.from_numpy(feed_val["history_feat"]),
            torch.from_numpy(feed_val["action_mask"]),
        )
    ox_p, ox_v, ox_hp = runner.predict(feed_val)
    max_abs_err = max(
        float(np.max(np.abs(pt_p.numpy() - ox_p))),
        float(np.max(np.abs(pt_v.numpy() - ox_v))),
        float(np.max(np.abs(pt_hp.numpy() - ox_hp))),
    )

    sim_eval = evaluate_cw_sim_rollout(onnx_out)
    return {
        "dataset": meta,
        "device": str(device),
        "params": model_cpu.count_parameters(),
        "load_sec": round(time.perf_counter() - t_load0, 2),
        "train_sec": round(time.perf_counter() - t_train0, 2),
        "best_val_top1": best_val_top1,
        "final_epoch": history[-1] if history else {},
        "onnx_path": str(onnx_out),
        "onnx_size_mb": round(onnx_out.stat().st_size / (1024 * 1024), 2),
        "onnx_max_abs_err": max_abs_err,
        "sim_eval": sim_eval,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Currency Wars 3.0 Unified Sequential Policy")
    parser.add_argument("--data", type=Path, default=Path("autochess/data/ml/distill_v3/unified_v3_distill_merged.jsonl"))
    parser.add_argument("--onnx-out", type=Path, default=Path("autochess/data/ml/unified_policy_v3.onnx"))
    parser.add_argument("--ckpt-out", type=Path, default=Path("autochess/data/ml/unified_policy_v3.pt"))
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()
    summary = train_and_export(
        data_path=args.data,
        onnx_out=args.onnx_out,
        ckpt_out=args.ckpt_out,
        init_ckpt=args.init_ckpt,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        max_samples=args.max_samples,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
