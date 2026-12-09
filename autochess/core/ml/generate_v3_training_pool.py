# -*- coding: utf-8 -*-
"""core/ml/generate_v3_training_pool.py - 高吞吐、多档位、100% 掩码合法的 3.0 统一策略扩充训练样本池生成器。

生成两类高信号数据并保存为紧凑的 .npz 张量池（供 train/iterative_awr 直接高速加载）：
1. Cleared-Only 多档位专家通关轨迹（覆盖 standard / A5 / A7 / A8_18 / A8_20 / A8_30 / A8_35 / A8_45 / A8_50 × 三档账号配置，严格过滤仅保留通关局）；
2. On-Policy ONNX DAgger 纠偏样本（在当前最优 ONNX 策略访问的真实状态分布上记录专家纠偏与负样本对比）。

所有训练种子严格位于 100000+ 区间，与 101..474 独立评测集完全隔离。
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from core.decision.unified_v3_guard import OFF_MACRO, decode_unified_action
from core.ml.iterative_awr_v3 import (
    _PLANE_NONLINEAR_PENALTY,
    _difficulty_weight,
    _oracle_action_for_env,
    make_two_layer_ui_augmented_mask,
)
from core.ml.unified_policy_v3 import (
    UnifiedPolicyV3OnnxRunner,
    encode_observation_to_v3_tensors,
)
from cw_sim.data_loader import load_sim_data
from cw_sim.environment import SimConfig, StandaloneCurrencyWarEnv


def _worker_collect_chunk(args: Tuple[List[Tuple[str, int, str, str]], str, float]) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Worker process: collects oracle (cleared-only) and/or ONNX-DAgger episodes."""
    tasks, onnx_path_str, policy_prob = args
    bundle = load_sim_data()
    runner = UnifiedPolicyV3OnnxRunner(Path(onnx_path_str)) if onnx_path_str else None
    rng = np.random.default_rng(tasks[0][1] if tasks else 100000)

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

    meta_counts: Dict[str, int] = {}
    meta_clears: Dict[str, int] = {}
    meta_kept_eps = 0
    meta_dropped_eps = 0
    meta_pool_ok = True
    action_type_hist: Dict[str, int] = {}
    disagreements = 0

    for mode, sd, diff, prof in tasks:
        realism_mode = "realistic" if (sd % 4 == 0) else "ideal"
        env = StandaloneCurrencyWarEnv(
            SimConfig(difficulty=diff, seed=sd, realism=realism_mode, account_profile={"preset": prof}),
            bundle=bundle,
        )
        obs = env.start_episode(seed=sd)
        ep_records: List[Dict[str, Any]] = []
        same_r = 0
        last_r = env.round_index

        for _ in range(700):
            if env.done:
                break
            feed = encode_observation_to_v3_tensors(obs)
            mask_list = feed["action_mask"][0].tolist()
            oracle_idx = _oracle_action_for_env(env, obs, mask_list)
            if mask_list[oracle_idx] < 0.5:
                # Strict mask-legality fallback
                legal = [i for i, v in enumerate(mask_list) if v > 0.5]
                oracle_idx = legal[0] if legal else (OFF_MACRO + 4)

            pol_idx = oracle_idx
            if mode == "dagger" and runner is not None:
                probs, _, _ = runner.predict(feed)
                pol_idx = int(np.argmax(probs[0]))

            if env.round_index == last_r:
                same_r += 1
            else:
                last_r = env.round_index
                same_r = 0

            if same_r >= 28 and obs.get("affordance") == "board_prep" and mask_list[OFF_MACRO + 4] > 0.5:
                exec_idx = OFF_MACRO + 4
            elif mode == "dagger" and rng.random() < policy_prob:
                exec_idx = pol_idx
            else:
                exec_idx = oracle_idx

            plane_before = int(obs.get("plane", 1) or 1)
            hp_before = int(env.hp)
            next_obs, _, _, _ = env.step(decode_unified_action(exec_idx))
            hp_delta = float(env.hp - hp_before)

            rej = pol_idx if (mode == "dagger" and pol_idx != oracle_idx and mask_list[pol_idx] > 0.5) else -1
            if rej >= 0:
                disagreements += 1
            ep_records.append({
                "feed": feed,
                "chosen_idx": oracle_idx,
                "rejected_idx": rej,
                "plane": plane_before,
                "hp_delta": hp_delta,
                "disagreed": (rej >= 0),
                "act_type": str(decode_unified_action(oracle_idx).get("type") or "unknown"),
            })
            obs = next_obs

        if int(env.pool_accounting()["delta"]) != 0:
            meta_pool_ok = False
        meta_counts[diff] = meta_counts.get(diff, 0) + 1
        if env.cleared:
            meta_clears[diff] = meta_clears.get(diff, 0) + 1

        # Cleared-only filter for pure expert demonstrations; for DAgger keep cleared episodes + disagreement corrections
        if mode == "expert" and not env.cleared:
            meta_dropped_eps += 1
            continue
        meta_kept_eps += 1

        prog = float(env.round_index) / 23.0
        term_val = (0.4 + 0.6 * (env.hp / 100.0)) if env.cleared else (-1.0 + 1.1 * (prog ** 1.5))
        d_wt = _difficulty_weight(diff)

        for rec in ep_records:
            # On non-cleared DAgger episodes, only keep explicit policy-correction steps so noisy losses don't dilute
            if mode == "dagger" and (not env.cleared) and (not rec["disagreed"]):
                continue
            p_mult = _PLANE_NONLINEAR_PENALTY.get(rec["plane"], 1.0)
            loss_pen = max(0.0, -rec["hp_delta"]) * 0.055 * p_mult
            base_w = (2.4 if env.cleared else 1.5) * d_wt * (0.7 + 0.35 * p_mult)
            if rec["disagreed"]:
                base_w *= 1.45
            adv_w = float(np.clip(base_w + loss_pen, 0.4, 5.5))
            step_val = float(np.clip(term_val - loss_pen * 0.15, -1.0, 1.0))

            f = rec["feed"]
            g_list.append(f["global_feat"][0])
            e_list.append(f["entity_feat"][0])
            p_list.append(f["entity_present"][0])
            h_list.append(f["history_feat"][0])
            m_list.append(f["action_mask"][0])
            act_list.append(int(rec["chosen_idx"]))
            rej_list.append(int(rec["rejected_idx"]))
            wt_list.append(adv_w)
            val_list.append(step_val)
            hp_list.append(float(np.clip(rec["hp_delta"], -40.0, 20.0)))
            at = rec["act_type"]
            action_type_hist[at] = action_type_hist.get(at, 0) + 1

            if (len(act_list) % 2 == 0):
                aug_mask = make_two_layer_ui_augmented_mask(
                    f["action_mask"][0], int(rec["chosen_idx"]), step_parity=len(act_list)
                )
                if aug_mask is not None:
                    aug_rej = int(rec["rejected_idx"])
                    if aug_rej >= 0 and float(aug_mask[aug_rej]) < 0.5:
                        aug_rej = -1
                    g_list.append(f["global_feat"][0])
                    e_list.append(f["entity_feat"][0])
                    p_list.append(f["entity_present"][0])
                    h_list.append(f["history_feat"][0])
                    m_list.append(aug_mask)
                    act_list.append(int(rec["chosen_idx"]))
                    rej_list.append(aug_rej)
                    wt_list.append(float(np.clip(adv_w * 0.85, 0.35, 5.5)))
                    val_list.append(step_val)
                    hp_list.append(float(np.clip(rec["hp_delta"], -40.0, 20.0)))

    if not g_list:
        return {}, {
            "samples": 0, "kept_eps": meta_kept_eps, "dropped_eps": meta_dropped_eps,
            "counts": meta_counts, "clears": meta_clears, "pool_ok": meta_pool_ok,
            "disagreements": disagreements, "action_types": action_type_hist,
        }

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
    return data, {
        "samples": len(act_list),
        "kept_eps": meta_kept_eps,
        "dropped_eps": meta_dropped_eps,
        "counts": meta_counts,
        "clears": meta_clears,
        "pool_ok": meta_pool_ok,
        "disagreements": disagreements,
        "action_types": action_type_hist,
    }


def build_diverse_task_plan(seed_base: int = 100000, *, expert_only: bool = False) -> List[Tuple[str, int, str, str]]:
    """320 diverse episodes across 9 difficulty tiers, 3 account profiles & clean/realistic regimes (disjoint from eval 101..474)."""
    profiles_3 = ("trial_only", "owned_0_1", "owned_2_1")
    profiles_hard = ("trial_only", "trial_only", "owned_0_1", "owned_2_1")  # 50% trial_only focus
    tasks: List[Tuple[str, int, str, str]] = []
    sd = seed_base

    # 1. Expert Cleared-Only Demonstrations (220 episodes; 320 if expert_only)
    expert_spec = [
        ("standard", 24, profiles_3),
        ("A5",       12, profiles_3),
        ("A7",       12, profiles_3),
        ("A8_18",    16, profiles_3),
        ("A8_20",    64, profiles_hard),
        ("A8_30",    20, profiles_hard),
        ("A8_35",    28, profiles_hard),
        ("A8_45",    16, profiles_hard),
        ("A8_50",    28, profiles_hard),
    ]
    for diff, cnt, profs in expert_spec:
        for k in range(cnt):
            tasks.append(("expert", sd, diff, profs[k % len(profs)]))
            sd += 1

    # 2. On-Policy ONNX DAgger Corrections (100 episodes; downgraded to expert when expert_only=True)
    dagger_mode = "expert" if expert_only else "dagger"
    dagger_spec = [
        ("standard", 12, profiles_3),
        ("A8_20",    36, profiles_hard),
        ("A8_35",    24, profiles_hard),
        ("A8_50",    28, profiles_hard),
    ]
    for diff, cnt, profs in dagger_spec:
        for k in range(cnt):
            tasks.append((dagger_mode, sd, diff, profs[k % len(profs)]))
            sd += 1

    return tasks


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate expanded multi-tier training pool for Unified Policy V3.1")
    ap.add_argument("--onnx", type=Path, default=Path("autochess/data/ml/unified_policy_v3.onnx"))
    ap.add_argument("--out-npz", type=Path, default=Path("autochess/data/ml/distill_v3/v3_expanded_pool.npz"))
    ap.add_argument("--out-manifest", type=Path, default=Path("autochess/data/ml/distill_v3/v3_expanded_pool_manifest.json"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--policy-prob", type=float, default=0.82)
    ap.add_argument("--seed-base", type=int, default=100000)
    ap.add_argument("--expert-only", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tasks = build_diverse_task_plan(seed_base=args.seed_base, expert_only=bool(args.expert_only))
    workers = max(1, int(args.workers))
    # Split tasks round-robin across workers for balanced load
    chunks: List[List[Tuple[str, int, str, str]]] = [[] for _ in range(workers)]
    for i, t in enumerate(tasks):
        chunks[i % workers].append(t)

    onnx_str = "" if args.expert_only else (str(args.onnx) if args.onnx.is_file() else "")
    work_args = [(ch, onnx_str, float(args.policy_prob)) for ch in chunks if ch]

    if len(work_args) == 1:
        results = [_worker_collect_chunk(work_args[0])]
    else:
        with ProcessPoolExecutor(max_workers=len(work_args)) as ex:
            results = list(ex.map(_worker_collect_chunk, work_args))

    # Merge arrays & stats
    merged: Dict[str, List[np.ndarray]] = {}
    total_counts: Dict[str, int] = {}
    total_clears: Dict[str, int] = {}
    total_actions: Dict[str, int] = {}
    kept_eps = 0
    dropped_eps = 0
    disagreements = 0
    pool_ok = True

    for data, st in results:
        kept_eps += st["kept_eps"]
        dropped_eps += st["dropped_eps"]
        disagreements += st["disagreements"]
        pool_ok = pool_ok and st["pool_ok"]
        for k, v in st["counts"].items():
            total_counts[k] = total_counts.get(k, 0) + v
        for k, v in st["clears"].items():
            total_clears[k] = total_clears.get(k, 0) + v
        for k, v in st["action_types"].items():
            total_actions[k] = total_actions.get(k, 0) + v
        for k, arr in data.items():
            merged.setdefault(k, []).append(arr)

    final_arrays = {k: np.concatenate(vs, axis=0) for k, vs in merged.items()}
    # Strict 100% mask-legality audit
    chosen = final_arrays["chosen_idx"]
    masks = final_arrays["action_mask"]
    mask_legal_count = int(np.sum(masks[np.arange(len(chosen)), chosen] > 0.5))

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, **final_arrays)

    g_all = final_arrays["global_feat"]
    manifest = {
        "schema_version": "3.1",
        "total_episodes_run": len(tasks),
        "kept_episodes": kept_eps,
        "dropped_non_cleared_expert_episodes": dropped_eps,
        "total_samples": int(len(chosen)),
        "mask_legal_samples": mask_legal_count,
        "mask_legality_rate": round(mask_legal_count / max(1, len(chosen)), 6),
        "all_pool_conserved": pool_ok,
        "pairwise_dagger_corrections": int(np.sum(final_arrays["rejected_idx"] >= 0)),
        "feature_coverage": {
            "tactical_block_0_32_nonzero_ratio": round(float((np.abs(g_all[:, 0:32]).sum(axis=1) > 1e-6).mean()), 4),
            "objective_rule_148_164_nonzero_ratio": round(float((np.abs(g_all[:, 148:164]).sum(axis=1) > 1e-6).mean()), 4),
            "boss_feature_164_172_nonzero_ratio": round(float((np.abs(g_all[:, 164:172]).sum(axis=1) > 1e-6).mean()), 4),
        },
        "difficulty_episode_stats": {
            d: {
                "episodes": total_counts[d],
                "cleared": total_clears.get(d, 0),
                "clear_rate": round(total_clears.get(d, 0) / max(1, total_counts[d]), 4),
            }
            for d in sorted(total_counts)
        },
        "action_type_distribution": dict(sorted(total_actions.items(), key=lambda kv: -kv[1])),
        "npz_path": str(args.out_npz),
        "npz_size_mb": round(args.out_npz.stat().st_size / (1024 * 1024), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    args.out_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
