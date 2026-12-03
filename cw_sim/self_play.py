# -*- coding: utf-8 -*-
"""
cw_sim/self_play.py - 独立高速蒙特卡洛自博弈、DNA 进化（Train/Val 盲测）与模型自我迭代训练数据导出

三条对外管线：
  1. run_batch / compare_dna        —— 同种子公平 A/B 评测；
  2. evolve_policy_dna              —— 策略 DNA 进化，每代在**独立验证种子集**上盲测打分，
                                       输出 train_fitness / val_fitness 对比以防过拟合；
  3. export_self_play_dataset       —— 逐步轨迹 JSONL（行为克隆 / 价值网络）；
     export_ranking_pairs           —— 同阶段棋盘 Pairwise / Listwise 排序样本 JSONL，
                                       直接供外部 lineup_ranker 重训使用。
"""
from __future__ import annotations

import copy
import json
import os
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cw_sim.agents import DEFAULT_POLICY_DNA, HeuristicSelfPlayAgent, RandomBaselineAgent
from cw_sim.combat_model import DualAxisCombatModel
from cw_sim.data_loader import SimDataBundle, load_sim_data
from cw_sim.environment import StandaloneCurrencyWarEnv
from cw_sim.schemas import SimConfig, SimMatchSummary

# 验证种子与训练种子必须完全隔离：默认偏移 500000，且会主动避让生成训练种子的碰撞
VAL_SEED_OFFSET = 500_000


def aggregate_summaries(summaries: Sequence[SimMatchSummary]) -> Dict[str, Any]:
    n = len(summaries)
    if n == 0:
        return {"episodes": 0}
    cleared = sum(1 for s in summaries if s.cleared)
    sss = sum(1 for s in summaries if s.rank_grade == "SSS")
    grades = Counter(s.rank_grade for s in summaries)
    bonds = Counter(s.main_bond or "未定型" for s in summaries)
    fitness = (
        (cleared / n) * 55.0
        + (sss / n) * 25.0
        + (sum(s.final_hp for s in summaries) / n) * 0.35
        + (sum(s.wins for s in summaries) / n) * 0.6
    )
    out: Dict[str, Any] = {
        "episodes": n,
        "realism": summaries[0].realism,
        "clear_rate": round(cleared / n, 4),
        "sss_rate": round(sss / n, 4),
        "avg_final_hp": round(sum(s.final_hp for s in summaries) / n, 2),
        "avg_final_level": round(sum(s.final_level for s in summaries) / n, 2),
        "avg_wins": round(sum(s.wins for s in summaries) / n, 2),
        "avg_losses": round(sum(s.losses for s in summaries) / n, 2),
        "avg_three_stars": round(sum(len(s.three_star_units) for s in summaries) / n, 2),
        "avg_refreshes": round(sum(s.total_refreshes for s in summaries) / n, 2),
        "avg_exp_buys": round(sum(s.total_exp_buys for s in summaries) / n, 2),
        "fitness_score": round(fitness, 3),
        "grade_distribution": dict(grades),
        "top_main_bonds": dict(bonds.most_common(6)),
    }
    penalty_keys = sorted({k for s in summaries for k in (s.penalty_stats or {})})
    if penalty_keys:
        avg_penalties = {
            k: round(sum(int((s.penalty_stats or {}).get(k, 0)) for s in summaries) / n, 2)
            for k in penalty_keys
        }
        if any(v > 0 for v in avg_penalties.values()):
            out["avg_penalties"] = avg_penalties
    return out


_WORKER_BUNDLE: Optional[SimDataBundle] = None
_WORKER_COMBAT_MODEL: Optional[DualAxisCombatModel] = None


def _run_batch_chunk_worker(payload: Dict[str, Any]) -> List[SimMatchSummary]:
    """多进程批处理子任务：进程内缓存静态数据快照，按确定性种子区间执行对局。"""
    global _WORKER_BUNDLE, _WORKER_COMBAT_MODEL
    if _WORKER_BUNDLE is None:
        _WORKER_BUNDLE = load_sim_data()
        _WORKER_COMBAT_MODEL = DualAxisCombatModel(_WORKER_BUNDLE)
    data = _WORKER_BUNDLE
    cm = _WORKER_COMBAT_MODEL
    agent = (
        RandomBaselineAgent()
        if payload["use_random_baseline"]
        else HeuristicSelfPlayAgent(dna=payload["dna"], learned_model=payload["learned_model"])
    )
    out: List[SimMatchSummary] = []
    for seed in payload["seeds"]:
        cfg = SimConfig(
            difficulty=payload["difficulty"],
            adventure=payload["adventure"],
            affixes=list(payload["affixes"]),
            seed=int(seed),
            record_traces=bool(payload["record_traces"]),
            realism=payload["realism"],
            realism_overrides=dict(payload["realism_overrides"]),
        )
        env = StandaloneCurrencyWarEnv(cfg, bundle=data, combat_model=cm)
        out.append(env.run_episode(agent))
    return out


def run_batch(
    *,
    episodes: int = 50,
    base_seed: int = 42,
    difficulty: str = "A8_20",
    dna: Optional[Dict[str, float]] = None,
    learned_model: Optional[Dict[str, Any]] = None,
    use_random_baseline: bool = False,
    record_traces: bool = False,
    adventure: Optional[str] = None,
    affixes: Optional[List[str]] = None,
    realism: str = "ideal",
    realism_overrides: Optional[Dict[str, Any]] = None,
    workers: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
    bundle: Optional[SimDataBundle] = None,
) -> Dict[str, Any]:
    """高速批量蒙特卡洛仿真（支持多进程并行，结果按种子排序与单进程逐位一致）。"""
    n_eps = max(1, int(episodes))
    seeds = [int(base_seed) + i for i in range(n_eps)]
    t0 = time.perf_counter()
    cpu0 = time.process_time()

    n_workers = max(1, min(int(workers or 1), n_eps, os.cpu_count() or 1))
    use_pool = (executor is not None and n_eps >= 8) or (n_workers > 1 and n_eps >= 16)

    if use_pool:
        split_n = n_workers if executor is None else max(2, min(16, n_eps // 4))
        chunks: List[List[int]] = [[] for _ in range(split_n)]
        for idx, sd in enumerate(seeds):
            chunks[idx % split_n].append(sd)
        payloads = [
            {
                "seeds": ch,
                "difficulty": difficulty,
                "adventure": adventure,
                "affixes": list(affixes or []),
                "record_traces": record_traces,
                "realism": realism,
                "realism_overrides": dict(realism_overrides or {}),
                "dna": dict(dna) if dna else None,
                "learned_model": learned_model,
                "use_random_baseline": use_random_baseline,
            }
            for ch in chunks
            if ch
        ]
        summaries_all: List[SimMatchSummary] = []
        if executor is not None:
            for part in executor.map(_run_batch_chunk_worker, payloads):
                summaries_all.extend(part)
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                for part in pool.map(_run_batch_chunk_worker, payloads):
                    summaries_all.extend(part)
        summaries_all.sort(key=lambda s: s.seed)
        summaries = summaries_all
    else:
        data = bundle or load_sim_data()
        cm = DualAxisCombatModel(data)
        agent = (
            RandomBaselineAgent()
            if use_random_baseline
            else HeuristicSelfPlayAgent(dna=dna, learned_model=learned_model)
        )
        summaries = []
        for sd in seeds:
            cfg = SimConfig(
                difficulty=difficulty,
                adventure=adventure,
                affixes=list(affixes or []),
                seed=sd,
                record_traces=record_traces,
                realism=realism,
                realism_overrides=dict(realism_overrides or {}),
            )
            env = StandaloneCurrencyWarEnv(cfg, bundle=data, combat_model=cm)
            summaries.append(env.run_episode(agent))

    elapsed = time.perf_counter() - t0
    cpu_elapsed = time.process_time() - cpu0
    metrics = aggregate_summaries(summaries)
    metrics["elapsed_sec"] = round(elapsed, 3)
    metrics["cpu_sec"] = round(cpu_elapsed, 3)
    metrics["episodes_per_sec"] = round(len(summaries) / max(1e-6, elapsed), 2)
    # 进程 CPU 时间口径：用于吞吐量回归断言，不受同机并行任务抢占墙钟的影响
    # （单进程 worker 下即真实计算吞吐；多进程时只计父进程，仅作参考）。
    metrics["episodes_per_cpu_sec"] = round(len(summaries) / max(1e-6, cpu_elapsed), 2)
    return {"metrics": metrics, "summaries": summaries}


def compare_dna(
    label_a: str,
    dna_a: Dict[str, float],
    label_b: str,
    dna_b: Dict[str, float],
    *,
    episodes: int = 50,
    base_seed: int = 42,
    difficulty: str = "A8_20",
    realism: str = "ideal",
    bundle: Optional[SimDataBundle] = None,
) -> Dict[str, Any]:
    """配对同种子 A/B 对照实验。"""
    data = bundle or load_sim_data()
    ra = run_batch(episodes=episodes, base_seed=base_seed, difficulty=difficulty, dna=dna_a, realism=realism, bundle=data)
    rb = run_batch(episodes=episodes, base_seed=base_seed, difficulty=difficulty, dna=dna_b, realism=realism, bundle=data)
    ma, mb = ra["metrics"], rb["metrics"]
    return {
        "episodes": episodes,
        "base_seed": base_seed,
        "difficulty": difficulty,
        label_a: ma,
        label_b: mb,
        f"delta({label_b} - {label_a})": {
            "clear_rate_diff": round(mb["clear_rate"] - ma["clear_rate"], 4),
            "sss_rate_diff": round(mb["sss_rate"] - ma["sss_rate"], 4),
            "avg_final_hp_diff": round(mb["avg_final_hp"] - ma["avg_final_hp"], 2),
            "fitness_diff": round(mb["fitness_score"] - ma["fitness_score"], 3),
        },
    }


def _mutate_dna(base_dna: Dict[str, float], rng: random.Random, scale: float = 0.14) -> Dict[str, float]:
    bounds = {
        "buy_threshold": (85.0, 150.0),
        "main_bond_bonus": (15.0, 75.0),
        "secondary_bond_bonus": (5.0, 45.0),
        "carry_role_bonus": (10.0, 55.0),
        "missing_role_bonus": (10.0, 60.0),
        "pair_upgrade_bonus": (15.0, 70.0),
        "high_cost_late_bonus": (5.0, 60.0),
        "partner_binding_bonus": (15.0, 80.0),
        "unrelated_carry_penalty": (25.0, 95.0),
        "triad_compat_bonus": (8.0, 50.0),
        "extra_sustain_penalty": (5.0, 48.0),
        "interest_floor_early": (0.0, 50.0),
        "interest_floor_mid": (10.0, 50.0),
        "panic_hp_threshold": (15.0, 55.0),
        "exp_aggressiveness": (0.20, 0.95),
        "roll_aggressiveness": (0.15, 0.90),
        "modal_refresh_threshold": (45.0, 82.0),
        "encounter_high_risk_hp": (40.0, 90.0),
    }
    child = dict(base_dna)
    # 每代随机扰动 4~6 个基因，稳定收敛
    keys = rng.sample(list(bounds.keys()), k=rng.randint(4, 6))
    for k in keys:
        lo, hi = bounds[k]
        span = hi - lo
        cur = float(child.get(k, (lo + hi) * 0.5))
        mutated = cur + rng.gauss(0.0, span * scale)
        child[k] = round(max(lo, min(hi, mutated)), 3)
    return child


def evolve_policy_dna(
    *,
    generations: int = 4,
    population_size: int = 6,
    episodes_per_eval: int = 30,
    difficulty: str = "A8_20",
    seed: int = 2026,
    val_seed: Optional[int] = None,
    val_episodes: Optional[int] = None,
    initial_dna: Optional[Dict[str, float]] = None,
    realism: str = "ideal",
    bundle: Optional[SimDataBundle] = None,
) -> Dict[str, Any]:
    """策略超参自我进化循环（训练种子选精英 + 独立验证种子盲测，防止训练集过拟合）。

    防过拟合设计：
      * 训练评测：每代在同代配对的训练种子块 base_seed = seed + gen*1000 上打分选优；
      * 盲测评测：每代选出最优 DNA 后，立刻在**完全未见过的验证种子集** val_seed 上重跑，
        同时把上届精英也在同一验证集上跑一遍（同种子公平对照）；
      * 输出 train_fitness / val_fitness / overfit_gap，用于判断"涨分"是真实泛化还是刷种子。
    """
    data = bundle or load_sim_data()
    rng = random.Random(seed)
    best_dna = dict(DEFAULT_POLICY_DNA)
    if initial_dna:
        best_dna.update(initial_dna)

    gens = max(1, int(generations))
    val_base = int(val_seed) if val_seed is not None else int(seed) + VAL_SEED_OFFSET
    train_seed_blocks = {int(seed) + g * 1000 for g in range(1, gens + 2)}
    while val_base in train_seed_blocks:
        val_base += 1
    n_val = max(4, int(val_episodes) if val_episodes else max(6, int(episodes_per_eval) // 2))

    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    last_val_metrics: Dict[str, Any] = {}

    for gen in range(1, gens + 1):
        gen_seed = int(seed) + gen * 1000
        elite_dna = dict(best_dna)
        candidates = [best_dna] + [_mutate_dna(best_dna, rng) for _ in range(max(1, population_size - 1))]
        scored: List[Tuple[float, Dict[str, Any], Dict[str, float]]] = []
        for cand_dna in candidates:
            res = run_batch(
                episodes=episodes_per_eval,
                base_seed=gen_seed,
                difficulty=difficulty,
                dna=cand_dna,
                realism=realism,
                bundle=data,
            )
            m = res["metrics"]
            scored.append((float(m["fitness_score"]), m, cand_dna))

        scored.sort(key=lambda x: x[0], reverse=True)
        # candidates[0] 是本代上届精英（同 gen_seed 基准）
        baseline_fit = next(fit for fit, _, d in scored if d is best_dna)
        top_fit, top_metrics, new_best = scored[0]

        # --- 独立验证种子盲测（未参与选优，纯泛化探测） ---
        val_best = run_batch(
            episodes=n_val,
            base_seed=val_base,
            difficulty=difficulty,
            dna=new_best,
            realism=realism,
            bundle=data,
        )["metrics"]
        val_elite = run_batch(
            episodes=n_val,
            base_seed=val_base,
            difficulty=difficulty,
            dna=elite_dna,
            realism=realism,
            bundle=data,
        )["metrics"]
        last_val_metrics = val_best
        best_dna = new_best

        history.append({
            "generation": gen,
            "train_base_seed": gen_seed,
            "val_base_seed": val_base,
            "val_episodes": n_val,
            "baseline_fitness": baseline_fit,
            "best_fitness": top_fit,
            "train_fitness": top_fit,
            "val_fitness": val_best["fitness_score"],
            "baseline_val_fitness": val_elite["fitness_score"],
            "gain_vs_baseline": round(top_fit - baseline_fit, 3),
            "val_gain_vs_elite": round(val_best["fitness_score"] - val_elite["fitness_score"], 3),
            "overfit_gap": round(top_fit - val_best["fitness_score"], 3),
            "clear_rate": top_metrics["clear_rate"],
            "sss_rate": top_metrics["sss_rate"],
            "avg_final_hp": top_metrics["avg_final_hp"],
            "avg_three_stars": top_metrics["avg_three_stars"],
            "val_clear_rate": val_best["clear_rate"],
            "val_sss_rate": val_best["sss_rate"],
            "val_avg_final_hp": val_best["avg_final_hp"],
        })

    gaps = [float(h["overfit_gap"]) for h in history]
    mean_gap = round(sum(gaps) / max(1, len(gaps)), 3)
    return {
        "difficulty": difficulty,
        "generations": gens,
        "population_size": population_size,
        "episodes_per_eval": episodes_per_eval,
        "val_episodes": n_val,
        "val_seed": val_base,
        "seed": seed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "best_dna": best_dna,
        "best_val_metrics": last_val_metrics,
        "mean_train_val_gap": mean_gap,
        "overfit_warning": bool(mean_gap > 8.0),
        "history": history,
    }


def export_self_play_dataset(
    out_path: Path,
    *,
    episodes: int = 50,
    base_seed: int = 1000,
    difficulty: str = "A8_20",
    dna: Optional[Dict[str, float]] = None,
    min_hp_filter: int = 0,
    realism: str = "ideal",
    bundle: Optional[SimDataBundle] = None,
) -> Dict[str, Any]:
    """运行自博弈并导出标准化 JSONL 训练轨迹，供 lineup_ranker / 离线策略蒸馏迭代使用。"""
    res = run_batch(
        episodes=episodes,
        base_seed=base_seed,
        difficulty=difficulty,
        dna=dna,
        record_traces=True,
        realism=realism,
        bundle=bundle,
    )
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    rows_written = 0
    kept_episodes = 0
    with out_p.open("w", encoding="utf-8") as f:
        for s in res["summaries"]:
            if s.final_hp < min_hp_filter:
                continue
            kept_episodes += 1
            reward = (1.0 if s.cleared else -0.5) + (s.final_hp / 100.0)
            for tr in s.traces:
                rec = {
                    "seed": s.seed,
                    "difficulty": s.difficulty,
                    "stage_id": tr.stage_id,
                    "plane": tr.plane,
                    "level": tr.level,
                    "gold": tr.gold_end,
                    "hp": tr.hp_after,
                    "win_streak": tr.win_streak_after,
                    "field_units": tr.field_units,
                    "bench_units": tr.bench_units,
                    "active_bonds": tr.active_bonds,
                    "actions_taken": tr.actions_taken,
                    "modal_events": tr.modal_events,
                    "round_won": tr.combat.won if tr.combat else None,
                    "clear_time_ratio": tr.combat.clear_time_ratio if tr.combat else None,
                    "episode_cleared": s.cleared,
                    "episode_grade": s.rank_grade,
                    "episode_final_hp": s.final_hp,
                    "outcome_reward": round(reward, 4),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rows_written += 1

    return {
        "out_path": str(out_p),
        "episodes_total": episodes,
        "episodes_kept": kept_episodes,
        "rows_written": rows_written,
        "batch_metrics": res["metrics"],
    }


# ---------------------------------------------------------------------------
# 排序模型（lineup_ranker）训练样本导出：Pairwise / Listwise
# ---------------------------------------------------------------------------
def episode_outcome_reward(summary: SimMatchSummary) -> float:
    """结局级奖励 ∈ [0, 1]：通关 + 剩余血量 + 胜率三项加权，单调优于任何失败局。"""
    rounds = max(1, int(summary.rounds_played))
    return round(
        0.55 * (1.0 if summary.cleared else 0.0)
        + 0.30 * (max(0.0, float(summary.final_hp)) / 100.0)
        + 0.15 * (max(0, summary.wins) / rounds),
        4,
    )


def role_value_vector(board: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """把一套棋盘折算成归一化的角色价值分布（费用 × 星级 × 装备 × 站位权重）。"""
    raw: Dict[str, float] = {}
    for u in board or []:
        role = str(u.get("role") or u.get("role_name") or "")
        if not role:
            continue
        cost = float(u.get("cost", 1) or 1)
        star = float(u.get("star", 1) or 1)
        items = len(u.get("items") or [])
        zone = str(u.get("zone") or "bench")
        v = (1.0 + 0.60 * (cost - 1.0)) * (1.0 + 0.35 * (star - 1.0)) * (1.0 + 0.25 * items)
        if zone == "front":
            v *= 1.25
        elif zone == "bench":
            v *= 0.35
        raw[role] = raw.get(role, 0.0) + v
    total = sum(raw.values()) or 1.0
    return {k: round(v / total, 4) for k, v in raw.items()}


def _role_value_delta(winner_board: Sequence[Dict[str, Any]], loser_board: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """winner - loser 的角色价值差（字典序确定性输出）。

    注意：候选角色集合是 set 并集，若排序键只取 -abs(delta)，同分值角色之间会回落到
    set 的遍历顺序，导致跨进程（PYTHONHASHSEED 不同）JSONL 行内容不一致。
    因此先 sorted(set) 固定输入序，再以 (-|delta|, 角色名) 双键排序。
    """
    wv = role_value_vector(winner_board)
    lv = role_value_vector(loser_board)
    roles = sorted(set(wv) | set(lv))
    delta = {r: round(wv.get(r, 0.0) - lv.get(r, 0.0), 4) for r in roles}
    ordered = sorted(delta.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
    return {r: d for r, d in ordered if abs(d) >= 1e-4}


def _board_meta(summary: SimMatchSummary, trace: Any) -> Dict[str, Any]:
    return {
        "episode_seed": summary.seed,
        "round_index": trace.round_index,
        "rank_grade": summary.rank_grade,
        "final_hp": summary.final_hp,
        "level": trace.level,
        "gold": trace.gold_end,
        "hp": trace.hp_after,
        "win_streak": trace.win_streak_after,
    }


def export_ranking_pairs(
    out_path: Path,
    *,
    episodes: int = 60,
    base_seed: int = 3000,
    difficulty: str = "A8_20",
    dna: Optional[Dict[str, float]] = None,
    learned_model: Optional[Dict[str, Any]] = None,
    pair_format: str = "pairwise",
    winner_min_hp: int = 80,
    loser_max_hp: int = 20,
    stages: Optional[Sequence[str]] = None,
    max_pairs_per_stage: int = 8,
    realism: str = "ideal",
    realism_overrides: Optional[Dict[str, Any]] = None,
    bundle: Optional[SimDataBundle] = None,
) -> Dict[str, Any]:
    """导出自博弈排序样本 JSONL：同阶段棋盘快照 × 最终结局强弱配对，专供 lineup_ranker 重训。

    配对规则：
      * 强样本（winner）：cleared 且 final_hp >= winner_min_hp（A8 满血 SSS 级）；
      * 弱样本（loser）：未通关或 final_hp <= loser_max_hp（崩盘 FAIL 级）；
      * 只在**同一 stage_id** 内跨对局配对，避免把不同难度节点的棋盘混在一起；
      * 每行包含 stage_id / winner_board / loser_board / winner_bonds / loser_bonds /
        winner_reward / loser_reward / role_value_delta 等字段。

    pair_format = "pairwise"：每行一组 (胜, 负) 棋盘；
    pair_format = "listwise"：每行一个 stage 的完整排序列表（按 reward 降序）。
    """
    fmt = str(pair_format or "pairwise").lower()
    if fmt not in ("pairwise", "listwise"):
        raise ValueError(f"unsupported pair_format: {pair_format}")
    # set 只用于成员判定；导出顺序统一走 sorted，避免集合遍历序影响行序
    stage_filter_sorted = sorted({str(st) for st in stages}) if stages else []

    data = bundle or load_sim_data()
    res = run_batch(
        episodes=episodes,
        base_seed=base_seed,
        difficulty=difficulty,
        dna=dna,
        learned_model=learned_model,
        record_traces=True,
        realism=realism,
        realism_overrides=realism_overrides,
        bundle=data,
    )
    stage_filter = set(stage_filter_sorted) if stage_filter_sorted else None

    winners: List[SimMatchSummary] = [
        s for s in res["summaries"] if s.cleared and s.final_hp >= int(winner_min_hp)
    ]
    losers: List[SimMatchSummary] = [
        s for s in res["summaries"] if (not s.cleared) or s.final_hp <= int(loser_max_hp)
    ]

    # stage_id -> 该阶段出现过的棋盘快照（保持对局顺序，便于复现）
    win_by_stage: Dict[str, List[Tuple[SimMatchSummary, Any]]] = defaultdict(list)
    for s in winners:
        for tr in s.traces:
            if stage_filter and tr.stage_id not in stage_filter:
                continue
            win_by_stage[tr.stage_id].append((s, tr))
    lose_by_stage: Dict[str, List[Tuple[SimMatchSummary, Any]]] = defaultdict(list)
    for s in losers:
        for tr in s.traces:
            if stage_filter and tr.stage_id not in stage_filter:
                continue
            lose_by_stage[tr.stage_id].append((s, tr))

    shared_stages = [st for st in win_by_stage if st in lose_by_stage and win_by_stage[st] and lose_by_stage[st]]

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    per_stage_counts: Dict[str, int] = {}
    stage_of_rows: set = set()

    with out_p.open("w", encoding="utf-8") as f:
        for stage_id in shared_stages:
            w_list = win_by_stage[stage_id]
            l_list = lose_by_stage[stage_id]
            n_pairs = min(len(w_list), len(l_list), max(1, int(max_pairs_per_stage)))
            if fmt == "pairwise":
                for i in range(n_pairs):
                    ws, wt = w_list[i]
                    ls, lt = l_list[i]
                    w_rew = episode_outcome_reward(ws)
                    l_rew = episode_outcome_reward(ls)
                    if w_rew <= l_rew:
                        continue
                    rec = {
                        "pair_id": f"{stage_id}#{i:03d}",
                        "source": "cw_sim.self_play",
                        "difficulty": difficulty,
                        "stage_id": stage_id,
                        "plane": wt.plane,
                        "winner_board": list(wt.field_units),
                        "loser_board": list(lt.field_units),
                        "winner_bonds": dict(wt.active_bonds),
                        "loser_bonds": dict(lt.active_bonds),
                        "winner_reward": w_rew,
                        "loser_reward": l_rew,
                        "reward_margin": round(w_rew - l_rew, 4),
                        "role_value_delta": _role_value_delta(wt.field_units, lt.field_units),
                        "winner_meta": _board_meta(ws, wt),
                        "loser_meta": _board_meta(ls, lt),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    rows_written += 1
                    per_stage_counts[stage_id] = per_stage_counts.get(stage_id, 0) + 1
                    stage_of_rows.add(stage_id)
            else:
                ranked = []
                for ws, wt in w_list[:n_pairs]:
                    ranked.append({
                        "board": list(wt.field_units),
                        "bonds": dict(wt.active_bonds),
                        "reward": episode_outcome_reward(ws),
                        "label": "win",
                        "meta": _board_meta(ws, wt),
                    })
                for ls, lt in l_list[:n_pairs]:
                    ranked.append({
                        "board": list(lt.field_units),
                        "bonds": dict(lt.active_bonds),
                        "reward": episode_outcome_reward(ls),
                        "label": "lose",
                        "meta": _board_meta(ls, lt),
                    })
                ranked.sort(key=lambda r: r["reward"], reverse=True)
                if len(ranked) < 2:
                    continue
                rec = {
                    "list_id": f"{stage_id}#list",
                    "source": "cw_sim.self_play",
                    "difficulty": difficulty,
                    "stage_id": stage_id,
                    "plane": w_list[0][1].plane,
                    "group_size": len(ranked),
                    "ranked_boards": ranked,
                    "role_value_ranking": _role_value_delta(
                        ranked[0]["board"], ranked[-1]["board"]
                    ),
                    "rewards_desc": [r["reward"] for r in ranked],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rows_written += 1
                per_stage_counts[stage_id] = per_stage_counts.get(stage_id, 0) + 1
                stage_of_rows.add(stage_id)

    return {
        "out_path": str(out_p),
        "pair_format": fmt,
        "episodes_total": int(episodes),
        "winners_found": len(winners),
        "losers_found": len(losers),
        "shared_stages": len(shared_stages),
        "stages_exported": sorted(stage_of_rows),
        "rows_written": rows_written,
        "per_stage_rows": dict(sorted(per_stage_counts.items())),
        "criteria": {
            "winner": f"cleared and final_hp >= {int(winner_min_hp)}",
            "loser": f"not cleared or final_hp <= {int(loser_max_hp)}",
            "max_pairs_per_stage": int(max_pairs_per_stage),
        },
        "batch_metrics": res["metrics"],
    }
