# -*- coding: utf-8 -*-
"""
cw_sim/self_iterate.py - 独立闭环自我迭代训练引擎（零外部依赖）

功能：
  1. 连续难度课程控制器（realism_from_intensity + update_difficulty_intensity）：
     以 target_clear_rate（默认 0.50）为锚点，随模型变强/变弱动态同步调节全套真实对局惩罚参数
     （负词缀数、整备步数预算、商店 OCR 漏识率、拖拽滑脱率、装备错挂率、弹窗误选率、晶矿漏拾率、自动战斗效率），
     始终把训练对局通关率控制在 ~50% 左右，最大化自博弈胜负梯度信息量；
  2. 每轮 200 局（可配）自博弈数据同时驱动两层模型更新：
     - 统计经验贝叶斯优势权重：role_bias（角色胜率偏置）/ bond_bias（羁绊偏置）/ synergy_bias（双人协同偏置）；
     - 策略 DNA 参数协同进化（15 维经济/D牌/升人口/搭档权重），并在完全隔离的独立验证种子集上盲测门控；
  3. 固定锚点评测（标准 realistic 200 局盲测）与最终未见过测试集对照，清晰剥离"难度上升"与"真实实力提升"。
"""
from __future__ import annotations

import json
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cw_sim.agents import DEFAULT_CARRY_PARTNERS, DEFAULT_POLICY_DNA
from cw_sim.combat_model import (
    _NON_COMBAT_SHARED_BONDS,
    SPECIALIST_SUPPORT_RULES,
    UNIVERSAL_SUPPORT_ROLES,
    is_pure_carry_roles,
)
from cw_sim.data_loader import SimDataBundle, load_sim_data
from cw_sim.schemas import SimMatchSummary
from cw_sim.self_play import (
    _mutate_dna,
    episode_outcome_reward,
    export_ranking_pairs,
    run_batch,
)


# ---------------------------------------------------------------------------
# 1. 连续真实度课程参数映射（intensity ∈ [0.0, 1.5]）
#    0.0 = ideal | 0.5 = realistic | 1.0 = harsh | 1.5 = extreme
# ---------------------------------------------------------------------------
_ANCHORS: Tuple[Tuple[float, Dict[str, float]], ...] = (
    (
        0.0,
        {
            "action_budget": 16.0,
            "shop_ocr_miss_prob": 0.00,
            "drag_fail_prob": 0.00,
            "modal_ocr_noise_prob": 0.00,
            "mineral_miss_prob": 0.00,
            "equip_misplace_prob": 0.00,
            "auto_battle_efficiency": 1.00,
        },
    ),
    (
        0.5,
        {
            "action_budget": 10.5,
            "shop_ocr_miss_prob": 0.07,
            "drag_fail_prob": 0.07,
            "modal_ocr_noise_prob": 0.11,
            "mineral_miss_prob": 0.07,
            "equip_misplace_prob": 0.09,
            "auto_battle_efficiency": 0.84,
        },
    ),
    (
        1.0,
        {
            "action_budget": 7.0,
            "shop_ocr_miss_prob": 0.14,
            "drag_fail_prob": 0.14,
            "modal_ocr_noise_prob": 0.22,
            "mineral_miss_prob": 0.14,
            "equip_misplace_prob": 0.18,
            "auto_battle_efficiency": 0.74,
        },
    ),
    (
        1.5,
        {
            "action_budget": 5.0,
            "shop_ocr_miss_prob": 0.21,
            "drag_fail_prob": 0.21,
            "modal_ocr_noise_prob": 0.32,
            "mineral_miss_prob": 0.21,
            "equip_misplace_prob": 0.26,
            "auto_battle_efficiency": 0.64,
        },
    ),
)


def _lerp_anchor(intensity: float, key: str) -> float:
    x = max(0.0, min(1.5, float(intensity)))
    for (x0, d0), (x1, d1) in zip(_ANCHORS, _ANCHORS[1:]):
        if x <= x1:
            t = (x - x0) / max(1e-9, x1 - x0)
            return d0[key] + t * (d1[key] - d0[key])
    return _ANCHORS[-1][1][key]


def realism_from_intensity(intensity: float) -> Dict[str, Any]:
    """把标量惩罚强度 intensity ∈ [0.0, 1.5] 映射为完整 realism_overrides 参数字典（支持连续小数步数预算）。"""
    x = round(max(0.0, min(1.5, float(intensity))), 4)
    if x <= 0.02:
        auto_affix = 0
        budget = 0.0
    else:
        auto_affix = 4 if x < 1.15 else (5 if x < 1.38 else 6)
        budget = round(max(5.0, _lerp_anchor(x, "action_budget")), 2)
    return {
        "name": f"adaptive_{x:.3f}",
        "auto_affix_count": auto_affix,
        "action_budget_per_round": budget,
        "shop_ocr_miss_prob": round(_lerp_anchor(x, "shop_ocr_miss_prob"), 4),
        "drag_fail_prob": round(_lerp_anchor(x, "drag_fail_prob"), 4),
        "modal_ocr_noise_prob": round(_lerp_anchor(x, "modal_ocr_noise_prob"), 4),
        "mineral_miss_prob": round(_lerp_anchor(x, "mineral_miss_prob"), 4),
        "equip_misplace_prob": round(_lerp_anchor(x, "equip_misplace_prob"), 4),
        "auto_battle_efficiency": round(_lerp_anchor(x, "auto_battle_efficiency"), 4),
    }


def update_difficulty_intensity(
    current_intensity: float,
    observed_clear_rate: float,
    *,
    target_clear_rate: float = 0.50,
    deadband: float = 0.025,
    kp: float = 0.65,
    max_step: float = 0.09,
    min_intensity: float = 0.05,
    max_intensity: float = 1.50,
) -> Tuple[float, float]:
    """比例反馈控制器：当通关率偏离目标（默认 50%）时，平滑同步调整惩罚强度与全套参数。"""
    err = float(observed_clear_rate) - float(target_clear_rate)
    if abs(err) <= deadband:
        return round(current_intensity, 4), 0.0
    raw_delta = kp * err
    delta = max(-max_step, min(max_step, raw_delta))
    nxt = max(min_intensity, min(max_intensity, float(current_intensity) + delta))
    return round(nxt, 4), round(nxt - float(current_intensity), 4)


# ---------------------------------------------------------------------------
# 2. 经验贝叶斯自博弈权重学习器（纯标准库，200 局胜负优势驱动）
# ---------------------------------------------------------------------------
def empty_learned_model() -> Dict[str, Any]:
    return {"role_bias": {}, "bond_bias": {}, "synergy_bias": {}}


def fit_model_from_episodes(
    summaries: Sequence[SimMatchSummary],
    prev_model: Optional[Dict[str, Any]] = None,
    *,
    bundle: Optional[SimDataBundle] = None,
    lr: float = 0.35,
    decay: float = 0.92,
) -> Dict[str, Any]:
    """从一批自博弈对局（如 200 局）提取胜负优势，增量更新角色/羁绊/三职责适配协同权重。

    去伪相关机制：
      1. 不再对棋盘上任意两两角色统计原始共现胜率（杜绝「藿藿|风堇」「缇宝|风堇」等偶然共现假绑定）；
      2. 仅在「本局核心主 C ↔ 辅助/生存位」跨职责关系上学习 `synergy_bias`；
      3. 计算交互残差（扣除两个角色各自的边际胜率贡献），只保留真正超出个体强度的适配协同。
    """
    prev = prev_model or empty_learned_model()
    if not summaries:
        return {
            "role_bias": dict(prev.get("role_bias") or {}),
            "bond_bias": dict(prev.get("bond_bias") or {}),
            "synergy_bias": dict(prev.get("synergy_bias") or {}),
        }

    data = bundle or load_sim_data()
    chars = data.characters

    def _classify_role(rname: str) -> Tuple[bool, bool, bool, bool]:
        sp = chars.get(rname)
        if sp is None:
            return (False, False, False, False)
        rts = set(sp.role_types)
        bset = set(sp.bonds)
        is_c = ("主c" in rts) or ("输出" in rts)
        is_sup = "辅助" in rts
        is_sus = ("生存" in rts) or bool({"治疗", "守护"} & bset)
        is_pure_c = is_pure_carry_roles(sp.role_types, sp.bonds)
        return (is_c, is_sup, is_sus, is_pure_c)

    rewards = [episode_outcome_reward(s) for s in summaries]
    mean_r = sum(rewards) / len(rewards)

    role_sum: Dict[str, float] = defaultdict(float)
    role_cnt: Dict[str, float] = defaultdict(float)
    bond_sum: Dict[str, float] = defaultdict(float)
    bond_cnt: Dict[str, float] = defaultdict(float)
    pair_sum: Dict[str, float] = defaultdict(float)
    pair_cnt: Dict[str, float] = defaultdict(float)

    def _is_structurally_plausible_pair(carry_name: str, ally_name: str) -> bool:
        """判定 (核心主C, 辅助/生存) 是否具备真实机制/羁绊/泛用拐/生存位基础，排除毫无关系的偶然杂牌配对（如大丽花|瓦尔特）。"""
        if carry_name == ally_name:
            return False
        _c_ic, _c_sup, _c_sus, _c_pure = _classify_role(carry_name)
        _a_ic, a_sup, a_sus, a_pure = _classify_role(ally_name)
        if not _c_ic or a_pure or not (a_sup or a_sus):
            return False
        # 1. 显式搭档或专辅目标
        if ally_name in DEFAULT_CARRY_PARTNERS.get(carry_name, ()):
            return True
        spec_rule = SPECIALIST_SUPPORT_RULES.get(ally_name)
        if spec_rule is not None:
            # 专辅只允许和其目标主 C 或共享战斗羁绊的主 C 建立协同条目
            if carry_name in spec_rule["targets"]:
                return True
        # 2. 泛用拐或生存位（可与任意主 C 测试真实残差适配性）
        if ally_name in UNIVERSAL_SUPPORT_ROLES or a_sus:
            return True
        # 3. 非泛用副C/辅助必须与核心主 C 共享至少一个战斗羁绊（不含奇兽花园/纯治疗守护）
        sp_c = chars.get(carry_name)
        sp_a = chars.get(ally_name)
        if sp_c is not None and sp_a is not None:
            bc = set(sp_c.bonds) - _NON_COMBAT_SHARED_BONDS
            ba = set(sp_a.bonds) - _NON_COMBAT_SHARED_BONDS
            if bc & ba:
                return True
        return False

    # 第一遍：汇总角色/羁绊边际优势，同时解析每局唯一核心主 C 与辅助/生存位列表
    ep_triad_records: List[Tuple[float, str, List[str]]] = []
    for s, rew in zip(summaries, rewards):
        adv = rew - mean_r
        board_items: List[Tuple[str, float, int, int]] = []
        seen_roles: set = set()
        for u in s.final_board:
            role = str(u.get("role_name") or u.get("role") or "").strip()
            if not role:
                continue
            star = float(u.get("star", 1) or 1)
            eq_cnt = len(u.get("items") or u.get("equipped_items") or ())
            sp = chars.get(role)
            cost = int(u.get("cost") or (sp.cost if sp else 1))
            w = 1.0 + 0.25 * (star - 1.0)
            role_sum[role] += adv * w
            role_cnt[role] += w
            if role not in seen_roles:
                seen_roles.add(role)
                board_items.append((role, star, eq_cnt, cost))

        for bond, cnt in (s.final_bonds or {}).items():
            if int(cnt) >= 2 and bond != "奇兽花园":
                bw = 1.0 + 0.15 * min(6, int(cnt) - 2)
                bond_sum[bond] += adv * bw
                bond_cnt[bond] += bw

        # 确定该局最终阵容的核心主 C（优先纯主 C / 高星 / 高装备 / 高费）
        carry_cands = [item for item in board_items if _classify_role(item[0])[0]]
        if carry_cands:
            primary_c = max(
                carry_cands,
                key=lambda x: (x[1], x[2], 1 if _classify_role(x[0])[3] else 0, x[3], x[0]),
            )[0]
            allies: List[str] = []
            for rname, _st, _eq, _cost in board_items:
                if rname == primary_c:
                    continue
                if _is_structurally_plausible_pair(primary_c, rname):
                    allies.append(rname)
            if allies:
                ep_triad_records.append((adv, primary_c, allies))

    # 批次内角色边际期望优势（用于残差剥离，防止高胜率泛用奶/拐与任意主 C 产生虚假正相关）
    role_marginal: Dict[str, float] = {
        r: float(role_sum[r]) / (float(role_cnt[r]) + 8.0)
        for r in role_cnt
    }

    # 第二遍：仅在「核心主 C ↔ 辅助/生存位」上累计去边际后的真实交互残差
    for adv, primary_c, allies in ep_triad_records:
        mc = role_marginal.get(primary_c, 0.0)
        for ally in allies:
            ma = role_marginal.get(ally, 0.0)
            residual = adv - 0.65 * mc - 0.65 * ma
            key = f"{primary_c}|{ally}" if primary_c < ally else f"{ally}|{primary_c}"
            pair_sum[key] += residual
            pair_cnt[key] += 1.0

    # 同步过滤历史 prev synergy_bias 中不满足结构适配条件的旧伪相关条目
    clean_prev_syn: Dict[str, float] = {}
    for k, v in (prev.get("synergy_bias") or {}).items():
        parts = str(k).split("|")
        if len(parts) != 2:
            continue
        if _is_structurally_plausible_pair(parts[0], parts[1]) or _is_structurally_plausible_pair(parts[1], parts[0]):
            clean_prev_syn[k] = float(v)

    def _blend(
        prev_map: Dict[str, float],
        sums: Dict[str, float],
        cnts: Dict[str, float],
        *,
        scale: float,
        prior_k: float,
        lo: float,
        hi: float,
        min_cnt: float = 1.0,
        top_k: Optional[int] = None,
    ) -> Dict[str, float]:
        merged: Dict[str, float] = {}
        all_keys = sorted(set(prev_map.keys()) | set(sums.keys()))
        for k in all_keys:
            old_v = float(prev_map.get(k, 0.0)) * decay
            c = float(cnts.get(k, 0.0))
            if c >= min_cnt:
                step = scale * (float(sums[k]) / (c + prior_k))
                val = old_v * (1.0 - lr) + step * lr
            else:
                val = old_v
            val = round(max(lo, min(hi, val)), 3)
            if abs(val) >= 0.05:
                merged[k] = val
        if top_k is not None and len(merged) > top_k:
            ordered = sorted(merged.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:top_k]
            merged = dict(sorted(ordered, key=lambda kv: kv[0]))
        return merged

    return {
        "role_bias": _blend(
            prev.get("role_bias") or {},
            role_sum,
            role_cnt,
            scale=48.0,
            prior_k=8.0,
            lo=-28.0,
            hi=32.0,
            min_cnt=2.0,
        ),
        "bond_bias": _blend(
            prev.get("bond_bias") or {},
            bond_sum,
            bond_cnt,
            scale=40.0,
            prior_k=10.0,
            lo=-22.0,
            hi=28.0,
            min_cnt=2.0,
        ),
        "synergy_bias": _blend(
            clean_prev_syn,
            pair_sum,
            pair_cnt,
            scale=44.0,
            prior_k=14.0,
            lo=-16.0,
            hi=24.0,
            min_cnt=5.0,
            top_k=60,
        ),
    }


# ---------------------------------------------------------------------------
# 3. 10 轮 × 200 局自适应 50% 胜率闭环自我迭代主循环
# ---------------------------------------------------------------------------
def run_self_iteration(
    *,
    iterations: int = 10,
    episodes_per_iter: int = 200,
    population_size: int = 6,
    val_episodes: int = 200,
    difficulty: str = "A8_20",
    target_clear_rate: float = 0.50,
    initial_intensity: float = 0.48,
    seed: int = 2026,
    workers: Optional[int] = None,
    out_dir: Optional[Path] = None,
    export_final_pairs: bool = True,
    bundle: Optional[SimDataBundle] = None,
) -> Dict[str, Any]:
    """执行 N 轮模型自我迭代：每轮 200 局自博弈训练 + 独立盲测门控 + 目标 50% 胜率自适应参数调优。"""
    n_iters = max(1, int(iterations))
    n_train = max(10, int(episodes_per_iter))
    n_pop = max(2, int(population_size))
    n_val = max(10, int(val_episodes))
    n_workers = max(1, min(int(workers) if workers else min(12, os.cpu_count() or 1), os.cpu_count() or 1))

    rng = random.Random(int(seed))
    data = bundle or load_sim_data()

    best_dna: Dict[str, float] = dict(DEFAULT_POLICY_DNA)
    best_model: Dict[str, Any] = empty_learned_model()
    intensity = round(max(0.05, min(1.50, float(initial_intensity))), 4)

    val_base_seed = int(seed) + 500_000
    test_base_seed = int(seed) + 900_000

    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    def _run_with_pool(
        pool: Optional[ProcessPoolExecutor],
        *,
        episodes: int,
        base_seed: int,
        dna: Dict[str, float],
        model: Dict[str, Any],
        realism: str = "realistic",
        overrides: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return run_batch(
            episodes=episodes,
            base_seed=base_seed,
            difficulty=difficulty,
            dna=dna,
            learned_model=model,
            realism=realism,
            realism_overrides=overrides,
            workers=n_workers,
            executor=pool,
            bundle=data if pool is None else None,
        )

    pool_ctx = ProcessPoolExecutor(max_workers=n_workers) if n_workers > 1 else None
    try:
        # Iter 0 基线：固定标准 realistic 锚点 + 初始课程强度锚点
        init_overrides = realism_from_intensity(intensity)
        base_anchor = _run_with_pool(
            pool_ctx,
            episodes=n_val,
            base_seed=val_base_seed,
            dna=best_dna,
            model=best_model,
            realism="realistic",
            overrides=None,
        )["metrics"]
        base_curr = _run_with_pool(
            pool_ctx,
            episodes=n_val,
            base_seed=val_base_seed,
            dna=best_dna,
            model=best_model,
            realism="realistic",
            overrides=init_overrides,
        )["metrics"]

        # 若初始强度离 50% 偏离较大，先预校准一次让第 1 轮直接落入 ~50% 区间
        intensity, _ = update_difficulty_intensity(
            intensity,
            base_curr["clear_rate"],
            target_clear_rate=target_clear_rate,
            deadband=0.025,
            kp=0.65,
            max_step=0.09,
        )

        for it in range(1, n_iters + 1):
            it_t0 = time.perf_counter()
            cur_overrides = realism_from_intensity(intensity)
            train_seed = int(seed) + it * 10_000

            # Step 1: 用当前冠军模型跑 200 局训练数据（真实课程参数下）
            train_rollout = _run_with_pool(
                pool_ctx,
                episodes=n_train,
                base_seed=train_seed,
                dna=best_dna,
                model=best_model,
                realism="realistic",
                overrides=cur_overrides,
            )
            train_base_metrics = train_rollout["metrics"]

            # Step 2: 从这 200 局胜负轨迹拟合新一轮角色/羁绊/三职责适配残差权重模型
            trained_model = fit_model_from_episodes(
                train_rollout["summaries"],
                best_model,
                bundle=data,
                lr=0.38 if it <= 5 else 0.28,
                decay=0.92,
            )

            # Step 3: 在同一 200 局种子块上构造并评测候选策略（退火变异尺度）
            mut_scale = max(0.06, 0.16 - 0.01 * (it - 1))
            candidates: List[Tuple[str, Dict[str, float], Dict[str, Any]]] = [
                ("champion_keep", dict(best_dna), best_model),
                ("model_update_only", dict(best_dna), trained_model),
            ]
            for c_idx in range(n_pop - 2):
                # 一半基于新模型变异 DNA，一半在 DNA 变异中保持旧权重做对照，防止权重过拟合
                use_model = trained_model if c_idx < max(1, (n_pop - 2) - 1) else best_model
                candidates.append(
                    (f"mut_{c_idx + 1}", _mutate_dna(best_dna, rng, scale=mut_scale), use_model)
                )

            scored_cands: List[Tuple[float, str, Dict[str, Any], Dict[str, float], Dict[str, Any]]] = [
                (float(train_base_metrics["fitness_score"]), "champion_keep", train_base_metrics, best_dna, best_model)
            ]
            for label, cand_dna, cand_model in candidates[1:]:
                res = _run_with_pool(
                    pool_ctx,
                    episodes=n_train,
                    base_seed=train_seed,
                    dna=cand_dna,
                    model=cand_model,
                    realism="realistic",
                    overrides=cur_overrides,
                )
                m = res["metrics"]
                scored_cands.append((float(m["fitness_score"]), label, m, cand_dna, cand_model))

            scored_cands.sort(key=lambda x: x[0], reverse=True)
            top_fit, top_label, top_train_m, cand_dna, cand_model = scored_cands[0]

            # Step 4: 在完全未见过的 200 局验证集上做公平同种子门控
            val_prev = _run_with_pool(
                pool_ctx,
                episodes=n_val,
                base_seed=val_base_seed,
                dna=best_dna,
                model=best_model,
                realism="realistic",
                overrides=cur_overrides,
            )["metrics"]
            if top_label == "champion_keep":
                val_cand = val_prev
                accepted = False
            else:
                val_cand = _run_with_pool(
                    pool_ctx,
                    episodes=n_val,
                    base_seed=val_base_seed,
                    dna=cand_dna,
                    model=cand_model,
                    realism="realistic",
                    overrides=cur_overrides,
                )["metrics"]
                # 盲测 fitness 严格不退步（允许极小平局容差换取通关率提升）则晋级
                accepted = (
                    float(val_cand["fitness_score"]) > float(val_prev["fitness_score"]) + 0.05
                    or (
                        float(val_cand["clear_rate"]) > float(val_prev["clear_rate"]) + 0.005
                        and float(val_cand["fitness_score"]) >= float(val_prev["fitness_score"]) - 0.3
                    )
                )

            if accepted:
                best_dna = dict(cand_dna)
                best_model = cand_model
                active_val = val_cand
            else:
                active_val = val_prev

            # Step 5: 固定标准 realistic 锚点评测（观察真实实力绝对提升）
            anchor_val = _run_with_pool(
                pool_ctx,
                episodes=n_val,
                base_seed=val_base_seed,
                dna=best_dna,
                model=best_model,
                realism="realistic",
                overrides=None,
            )["metrics"]

            # Step 6: 50% 目标胜率闭环反馈调参，计算下一轮惩罚强度与参数（阻尼平滑防震荡）
            next_intensity, delta_intensity = update_difficulty_intensity(
                intensity,
                active_val["clear_rate"],
                target_clear_rate=target_clear_rate,
                deadband=0.025,
                kp=0.65,
                max_step=0.09,
            )

            history.append(
                {
                    "iteration": it,
                    "train_seed": train_seed,
                    "train_episodes": n_train,
                    "val_episodes": n_val,
                    "intensity": intensity,
                    "next_intensity": next_intensity,
                    "delta_intensity": delta_intensity,
                    "realism_params": cur_overrides,
                    "winner_candidate": top_label,
                    "accepted": accepted,
                    "train_baseline_clear_rate": train_base_metrics["clear_rate"],
                    "train_best_clear_rate": top_train_m["clear_rate"],
                    "train_best_fitness": top_fit,
                    "val_prev_clear_rate": val_prev["clear_rate"],
                    "val_prev_fitness": val_prev["fitness_score"],
                    "val_active_clear_rate": active_val["clear_rate"],
                    "val_active_sss_rate": active_val["sss_rate"],
                    "val_active_avg_hp": active_val["avg_final_hp"],
                    "val_active_fitness": active_val["fitness_score"],
                    "anchor_realistic_clear_rate": anchor_val["clear_rate"],
                    "anchor_realistic_sss_rate": anchor_val["sss_rate"],
                    "anchor_realistic_avg_hp": anchor_val["avg_final_hp"],
                    "anchor_realistic_fitness": anchor_val["fitness_score"],
                    "avg_penalties": active_val.get("avg_penalties", {}),
                    "elapsed_sec": round(time.perf_counter() - it_t0, 2),
                }
            )
            intensity = next_intensity

        # 最终未参与任何选优/门控的 200 局独立测试集（test_base_seed）
        final_overrides = realism_from_intensity(intensity)
        test_base_realistic = _run_with_pool(
            pool_ctx,
            episodes=n_val,
            base_seed=test_base_seed,
            dna=dict(DEFAULT_POLICY_DNA),
            model=empty_learned_model(),
            realism="realistic",
            overrides=None,
        )["metrics"]
        test_evolved_realistic = _run_with_pool(
            pool_ctx,
            episodes=n_val,
            base_seed=test_base_seed,
            dna=best_dna,
            model=best_model,
            realism="realistic",
            overrides=None,
        )["metrics"]
        test_evolved_final_curriculum = _run_with_pool(
            pool_ctx,
            episodes=n_val,
            base_seed=test_base_seed,
            dna=best_dna,
            model=best_model,
            realism="realistic",
            overrides=final_overrides,
        )["metrics"]
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    # 汇总最受模型青睐的角色 / 羁绊 / 双人协同
    top_roles = sorted(best_model["role_bias"].items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    bottom_roles = sorted(best_model["role_bias"].items(), key=lambda kv: (kv[1], kv[0]))[:6]
    top_bonds = sorted(best_model["bond_bias"].items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    top_synergies = sorted(best_model["synergy_bias"].items(), key=lambda kv: (-kv[1], kv[0]))[:10]

    report: Dict[str, Any] = {
        "config": {
            "difficulty": difficulty,
            "iterations": n_iters,
            "episodes_per_iter": n_train,
            "population_size": n_pop,
            "val_episodes": n_val,
            "target_clear_rate": target_clear_rate,
            "initial_intensity": initial_intensity,
            "final_intensity": intensity,
            "seed": seed,
            "workers": n_workers,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "baseline_val_realistic": base_anchor,
        "heldout_test_comparison": {
            "test_seed": test_base_seed,
            "test_episodes": n_val,
            "baseline_on_realistic": test_base_realistic,
            "evolved_on_realistic": test_evolved_realistic,
            "delta_on_realistic": {
                "clear_rate_diff": round(
                    test_evolved_realistic["clear_rate"] - test_base_realistic["clear_rate"], 4
                ),
                "sss_rate_diff": round(
                    test_evolved_realistic["sss_rate"] - test_base_realistic["sss_rate"], 4
                ),
                "avg_final_hp_diff": round(
                    test_evolved_realistic["avg_final_hp"] - test_base_realistic["avg_final_hp"], 2
                ),
                "fitness_diff": round(
                    test_evolved_realistic["fitness_score"] - test_base_realistic["fitness_score"], 3
                ),
            },
            "evolved_on_final_curriculum": {
                "intensity": intensity,
                "realism_params": final_overrides,
                "metrics": test_evolved_final_curriculum,
            },
        },
        "best_dna": best_dna,
        "dna_changes_vs_default": {
            k: {"before": DEFAULT_POLICY_DNA[k], "after": best_dna[k], "diff": round(best_dna[k] - DEFAULT_POLICY_DNA[k], 3)}
            for k in sorted(DEFAULT_POLICY_DNA)
            if abs(best_dna[k] - DEFAULT_POLICY_DNA[k]) >= 1e-6
        },
        "learned_model_highlights": {
            "role_count": len(best_model["role_bias"]),
            "bond_count": len(best_model["bond_bias"]),
            "synergy_count": len(best_model["synergy_bias"]),
            "top_roles": dict(top_roles),
            "bottom_roles": dict(bottom_roles),
            "top_bonds": dict(top_bonds),
            "top_synergies": dict(top_synergies),
        },
        "history": history,
    }

    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_p / "best_model.json").write_text(
            json.dumps(
                {
                    "difficulty": difficulty,
                    "final_intensity": intensity,
                    "final_realism_params": final_overrides,
                    "dna": best_dna,
                    "learned_model": best_model,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        if export_final_pairs:
            # 在 50% 胜率锚点下导出 200 局高信息量 Pairwise 排序样本（约 100 胜 vs 100 负）
            pairs_path = out_p / "ranking_pairs_final.jsonl"
            pairs_rep = export_ranking_pairs(
                pairs_path,
                episodes=n_train,
                base_seed=int(seed) + 777_000,
                difficulty=difficulty,
                dna=best_dna,
                learned_model=best_model,
                realism="realistic",
                realism_overrides=final_overrides,
                winner_min_hp=25,
                loser_max_hp=0,
                max_pairs_per_stage=16,
                bundle=data,
            )
            report["exported_pairs"] = {
                "path": str(pairs_path),
                "winners_found": pairs_rep["winners_found"],
                "losers_found": pairs_rep["losers_found"],
                "rows_written": pairs_rep["rows_written"],
                "shared_stages": pairs_rep["shared_stages"],
            }
            (out_p / "report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    return report
