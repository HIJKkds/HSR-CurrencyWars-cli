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
import math
import os
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cw_sim.agents import DEFAULT_CARRY_PARTNERS, DEFAULT_POLICY_DNA
from cw_sim.combat_model import (
    _NON_COMBAT_SHARED_BONDS,
    SPECIALIST_SUPPORT_RULES,
    UNIVERSAL_SUPPORT_ROLES,
    is_pure_carry_roles,
    is_viable_late_carry,
)
from cw_sim.data_loader import SimDataBundle, load_sim_data
from cw_sim.guide_prior import evaluate_ally_context_compatibility
from cw_sim.schemas import SimMatchSummary
from cw_sim.self_play import (
    _mutate_dna,
    episode_outcome_reward,
    export_ranking_pairs,
    run_batch,
)


# ---------------------------------------------------------------------------
# 1. 连续软性惩罚课程参数映射（intensity ∈ [0.0, 1.5]）
#    核心原则（客观审计 P1-3 修复 + 用户要求）：
#      - 模拟自动战斗缺陷采用「提高敌人等效血量 +50%~+100%（enemy_ehp_soft_mult ∈ [1.50, 2.00]）」的软性惩罚，
#        不再用 5~7 步截断或 26% 错装污染策略梯度，也不再触发 auto_eff² 平方级崩塌！
#      - 0.0 = ideal (1.0x) | 0.5 = realistic (1.65x) | 1.0 = harsh (1.85x) | 1.5 = extreme (2.00x)
# ---------------------------------------------------------------------------
_ANCHORS: Tuple[Tuple[float, Dict[str, float]], ...] = (
    (
        0.0,
        {
            "action_budget": 20.0,
            "shop_ocr_miss_prob": 0.00,
            "drag_fail_prob": 0.00,
            "modal_ocr_noise_prob": 0.00,
            "mineral_miss_prob": 0.00,
            "equip_misplace_prob": 0.00,
            "auto_battle_efficiency": 1.00,
            "enemy_ehp_soft_mult": 1.50,
        },
    ),
    (
        0.5,
        {
            "action_budget": 18.0,
            "shop_ocr_miss_prob": 0.03,
            "drag_fail_prob": 0.03,
            "modal_ocr_noise_prob": 0.05,
            "mineral_miss_prob": 0.03,
            "equip_misplace_prob": 0.04,
            "auto_battle_efficiency": 1.00,
            "enemy_ehp_soft_mult": 1.65,
        },
    ),
    (
        1.0,
        {
            "action_budget": 16.0,
            "shop_ocr_miss_prob": 0.04,
            "drag_fail_prob": 0.04,
            "modal_ocr_noise_prob": 0.07,
            "mineral_miss_prob": 0.04,
            "equip_misplace_prob": 0.05,
            "auto_battle_efficiency": 1.00,
            "enemy_ehp_soft_mult": 1.85,
        },
    ),
    (
        1.5,
        {
            "action_budget": 14.0,
            "shop_ocr_miss_prob": 0.05,
            "drag_fail_prob": 0.05,
            "modal_ocr_noise_prob": 0.08,
            "mineral_miss_prob": 0.05,
            "equip_misplace_prob": 0.06,
            "auto_battle_efficiency": 1.00,
            "enemy_ehp_soft_mult": 2.00,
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
    """把标量惩罚强度 intensity ∈ [0.0, 1.5] 映射为软性敌人等效血量惩罚参数（+50%~+100%）。"""
    x = round(max(0.0, min(1.5, float(intensity))), 4)
    if x <= 0.02:
        auto_affix = 0
        budget = 0.0
        soft_ehp = 1.0
    else:
        auto_affix = 4
        budget = round(max(12.0, _lerp_anchor(x, "action_budget")), 2)
        soft_ehp = round(_lerp_anchor(x, "enemy_ehp_soft_mult"), 4)
    return {
        "name": f"soft_ehp_{soft_ehp:.2f}x",
        "auto_affix_count": auto_affix,
        "action_budget_per_round": budget,
        "shop_ocr_miss_prob": round(_lerp_anchor(x, "shop_ocr_miss_prob"), 4),
        "drag_fail_prob": round(_lerp_anchor(x, "drag_fail_prob"), 4),
        "modal_ocr_noise_prob": round(_lerp_anchor(x, "modal_ocr_noise_prob"), 4),
        "mineral_miss_prob": round(_lerp_anchor(x, "mineral_miss_prob"), 4),
        "equip_misplace_prob": round(_lerp_anchor(x, "equip_misplace_prob"), 4),
        "auto_battle_efficiency": 1.0,
        "enemy_ehp_soft_mult": soft_ehp,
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
    return {"role_bias": {}, "bond_bias": {}, "synergy_bias": {}, "combo_bias": {}}


def _wilson_lb(wins: int, total: int, z: float = 1.28) -> float:
    if total <= 0:
        return 0.0
    p = wins / float(total)
    denom = 1.0 + (z * z) / total
    center = p + (z * z) / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return round(max(0.0, (center - margin) / denom), 4)


def discover_high_winrate_combos(
    summaries: Sequence[SimMatchSummary],
    bundle: Optional[SimDataBundle] = None,
    *,
    min_archetype_n: int = 5,
    min_triad_n: int = 4,
) -> Dict[str, Any]:
    """从自博弈对局轨迹中主动发掘高胜率（主C体系 / 3人核心铁三角 / 完整通关阵容）组合。"""
    data = bundle or load_sim_data()
    chars = data.characters
    n_total = len(summaries)
    if n_total == 0:
        return {
            "total_episodes": 0,
            "overall_clear_rate": 0.0,
            "top_carry_archetypes": [],
            "top_triad_combos": [],
            "top_full_lineups": [],
            "combo_bias": {},
        }

    overall_clears = sum(1 for s in summaries if s.cleared)
    overall_rate = overall_clears / float(n_total)

    role_wins: Counter = Counter()
    role_apps: Counter = Counter()
    arch_stats: Dict[Tuple[str, str], List[Tuple[bool, int, List[str]]]] = defaultdict(list)
    triad_stats: Dict[Tuple[str, str, str], List[Tuple[bool, int]]] = defaultdict(list)

    for s in summaries:
        board_roles: List[Tuple[str, int, int, int]] = []
        seen: set = set()
        for u in s.final_board:
            r = str(u.get("role_name") or u.get("role") or "").strip()
            if not r or r in seen:
                continue
            seen.add(r)
            sp = chars.get(r)
            st = int(u.get("star", 1) or 1)
            eq = len(u.get("items") or u.get("equipped_items") or ())
            cost = int(u.get("cost") or (sp.cost if sp else 1))
            board_roles.append((r, st, eq, cost))
            role_apps[r] += 1
            if s.cleared:
                role_wins[r] += 1

        if not board_roles:
            continue

        carries = [
            b for b in board_roles
            if chars.get(b[0]) is not None
            and ("主c" in chars[b[0]].role_types or "输出" in chars[b[0]].role_types)
        ]
        if not carries:
            continue
        primary_c = max(
            carries,
            key=lambda x: (
                1 if is_viable_late_carry(x[0], x[3], chars[x[0]].role_types, chars[x[0]].bonds) else 0,
                x[1],
                x[2],
                1 if is_pure_carry_roles(chars[x[0]].role_types, chars[x[0]].bonds) else 0,
                x[3],
                x[0],
            ),
        )[0]
        mb = str(s.main_bond or "").strip()
        if not mb and chars.get(primary_c):
            non_trap = [b for b in chars[primary_c].bonds if "陷阱" not in data.bond_types.get(b, ())]
            mb = non_trap[0] if non_trap else ""
        arch_stats[(primary_c, mb)].append((bool(s.cleared), int(s.final_hp), sorted(seen)))

        # 收集同场适配辅助/副C 与 生存位（结合零硬编码官方攻略熵/PMI 过滤跨体系无用专辅，放行高熵通辅与同体系辅助）
        guide_prior = getattr(data, "guide_prior", None) or {}
        pc_sp = chars.get(primary_c)
        pc_cb = (set(pc_sp.bonds) - _NON_COMBAT_SHARED_BONDS) if pc_sp is not None else set()
        supports: List[str] = []
        sustains: List[str] = []
        for r, _st, _eq, _cost in board_roles:
            if r == primary_c:
                continue
            sp = chars.get(r)
            if sp is None:
                continue
            rts = set(sp.role_types)
            bset = set(sp.bonds)
            is_sus = ("生存" in rts) or bool({"治疗", "守护"} & bset)
            is_sup = ("辅助" in rts) or (not is_pure_carry_roles(sp.role_types, sp.bonds) and not is_sus)
            if is_sus:
                sustains.append(r)
            elif is_sup:
                shares_b = bool(pc_cb & (bset - _NON_COMBAT_SHARED_BONDS))
                compat = evaluate_ally_context_compatibility(
                    guide_prior,
                    r,
                    primary_carry=primary_c,
                    main_bond=mb,
                    shares_combat_bond=shares_b,
                    is_sustain=False,
                )
                if compat["status"] != "mismatch":
                    supports.append(r)

        for sup in supports[:4]:
            for sus in sustains[:2]:
                triad_stats[(primary_c, sup, sus)].append((bool(s.cleared), int(s.final_hp)))

    # 1. 排名主C+主羁绊体系
    top_archetypes: List[Dict[str, Any]] = []
    top_lineups: List[Dict[str, Any]] = []
    for (pc, mb), rows in arch_stats.items():
        tot = len(rows)
        if tot < min_archetype_n:
            continue
        wins = sum(1 for c, _hp, _b in rows if c)
        avg_hp = round(sum(hp for _c, hp, _b in rows) / tot, 1)
        wlb = _wilson_lb(wins, tot)
        win_boards = [b for c, hp, b in sorted(rows, key=lambda x: (-int(x[0]), -x[1])) if c]
        top_archetypes.append(
            {
                "primary_carry": pc,
                "main_bond": mb,
                "n": tot,
                "clears": wins,
                "clear_rate": round(wins / tot, 4),
                "wilson_lb": wlb,
                "lift_vs_avg": round((wins / tot) - overall_rate, 4),
                "avg_hp": avg_hp,
            }
        )
        if win_boards:
            # 统计胜局高频核心 6 人模板
            freq = Counter(r for b in win_boards for r in b)
            core_members = [r for r, _cnt in freq.most_common(7)]
            top_lineups.append(
                {
                    "primary_carry": pc,
                    "main_bond": mb,
                    "n": tot,
                    "clear_rate": round(wins / tot, 4),
                    "wilson_lb": wlb,
                    "avg_hp": avg_hp,
                    "core_board": core_members,
                }
            )
    top_archetypes.sort(key=lambda x: (-x["wilson_lb"], -x["clear_rate"], -x["n"]))
    top_lineups.sort(key=lambda x: (-x["wilson_lb"], -x["clear_rate"], -x["n"]))

    # 2. 排名 3 人铁三角核心组合 (主C + 辅助/副C + 生存) 并计算扣除单体胜率后的真实协同 Lift
    top_triads: List[Dict[str, Any]] = []
    combo_bias: Dict[str, float] = {}
    for (pc, sup, sus), rows in triad_stats.items():
        tot = len(rows)
        if tot < min_triad_n:
            continue
        wins = sum(1 for c, _hp in rows if c)
        cr = wins / float(tot)
        wlb = _wilson_lb(wins, tot)
        avg_hp = round(sum(hp for _c, hp in rows) / tot, 1)
        r_pc = role_wins[pc] / max(1, role_apps[pc])
        r_sup = role_wins[sup] / max(1, role_apps[sup])
        r_sus = role_wins[sus] / max(1, role_apps[sus])
        expected = (r_pc + r_sup + r_sus) / 3.0
        lift = cr - expected
        top_triads.append(
            {
                "carry": pc,
                "support": sup,
                "sustain": sus,
                "combo": f"{pc}+{sup}+{sus}",
                "n": tot,
                "clears": wins,
                "clear_rate": round(cr, 4),
                "wilson_lb": wlb,
                "lift_over_marginals": round(lift, 4),
                "avg_hp": avg_hp,
            }
        )
        # 仅将经过小样本保守校验（wilson_lb 与正 lift）的高胜率组合写入 combo_bias，主动引导模型复现
        if wins >= 2 and (lift >= 0.03 or wlb >= overall_rate + 0.05):
            key = "+".join(sorted((pc, sup, sus)))
            bias_val = round(min(22.0, max(4.0, (wlb - overall_rate) * 28.0 + max(0.0, lift) * 24.0)), 2)
            combo_bias[key] = max(combo_bias.get(key, 0.0), bias_val)

    top_triads.sort(key=lambda x: (-x["wilson_lb"], -x["lift_over_marginals"], -x["n"]))
    if len(combo_bias) > 40:
        combo_bias = dict(sorted(combo_bias.items(), key=lambda kv: (-kv[1], kv[0]))[:40])

    return {
        "total_episodes": n_total,
        "overall_clear_rate": round(overall_rate, 4),
        "top_carry_archetypes": top_archetypes[:16],
        "top_triad_combos": top_triads[:24],
        "top_full_lineups": top_lineups[:12],
        "combo_bias": combo_bias,
    }


def build_ucb_exploration_model(
    base_model: Dict[str, Any],
    accumulated_summaries: Sequence[SimMatchSummary],
    bundle: SimDataBundle,
    *,
    explore_scale: float = 16.0,
) -> Dict[str, Any]:
    """构造带 UCB1 探索激励的临时训练模型，主动引导智能体尝试欠探索的 S2 主C与非陷阱羁绊，发掘冷门高胜率组合。"""
    carry_counts: Counter = Counter()
    bond_counts: Counter = Counter()
    total_eps = max(1, len(accumulated_summaries))
    for s in accumulated_summaries:
        for u in s.final_board:
            r = str(u.get("role_name") or u.get("role") or "").strip()
            if r:
                carry_counts[r] += 1
        if s.main_bond:
            bond_counts[s.main_bond] += 1

    log_n = math.log(total_eps + 2.0)
    explore_role: Dict[str, float] = {}
    for rname, sp in bundle.characters.items():
        if "主c" in sp.role_types or "输出" in sp.role_types:
            c = carry_counts.get(rname, 0)
            # 聚焦探索合格中后期主 C（景元/那刻夏/瓦尔特/大黑塔 + 3~5 费大 C），不再浪费探索预算在弱势 1/2 费挂名输出或椒丘上
            if is_viable_late_carry(rname, sp.cost, sp.role_types, sp.bonds):
                cost_boost = 1.50 if sp.cost >= 4 else (1.25 if sp.cost == 3 else 0.95)
            else:
                cost_boost = 0.20
            bonus = explore_scale * cost_boost * math.sqrt(log_n / (c + 1.5))
            explore_role[rname] = round(min(explore_scale * 1.90, bonus), 2)

    explore_bond: Dict[str, float] = {}
    for bname in bundle.bond_tiers:
        if bname == "奇兽花园" or "陷阱" in bundle.bond_types.get(bname, ()):
            continue
        c = bond_counts.get(bname, 0)
        bonus = (explore_scale * 0.85) * math.sqrt(log_n / (c + 2.0))
        explore_bond[bname] = round(min(explore_scale * 1.15, bonus), 2)

    return {
        "role_bias": dict(base_model.get("role_bias") or {}),
        "bond_bias": dict(base_model.get("bond_bias") or {}),
        "synergy_bias": dict(base_model.get("synergy_bias") or {}),
        "combo_bias": dict(base_model.get("combo_bias") or {}),
        "explore_role_bonus": explore_role,
        "explore_bond_bonus": explore_bond,
    }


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
    var_r = sum((r - mean_r) ** 2 for r in rewards) / max(1, len(rewards))
    std_r = max(0.18, math.sqrt(var_r))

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

    # 第一遍：汇总角色/羁绊标准化优势（z-score 消除低通关率下梯度过小问题），同时解析每局唯一核心主 C 与辅助/生存位
    ep_triad_records: List[Tuple[float, str, List[str]]] = []
    for s, rew in zip(summaries, rewards):
        adv = max(-3.0, min(3.0, (rew - mean_r) / std_r))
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

        # 确定该局最终阵容的核心主 C（优先合格后期主 C / 高星 / 高装备 / 纯主 C / 高费）
        carry_cands = [item for item in board_items if _classify_role(item[0])[0]]
        if carry_cands:
            primary_c = max(
                carry_cands,
                key=lambda x: (
                    1 if (chars.get(x[0]) is not None and is_viable_late_carry(x[0], x[3], chars[x[0]].role_types, chars[x[0]].bonds)) else 0,
                    x[1],
                    x[2],
                    1 if _classify_role(x[0])[3] else 0,
                    x[3],
                    x[0],
                ),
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

    discovered_now = discover_high_winrate_combos(summaries, bundle=data, min_archetype_n=3, min_triad_n=3)
    prev_combos = {str(k): float(v) * decay for k, v in (prev.get("combo_bias") or {}).items()}
    for ck, cv in (discovered_now.get("combo_bias") or {}).items():
        prev_combos[ck] = round(prev_combos.get(ck, 0.0) * (1.0 - lr) + float(cv) * lr, 3)
    merged_combos = {
        k: round(min(24.0, v), 3)
        for k, v in sorted(prev_combos.items(), key=lambda kv: (-kv[1], kv[0]))[:40]
        if v >= 1.0
    }

    return {
        "role_bias": _blend(
            prev.get("role_bias") or {},
            role_sum,
            role_cnt,
            scale=16.0,
            prior_k=8.0,
            lo=-26.0,
            hi=30.0,
            min_cnt=2.0,
        ),
        "bond_bias": _blend(
            prev.get("bond_bias") or {},
            bond_sum,
            bond_cnt,
            scale=13.0,
            prior_k=10.0,
            lo=-20.0,
            hi=24.0,
            min_cnt=2.0,
        ),
        "synergy_bias": _blend(
            clean_prev_syn,
            pair_sum,
            pair_cnt,
            scale=14.0,
            prior_k=14.0,
            lo=-16.0,
            hi=22.0,
            min_cnt=5.0,
            top_k=60,
        ),
        "combo_bias": merged_combos,
    }


def blend_learned_models(
    model_a: Dict[str, Any],
    model_b: Dict[str, Any],
    *,
    alpha: float = 0.5,
) -> Dict[str, Any]:
    """平滑融合两份策略权重表（alpha 为 model_b 占比）。"""
    a_w = max(0.0, min(1.0, 1.0 - float(alpha)))
    b_w = 1.0 - a_w
    out: Dict[str, Dict[str, float]] = {}
    for field in ("role_bias", "bond_bias", "synergy_bias", "combo_bias"):
        ma = model_a.get(field) or {}
        mb = model_b.get(field) or {}
        merged: Dict[str, float] = {}
        for k in sorted(set(ma.keys()) | set(mb.keys())):
            v = round(float(ma.get(k, 0.0)) * a_w + float(mb.get(k, 0.0)) * b_w, 3)
            if abs(v) >= 0.05:
                merged[k] = v
        out[field] = merged
    return out


def distill_model_from_pool(
    summaries: Sequence[SimMatchSummary],
    *,
    bundle: Optional[SimDataBundle] = None,
    scale_mult: float = 1.0,
    recency_gamma: float = 0.9994,
    min_role_cnt: float = 6.0,
    min_bond_cnt: float = 6.0,
    min_syn_cnt: float = 8.0,
    min_combo_n: int = 4,
) -> Dict[str, Any]:
    """全量探索池离线蒸馏器：从累计全部自博弈轨迹提取高置信、低方差的 role/bond/synergy/combo 策略权重。"""
    if not summaries:
        return empty_learned_model()

    data = bundle or load_sim_data()
    chars = data.characters
    n_total = len(summaries)
    rewards = [episode_outcome_reward(s) for s in summaries]
    mean_r = sum(rewards) / n_total
    var_r = sum((r - mean_r) ** 2 for r in rewards) / max(1, n_total)
    std_r = max(0.18, math.sqrt(var_r))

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

    guide_prior = getattr(data, "guide_prior", None) or {}

    def _is_plausible_pair(carry_name: str, ally_name: str, main_bond: str = "") -> bool:
        if carry_name == ally_name:
            return False
        c_ic, _, _, _ = _classify_role(carry_name)
        _, a_sup, a_sus, a_pure = _classify_role(ally_name)
        if not c_ic or a_pure or not (a_sup or a_sus):
            return False
        sp_c = chars.get(carry_name)
        sp_a = chars.get(ally_name)
        shares_b = bool(
            sp_c is not None
            and sp_a is not None
            and ((set(sp_c.bonds) - _NON_COMBAT_SHARED_BONDS) & (set(sp_a.bonds) - _NON_COMBAT_SHARED_BONDS))
        )
        # 零硬编码攻略熵+PMI 结构门控：明确跨体系错配（如刻律德菈|银狼LV.999）严禁进入协同表；高熵通辅（缇宝/昔涟/千冶·刃等）全体系放行
        compat = evaluate_ally_context_compatibility(
            guide_prior,
            ally_name,
            primary_carry=carry_name,
            main_bond=main_bond,
            shares_combat_bond=shares_b,
            is_sustain=a_sus,
        )
        if compat["status"] == "mismatch":
            return False
        if compat["status"] in ("universal", "matched") or shares_b or a_sus:
            return True
        if ally_name in DEFAULT_CARRY_PARTNERS.get(carry_name, ()):
            return True
        spec_rule = SPECIALIST_SUPPORT_RULES.get(ally_name)
        if spec_rule is not None and carry_name in spec_rule["targets"]:
            return True
        return ally_name in UNIVERSAL_SUPPORT_ROLES

    role_sum: Dict[str, float] = defaultdict(float)
    role_cnt: Dict[str, float] = defaultdict(float)
    role_sum_a: Dict[str, float] = defaultdict(float)
    role_cnt_a: Dict[str, float] = defaultdict(float)
    role_sum_b: Dict[str, float] = defaultdict(float)
    role_cnt_b: Dict[str, float] = defaultdict(float)
    bond_sum: Dict[str, float] = defaultdict(float)
    bond_cnt: Dict[str, float] = defaultdict(float)
    bond_sum_a: Dict[str, float] = defaultdict(float)
    bond_cnt_a: Dict[str, float] = defaultdict(float)
    bond_sum_b: Dict[str, float] = defaultdict(float)
    bond_cnt_b: Dict[str, float] = defaultdict(float)
    pair_sum: Dict[str, float] = defaultdict(float)
    pair_cnt: Dict[str, float] = defaultdict(float)
    pair_sum_a: Dict[str, float] = defaultdict(float)
    pair_cnt_a: Dict[str, float] = defaultdict(float)
    pair_sum_b: Dict[str, float] = defaultdict(float)
    pair_cnt_b: Dict[str, float] = defaultdict(float)
    ep_triads: List[Tuple[int, float, float, str, List[str]]] = []

    for idx, (s, rew) in enumerate(zip(summaries, rewards)):
        ep_w = recency_gamma ** max(0, n_total - 1 - idx)
        z_adv = max(-3.0, min(3.0, (rew - mean_r) / std_r))
        half = idx % 2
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
            w = ep_w * (1.0 + 0.25 * (star - 1.0))
            role_sum[role] += z_adv * w
            role_cnt[role] += w
            if half == 0:
                role_sum_a[role] += z_adv * w
                role_cnt_a[role] += w
            else:
                role_sum_b[role] += z_adv * w
                role_cnt_b[role] += w
            if role not in seen_roles:
                seen_roles.add(role)
                board_items.append((role, star, eq_cnt, cost))

        for bond, cnt in (s.final_bonds or {}).items():
            if int(cnt) >= 2 and bond != "奇兽花园":
                bw = ep_w * (1.0 + 0.15 * min(6, int(cnt) - 2))
                bond_sum[bond] += z_adv * bw
                bond_cnt[bond] += bw
                if half == 0:
                    bond_sum_a[bond] += z_adv * bw
                    bond_cnt_a[bond] += bw
                else:
                    bond_sum_b[bond] += z_adv * bw
                    bond_cnt_b[bond] += bw

        carry_cands = [item for item in board_items if _classify_role(item[0])[0]]
        if carry_cands:
            primary_c = max(
                carry_cands,
                key=lambda x: (
                    1 if (chars.get(x[0]) is not None and is_viable_late_carry(x[0], x[3], chars[x[0]].role_types, chars[x[0]].bonds)) else 0,
                    x[1],
                    x[2],
                    1 if _classify_role(x[0])[3] else 0,
                    x[3],
                    x[0],
                ),
            )[0]
            mb = str(s.main_bond or "").strip()
            allies = [r for r, _st, _eq, _c in board_items if r != primary_c and _is_plausible_pair(primary_c, r, mb)]
            if allies:
                ep_triads.append((half, ep_w, z_adv, primary_c, allies))

    role_marginal: Dict[str, float] = {
        r: float(role_sum[r]) / (float(role_cnt[r]) + 14.0)
        for r in role_cnt
    }
    for half, ep_w, z_adv, primary_c, allies in ep_triads:
        mc = role_marginal.get(primary_c, 0.0)
        for ally in allies:
            ma = role_marginal.get(ally, 0.0)
            residual = z_adv - 0.65 * mc - 0.65 * ma
            key = f"{primary_c}|{ally}" if primary_c < ally else f"{ally}|{primary_c}"
            pair_sum[key] += residual * ep_w
            pair_cnt[key] += ep_w
            if half == 0:
                pair_sum_a[key] += residual * ep_w
                pair_cnt_a[key] += ep_w
            else:
                pair_sum_b[key] += residual * ep_w
                pair_cnt_b[key] += ep_w

    sm = max(0.25, float(scale_mult))

    def _shrink(
        sums: Dict[str, float],
        cnts: Dict[str, float],
        sums_a: Dict[str, float],
        cnts_a: Dict[str, float],
        sums_b: Dict[str, float],
        cnts_b: Dict[str, float],
        *,
        scale: float,
        prior_k: float,
        lo: float,
        hi: float,
        min_cnt: float,
        top_k: Optional[int] = None,
    ) -> Dict[str, float]:
        res: Dict[str, float] = {}
        half_prior = prior_k * 0.55
        for k, c in cnts.items():
            if c < min_cnt:
                continue
            raw_mean = sums[k] / (c + prior_k)
            # 折半一致性防过拟合收缩：若奇偶两半对局符号相反，判定为噪声并压至 0.25x；同号按几何一致度平滑保真
            ca = cnts_a.get(k, 0.0)
            cb = cnts_b.get(k, 0.0)
            stability = 1.0
            if ca >= 2.0 and cb >= 2.0:
                za = sums_a[k] / (ca + half_prior)
                zb = sums_b[k] / (cb + half_prior)
                if za * zb <= 0.0:
                    stability = 0.25
                else:
                    hi_abs = max(abs(za), abs(zb), 1e-6)
                    stability = max(0.45, min(1.0, math.sqrt(abs(za * zb)) / hi_abs))
            v = round(max(lo, min(hi, scale * sm * raw_mean * stability)), 3)
            if abs(v) >= 0.08:
                res[k] = v
        if top_k is not None and len(res) > top_k:
            ordered = sorted(res.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:top_k]
            res = dict(sorted(ordered, key=lambda kv: kv[0]))
        return dict(sorted(res.items(), key=lambda kv: kv[0]))

    disc = discover_high_winrate_combos(
        summaries,
        bundle=data,
        min_archetype_n=max(4, min_combo_n),
        min_triad_n=max(4, min_combo_n),
    )
    combo_bias = {
        k: round(max(1.0, min(28.0, float(v) * sm)), 3)
        for k, v in (disc.get("combo_bias") or {}).items()
    }

    return {
        "role_bias": _shrink(role_sum, role_cnt, role_sum_a, role_cnt_a, role_sum_b, role_cnt_b, scale=18.0, prior_k=14.0, lo=-28.0, hi=32.0, min_cnt=min_role_cnt),
        "bond_bias": _shrink(bond_sum, bond_cnt, bond_sum_a, bond_cnt_a, bond_sum_b, bond_cnt_b, scale=15.0, prior_k=16.0, lo=-22.0, hi=26.0, min_cnt=min_bond_cnt),
        "synergy_bias": _shrink(pair_sum, pair_cnt, pair_sum_a, pair_cnt_a, pair_sum_b, pair_cnt_b, scale=15.0, prior_k=18.0, lo=-16.0, hi=24.0, min_cnt=min_syn_cnt, top_k=60),
        "combo_bias": combo_bias,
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
    all_discovery_summaries: List[SimMatchSummary] = []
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

            # Step 1: 用当前冠军模型跑利用轨迹 + 主动 UCB 探索轨迹（主动发掘欠探索的高胜率角色组合/阵容）
            explore_eps = max(2, min(n_train // 2, int(round(n_train * 0.35))))
            exploit_eps = max(2, n_train - explore_eps)
            train_rollout = _run_with_pool(
                pool_ctx,
                episodes=exploit_eps,
                base_seed=train_seed,
                dna=best_dna,
                model=best_model,
                realism="realistic",
                overrides=cur_overrides,
            )
            explore_scale = max(6.0, 20.0 * (1.0 - 0.65 * ((it - 1) / max(1, n_iters))))
            ucb_model = build_ucb_exploration_model(
                best_model,
                all_discovery_summaries,
                data,
                explore_scale=explore_scale,
            )
            explore_rollout = _run_with_pool(
                pool_ctx,
                episodes=explore_eps,
                base_seed=train_seed + 5_000,
                dna=best_dna,
                model=ucb_model,
                realism="realistic",
                overrides=cur_overrides,
            )
            combined_train_summaries = list(train_rollout["summaries"]) + list(explore_rollout["summaries"])
            all_discovery_summaries.extend(combined_train_summaries)
            train_base_metrics = train_rollout["metrics"]

            # Step 2: 从本轮轨迹增量拟合 + 从累计全量探索池蒸馏低方差候选权重
            trained_model = fit_model_from_episodes(
                combined_train_summaries,
                best_model,
                bundle=data,
                lr=0.38 if it <= 5 else 0.28,
                decay=0.92,
            )
            pool_distilled_model = (
                distill_model_from_pool(
                    all_discovery_summaries,
                    bundle=data,
                    scale_mult=1.0,
                    min_role_cnt=max(3.0, min(8.0, len(all_discovery_summaries) * 0.008)),
                    min_bond_cnt=max(3.0, min(8.0, len(all_discovery_summaries) * 0.008)),
                    min_syn_cnt=max(4.0, min(10.0, len(all_discovery_summaries) * 0.01)),
                    min_combo_n=max(3, min(5, len(all_discovery_summaries) // 250)),
                )
                if it >= 2 and len(all_discovery_summaries) >= 80
                else trained_model
            )

            # Step 3: 在同一训练种子块上构造并评测候选策略（增量模型 + 全量池蒸馏模型 + 退火 DNA 变异）
            mut_scale = max(0.06, 0.16 - 0.01 * (it - 1))
            candidates: List[Tuple[str, Dict[str, float], Dict[str, Any]]] = [
                ("champion_keep", dict(best_dna), best_model),
                ("model_update_only", dict(best_dna), trained_model),
            ]
            if n_pop >= 3 and it >= 2:
                candidates.append(("pool_distilled", dict(best_dna), pool_distilled_model))
            rem_slots = max(0, n_pop - len(candidates))
            for c_idx in range(rem_slots):
                if c_idx == 0 and it >= 2:
                    use_model = pool_distilled_model
                elif c_idx < max(1, rem_slots - 1):
                    use_model = trained_model
                else:
                    use_model = best_model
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

            # Step 4: 双切片防卡死验证门控（50% 固定锚点 + 50% 逐轮轮换未见验证块，防止单种子幸运值锁死后续进化）
            val_half_a = max(5, n_val // 2)
            val_half_b = max(5, n_val - val_half_a)
            val_rot_seed = val_base_seed + 100_000 + it * 1_000

            def _eval_dual_val(dna_v: Dict[str, float], model_v: Dict[str, Any]) -> Dict[str, Any]:
                ma = _run_with_pool(
                    pool_ctx,
                    episodes=val_half_a,
                    base_seed=val_base_seed,
                    dna=dna_v,
                    model=model_v,
                    realism="realistic",
                    overrides=cur_overrides,
                )["metrics"]
                mb = _run_with_pool(
                    pool_ctx,
                    episodes=val_half_b,
                    base_seed=val_rot_seed,
                    dna=dna_v,
                    model=model_v,
                    realism="realistic",
                    overrides=cur_overrides,
                )["metrics"]
                wa = float(val_half_a) / float(val_half_a + val_half_b)
                wb = 1.0 - wa
                return {
                    "episodes": val_half_a + val_half_b,
                    "clear_rate": round(ma["clear_rate"] * wa + mb["clear_rate"] * wb, 4),
                    "sss_rate": round(ma["sss_rate"] * wa + mb["sss_rate"] * wb, 4),
                    "avg_final_hp": round(ma["avg_final_hp"] * wa + mb["avg_final_hp"] * wb, 2),
                    "fitness_score": round(ma["fitness_score"] * wa + mb["fitness_score"] * wb, 3),
                    "avg_penalties": ma.get("avg_penalties", {}),
                }

            val_prev = _eval_dual_val(best_dna, best_model)
            if top_label == "champion_keep":
                val_cand = val_prev
                accepted = False
            else:
                val_cand = _eval_dual_val(cand_dna, cand_model)
                # 双切片盲测 fitness 严格不退步（允许极小平局容差换取通关率提升）则晋级
                accepted = (
                    float(val_cand["fitness_score"]) > float(val_prev["fitness_score"]) + 0.05
                    or (
                        float(val_cand["clear_rate"]) > float(val_prev["clear_rate"]) + 0.005
                        and float(val_cand["fitness_score"]) >= float(val_prev["fitness_score"]) - 0.25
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
            if out_dir is not None:
                ehp_m = cur_overrides.get("enemy_ehp_soft_mult", 1.0)
                print(
                    f"[Iter {it:2d}/{n_iters}] EHPx{ehp_m:.2f} | train={top_train_m['clear_rate']:.3f} | "
                    f"val={active_val['clear_rate']:.3f} (hp={active_val['avg_final_hp']:.1f}) | "
                    f"anchor={anchor_val['clear_rate']:.3f} | winner={top_label} accepted={accepted} "
                    f"({time.perf_counter() - it_t0:.1f}s)",
                    flush=True,
                )
            intensity = next_intensity

        # Step 7: 迭代结束后基于累计全量探索池做多温度离线蒸馏 & 验证集门控择优（严禁偷看 test_base_seed！）
        final_overrides = realism_from_intensity(intensity)
        iterative_best_model = best_model
        distill_scales = (0.70, 1.00, 1.35, 1.75) if n_val >= 40 else (0.85, 1.25)
        distill_candidates: List[Tuple[str, Dict[str, Any]]] = [
            ("iterative_best", iterative_best_model),
        ]
        pool_base_10 = distill_model_from_pool(
            all_discovery_summaries,
            bundle=data,
            scale_mult=1.0,
            min_role_cnt=max(4.0, min(10.0, len(all_discovery_summaries) * 0.006)),
            min_bond_cnt=max(4.0, min(10.0, len(all_discovery_summaries) * 0.006)),
            min_syn_cnt=max(5.0, min(12.0, len(all_discovery_summaries) * 0.008)),
            min_combo_n=max(3, min(5, len(all_discovery_summaries) // 300)),
        )
        for sc in distill_scales:
            m_sc = (
                pool_base_10
                if abs(sc - 1.0) < 1e-6
                else distill_model_from_pool(
                    all_discovery_summaries,
                    bundle=data,
                    scale_mult=sc,
                    min_role_cnt=max(4.0, min(10.0, len(all_discovery_summaries) * 0.006)),
                    min_bond_cnt=max(4.0, min(10.0, len(all_discovery_summaries) * 0.006)),
                    min_syn_cnt=max(5.0, min(12.0, len(all_discovery_summaries) * 0.008)),
                    min_combo_n=max(3, min(5, len(all_discovery_summaries) // 300)),
                )
            )
            distill_candidates.append((f"distill_s{sc:.2f}", m_sc))
        if n_val >= 40:
            distill_candidates.append(
                ("distill_blend50", blend_learned_models(iterative_best_model, pool_base_10, alpha=0.5))
            )

        distill_val_rows: List[Dict[str, Any]] = []
        best_distill_label = "iterative_best"
        best_distill_model = iterative_best_model
        best_distill_fit = -1e9
        best_pure_distill_label = "distill_s1.00"
        best_pure_distill_model = pool_base_10
        best_pure_distill_fit = -1e9

        for d_label, d_model in distill_candidates:
            dm = _run_with_pool(
                pool_ctx,
                episodes=n_val,
                base_seed=val_base_seed,
                dna=best_dna,
                model=d_model,
                realism="realistic",
                overrides=None,
            )["metrics"]
            fit = float(dm["fitness_score"])
            distill_val_rows.append(
                {
                    "label": d_label,
                    "val_realistic_clear_rate": dm["clear_rate"],
                    "val_realistic_avg_hp": dm["avg_final_hp"],
                    "val_realistic_fitness": dm["fitness_score"],
                }
            )
            if fit > best_distill_fit:
                best_distill_fit = fit
                best_distill_label = d_label
                best_distill_model = d_model
            if d_label != "iterative_best" and fit > best_pure_distill_fit:
                best_pure_distill_fit = fit
                best_pure_distill_label = d_label
                best_pure_distill_model = d_model

        if out_dir is not None:
            print(
                f"[DISTILL] Full pool ({len(all_discovery_summaries)} eps) -> "
                f"winner={best_distill_label} (val_fit={best_distill_fit:.3f}), "
                f"best_pure_distill={best_pure_distill_label} (val_fit={best_pure_distill_fit:.3f})",
                flush=True,
            )

        # 严格以验证集结果择优晋级最终冠军模型（不窥探 test_base_seed）
        best_model = best_distill_model

        # 最终未参与任何选优/门控的独立测试集（test_base_seed）
        test_base_realistic = _run_with_pool(
            pool_ctx,
            episodes=n_val,
            base_seed=test_base_seed,
            dna=dict(DEFAULT_POLICY_DNA),
            model=empty_learned_model(),
            realism="realistic",
            overrides=None,
        )["metrics"]
        test_iterative_realistic = _run_with_pool(
            pool_ctx,
            episodes=n_val,
            base_seed=test_base_seed,
            dna=best_dna,
            model=iterative_best_model,
            realism="realistic",
            overrides=None,
        )["metrics"]
        test_distilled_realistic = _run_with_pool(
            pool_ctx,
            episodes=n_val,
            base_seed=test_base_seed,
            dna=best_dna,
            model=best_pure_distill_model,
            realism="realistic",
            overrides=None,
        )["metrics"]
        test_evolved_realistic = (
            test_iterative_realistic
            if best_distill_label == "iterative_best"
            else (
                test_distilled_realistic
                if best_distill_label == best_pure_distill_label
                else _run_with_pool(
                    pool_ctx,
                    episodes=n_val,
                    base_seed=test_base_seed,
                    dna=best_dna,
                    model=best_model,
                    realism="realistic",
                    overrides=None,
                )["metrics"]
            )
        )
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

    # 汇总最受模型青睐的角色 / 羁绊 / 双人协同 / 主动发掘出的高胜率铁三角与完整阵容
    discovered_combos = discover_high_winrate_combos(
        all_discovery_summaries,
        bundle=data,
        min_archetype_n=max(5, n_train // 40),
        min_triad_n=max(4, n_train // 50),
    )
    top_roles = sorted(best_model["role_bias"].items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    bottom_roles = sorted(best_model["role_bias"].items(), key=lambda kv: (kv[1], kv[0]))[:6]
    top_bonds = sorted(best_model["bond_bias"].items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    top_synergies = sorted(best_model["synergy_bias"].items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    top_combos = sorted((best_model.get("combo_bias") or {}).items(), key=lambda kv: (-kv[1], kv[0]))[:12]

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
            "promoted_model_source": best_distill_label,
            "baseline_on_realistic": test_base_realistic,
            "iterative_on_realistic": test_iterative_realistic,
            "distilled_on_realistic": test_distilled_realistic,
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
        "distillation_report": {
            "pool_episodes": len(all_discovery_summaries),
            "promoted_winner": best_distill_label,
            "best_pure_distill": best_pure_distill_label,
            "val_candidates": distill_val_rows,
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
            "combo_count": len(best_model.get("combo_bias") or {}),
            "top_roles": dict(top_roles),
            "bottom_roles": dict(bottom_roles),
            "top_bonds": dict(top_bonds),
            "top_synergies": dict(top_synergies),
            "top_combos": dict(top_combos),
        },
        "discovered_combinations": discovered_combos,
        "history": history,
    }

    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "discovered_lineups.json").write_text(
            json.dumps(discovered_combos, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_p / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_p / "best_model.json").write_text(
            json.dumps(
                {
                    "difficulty": difficulty,
                    "source": best_distill_label,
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
        (out_p / "distilled_model.json").write_text(
            json.dumps(
                {
                    "difficulty": difficulty,
                    "source": best_pure_distill_label,
                    "pool_episodes": len(all_discovery_summaries),
                    "final_intensity": intensity,
                    "final_realism_params": final_overrides,
                    "dna": best_dna,
                    "learned_model": best_pure_distill_model,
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
