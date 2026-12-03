# -*- coding: utf-8 -*-
"""
cw_sim/guide_prior.py - 零硬编码官方攻略结构先验提取与上下文适配度评估器

核心思想（信息论 + 经验贝叶斯，绝不写死任何角色名单）：
1. 从官方精选攻略库（official_curated_lineups.jsonl）自动学习配队结构逻辑（主C + 羁绊/适配辅 + 通辅 + 生存）：
   - 利用香农熵（Shannon Entropy）计算每个非纯主 C 角色跨主羁绊与跨主 C 的分布广度，结合跨羁绊出场占比，
     自动量化「通适度 U(s) ∈ [0, 1]」（例如自然识别缇宝/昔涟/千冶·刃/风堇/藿藿/花火/符玄/开拓者·欢愉等通辅，
     而无需手写任何通辅名单）；
   - 利用平滑点互信息（Smoothed PMI）与条件出场概率 P(s | carry)、P(s | main_bond)，
     自动识别每个专辅/体系拐的真实适配对象与不适配体系（例如刻律德菈在连击/那刻夏/大黑塔/瓦尔特中为强正 PMI，
     而在欢愉/银狼LV.999 中为强负 PMI 且非高熵通辅，自动门控抑制）；
   - 自动统计官方攻略的平均编队比例（纯主C / 羁绊内辅 / 跨羁绊通辅 / 生存位），作为结构先验参考。
2. 攻略只提供「结构与上下文适配先验」，不替代自博弈对真实强度的实证校验（劣质攻略在软惩罚自博弈中会被自然淘汰）。
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

_NON_COMBAT_BONDS = frozenset({"奇兽花园", "治疗", "守护", "护盾", "存护"})
_FARM_TITLE_KEYWORDS = ("成就", "刷分", "刷图鉴", "速刷成就")

# 由 260 份官方攻略香农熵分布自然分界：>= 0.76 为高熵跨体系通辅/通生存
DEFAULT_UNIVERSAL_THRESHOLD = 0.76


def _norm_name(name: Any, char_names: Mapping[str, Any], aliases: Mapping[str, str]) -> str:
    raw = str(name or "").strip().replace("•", "·")
    if not raw:
        return ""
    if raw in char_names:
        return raw
    if raw in aliases and aliases[raw] in char_names:
        return aliases[raw]
    return raw


def _shannon_perplexity(dist: Mapping[str, float]) -> Tuple[float, float]:
    total = sum(v for v in dist.values() if v > 0.0)
    if total <= 0.0 or len(dist) <= 1:
        return 0.0, 1.0
    h = -sum((v / total) * math.log(v / total) for v in dist.values() if v > 0.0)
    return h, math.exp(h)


def build_guide_structure_prior(
    guides_jsonl_path: Path,
    characters_json_path: Path,
    *,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """从官方攻略库自动提炼零硬编码结构先验（通辅熵、条件 PMI、编队角色比例）。"""
    chars_raw = json.loads(Path(characters_json_path).read_text(encoding="utf-8"))
    char_list = chars_raw.get("characters") or []
    char_map: Dict[str, Dict[str, Any]] = {str(c["name"]): c for c in char_list if c.get("name")}
    aliases: Dict[str, str] = {str(k): str(v) for k, v in (chars_raw.get("aliases") or {}).items()}

    raw_lines = Path(guides_jsonl_path).read_text(encoding="utf-8").splitlines()
    guides: List[Dict[str, Any]] = []
    for line in raw_lines:
        s = line.strip()
        if not s:
            continue
        try:
            g = json.loads(s)
        except Exception:
            continue
        title = str(g.get("title") or "")
        if any(kw in title for kw in _FARM_TITLE_KEYWORDS):
            continue
        guides.append(g)

    total_w = 0.0
    role_w: Dict[str, float] = defaultdict(float)
    carry_w: Dict[str, float] = defaultdict(float)
    bond_w: Dict[str, float] = defaultdict(float)
    ally_by_carry: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    ally_by_bond: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    in_bond_w: Dict[str, float] = defaultdict(float)
    out_bond_w: Dict[str, float] = defaultdict(float)

    comp_rows: List[Tuple[int, int, int, int, int]] = []
    used_guides = 0

    for g in guides:
        w = max(0.25, min(3.0, float(g.get("quality_weight") or 1.0)))
        roles: List[str] = []
        fs = g.get("final_stage")
        if isinstance(fs, dict) and fs.get("roles"):
            roles = [_norm_name(r, char_map, aliases) for r in fs["roles"]]
        if not roles:
            roles = [_norm_name(r, char_map, aliases) for r in (g.get("roles") or [])]
        roles = [r for r in dict.fromkeys(roles) if r in char_map]
        if len(roles) < 4:
            continue

        mb = str(g.get("main_bond") or "").strip()
        explicit_carries = [_norm_name(c, char_map, aliases) for c in (g.get("main_carries") or [])]
        explicit_carries = [c for c in explicit_carries if c in char_map]
        if not explicit_carries:
            explicit_carries = [r for r in roles if "主c" in (char_map[r].get("role_types") or ())]
        if not explicit_carries:
            continue

        used_guides += 1
        total_w += w
        primary_c = explicit_carries[0]
        carry_w[primary_c] += w
        if mb:
            bond_w[mb] += w

        for r in roles:
            role_w[r] += w
            if r == primary_c:
                continue
            ally_by_carry[r][primary_c] += w
            if mb:
                ally_by_bond[r][mb] += w
                if mb in (char_map[r].get("bonds") or ()):
                    in_bond_w[r] += w
                else:
                    out_bond_w[r] += w

        n_c = n_in_sup = n_out_sup = n_sus = 0
        for r in roles:
            rts = set(char_map[r].get("role_types") or ())
            bs = set(char_map[r].get("bonds") or ())
            is_sus = ("生存" in rts) or bool({"治疗", "守护"} & bs)
            is_pure_c = ("主c" in rts) and ("辅助" not in rts) and not is_sus
            if is_sus:
                n_sus += 1
            elif is_pure_c:
                n_c += 1
            elif mb and mb in bs:
                n_in_sup += 1
            else:
                n_out_sup += 1
        comp_rows.append((len(roles), n_c, n_in_sup, n_out_sup, n_sus))

    # 1. 计算每个非纯主 C 角色的跨体系通适度 U(s)
    universality: Dict[str, float] = {}
    role_entropy_stats: Dict[str, Dict[str, float]] = {}
    for r, wr in sorted(role_w.items()):
        if wr < 2.0:
            continue
        rts = set(char_map[r].get("role_types") or ())
        bs = set(char_map[r].get("bonds") or ())
        is_sus = ("生存" in rts) or bool({"治疗", "守护"} & bs)
        is_pure_c = ("主c" in rts) and ("辅助" not in rts) and not is_sus
        if is_pure_c:
            continue
        _, eff_c = _shannon_perplexity(ally_by_carry[r])
        _, eff_b = _shannon_perplexity(ally_by_bond[r])
        ib = in_bond_w[r]
        ob = out_bond_w[r]
        cross_ratio = ob / max(1e-6, ib + ob)
        breadth_b = min(1.0, max(0.0, (eff_b - 1.0) / 5.5))
        breadth_c = min(1.0, max(0.0, (eff_c - 1.0) / 8.0))
        conf = wr / (wr + 8.0)
        u_val = round(conf * (0.45 * breadth_b + 0.30 * breadth_c + 0.25 * cross_ratio), 4)
        universality[r] = u_val
        role_entropy_stats[r] = {
            "universality": u_val,
            "weight": round(wr, 2),
            "eff_bonds": round(eff_b, 2),
            "eff_carries": round(eff_c, 2),
            "out_bond_ratio": round(cross_ratio, 4),
        }

    # 2. 计算经验贝叶斯平滑对数提升度（Empirical-Bayes Smoothed Log-Lift / PMI）与条件概率 P(s | carry), P(s | bond)
    #    P_smooth(s | x) = (W(x, s) + prior_alpha * P(s)) / (W(x) + prior_alpha)
    #    Lift(s | x) = log(P_smooth(s | x) / P(s))，天然抗小样本噪声，且在“高频专辅缺席某体系”时给出干净负信号！
    carry_ally_pmi: Dict[str, Dict[str, float]] = {}
    carry_ally_prob: Dict[str, Dict[str, float]] = {}
    prior_alpha_carry = 18.0
    prior_alpha_bond = 24.0
    for c, wc in sorted(carry_w.items()):
        if wc < 6.0:
            continue
        c_pmi: Dict[str, float] = {}
        c_prob: Dict[str, float] = {}
        for s in sorted(universality.keys()):
            ws = role_w.get(s, 0.0)
            if ws < 6.0 or s == c:
                continue
            w_cs = ally_by_carry[s].get(c, 0.0)
            p_s = max(1e-5, ws / max(1e-6, total_w))
            p_smooth = (w_cs + prior_alpha_carry * p_s) / (wc + prior_alpha_carry)
            log_lift = math.log(max(1e-6, p_smooth) / p_s)
            pmi_norm = round(max(-1.0, min(1.0, math.tanh(log_lift * 1.15))), 4)
            prob = round(w_cs / max(1e-6, wc), 4)
            if abs(pmi_norm) >= 0.06 or prob >= 0.12:
                c_pmi[s] = pmi_norm
            if prob >= 0.08:
                c_prob[s] = prob
        if c_pmi:
            carry_ally_pmi[c] = c_pmi
        if c_prob:
            carry_ally_prob[c] = c_prob

    bond_ally_pmi: Dict[str, Dict[str, float]] = {}
    bond_ally_prob: Dict[str, Dict[str, float]] = {}
    for b, wb in sorted(bond_w.items()):
        if wb < 8.0:
            continue
        b_pmi: Dict[str, float] = {}
        b_prob: Dict[str, float] = {}
        for s in sorted(universality.keys()):
            ws = role_w.get(s, 0.0)
            if ws < 6.0:
                continue
            w_bs = ally_by_bond[s].get(b, 0.0)
            p_s = max(1e-5, ws / max(1e-6, total_w))
            p_smooth = (w_bs + prior_alpha_bond * p_s) / (wb + prior_alpha_bond)
            log_lift = math.log(max(1e-6, p_smooth) / p_s)
            pmi_norm = round(max(-1.0, min(1.0, math.tanh(log_lift * 1.15))), 4)
            prob = round(w_bs / max(1e-6, wb), 4)
            if abs(pmi_norm) >= 0.06 or prob >= 0.12:
                b_pmi[s] = pmi_norm
            if prob >= 0.08:
                b_prob[s] = prob
        if b_pmi:
            bond_ally_pmi[b] = b_pmi
        if b_prob:
            bond_ally_prob[b] = b_prob

    # 3. 平均编队结构比例
    n_comp = max(1, len(comp_rows))
    comp_target = {
        "avg_board_size": round(sum(x[0] for x in comp_rows) / n_comp, 2),
        "avg_pure_carries": round(sum(x[1] for x in comp_rows) / n_comp, 2),
        "avg_in_bond_supports": round(sum(x[2] for x in comp_rows) / n_comp, 2),
        "avg_universal_supports": round(sum(x[3] for x in comp_rows) / n_comp, 2),
        "avg_sustains": round(sum(x[4] for x in comp_rows) / n_comp, 2),
    }

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "source": "official_curated_lineups.jsonl",
        "guides_used": used_guides,
        "universal_threshold": DEFAULT_UNIVERSAL_THRESHOLD,
        "composition_target": comp_target,
        "universality": universality,
        "role_entropy_stats": role_entropy_stats,
        "carry_ally_pmi": carry_ally_pmi,
        "carry_ally_prob": carry_ally_prob,
        "bond_ally_pmi": bond_ally_pmi,
        "bond_ally_prob": bond_ally_prob,
    }
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def evaluate_ally_context_compatibility(
    guide_prior: Optional[Mapping[str, Any]],
    ally_name: str,
    *,
    primary_carry: str = "",
    main_bond: str = "",
    shares_combat_bond: bool = False,
    is_sustain: bool = False,
) -> Dict[str, Any]:
    """基于零硬编码攻略熵与 PMI 评估候选辅助/生存位与当前 (主C, 主羁绊) 的上下文适配度。

    返回:
      - `universality`: float ∈ [0, 1]，高熵跨体系通适度（自动识别通辅如缇宝/昔涟/千冶·刃/风堇/藿藿）
      - `is_universal`: bool，是否属于数据自动发现的跨体系通辅/通生存
      - `bias_gate`: float ∈ [0.05, 1.0]，对全局 role_bias 的上下文门控系数（专辅错配时近乎归零，防过拟合泄漏！）
      - `compat_score`: float ∈ [-1.0, +1.0]，结构适配分（正值=同体系/高PMI/高通适度通辅，负值=跨体系无用专辅错配）
      - `status`: "universal" | "matched" | "mismatch" | "neutral"
    """
    if not guide_prior or not ally_name:
        return {
            "universality": 0.5,
            "is_universal": False,
            "bias_gate": 1.0,
            "compat_score": 0.0,
            "status": "neutral",
        }

    u_map = guide_prior.get("universality") or {}
    u_thresh = float(guide_prior.get("universal_threshold", DEFAULT_UNIVERSAL_THRESHOLD))
    u_val = float(u_map.get(ally_name, 0.55 if is_sustain else 0.50))
    is_universal = u_val >= u_thresh

    c_pmi_map = (guide_prior.get("carry_ally_pmi") or {}).get(primary_carry) or {}
    c_prob_map = (guide_prior.get("carry_ally_prob") or {}).get(primary_carry) or {}
    b_pmi_map = (guide_prior.get("bond_ally_pmi") or {}).get(main_bond) or {}
    b_prob_map = (guide_prior.get("bond_ally_prob") or {}).get(main_bond) or {}

    has_c_ctx = bool(primary_carry and primary_carry in (guide_prior.get("carry_ally_pmi") or {}))
    has_b_ctx = bool(main_bond and main_bond in (guide_prior.get("bond_ally_pmi") or {}))

    pmi_c = float(c_pmi_map.get(ally_name, -0.35 if has_c_ctx else 0.0))
    prob_c = float(c_prob_map.get(ally_name, 0.0))
    pmi_b = float(b_pmi_map.get(ally_name, -0.35 if has_b_ctx else 0.0))
    prob_b = float(b_prob_map.get(ally_name, 0.0))

    # 融合主C与主羁绊上下文证据：两者都有时按 0.55(主C)+0.45(主羁绊) 联合评估，避免单边稀疏噪声掩盖强负体系信号
    if has_c_ctx and has_b_ctx:
        joint_pmi = 0.55 * pmi_c + 0.45 * pmi_b
        joint_prob = 0.55 * prob_c + 0.45 * prob_b
    elif has_c_ctx:
        joint_pmi = pmi_c
        joint_prob = prob_c
    elif has_b_ctx:
        joint_pmi = pmi_b
        joint_prob = prob_b
    else:
        joint_pmi = 0.0
        joint_prob = 0.0

    # 1. 高熵跨体系通辅/通生存（如数据自动发现的缇宝/昔涟/千冶·刃/风堇/藿藿/花火/符玄/开拓者·欢愉/丹恒·腾荒）
    if is_universal:
        pos_lift = max(0.0, joint_pmi) * 0.45 + min(0.35, max(prob_c, prob_b) * 0.45)
        compat = round(min(1.0, 0.25 + 0.35 * u_val + pos_lift), 4)
        return {
            "universality": round(u_val, 4),
            "is_universal": True,
            "bias_gate": round(max(0.85, u_val), 4),
            "compat_score": compat,
            "status": "universal",
        }

    # 2. 同战斗羁绊或攻略数据中与当前 (主C, 主羁绊) 存在明确正适配
    if shares_combat_bond or joint_pmi >= 0.14 or (prob_c >= 0.25 and pmi_c >= 0.08) or (prob_b >= 0.28 and pmi_b >= 0.08):
        compat = round(
            min(
                1.0,
                (0.32 if shares_combat_bond else 0.12)
                + max(0.0, joint_pmi, pmi_c * 0.85, pmi_b * 0.85) * 0.58
                + min(0.32, max(prob_c, prob_b) * 0.48),
            ),
            4,
        )
        return {
            "universality": round(u_val, 4),
            "is_universal": False,
            "bias_gate": 1.0,
            "compat_score": compat,
            "status": "matched",
        }

    # 3. 明确跨体系错配：非通辅（U < 阈值）、不共享战斗羁绊、且在官方攻略中与当前主C/主羁绊显著负相关（如刻律德菈落入欢愉/银狼）
    if (has_c_ctx or has_b_ctx) and joint_pmi <= -0.14 and joint_prob < 0.16:
        if is_sustain:
            gate = round(max(0.35, u_val * 0.65), 4)
            compat = round(max(-0.35, joint_pmi * 0.50), 4)
        else:
            spec_strength = max(0.45, 1.0 - max(0.0, u_val - 0.25) * 0.55)
            gate = round(max(0.05, 0.22 * max(0.0, 1.0 + joint_pmi) * u_val), 4)
            compat = round(max(-1.0, joint_pmi * 1.25 * spec_strength), 4)
        return {
            "universality": round(u_val, 4),
            "is_universal": False,
            "bias_gate": gate,
            "compat_score": compat,
            "status": "mismatch",
        }

    # 4. 中性/未充分覆盖组合
    return {
        "universality": round(u_val, 4),
        "is_universal": False,
        "bias_gate": round(max(0.40, u_val), 4),
        "compat_score": round(max(-0.15, min(0.15, joint_pmi * 0.25)), 4),
        "status": "neutral",
    }
