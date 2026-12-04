# -*- coding: utf-8 -*-
# cw_sim/guide_prior.py - zero-hardcoded guide-structure prior (Shannon entropy + smoothed PMI).
from __future__ import annotations

import json; import math; from collections import defaultdict; from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

_NON_COMBAT_BONDS = frozenset({"奇兽花园", "治疗", "守护", "护盾", "存护"}); _FARM_TITLE_KEYWORDS = ("成就", "刷分", "刷图鉴", "速刷成就"); DEFAULT_UNIVERSAL_THRESHOLD = 0.76

def _norm_name(name: Any, char_names: Mapping[str, Any], aliases: Mapping[str, str]) -> str:
    raw = str(name or "").strip().replace("•", "·")
    if not raw: return ""
    if raw in char_names: return raw
    return aliases[raw] if raw in aliases and aliases[raw] in char_names else raw

def _shannon_perplexity(dist: Mapping[str, float]) -> Tuple[float, float]:
    total = sum(v for v in dist.values() if v > 0.0)
    if total <= 0.0 or len(dist) <= 1:
        return 0.0, 1.0
    h = -sum((v / total) * math.log(v / total) for v in dist.values() if v > 0.0); return h, math.exp(h)

def _role_kind(char: Mapping[str, Any]) -> Tuple[bool, bool]:
    rts = set(char.get("role_types") or ()); bs = set(char.get("bonds") or ()); is_sus = ("生存" in rts) or bool({"治疗", "守护"} & bs)
    return is_sus, (("主c" in rts) and ("辅助" not in rts) and not is_sus)

def build_guide_structure_prior(guides_jsonl_path: Path, characters_json_path: Path, *, out_path: Optional[Path] = None) -> Dict[str, Any]:
    chars_raw = json.loads(Path(characters_json_path).read_text(encoding="utf-8"))
    char_map: Dict[str, Dict[str, Any]] = {str(c["name"]): c for c in (chars_raw.get("characters") or []) if c.get("name")}
    aliases: Dict[str, str] = {str(k): str(v) for k, v in (chars_raw.get("aliases") or {}).items()}; guides: List[Dict[str, Any]] = []
    for line in Path(guides_jsonl_path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            g = json.loads(s)
        except Exception:
            continue
        if not any(kw in str(g.get("title") or "") for kw in _FARM_TITLE_KEYWORDS):
            guides.append(g)

    total_w = 0.0; role_w: Dict[str, float] = defaultdict(float); carry_w: Dict[str, float] = defaultdict(float); bond_w: Dict[str, float] = defaultdict(float)
    ally_by_carry: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float)); ally_by_bond: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    in_bond_w: Dict[str, float] = defaultdict(float); out_bond_w: Dict[str, float] = defaultdict(float); comp_rows: List[Tuple[int, int, int, int, int]] = []; used_guides = 0

    for g in guides:
        w = max(0.25, min(3.0, float(g.get("quality_weight") or 1.0))); fs = g.get("final_stage")
        roles = [_norm_name(r, char_map, aliases) for r in fs["roles"]] if isinstance(fs, dict) and fs.get("roles") else []
        if not roles:
            roles = [_norm_name(r, char_map, aliases) for r in (g.get("roles") or [])]
        roles = [r for r in dict.fromkeys(roles) if r in char_map]
        if len(roles) < 4:
            continue
        mb = str(g.get("main_bond") or "").strip(); carries = [c for c in (_norm_name(c, char_map, aliases) for c in (g.get("main_carries") or [])) if c in char_map]
        if not carries:
            carries = [r for r in roles if "主c" in (char_map[r].get("role_types") or ())]
        if not carries:
            continue
        used_guides += 1; total_w += w; primary_c = carries[0]; carry_w[primary_c] += w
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
            is_sus, is_pure_c = _role_kind(char_map[r])
            if is_sus:
                n_sus += 1
            elif is_pure_c:
                n_c += 1
            elif mb and mb in set(char_map[r].get("bonds") or ()):
                n_in_sup += 1
            else:
                n_out_sup += 1
        comp_rows.append((len(roles), n_c, n_in_sup, n_out_sup, n_sus))

    universality: Dict[str, float] = {}; role_entropy_stats: Dict[str, Dict[str, float]] = {}
    for r, wr in sorted(role_w.items()):
        if wr < 2.0 or _role_kind(char_map[r])[1]:
            continue
        _, eff_c = _shannon_perplexity(ally_by_carry[r]); _, eff_b = _shannon_perplexity(ally_by_bond[r]); ib, ob = in_bond_w[r], out_bond_w[r]; cross_ratio = ob / max(1e-6, ib + ob)
        breadth_b = min(1.0, max(0.0, (eff_b - 1.0) / 5.5)); breadth_c = min(1.0, max(0.0, (eff_c - 1.0) / 8.0))
        u_val = round((wr / (wr + 8.0)) * (0.45 * breadth_b + 0.30 * breadth_c + 0.25 * cross_ratio), 4); universality[r] = u_val
        role_entropy_stats[r] = {"universality": u_val, "weight": round(wr, 2), "eff_bonds": round(eff_b, 2), "eff_carries": round(eff_c, 2), "out_bond_ratio": round(cross_ratio, 4)}

    carry_ally_pmi: Dict[str, Dict[str, float]] = {}; carry_ally_prob: Dict[str, Dict[str, float]] = {}; prior_alpha_carry = 18.0; prior_alpha_bond = 24.0
    for c, wc in sorted(carry_w.items()):
        if wc < 6.0:
            continue
        c_pmi: Dict[str, float] = {}; c_prob: Dict[str, float] = {}
        for s in sorted(universality):
            ws = role_w.get(s, 0.0)
            if ws < 6.0 or s == c:
                continue
            w_cs = ally_by_carry[s].get(c, 0.0); p_s = max(1e-5, ws / max(1e-6, total_w)); log_lift = math.log(max(1e-6, (w_cs + prior_alpha_carry * p_s) / (wc + prior_alpha_carry)) / p_s)
            pmi_norm = round(max(-1.0, min(1.0, math.tanh(log_lift * 1.15))), 4); prob = round(w_cs / max(1e-6, wc), 4)
            if abs(pmi_norm) >= 0.06 or prob >= 0.12:
                c_pmi[s] = pmi_norm
            if prob >= 0.08:
                c_prob[s] = prob
        if c_pmi:
            carry_ally_pmi[c] = c_pmi
        if c_prob:
            carry_ally_prob[c] = c_prob

    bond_ally_pmi: Dict[str, Dict[str, float]] = {}; bond_ally_prob: Dict[str, Dict[str, float]] = {}
    for b, wb in sorted(bond_w.items()):
        if wb < 8.0:
            continue
        b_pmi: Dict[str, float] = {}; b_prob: Dict[str, float] = {}
        for s in sorted(universality):
            ws = role_w.get(s, 0.0)
            if ws < 6.0:
                continue
            w_bs = ally_by_bond[s].get(b, 0.0); p_s = max(1e-5, ws / max(1e-6, total_w)); log_lift = math.log(max(1e-6, (w_bs + prior_alpha_bond * p_s) / (wb + prior_alpha_bond)) / p_s)
            pmi_norm = round(max(-1.0, min(1.0, math.tanh(log_lift * 1.15))), 4); prob = round(w_bs / max(1e-6, wb), 4)
            if abs(pmi_norm) >= 0.06 or prob >= 0.12:
                b_pmi[s] = pmi_norm
            if prob >= 0.08:
                b_prob[s] = prob
        if b_pmi:
            bond_ally_pmi[b] = b_pmi
        if b_prob:
            bond_ally_prob[b] = b_prob

    n_comp = max(1, len(comp_rows))
    payload: Dict[str, Any] = {"schema_version": "1.0", "source": "official_curated_lineups.jsonl", "guides_used": used_guides, "universal_threshold": DEFAULT_UNIVERSAL_THRESHOLD,
        "composition_target": { "avg_board_size": round(sum(x[0] for x in comp_rows) / n_comp, 2), "avg_pure_carries": round(sum(x[1] for x in comp_rows) / n_comp, 2),
            "avg_in_bond_supports": round(sum(x[2] for x in comp_rows) / n_comp, 2), "avg_universal_supports": round(sum(x[3] for x in comp_rows) / n_comp, 2),
            "avg_sustains": round(sum(x[4] for x in comp_rows) / n_comp, 2)}, "universality": universality, "role_entropy_stats": role_entropy_stats, "carry_ally_pmi": carry_ally_pmi,
        "carry_ally_prob": carry_ally_prob, "bond_ally_pmi": bond_ally_pmi, "bond_ally_prob": bond_ally_prob}
    if out_path is not None:
        out_p = Path(out_path); out_p.parent.mkdir(parents=True, exist_ok=True); out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload

_ALLY_COMPAT_CACHE: Dict[Tuple[int, str, str, str, bool, bool], Tuple[Any, Dict[str, Any]]] = {}
_NEUTRAL_ALLY_COMPAT: Dict[str, Any] = {"universality": 0.5, "is_universal": False, "bias_gate": 1.0, "compat_score": 0.0, "status": "neutral"}

def evaluate_ally_context_compatibility(guide_prior: Optional[Mapping[str, Any]], ally_name: str, *, primary_carry: str = "", main_bond: str = "", shares_combat_bond: bool = False,
                                        is_sustain: bool = False) -> Dict[str, Any]:
    if not guide_prior or not ally_name:
        return _NEUTRAL_ALLY_COMPAT
    ck = (id(guide_prior), ally_name, primary_carry, main_bond, shares_combat_bond, is_sustain)
    hit = _ALLY_COMPAT_CACHE.get(ck)
    if hit is not None and hit[0] is guide_prior:
        return hit[1]
    res = _evaluate_ally_context_compatibility_impl(guide_prior, ally_name, primary_carry, main_bond, shares_combat_bond, is_sustain)
    if len(_ALLY_COMPAT_CACHE) > 16384:
        _ALLY_COMPAT_CACHE.clear()
    _ALLY_COMPAT_CACHE[ck] = (guide_prior, res)
    return res

def _evaluate_ally_context_compatibility_impl(guide_prior: Mapping[str, Any], ally_name: str, primary_carry: str, main_bond: str, shares_combat_bond: bool, is_sustain: bool) -> Dict[str, Any]:
    u_map = guide_prior.get("universality") or {}; u_thresh = float(guide_prior.get("universal_threshold", DEFAULT_UNIVERSAL_THRESHOLD))
    u_val = float(u_map.get(ally_name, 0.55 if is_sustain else 0.50)); is_universal = u_val >= u_thresh; c_all = guide_prior.get("carry_ally_pmi") or {}
    b_all = guide_prior.get("bond_ally_pmi") or {}; c_pmi_map = c_all.get(primary_carry) or {}; c_prob_map = (guide_prior.get("carry_ally_prob") or {}).get(primary_carry) or {}
    b_pmi_map = b_all.get(main_bond) or {}; b_prob_map = (guide_prior.get("bond_ally_prob") or {}).get(main_bond) or {}; has_c_ctx = bool(primary_carry and primary_carry in c_all)
    has_b_ctx = bool(main_bond and main_bond in b_all); pmi_c = float(c_pmi_map.get(ally_name, -0.35 if has_c_ctx else 0.0)); prob_c = float(c_prob_map.get(ally_name, 0.0))
    pmi_b = float(b_pmi_map.get(ally_name, -0.35 if has_b_ctx else 0.0)); prob_b = float(b_prob_map.get(ally_name, 0.0))
    if has_c_ctx and has_b_ctx:
        joint_pmi, joint_prob = 0.55 * pmi_c + 0.45 * pmi_b, 0.55 * prob_c + 0.45 * prob_b
    elif has_c_ctx:
        joint_pmi, joint_prob = pmi_c, prob_c
    elif has_b_ctx:
        joint_pmi, joint_prob = pmi_b, prob_b
    else:
        joint_pmi = joint_prob = 0.0
    if is_universal:
        pos_lift = max(0.0, joint_pmi) * 0.45 + min(0.35, max(prob_c, prob_b) * 0.45)
        return {"universality": round(u_val, 4), "is_universal": True, "bias_gate": round(max(0.85, u_val), 4),
                "compat_score": round(min(1.0, 0.25 + 0.35 * u_val + pos_lift), 4), "status": "universal"}
    if shares_combat_bond or joint_pmi >= 0.14 or (prob_c >= 0.25 and pmi_c >= 0.08) or (prob_b >= 0.28 and pmi_b >= 0.08):
        compat = round(min(1.0, (0.32 if shares_combat_bond else 0.12) + max(0.0, joint_pmi, pmi_c * 0.85, pmi_b * 0.85) * 0.58 + min(0.32, max(prob_c, prob_b) * 0.48)), 4)
        return {"universality": round(u_val, 4), "is_universal": False, "bias_gate": 1.0, "compat_score": compat, "status": "matched"}
    if (has_c_ctx or has_b_ctx) and joint_pmi <= -0.14 and joint_prob < 0.16:
        if is_sustain:
            gate = round(max(0.35, u_val * 0.65), 4); compat = round(max(-0.35, joint_pmi * 0.50), 4)
        else:
            spec_strength = max(0.45, 1.0 - max(0.0, u_val - 0.25) * 0.55); gate = round(max(0.05, 0.22 * max(0.0, 1.0 + joint_pmi) * u_val), 4)
            compat = round(max(-1.0, joint_pmi * 1.25 * spec_strength), 4)
        return {"universality": round(u_val, 4), "is_universal": False, "bias_gate": gate, "compat_score": compat, "status": "mismatch"}
    return {"universality": round(u_val, 4), "is_universal": False, "bias_gate": round(max(0.40, u_val), 4), "compat_score": round(max(-0.15, min(0.15, joint_pmi * 0.25)), 4), "status": "neutral"}
