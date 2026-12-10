# -*- coding: utf-8 -*-
"""core/ml/iterative_awr_v3.py - 货币战争 3.0 Iterative AWR / DAgger 高难自博弈巩固管线。

特性：
1. 引入与货币战争非线性怪物血量曲线（1-1:100 -> 2-1:220 -> 3-1:400 -> 3-7:1101）及高难档位（A8_20 -> A8_35 -> A8_50）对齐的超线性惩罚；
2. 采用纯属性驱动（零硬编码角色名）的强力顺序式专家策略执行 DAgger 纠偏与负样本对比，覆盖换阵升级（retract/sell_field+deploy）、前排/后排站位、备战席清理、10 级节奏与 3-7 首领冲刺；
3. 从已有权重热启动，在 standard + A8_20 + A8_35 + A8_50 多档位与多账号配置上联合巩固，并在独立未见种子集上做客观闭环评测。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    torch = None  # type: ignore[assignment]
    DataLoader = TensorDataset = None  # type: ignore[assignment]

from core.decision.unified_v3_guard import (
    OFF_BUY_SLOT,
    OFF_DEPLOY,
    OFF_EQUIP_PAIR,
    OFF_MACRO,
    OFF_MODAL_PICK,
    OFF_RETRACT,
    OFF_SELL_BENCH,
    OFF_SELL_FIELD,
    OFF_SWAP_ZONE,
    OFF_WRENCH_DETACH,
    UNIFIED_ACTION_DIM,
    build_unified_affordance_mask,
    decode_unified_action,
)
from core.ml.train_unified_policy_v3 import (
    _compute_batch_loss,
    evaluate_cw_sim_rollout,
    load_distill_tensors,
)
from core.ml.unified_policy_v3 import (
    UnifiedPolicyV3OnnxRunner,
    UnifiedSequentialPolicyV3,
    encode_observation_to_v3_tensors,
    export_unified_policy_v3_onnx,
)
from cw_sim.agents import HeuristicSelfPlayAgent
from cw_sim.combat_model import is_defensive_or_support_item, match_cross_row_rule
from cw_sim.data_loader import load_sim_data
from cw_sim.environment import SimConfig, StandaloneCurrencyWarEnv

# Non-linear monster HP scaling pressure weights aligned with stage_power_curve (100 -> 220 -> 400 -> 1101)
_PLANE_NONLINEAR_PENALTY = {1: 1.0, 2: 1.80, 3: 3.30}

_CHARACTERS_SSOT_CACHE: Optional[Dict[str, Dict[str, Any]]] = None


def _get_characters_ssot() -> Dict[str, Dict[str, Any]]:
    """Load atomic character SSOT table (data-driven trap/banned_auto flags, zero hardcoded names)."""
    global _CHARACTERS_SSOT_CACHE
    if _CHARACTERS_SSOT_CACHE is not None:
        return _CHARACTERS_SSOT_CACHE
    out: Dict[str, Dict[str, Any]] = {}
    p = Path(__file__).resolve().parents[2] / "data" / "ssot" / "characters_ssot.json"
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            chars = raw.get("characters") if isinstance(raw, dict) else {}
            if isinstance(chars, dict):
                for k, v in chars.items():
                    if isinstance(v, dict) and str(k).strip():
                        out[str(k).strip()] = v
        except Exception:
            pass
    _CHARACTERS_SSOT_CACHE = out
    return out


def make_two_layer_ui_augmented_mask(
    base_mask: np.ndarray,
    chosen_idx: int,
    *,
    step_parity: int = 0,
) -> Optional[np.ndarray]:
    """Project flat cw_sim board_prep mask into live two-layer mutually-exclusive UI mask.

    Matches unified_v3_bridge.py:
    - shop_overlay: buy_slot[0..4], buy_exp, refresh_shop, toggle_shop_lock, end_prep (close shop).
    - board_prep (folded): deploy, retract, swap_zone, sell_field, sell_bench, equip_pair, wrench_detach, buy_exp, end_prep.
    Returns None if chosen_idx is modal/confirm or projection produces no mask difference.
    """
    if base_mask.shape[0] != UNIFIED_ACTION_DIM:
        return None
    if not (0 <= chosen_idx < UNIFIED_ACTION_DIM) or float(base_mask[chosen_idx]) < 0.5:
        return None
    if OFF_MODAL_PICK <= chosen_idx < OFF_EQUIP_PAIR or chosen_idx in (OFF_MACRO + 3, OFF_MACRO + 5):
        return None

    aug = np.array(base_mask, dtype=np.float32, copy=True)
    is_shop_only = (OFF_BUY_SLOT <= chosen_idx < OFF_SELL_FIELD) or (chosen_idx in (OFF_MACRO + 1, OFF_MACRO + 2))
    is_board_only = (OFF_SELL_FIELD <= chosen_idx < OFF_MODAL_PICK) or (chosen_idx >= OFF_EQUIP_PAIR) or (chosen_idx == OFF_MACRO + 4)

    if is_shop_only or (chosen_idx == OFF_MACRO + 0 and (step_parity % 2 == 0)):
        # shop_overlay view: mask out all board/bag/sell/equip actions
        aug[OFF_SELL_FIELD:OFF_MODAL_PICK] = 0.0
        aug[OFF_EQUIP_PAIR:] = 0.0
    elif is_board_only or chosen_idx == OFF_MACRO + 0:
        # board_prep folded view: mask out shop buy/refresh/lock actions
        aug[OFF_BUY_SLOT:OFF_SELL_FIELD] = 0.0
        aug[OFF_MACRO + 1] = 0.0
        aug[OFF_MACRO + 2] = 0.0
    else:
        return None

    if float(aug[chosen_idx]) < 0.5:
        return None
    if np.array_equal(aug, base_mask):
        return None
    return aug


def _difficulty_weight(difficulty: str) -> float:
    d = str(difficulty or "A8_20")
    if d == "standard":
        return 1.10
    if d.startswith("A8_") and d[3:].isdigit():
        lvl = int(d[3:])
        if lvl <= 20:
            return 1.35
        return min(2.10, 1.35 + 0.02 * (lvl - 20))
    return 1.20


_EMBLEM_TECH_CACHE: Optional[Dict[str, Dict[str, Any]]] = None
_CHAR_EQUIP_PRIOR_CACHE: Optional[Dict[str, Dict[str, Any]]] = None
_POS_TECH_PRIOR_CACHE: Optional[Dict[str, Any]] = None


def _get_positioning_tech_priors() -> Dict[str, Any]:
    """Load SSOT community cross-row positioning rules & equipment role classification (zero hardcoding)."""
    global _POS_TECH_PRIOR_CACHE
    if _POS_TECH_PRIOR_CACHE is not None:
        return _POS_TECH_PRIOR_CACHE
    out: Dict[str, Any] = {"pure_dps_only": set(), "cross_row_rules": []}
    try:
        pp = Path(__file__).resolve().parents[2] / "data" / "ml" / "priors" / "positioning_tech_priors.json"
        if pp.is_file():
            raw = json.loads(pp.read_text(encoding="utf-8"))
            cls = raw.get("equipment_role_classification") or {}
            out["pure_dps_only"] = {str(x).strip() for x in (cls.get("pure_dps_only") or ()) if str(x).strip()}
            out["cross_row_rules"] = [r for r in (raw.get("cross_row_rules") or ()) if isinstance(r, dict)]
    except Exception:
        pass
    _POS_TECH_PRIOR_CACHE = out
    return out


def _get_emblem_tech_matrix() -> Dict[str, Dict[str, Any]]:
    global _EMBLEM_TECH_CACHE
    if _EMBLEM_TECH_CACHE is not None:
        return _EMBLEM_TECH_CACHE
    out: Dict[str, Dict[str, Any]] = {}
    try:
        ep = Path(__file__).resolve().parents[2] / "data" / "ml" / "priors" / "emblem_synergy_priors.json"
        if ep.is_file():
            raw = json.loads(ep.read_text(encoding="utf-8"))
            for row in (raw.get("emblem_tech_matrix") or ()):
                if not isinstance(row, dict):
                    continue
                en = str(row.get("emblem") or "").strip()
                if en:
                    pte: Dict[str, set] = {}
                    for pk, pv in (row.get("partner_tech_equips") or {}).items():
                        if isinstance(pv, (list, tuple, set)):
                            pte[str(pk).strip()] = {str(x).strip() for x in pv if str(x).strip()}
                    out[en] = {
                        "priority": str(row.get("priority") or "A").upper(),
                        "bond": str(row.get("bond") or "").strip(),
                        "core_partners": {str(x).strip() for x in (row.get("core_partners") or ()) if str(x).strip()},
                        "best_carriers": {str(x).strip() for x in (row.get("best_carriers") or ()) if str(x).strip()},
                        "partner_tech_equips": pte,
                    }
    except Exception:
        pass
    _EMBLEM_TECH_CACHE = out
    return out


def _get_character_equipment_priors() -> Dict[str, Dict[str, Any]]:
    """Load SSOT community character BIS & conditional bond equipment pairings (zero hardcoding)."""
    global _CHAR_EQUIP_PRIOR_CACHE
    if _CHAR_EQUIP_PRIOR_CACHE is not None:
        return _CHAR_EQUIP_PRIOR_CACHE
    out: Dict[str, Dict[str, Any]] = {}
    try:
        cp = Path(__file__).resolve().parents[2] / "data" / "character_equipment.json"
        if cp.is_file():
            raw = json.loads(cp.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for nm, row in raw.items():
                    if not isinstance(row, dict):
                        continue
                    opt = [str(x).strip() for x in (row.get("optimal_advanced_equipments") or ()) if str(x).strip()]
                    cond: Dict[str, set] = {}
                    for ck, cv in (row.get("conditional_bond_equips") or {}).items():
                        if isinstance(cv, (list, tuple, set)):
                            cond[str(ck).strip()] = {str(x).strip() for x in cv if str(x).strip()}
                    out[str(nm).strip()] = {
                        "opt": opt,
                        "opt_rank": {it: i for i, it in enumerate(opt)},
                        "cond": cond,
                        "is_zero_dps_support": bool(row.get("is_zero_dps_support", False)),
                        "has_ult_in_default_row": bool(row.get("has_ult_in_default_row", True)),
                        "forbidden_equips": {str(x).strip() for x in (row.get("forbidden_equips") or ()) if str(x).strip()},
                    }
    except Exception:
        pass
    _CHAR_EQUIP_PRIOR_CACHE = out
    return out


_ORACLE_AGENT_CACHE: Dict[int, HeuristicSelfPlayAgent] = {}


def _get_oracle_agent(env: StandaloneCurrencyWarEnv) -> HeuristicSelfPlayAgent:
    eid = id(env)
    ag = _ORACLE_AGENT_CACHE.get(eid)
    if ag is None:
        if len(_ORACLE_AGENT_CACHE) > 64:
            _ORACLE_AGENT_CACHE.clear()
        ag = HeuristicSelfPlayAgent()
        ag.on_match_start(env)
        _ORACLE_AGENT_CACHE[eid] = ag
    return ag


def _oracle_action_for_env(env: StandaloneCurrencyWarEnv, obs: Dict[str, Any], mask: List[float]) -> int:
    """将 100% 通关率的 HeuristicSelfPlayAgent 精准桥接到 173 维统一顺序动作空间（全档位 standard~A8_50 专家教师）。"""
    ag = _get_oracle_agent(env)
    aff = str(obs.get("affordance") or "board_prep")
    if aff == "card_modal_pick":
        opts = list(obs.get("modal_options") or ())
        kind = str(obs.get("modal_kind") or "")
        if mask[OFF_MACRO + 3] > 0.5 and opts and ag.should_refresh_modal(kind, opts, env):
            return OFF_MACRO + 3
        if opts:
            chosen = ag.choose_modal_card(kind, opts, env)
            for i, opt in enumerate(opts[:4]):
                if opt is chosen and mask[OFF_MODAL_PICK + i] > 0.5:
                    return OFF_MODAL_PICK + i
            for i in range(min(4, len(opts))):
                if mask[OFF_MODAL_PICK + i] > 0.5:
                    return OFF_MODAL_PICK + i
        return OFF_MACRO + 5

    if aff != "board_prep":
        return OFF_MACRO + 5

    field_units = env.field_units
    bench_units = env.bench_units
    plane = int(obs.get("plane", 1) or 1)
    ag._update_main_bond(env)
    st = ag._build_env_state(env, plane)

    # 1. Frontline safety: prevent empty frontline
    front_units = [u for u in field_units if u.zone == "front"]
    if field_units and not front_units:
        best_sw, best_sw_sc = -1, -1e9
        for i, u in enumerate(field_units[:10]):
            if mask[OFF_SWAP_ZONE + i] < 0.5:
                continue
            is_sustain = any(("生存" in rt or "治疗" in rt or "守护" in rt) for rt in u.role_types)
            sc = (14.0 if u.preferred_row == "front" else 0.0) + (8.0 if is_sustain else 0.0) + u.star * 3.0 + u.cost * 1.5
            if sc > best_sw_sc:
                best_sw_sc, best_sw = sc, i
        if best_sw >= 0:
            return OFF_SWAP_ZONE + best_sw

    # 1.5 Data-driven community cross-row positioning (SSOT positioning_tech_priors.json, zero hardcoding)
    if field_units:
        primary_carry_pos = ag._resolve_primary_carry(env, plane=plane, state=st)
        active_bond_counts = env.active_bonds() if hasattr(env, "active_bonds") else {}
        boss_ctx = str(obs.get("upcoming_boss") or obs.get("boss_name") or getattr(env, "upcoming_boss", "") or "")
        affixes_ctx = list(obs.get("affixes") or getattr(env, "active_affixes", ()) or ())
        for i, u in enumerate(field_units[:10]):
            if mask[OFF_SWAP_ZONE + i] < 0.5:
                continue
            rule = match_cross_row_rule(
                u, field_units, active_bond_counts,
                boss_name=boss_ctx, active_affixes=affixes_ctx, primary_carry=primary_carry_pos,
            )
            if rule is None:
                continue
            want_zone = str(rule.get("target_zone") or "").strip()
            if want_zone not in ("front", "back") or want_zone == u.zone:
                continue
            # Never empty frontline when swapping front -> back
            if u.zone == "front" and len(front_units) <= 1:
                continue
            # Never exceed 4 front units when swapping back -> front
            if u.zone == "back" and len(front_units) >= 4:
                continue
            return OFF_SWAP_ZONE + i

    # 2. Deploy best non-duplicate bench unit whenever pop < max_pop
    field_names = {u.role_name for u in field_units}
    if env.current_pop < env.max_pop and bench_units:
        best_dp, best_dp_sc = -1, -1e9
        for i, u in enumerate(bench_units[:9]):
            if mask[OFF_DEPLOY + i] < 0.5:
                continue
            if u.role_name in field_names and not getattr(env.config, "allow_duplicate_deploy", False):
                continue
            sc = ag._score_unit(u, env, plane=plane, _state=st)
            if sc > best_dp_sc:
                best_dp_sc, best_dp = sc, i
        if best_dp >= 0:
            return OFF_DEPLOY + best_dp

    # 3. Board Upgrade: replace weak field unit when a non-duplicate bench unit scores >= +15 higher
    if env.current_pop >= env.max_pop and bench_units and field_units:
        cands = [(i, u, ag._score_unit(u, env, plane=plane, _state=st)) for i, u in enumerate(bench_units[:9]) if u.role_name not in field_names]
        if cands:
            _, _, best_b_sc = max(cands, key=lambda x: x[2])
            f_scored = [
                (fi, u, ag._score_unit(u, env, plane=plane, _state=st))
                for fi, u in enumerate(field_units[:10])
                if mask[OFF_RETRACT + fi] > 0.5 or mask[OFF_SELL_FIELD + fi] > 0.5
            ]
            if f_scored:
                weak_fi, wu, weak_f_sc = min(f_scored, key=lambda x: x[2])
                if best_b_sc >= weak_f_sc + 15.0:
                    if len(bench_units) < env.config.bench_size and mask[OFF_RETRACT + weak_fi] > 0.5:
                        return OFF_RETRACT + weak_fi
                    if mask[OFF_SELL_FIELD + weak_fi] > 0.5 and wu.star == 1:
                        return OFF_SELL_FIELD + weak_fi

    # 3.5 Wrench Detach: reclaim offensive advanced items from weaker non-carry units when primary carry needs items
    if env.wrench_count > 0 and len(env.bag_items) <= 8 and field_units:
        primary_carry_w = ag._resolve_primary_carry(env, plane=plane, state=st)
        if primary_carry_w is not None and len(primary_carry_w.equipped_items) < 3:
            for ui, u in enumerate(field_units[:10]):
                if mask[OFF_WRENCH_DETACH + ui] < 0.5 or u.uid == primary_carry_w.uid:
                    continue
                has_off_adv = any(
                    ((it in env.bundle.advanced_items) or str(it).endswith("·特权") or (str(it) in _get_emblem_tech_matrix() and _get_emblem_tech_matrix()[str(it)]["priority"].startswith("S")))
                    and not is_defensive_or_support_item(it, u.role_name, u.effective_bonds)
                    for it in u.equipped_items
                )
                if has_off_adv and (u.star < primary_carry_w.star or u.cost < primary_carry_w.cost):
                    return OFF_WRENCH_DETACH + ui

    # 4. Equip bag items using SSOT community BIS, conditional bond/partner tech, and synthesis
    if env.bag_items and field_units:
        primary_carry = ag._resolve_primary_carry(env, plane=plane, state=st)
        basic_set = set(env.bundle.basic_items)
        emblem_map = getattr(env.bundle, "emblems", None) or {}
        char_eq_priors = _get_character_equipment_priors()
        pos_tech_priors = _get_positioning_tech_priors()
        pure_dps_only_set = pos_tech_priors.get("pure_dps_only") or set()
        emblem_tech_all = _get_emblem_tech_matrix()
        active_bond_counts_eq = env.active_bonds() if hasattr(env, "active_bonds") else {}
        boss_ctx_eq = str(obs.get("upcoming_boss") or obs.get("boss_name") or getattr(env, "upcoming_boss", "") or "")
        affixes_ctx_eq = list(obs.get("affixes") or getattr(env, "active_affixes", ()) or ())
        active_field_bonds = {b for u in field_units for b in (u.effective_bonds or ())}
        held_embs_eq = {
            str(x)
            for x in (list(env.bag_items) + [e for u in (field_units + bench_units) for e in u.equipped_items])
            if str(x) in emblem_tech_all
        }
        best_eq, best_eq_sc = -1, -1e9
        for bi, it in enumerate(env.bag_items[:10]):
            is_emblem = ag._is_emblem_item(it, env)
            emblem_bond = str(emblem_map.get(it, "") or "") if is_emblem else ""
            is_priv = str(it).endswith("·特权")
            base_it = str(it)[:-3] if is_priv else str(it)
            is_adv = (base_it in env.bundle.advanced_items) or is_priv
            emblem_tech_info = emblem_tech_all.get(str(it)) if is_emblem else None
            is_s_tech_emblem = bool(emblem_tech_info and emblem_tech_info["priority"].startswith("S"))
            for ui, u in enumerate(field_units[:10]):
                aidx = OFF_EQUIP_PAIR + bi * 10 + ui
                if mask[aidx] < 0.5:
                    continue
                unsuitable = ag._is_item_unsuitable_for_unit(it, u, env)
                can_synth = (it in basic_set) and any(
                    ex in basic_set and tuple(sorted((it, ex))) in env.bundle.synthesis_recipes
                    for ex in u.equipped_items
                )
                is_pc = (primary_carry is not None and u.uid == primary_carry.uid)
                is_def_sup = is_defensive_or_support_item(it, u.role_name, u.effective_bonds)
                # Community SSOT rank-weighted BIS, conditional bond/partner tech, and zero-DPS guard
                ceq = char_eq_priors.get(u.role_name) or {}
                pos_rule_u = match_cross_row_rule(
                    u, field_units, active_bond_counts_eq,
                    boss_name=boss_ctx_eq, active_affixes=affixes_ctx_eq, primary_carry=primary_carry,
                )
                rule_rec_u = set(pos_rule_u.get("recommended_equips_in_target_row") or ()) if (pos_rule_u and u.zone == pos_rule_u.get("target_zone")) else set()
                rule_forbid_u = set(pos_rule_u.get("forbidden_equips_in_target_row") or ()) if (pos_rule_u and u.zone == pos_rule_u.get("target_zone")) else set()
                opt_rank = (ceq.get("opt_rank") or {}).get(base_it)
                bis_bonus = 0.0
                if opt_rank == 0:
                    bis_bonus = 46.0
                elif opt_rank == 1:
                    bis_bonus = 30.0
                elif opt_rank == 2:
                    bis_bonus = 18.0
                elif opt_rank is not None:
                    bis_bonus = 9.0
                if base_it in rule_rec_u:
                    bis_bonus = max(bis_bonus, 30.0)
                cond_bonus = 0.0
                for c_key, c_items in (ceq.get("cond") or {}).items():
                    if base_it in c_items and any(b and b in c_key for b in active_field_bonds):
                        cond_bonus = max(cond_bonus, 26.0)
                        break
                for he in held_embs_eq:
                    pte = (emblem_tech_all[he].get("partner_tech_equips") or {}).get(u.role_name)
                    if pte and base_it in pte:
                        cond_bonus = max(cond_bonus, 28.0)
                        break
                is_zero_dps_u = bool(ceq.get("is_zero_dps_support", False))
                role_forbid_u = (ceq.get("forbidden_equips") or set()) | rule_forbid_u
                is_forbidden_eq = bool(
                    (not is_emblem)
                    and (base_it not in rule_rec_u)
                    and (cond_bonus <= 0.0)
                    and ((base_it in role_forbid_u) or (is_zero_dps_u and base_it in pure_dps_only_set))
                )
                if is_forbidden_eq:
                    bis_bonus = 0.0

                if is_s_tech_emblem and emblem_tech_info is not None:
                    already = emblem_bond in u.effective_bonds
                    carrier_fit = 14.0 if u.role_name in emblem_tech_info["best_carriers"] else 0.0
                    sc = (-35.0 if already else 18.0) + (42.0 if (is_pc and not already) else 0.0) + carrier_fit + u.star * 7.0 + u.cost * 3.0
                elif is_emblem:
                    already = emblem_bond in u.effective_bonds
                    sc = (-30.0 if already else 28.0) + (16.0 if emblem_bond == ag.main_bond else 4.0) + u.star * 5.0
                elif is_forbidden_eq:
                    sc = -55.0
                elif is_def_sup and bis_bonus < 20.0 and cond_bonus <= 0.0:
                    is_sustain = any(("生存" in rt or "治疗" in rt or "守护" in rt) for rt in u.role_types)
                    sc = (-25.0 if unsuitable else 14.0) + (18.0 if is_sustain else 4.0) + (16.0 if can_synth else 0.0) + bis_bonus + u.star * 4.0 + (8.0 if is_adv else 2.0)
                else:
                    pc_bonus = 32.0 if (is_pc and (base_it in pure_dps_only_set or opt_rank is not None or cond_bonus > 0.0 or not is_adv)) else (10.0 if is_pc else 0.0)
                    sc = (
                        (-25.0 if unsuitable else 0.0)
                        + pc_bonus
                        + bis_bonus
                        + cond_bonus
                        + (26.0 if can_synth else 0.0)
                        + u.star * 8.0
                        + u.cost * 3.5
                        + (14.0 if is_adv else 3.0)
                        + len(u.equipped_items) * 4.0
                    )
                if sc > best_eq_sc:
                    best_eq_sc, best_eq = sc, aidx
        if best_eq >= 0 and best_eq_sc > -10.0:
            return best_eq

    # 5. Buy shop cards using HeuristicSelfPlayAgent._score_role + v3.1 Dreamweave/Boss/Affix tactical boost
    buy_thresh = float(ag.dna["buy_threshold"])
    panic = env.hp <= float(ag.dna["panic_hp_threshold"]) or (plane == 3 and env.round_index >= len(env.bundle.stage_flow) - 3)
    int_cap = max(1, int(obs.get("interest_cap", 5) or 5))
    base_floor = 0 if panic else int(ag.dna["interest_floor_early"] if plane == 1 else ag.dna["interest_floor_mid"])
    if (not panic) and plane <= 2 and env.hp >= 55 and env.gold >= 10:
        cur_tier_floor = min(int_cap * 10, (env.gold // 10) * 10)
        gold_floor = max(base_floor, cur_tier_floor)
    else:
        gold_floor = base_floor

    emblem_tech_map = _get_emblem_tech_matrix()
    held_tech_emblems = [
        str(it)
        for it in (list(env.bag_items) + [x for u in (field_units + bench_units) for x in u.equipped_items])
        if str(it) in emblem_tech_map
    ]
    bc_raw = env.bundle.boss_counters if isinstance(env.bundle.boss_counters, dict) else {}
    boss_map = bc_raw.get("bosses") if isinstance(bc_raw.get("bosses"), dict) else bc_raw
    boss_c_bonds: set = set()
    boss_a_bonds: set = set()
    boss_c_roles: set = set()
    boss_a_roles: set = set()
    boss_need_sustain = False
    for b_idx, bn in enumerate(obs.get("match_bosses") or ()):
        if (b_idx + 1) < plane or not bn:
            continue
        bp = boss_map.get(bn)
        if isinstance(bp, dict) and bool(bp.get("active", True)):
            boss_c_bonds.update(bp.get("counter_bonds") or ())
            boss_a_bonds.update(bp.get("avoid_bonds") or ())
            boss_c_roles.update(bp.get("counter_roles") or ())
            boss_a_roles.update(bp.get("avoid_roles") or ())
            if bp.get("need_healer") or bp.get("need_cleanse"):
                boss_need_sustain = True
    ap_raw = env.bundle.affix_priors if isinstance(env.bundle.affix_priors, dict) else {}
    aff_map = ap_raw.get("affixes") if isinstance(ap_raw.get("affixes"), dict) else ap_raw
    aff_fav: set = set()
    aff_avoid: set = set()
    for af in (obs.get("affixes") or ()):
        ap = aff_map.get(af)
        if isinstance(ap, dict):
            aff_fav.update(ap.get("favored_bonds") or ())
            aff_avoid.update(ap.get("avoid_bonds") or ())
    has_sustain_on_board = any(any(("生存" in rt or "治疗" in rt or "守护" in rt) for rt in u.role_types) for u in field_units)

    chars_ssot = _get_characters_ssot()
    _acc_cfg = getattr(env.config, "account_profile", None)
    _is_trial_acc = (not isinstance(_acc_cfg, dict)) or (str(_acc_cfg.get("preset") or "trial_only") == "trial_only")

    def _v31_tactical_bonus(role_name: str) -> float:
        delta = 0.0
        cmeta = chars_ssot.get(role_name)
        if isinstance(cmeta, dict):
            if bool(cmeta.get("banned_auto", False)):
                delta -= 65.0
            elif bool(cmeta.get("is_trap", False)):
                delta -= 35.0 if _is_trial_acc else 15.0
            if bool(cmeta.get("early_trap", False)):
                delta -= 55.0 if plane <= 1 else 5.0
        sp_r = env.bundle.characters.get(role_name)
        rbonds = tuple(sp_r.bonds) if sp_r is not None else ()
        rtypes = tuple(sp_r.role_types) if sp_r is not None else ()
        for he in held_tech_emblems:
            et = emblem_tech_map[he]
            if role_name in et["core_partners"]:
                delta += 28.0
                break
            if role_name in et["best_carriers"]:
                delta += 18.0
                break
        if role_name in boss_c_roles or any(b in boss_c_bonds for b in rbonds):
            delta += 12.0
        if role_name in boss_a_roles or any(b in boss_a_bonds for b in rbonds):
            delta -= 12.0
        if boss_need_sustain and not has_sustain_on_board and any(("生存" in rt or "治疗" in rt or "守护" in rt) for rt in rtypes):
            delta += 14.0
        if any(b in aff_fav for b in rbonds):
            delta += 8.0
        if any(b in aff_avoid for b in rbonds):
            delta -= 8.0
        return delta

    # Fast-leveling guard: level up cleanly before bench churning when holding surplus gold
    exp_cost_early = int(env.bundle.economy.get("buy_exp_cost", 4))
    if (
        mask[OFF_MACRO + 0] > 0.5
        and env.level < env.max_level
        and env.gold - exp_cost_early >= gold_floor + 16
        and (env.level < 8 or (plane == 3 and env.level < 10))
    ):
        return OFF_MACRO + 0

    avail = [
        (i, sl, ag._score_role(sl.role_name, env, plane=plane, _state=st) + _v31_tactical_bonus(sl.role_name))
        for i, sl in enumerate(env.shop_slots[:5])
        if not sl.purchased and not getattr(sl, "ocr_missed", False) and sl.cost <= env.gold
    ]
    avail.sort(key=lambda x: x[2], reverse=True)
    need_pop = env.current_pop + len(bench_units) < env.max_pop
    for i, sl, sc in avail:
        if not (sc >= buy_thresh or (sl.role_name in field_names and sc >= buy_thresh - 20.0) or need_pop):
            continue
        if len(bench_units) >= env.config.bench_size and not env.can_immediate_merge(sl.role_name):
            # Make room on bench only when shop card is substantially stronger than weakest bench unit
            b_scored = [(bi, ag._score_unit(u, env, plane=plane, _state=st)) for bi, u in enumerate(bench_units[:9]) if mask[OFF_SELL_BENCH + bi] > 0.5]
            if b_scored:
                wbi, wsc = min(b_scored, key=lambda x: x[1])
                if sc > wsc + 22.0:
                    return OFF_SELL_BENCH + wbi
            continue
        if mask[OFF_BUY_SLOT + i] > 0.5:
            return OFF_BUY_SLOT + i

    # 6. Level up vs Roll shop (exact HeuristicSelfPlayAgent economy tempo)
    exp_cost = int(env.bundle.economy.get("buy_exp_cost", 4))
    ref_cost = env.refresh_cost
    want_exp = (
        mask[OFF_MACRO + 0] > 0.5
        and env.level < env.max_level
        and env.gold - exp_cost >= gold_floor
        and (env.level < 8 or (plane == 3 and env.level < 10))
        and (env.level < 6 or plane >= 2 or env.gold >= gold_floor + 8)
    )
    if want_exp:
        return OFF_MACRO + 0

    can_roll = (
        mask[OFF_MACRO + 1] > 0.5
        and (
            int(env.modifiers.free_refreshes_banked) > 0
            or (env.gold - ref_cost >= gold_floor and (panic or env.level >= 7 or plane >= 2))
        )
    )
    if can_roll:
        return OFF_MACRO + 1

    # 7. Plane 2+: sell unrelated pure carries sitting idle on bench
    if plane >= 2 and bench_units:
        primary_carry = ag._get_primary_carry_unit(env, plane=plane)
        if primary_carry is not None:
            for bi, bu in enumerate(bench_units[:9]):
                if mask[OFF_SELL_BENCH + bi] < 0.5 or bu.equipped_items:
                    continue
                sp_b = env.bundle.characters.get(bu.role_name)
                if sp_b is not None and ag._is_unrelated_pure_carry(bu.role_name, sp_b, primary_carry):
                    return OFF_SELL_BENCH + bi

    # 8. End prep
    return OFF_MACRO + 4


def collect_dagger_awr_trajectories(
    model: UnifiedSequentialPolicyV3,
    *,
    schedule: Sequence[Tuple[str, int, str]],
    policy_prob: float = 0.60,
    seed_rng: int = 5000,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """在 cw_sim 上执行多档位混合策略自博弈，应用非线性怪物血量惩罚计算 AWR 权重与 DAgger 纠偏样本。"""
    bundle = load_sim_data()
    model_cpu = model.to("cpu").eval()
    rng = np.random.default_rng(seed_rng)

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

    clears_by_diff: Dict[str, int] = {}
    counts_by_diff: Dict[str, int] = {}
    total_steps = 0

    for diff, sd, prof in schedule:
        realism_mode = "realistic" if (sd % 4 == 0) else "ideal"
        env = StandaloneCurrencyWarEnv(
            SimConfig(difficulty=diff, seed=sd, realism=realism_mode, account_profile={"preset": prof}),
            bundle=bundle,
        )
        obs = env.start_episode(seed=sd)
        ep_records: List[Dict[str, Any]] = []
        same_round = 0
        last_round = env.round_index

        for _ in range(700):
            if env.done:
                break
            feed = encode_observation_to_v3_tensors(obs)
            mask_list = feed["action_mask"][0].tolist()
            oracle_idx = _oracle_action_for_env(env, obs, mask_list)
            with torch.no_grad():
                probs, _, _ = model_cpu(
                    torch.from_numpy(feed["global_feat"]),
                    torch.from_numpy(feed["entity_feat"]),
                    torch.from_numpy(feed["entity_present"]),
                    torch.from_numpy(feed["history_feat"]),
                    torch.from_numpy(feed["action_mask"]),
                )
                pol_idx = int(torch.argmax(probs[0]).item())

            if env.round_index == last_round:
                same_round += 1
            else:
                last_round = env.round_index
                same_round = 0

            # Execute mixed policy/oracle (prevent infinite prep loop)
            if same_round >= 28 and obs.get("affordance") == "board_prep" and mask_list[OFF_MACRO + 4] > 0.5:
                exec_idx = OFF_MACRO + 4
            elif rng.random() < policy_prob:
                exec_idx = pol_idx
            else:
                exec_idx = oracle_idx

            plane_before = int(obs.get("plane", 1) or 1)
            hp_before = int(env.hp)
            next_obs, _, _, _ = env.step(decode_unified_action(exec_idx))
            hp_delta = float(env.hp - hp_before)

            rej = pol_idx if (pol_idx != oracle_idx and mask_list[pol_idx] > 0.5) else -1
            ep_records.append({
                "feed": feed,
                "chosen_idx": oracle_idx,
                "rejected_idx": rej,
                "plane": plane_before,
                "hp_delta": hp_delta,
                "disagreed": (pol_idx != oracle_idx),
            })
            obs = next_obs
            total_steps += 1

        counts_by_diff[diff] = counts_by_diff.get(diff, 0) + 1
        if env.cleared:
            clears_by_diff[diff] = clears_by_diff.get(diff, 0) + 1

        # Non-linear HP-scaling terminal & per-step AWR weight
        prog = float(env.round_index) / 23.0
        term_val = (0.4 + 0.6 * (env.hp / 100.0)) if env.cleared else (-1.0 + 1.1 * (prog ** 1.5))
        d_wt = _difficulty_weight(diff)
        for rec in ep_records:
            p_mult = _PLANE_NONLINEAR_PENALTY.get(rec["plane"], 1.0)
            loss_pen = max(0.0, -rec["hp_delta"]) * 0.055 * p_mult
            base_w = (2.4 if env.cleared else 1.35) * d_wt * (0.7 + 0.35 * p_mult)
            if rec["disagreed"]:
                base_w *= 1.40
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

            # Two-layer UI mutual-exclusion mask augmentation (aligns sim with live bridge shop_overlay/board_prep)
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
    stats = {
        "steps": total_steps,
        "clear_rates": {
            d: round(clears_by_diff.get(d, 0) / max(1, counts_by_diff[d]), 4)
            for d in sorted(counts_by_diff)
        },
        "pairwise_corrections": sum(1 for r in rej_list if r >= 0),
    }
    return data, stats


def _concat_tensor_dicts(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {k: np.concatenate([a[k], b[k]], axis=0) for k in a}


def _build_consolidation_schedule(round_idx: int, seed_base: int) -> List[Tuple[str, int, str]]:
    """Balanced multi-tier curriculum covering standard, A8_20 (primary target), and A8_35/A8_50 scaling."""
    profiles = ("trial_only", "owned_0_1", "owned_2_1")
    sched: List[Tuple[str, int, str]] = []
    # 6 standard + 10 A8_20 + 4 A8_35 + 4 A8_50 = 24 episodes per round (balanced across all 3 account profiles)
    for k in range(6):
        sched.append(("standard", seed_base + 1000 + k, profiles[k % len(profiles)]))
    for k in range(10):
        sched.append(("A8_20", seed_base + 2000 + k, profiles[k % len(profiles)]))
    for k in range(4):
        sched.append(("A8_35", seed_base + 3500 + k, profiles[k % len(profiles)]))
    for k in range(4):
        sched.append(("A8_50", seed_base + 5000 + k, profiles[k % len(profiles)]))
    return sched


def run_iterative_awr(
    *,
    distill_path: Path,
    init_ckpt: Path,
    onnx_out: Path,
    ckpt_out: Path,
    rounds: int = 2,
    epochs_per_round: int = 4,
    batch_size: int = 256,
    lr: float = 8e-4,
    seed_offset: int = 0,
    pol_prob_override: float = -1.0,
    skip_eval: bool = False,
) -> Dict[str, Any]:
    torch.manual_seed(2026)
    np.random.seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if str(distill_path).endswith(".npz"):
        npz = np.load(str(distill_path), allow_pickle=False)
        base_data = {k: np.asarray(npz[k]) for k in (
            "global_feat", "entity_feat", "entity_present", "history_feat", "action_mask",
            "chosen_idx", "rejected_idx", "adv_weight", "value_target", "hp_delta_target",
        )}
        base_meta = {"count": int(len(base_data["chosen_idx"]))}
    else:
        base_data, base_meta = load_distill_tensors(distill_path)
    model = UnifiedSequentialPolicyV3().to(device)
    if init_ckpt is not None and str(init_ckpt) and init_ckpt.is_file():
        ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"Warm-started from {init_ckpt}", flush=True)

    cur_data = base_data
    round_logs: List[Dict[str, Any]] = []
    pol_probs = (0.35, 0.65, 0.85, 0.90)

    for r in range(1, rounds + 1):
        t0 = time.perf_counter()
        pol_p = pol_prob_override if pol_prob_override >= 0.0 else pol_probs[min(r - 1, len(pol_probs) - 1)]
        sched = _build_consolidation_schedule(r, seed_base=10000 + seed_offset + r * 1000)
        sp_data, sp_stats = collect_dagger_awr_trajectories(
            model,
            schedule=sched,
            policy_prob=pol_p,
            seed_rng=10000 + seed_offset + r * 1000,
        )
        cur_data = _concat_tensor_dicts(cur_data, sp_data)
        n = len(cur_data["chosen_idx"])
        perm = np.random.permutation(n)
        n_val = max(1, int(round(n * 0.10)))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]

        def _ds(idxs: np.ndarray) -> TensorDataset:
            return TensorDataset(*(torch.from_numpy(cur_data[k][idxs]) for k in (
                "global_feat", "entity_feat", "entity_present", "history_feat", "action_mask",
                "chosen_idx", "rejected_idx", "adv_weight", "value_target", "hp_delta_target",
            )))

        tr_loader = DataLoader(_ds(tr_idx), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(_ds(val_idx), batch_size=batch_size, shuffle=False)

        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr * (0.78 ** (r - 1)), weight_decay=1e-4)
        sched_lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs_per_round))
        last_val = {}
        for ep in range(1, epochs_per_round + 1):
            model.train()
            for batch in tr_loader:
                batch = tuple(x.to(device) for x in batch)
                opt.zero_grad(set_to_none=True)
                loss, _ = _compute_batch_loss(model, batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched_lr.step()
            model.eval()
            vs = []
            with torch.no_grad():
                for batch in val_loader:
                    batch = tuple(x.to(device) for x in batch)
                    _, st = _compute_batch_loss(model, batch)
                    vs.append(st)
            last_val = {
                "val_loss": round(float(np.mean([s["loss"] for s in vs])), 4),
                "val_top1": round(float(np.mean([s["top1"] for s in vs])), 4),
                "val_top3": round(float(np.mean([s["top3"] for s in vs])), 4),
            }
            print(f"[Consolidate R{r} Ep {ep}/{epochs_per_round}] n={n} | {last_val}", flush=True)

        round_logs.append({
            "round": r,
            "policy_prob": pol_p,
            "total_samples": n,
            "rollout": sp_stats,
            "val": last_val,
            "sec": round(time.perf_counter() - t0, 1),
        })
        print(f"[Consolidate R{r} DONE] sec={round_logs[-1]['sec']}s rollout={sp_stats}", flush=True)
        # Incremental checkpoint & ONNX export after every round
        model_cpu = model.to("cpu").eval()
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model_cpu.state_dict(), "rounds": round_logs}, ckpt_out)
        export_unified_policy_v3_onnx(model_cpu, onnx_out)

    if skip_eval:
        return {
            "base_distill_count": base_meta["count"],
            "final_train_pool": len(cur_data["chosen_idx"]),
            "rounds": round_logs,
            "onnx_path": str(onnx_out),
            "onnx_size_mb": round(onnx_out.stat().st_size / (1024 * 1024), 2),
        }
    eval_std = evaluate_cw_sim_rollout(onnx_out, seeds=tuple(range(101, 125)), difficulty="standard", max_steps_per_episode=700)
    eval_a8_20 = evaluate_cw_sim_rollout(onnx_out, seeds=tuple(range(201, 225)), difficulty="A8_20", max_steps_per_episode=700)
    eval_a8_35 = evaluate_cw_sim_rollout(onnx_out, seeds=tuple(range(301, 325)), difficulty="A8_35", max_steps_per_episode=700)
    eval_a8_50 = evaluate_cw_sim_rollout(onnx_out, seeds=tuple(range(401, 425)), difficulty="A8_50", max_steps_per_episode=700)
    # Non-zero feature coverage audit on final training pool
    g_all = cur_data["global_feat"]
    feat_cov = {
        "tactical_block_0_32_nonzero_ratio": round(float((np.abs(g_all[:, 0:32]).sum(axis=1) > 1e-6).mean()), 4),
        "objective_rule_148_164_nonzero_ratio": round(float((np.abs(g_all[:, 148:164]).sum(axis=1) > 1e-6).mean()), 4),
        "boss_feature_164_172_nonzero_ratio": round(float((np.abs(g_all[:, 164:172]).sum(axis=1) > 1e-6).mean()), 4),
    }
    report = {
        "schema_version": "3.3",
        "base_distill_count": base_meta["count"],
        "final_train_pool": len(cur_data["chosen_idx"]),
        "param_count": int(model.count_parameters()),
        "feature_coverage": feat_cov,
        "rounds": round_logs,
        "onnx_path": str(onnx_out),
        "onnx_size_mb": round(onnx_out.stat().st_size / (1024 * 1024), 2),
        "eval_standard_24": eval_std,
        "eval_a8_20_24": eval_a8_20,
        "eval_a8_35_24": eval_a8_35,
        "eval_a8_50_24": eval_a8_50,
    }
    meta_out = onnx_out.with_suffix(".meta.json")
    meta_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Iterative AWR / DAgger consolidation for Unified Policy V3")
    ap.add_argument("--distill", type=Path, default=Path("autochess/data/ml/distill_v3/unified_v3_distill_merged.jsonl"))
    ap.add_argument("--init-ckpt", type=Path, default=Path("autochess/data/ml/unified_policy_v3.pt"))
    ap.add_argument("--onnx-out", type=Path, default=Path("autochess/data/ml/unified_policy_v3.onnx"))
    ap.add_argument("--ckpt-out", type=Path, default=Path("autochess/data/ml/unified_policy_v3.pt"))
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--epochs-per-round", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--pol-prob", type=float, default=-1.0)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()
    out = run_iterative_awr(
        distill_path=args.distill,
        init_ckpt=args.init_ckpt,
        onnx_out=args.onnx_out,
        ckpt_out=args.ckpt_out,
        rounds=args.rounds,
        epochs_per_round=args.epochs_per_round,
        batch_size=args.batch_size,
        lr=args.lr,
        seed_offset=args.seed_offset,
        pol_prob_override=args.pol_prob,
        skip_eval=args.skip_eval,
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
