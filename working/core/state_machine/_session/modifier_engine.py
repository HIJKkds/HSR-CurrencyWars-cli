# -*- coding: utf-8 -*-
"""
core/state_machine/_session/modifier_engine.py - 运行时策略修正算子编译引擎与最小事实状态
"""
from __future__ import annotations

import copy
import logging
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from core.season.repository import get_data_repository
from core.state_machine._session.alias_expander import (
    expand_environment_identifiers,
    expand_strategy_identifiers,
)

logger = logging.getLogger("StateMachine.SessionStore")

_MODIFIERS_CACHE_LOCK = threading.Lock()
_MODIFIERS_CONFIG_CACHE: Optional[Dict[str, Any]] = None


def fast_copy(obj: Any) -> Any:
    """针对 JSON 原语/容器的快速深拷贝，消除 copy.deepcopy memo 调度开销"""
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    if isinstance(obj, dict):
        return {k: fast_copy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [fast_copy(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(fast_copy(v) for v in obj)
    return copy.deepcopy(obj)


@dataclass
class MinimalMatchState:
    """最小化对局事实状态快照（用于响应式策略归约与轻量决策同步）"""

    match_id: str = ""
    round_id: Tuple[int, int] = (1, 1)
    assigned_partner_id: str = ""
    env_ids: List[str] = field(default_factory=list)
    strategy_ids: List[str] = field(default_factory=list)
    protagonist_state: Dict[str, Any] = field(default_factory=dict)
    wildcard_emblems: Dict[str, int] = field(default_factory=dict)
    board_units: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RuntimePolicyModifiers:
    """由官方对局投资环境/策略与覆盖规则归约生成的运行时策略修正算子"""

    interest_cap: int = 50
    min_spend_gold_floor: int = 50
    buy_exp_weight_mult: float = 1.0
    reroll_cost_effective: int = 2
    cost_tier_bonus: Dict[int, float] = field(default_factory=dict)
    bond_bonus: Dict[str, float] = field(default_factory=dict)
    tempo_mode: str = "auto"
    target_level: int = 9
    suppress_reroll_below_target: bool = False
    high_cost_support_bonus: float = 0.0
    safe_hp_floor: int = 35


def _normalize_operator_entry(raw: Dict[str, Any]) -> Dict[str, Any]:
    raw_cost = raw.get("cost_tier_bonus")
    cost_tier_bonus: Dict[int, float] = {}
    if isinstance(raw_cost, dict):
        for k, v in raw_cost.items():
            try:
                cost_tier_bonus[int(k)] = float(v)
            except (TypeError, ValueError):
                continue

    raw_bond = raw.get("bond_bonus")
    bond_bonus: Dict[str, float] = {}
    if isinstance(raw_bond, dict):
        for k, v in raw_bond.items():
            key_s = str(k).strip()
            if key_s:
                try:
                    bond_bonus[key_s] = float(v)
                except (TypeError, ValueError):
                    continue

    reroll_override = raw.get("reroll_cost_override")
    floor_val = raw.get("min_spend_gold_floor")
    return {
        "interest_cap_delta": int(raw.get("interest_cap_delta", 0) or 0),
        "min_spend_gold_floor": int(floor_val) if floor_val is not None else None,
        "buy_exp_weight_mult": float(raw.get("buy_exp_weight_mult", 1.0) or 1.0),
        "reroll_cost_override": int(reroll_override) if reroll_override is not None else None,
        "cost_tier_bonus": cost_tier_bonus,
        "bond_bonus": bond_bonus,
    }


def _load_runtime_modifiers_config() -> Dict[str, Any]:
    raw_cfg: Dict[str, Any] = {}
    try:
        loaded = get_data_repository().get_yaml("runtime_modifiers_stub.yaml", default={})
        if isinstance(loaded, dict):
            raw_cfg = loaded
    except Exception as exc:
        logger.warning("读取 runtime_modifiers_stub.yaml 失败: %s", exc)

    environment_modifiers: Dict[str, Dict[str, Any]] = {}
    raw_envs = raw_cfg.get("environment_modifiers")
    if isinstance(raw_envs, dict):
        for name, val in raw_envs.items():
            if str(name).startswith("_") or not isinstance(val, dict):
                continue
            environment_modifiers[str(name)] = _normalize_operator_entry(val)

    strategy_modifiers: Dict[str, Dict[str, Any]] = {}
    raw_strats = raw_cfg.get("strategy_modifiers")
    if isinstance(raw_strats, dict):
        for name, val in raw_strats.items():
            if str(name).startswith("_") or not isinstance(val, dict):
                continue
            strategy_modifiers[str(name)] = _normalize_operator_entry(val)

    return {
        "environment_modifiers": environment_modifiers,
        "strategy_modifiers": strategy_modifiers,
    }


def _get_runtime_modifiers_config() -> Dict[str, Any]:
    # 兼容单测直接覆写 core.state_machine.session_store._MODIFIERS_CONFIG_CACHE
    facade_mod = sys.modules.get("core.state_machine.session_store")
    if facade_mod is not None:
        facade_override = getattr(facade_mod, "_MODIFIERS_CONFIG_CACHE", None)
        if isinstance(facade_override, dict):
            return facade_override

    global _MODIFIERS_CONFIG_CACHE
    cached = _MODIFIERS_CONFIG_CACHE
    if cached is not None:
        return cached
    with _MODIFIERS_CACHE_LOCK:
        if _MODIFIERS_CONFIG_CACHE is None:
            _MODIFIERS_CONFIG_CACHE = _load_runtime_modifiers_config()
        return _MODIFIERS_CONFIG_CACHE


def compile_runtime_modifiers(
    state_snapshot: Dict[str, Any],
    *,
    tempo_mode: Optional[str] = None,
    match_state: Optional[Any] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> RuntimePolicyModifiers:
    """将对局事实快照、实时镜像与节奏模式归约为 RuntimePolicyModifiers。"""
    resolved_cfg = cfg if isinstance(cfg, dict) else _get_runtime_modifiers_config()
    s = state_snapshot

    partner_candidates: List[str] = []
    partner_obj = s.get("partner")
    if isinstance(partner_obj, dict):
        for pk in (
            partner_obj.get("variant_id"),
            partner_obj.get("display_label"),
            partner_obj.get("name"),
        ):
            ps = str(pk or "").strip()
            if ps and ps not in partner_candidates:
                partner_candidates.append(ps)
    assigned_p = str(s.get("assigned_partner", "") or "").strip()
    if assigned_p and assigned_p not in partner_candidates:
        partner_candidates.append(assigned_p)

    envs_list: List[str] = []
    seen_env_aliases: set[str] = set()
    for raw_e in s.get("investment_environments") or ():
        es = str(raw_e or "").strip()
        if not es:
            continue
        aliases = expand_environment_identifiers((es,))
        if not any(a in seen_env_aliases for a in aliases):
            envs_list.append(es)
            seen_env_aliases.update(aliases)

    strats_list: List[str] = []
    seen_strat_aliases: set[str] = set()
    for raw_st in s.get("investment_strategies") or ():
        ss = str(raw_st or "").strip()
        if not ss:
            continue
        aliases = expand_strategy_identifiers((ss,))
        if not any(a in seen_strat_aliases for a in aliases):
            strats_list.append(ss)
            seen_strat_aliases.update(aliases)

    if match_state is not None:
        ms_partner = getattr(match_state, "partner", None)
        if ms_partner is not None:
            if isinstance(ms_partner, dict):
                ms_p_keys = (
                    ms_partner.get("variant_id"),
                    ms_partner.get("display_label"),
                    ms_partner.get("name"),
                )
            else:
                ms_p_keys = (
                    getattr(ms_partner, "variant_id", None),
                    getattr(ms_partner, "display_label", None),
                    getattr(ms_partner, "name", None),
                )
            for pk in ms_p_keys:
                ps = str(pk or "").strip()
                if ps and ps not in partner_candidates:
                    partner_candidates.insert(0, ps)
        ms_envs = getattr(match_state, "investment_environments", None)
        if ms_envs:
            for raw_me in ms_envs:
                ms_env = str(raw_me or "").strip()
                if ms_env:
                    aliases = expand_environment_identifiers((ms_env,))
                    if not any(a in seen_env_aliases for a in aliases):
                        envs_list.append(ms_env)
                        seen_env_aliases.update(aliases)
        else:
            ms_env = str(getattr(match_state, "investment_environment", "") or "").strip()
            if ms_env:
                aliases = expand_environment_identifiers((ms_env,))
                if not any(a in seen_env_aliases for a in aliases):
                    envs_list.append(ms_env)
                    seen_env_aliases.update(aliases)
        for st in getattr(match_state, "investment_strategies", ()) or ():
            ss = str(st or "").strip()
            if not ss:
                continue
            aliases = expand_strategy_identifiers((ss,))
            if not any(a in seen_strat_aliases for a in aliases):
                strats_list.append(ss)
                seen_strat_aliases.update(aliases)

    envs = tuple(envs_list)
    strats = tuple(strats_list)

    eff_tempo = str(tempo_mode).strip() if tempo_mode else "auto"
    if not eff_tempo:
        eff_tempo = "auto"

    interest_cap = 50
    min_spend_gold_floor = 50
    buy_exp_weight_mult = 1.0
    reroll_cost_effective = 2
    cost_tier_bonus: Dict[int, float] = {}
    bond_bonus: Dict[str, float] = {}
    target_level = 9
    suppress_reroll_below_target = False
    high_cost_support_bonus = 0.0
    safe_hp_floor = 35

    if envs:
        env_map = resolved_cfg.get("environment_modifiers") or {}
        applied_env_aliases: set[str] = set()
        applied_env_keys: set[str] = set()
        for env_id in envs:
            cands = expand_environment_identifiers((env_id,))
            if any(c in applied_env_aliases for c in cands):
                continue
            emod = None
            matched_key = ""
            for cand in cands:
                if cand in applied_env_keys:
                    emod = None
                    break
                emod = env_map.get(cand)
                if emod is not None:
                    matched_key = cand
                    break
            if emod is not None:
                applied_env_aliases.update(cands)
                applied_env_keys.add(matched_key)
                interest_cap += emod["interest_cap_delta"]
                if emod["min_spend_gold_floor"] is not None:
                    min_spend_gold_floor = emod["min_spend_gold_floor"]
                if emod["reroll_cost_override"] is not None:
                    reroll_cost_effective = emod["reroll_cost_override"]
                if emod["buy_exp_weight_mult"] != 1.0:
                    buy_exp_weight_mult *= emod["buy_exp_weight_mult"]
                for tk, tv in emod["cost_tier_bonus"].items():
                    cost_tier_bonus[tk] = cost_tier_bonus.get(tk, 0.0) + tv
                for bk, bv in emod["bond_bonus"].items():
                    bond_bonus[bk] = bond_bonus.get(bk, 0.0) + bv

    if strats:
        strat_map = resolved_cfg.get("strategy_modifiers") or {}
        applied_strat_aliases: set[str] = set()
        applied_strat_keys: set[str] = set()
        for strat_id in strats:
            cands = expand_strategy_identifiers((strat_id,))
            if any(c in applied_strat_aliases for c in cands):
                continue
            smod = None
            matched_key = ""
            for cand in cands:
                if cand in applied_strat_keys:
                    smod = None
                    break
                smod = strat_map.get(cand)
                if smod is not None:
                    matched_key = cand
                    break
            if smod is not None:
                applied_strat_aliases.update(cands)
                applied_strat_keys.add(matched_key)
                interest_cap += smod["interest_cap_delta"]
                if smod["min_spend_gold_floor"] is not None:
                    min_spend_gold_floor = smod["min_spend_gold_floor"]
                buy_exp_weight_mult *= smod["buy_exp_weight_mult"]
                if smod["reroll_cost_override"] is not None:
                    reroll_cost_effective = smod["reroll_cost_override"]
                for tk, tv in smod["cost_tier_bonus"].items():
                    cost_tier_bonus[tk] = cost_tier_bonus.get(tk, 0.0) + tv
                for bk, bv in smod["bond_bonus"].items():
                    bond_bonus[bk] = bond_bonus.get(bk, 0.0) + bv

    return RuntimePolicyModifiers(
        interest_cap=max(0, interest_cap),
        min_spend_gold_floor=max(0, min_spend_gold_floor),
        buy_exp_weight_mult=round(buy_exp_weight_mult, 6),
        reroll_cost_effective=max(0, reroll_cost_effective),
        cost_tier_bonus=cost_tier_bonus,
        bond_bonus=bond_bonus,
        tempo_mode=eff_tempo,
        target_level=target_level,
        suppress_reroll_below_target=suppress_reroll_below_target,
        high_cost_support_bonus=high_cost_support_bonus,
        safe_hp_floor=safe_hp_floor,
    )


__all__ = [
    "MinimalMatchState",
    "RuntimePolicyModifiers",
    "fast_copy",
    "_normalize_operator_entry",
    "_load_runtime_modifiers_config",
    "_get_runtime_modifiers_config",
    "compile_runtime_modifiers",
]
