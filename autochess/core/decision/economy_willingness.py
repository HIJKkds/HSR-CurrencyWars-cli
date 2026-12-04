# -*- coding: utf-8 -*-
"""core/decision/economy_willingness.py - 全局金币消费 × HP × 节点数 双通道随机意愿引擎"""
from __future__ import annotations

import random
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from core.settings import GLOBAL_SETTINGS

_DEFAULT_MIN_SPEND_GOLD = 10
_DEFAULT_ENCOUNTER_STAGES = frozenset({"1-7", "2-5", "3-5"})
_DEFAULT_BOSS_STAGES = frozenset({"1-9", "2-7", "3-7"})
_RE_STAGE_CODE = re.compile(r"(\d+)\s*[-－—]\s*(\d+)")

_EMPTY_MAP: Mapping[str, Any] = MappingProxyType({})
_ECONOMY_POLICY_DERIVED_PREFIX = "economy_policy@"
_STAGE_SCHEDULE_DERIVED_KEY = "stage_schedule_view"
_POP_DEFAULTS: Dict[str, Dict[str, float]] = {
    "exp": {"lv10": 0.0, "lv9": 0.65, "lv8": 1.30, "low": 1.55},
    "roll": {"lv10": 1.30, "lv9": 1.20, "lv8": 0.90, "low": 0.45},
}
_ROLL_POP_FLOORS: Dict[str, float] = {"critical": 1.0, "danger": 0.80, "warning": 0.60}


def _as_map(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else _EMPTY_MAP


def _canonical_signature(value: Any) -> Any:
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _canonical_signature(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_canonical_signature(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted(repr(_canonical_signature(v)) for v in value))
    return value


def _settings_policy_key(base: Any) -> str:
    try:
        return _ECONOMY_POLICY_DERIVED_PREFIX + repr(base)
    except Exception:
        try:
            return _ECONOMY_POLICY_DERIVED_PREFIX + repr(_canonical_signature(base))
        except Exception:
            return _ECONOMY_POLICY_DERIVED_PREFIX + repr(type(base).__name__)


def _merge_policy_layers(base: Mapping[str, Any], raw_override: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = dict(base) if isinstance(base, Mapping) else {}
    if not isinstance(raw_override, Mapping):
        return out
    for k, v in raw_override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            merged = dict(_as_map(out.get(k)))
            for sk, sv in v.items():
                merged[sk] = (
                    {**_as_map(merged.get(sk)), **dict(sv)}
                    if isinstance(sv, Mapping) and isinstance(merged.get(sk), Mapping)
                    else sv
                )
            out[k] = merged
        else:
            out[k] = v
    return out


@dataclass(frozen=True)
class StageProgressInfo:
    stage_code: str
    plane: int
    node: int
    is_encounter: bool
    is_boss: bool
    is_final: bool


def _build_economy_policy(repo: Any, base_map: Mapping[str, Any]) -> Dict[str, Any]:
    try:
        sr = repo.get_season_rules(borrow=True)
    except Exception:
        sr = _EMPTY_MAP
    raw = sr.get("economy_policy") if isinstance(sr, Mapping) else None
    return _merge_policy_layers(base_map, raw)


def _get_economy_policy() -> Mapping[str, Any]:
    base = getattr(GLOBAL_SETTINGS.economy, "economy_policy", None)
    base_map = base if isinstance(base, Mapping) else _EMPTY_MAP
    cache_key = _settings_policy_key(base_map)
    try:
        from core.season.repository import get_data_repository

        merged = get_data_repository().get_derived(
            cache_key, ("season_rules.yaml",), lambda repo: _build_economy_policy(repo, base_map)
        )
        if isinstance(merged, Mapping):
            return merged
    except Exception:
        pass
    return _merge_policy_layers(base_map, None)


def _build_stage_schedule_view(repo: Any) -> Dict[str, Any]:
    raw = repo.get_json("stage_schedule.json", default={}, borrow=True)
    raw_map = raw if isinstance(raw, Mapping) else _EMPTY_MAP
    out: Dict[str, Any] = {k: v for k, v in raw_map.items() if k not in ("encounter_stages", "boss_stages")}
    for key, default in (
        ("encounter_stages", _DEFAULT_ENCOUNTER_STAGES),
        ("boss_stages", _DEFAULT_BOSS_STAGES),
    ):
        out[key] = tuple(sorted(str(x).strip() for x in (raw_map.get(key) or default) if str(x).strip()))
    return out


def _load_stage_schedule_cached(stage_schedule: Optional[Mapping[str, Any]] = None) -> Mapping[str, Any]:
    if isinstance(stage_schedule, Mapping):
        return stage_schedule
    try:
        from core.season.repository import get_data_repository

        view = get_data_repository().get_derived(
            _STAGE_SCHEDULE_DERIVED_KEY, ("stage_schedule.json",), _build_stage_schedule_view
        )
        if isinstance(view, Mapping):
            return view
    except Exception:
        pass
    return _EMPTY_MAP


def parse_stage_progress(
    stage: Optional[str],
    stage_schedule: Optional[Mapping[str, Any]] = None,
    *,
    policy: Optional[Mapping[str, Any]] = None,
) -> Optional[StageProgressInfo]:
    if stage is None:
        return None
    raw = str(stage).strip()
    if not raw:
        return None
    m = _RE_STAGE_CODE.search(raw)
    if not m:
        return None
    plane = int(m.group(1))
    node = int(m.group(2))
    code = f"{plane}-{node}"
    pol = policy if isinstance(policy, Mapping) else _get_economy_policy()
    final_code = str(pol.get("final_stage_code") or "3-7").strip()
    sched = _load_stage_schedule_cached(stage_schedule)
    enc_set = set(sched.get("encounter_stages") or _DEFAULT_ENCOUNTER_STAGES)
    boss_set = set(sched.get("boss_stages") or _DEFAULT_BOSS_STAGES)
    is_final = (code == final_code) or (plane >= 3 and node >= 7)
    is_boss = (code in boss_set) or is_final
    return StageProgressInfo(
        stage_code=code,
        plane=plane,
        node=node,
        is_encounter=code in enc_set,
        is_boss=is_boss,
        is_final=is_final,
    )


def classify_hp_tier(hp: Optional[int], policy: Optional[Mapping[str, Any]] = None) -> str:
    if hp is None:
        return "healthy"
    try:
        hp_val = int(hp)
    except (TypeError, ValueError):
        return "healthy"
    pol = policy if isinstance(policy, Mapping) else _get_economy_policy()
    tiers = _as_map(pol.get("hp_tiers"))
    healthy_min = int(tiers.get("healthy_min", 60))
    warning_min = int(tiers.get("warning_min", 40))
    critical_max = int(tiers.get("critical_max", 20))
    if hp_val <= critical_max:
        return "critical"
    if hp_val < warning_min:
        return "danger"
    if hp_val < healthy_min:
        return "warning"
    return "healthy"


def resolve_effective_min_gold(
    *,
    hp: Optional[int] = None,
    stage: Optional[str] = None,
    min_gold_override: Optional[int] = None,
    stage_schedule: Optional[Mapping[str, Any]] = None,
    policy: Optional[Mapping[str, Any]] = None,
) -> int:
    pol = policy if isinstance(policy, Mapping) else _get_economy_policy()
    stage_info = parse_stage_progress(stage, stage_schedule, policy=pol)
    hp_tier = classify_hp_tier(hp, policy=pol)
    if (stage_info is not None and stage_info.is_final) or hp_tier == "critical":
        return 0
    default_floor = int(pol.get("default_min_spend_gold", _DEFAULT_MIN_SPEND_GOLD))
    base_floor = int(min_gold_override) if min_gold_override is not None else default_floor
    hp_cfg = _as_map(pol.get("hp_tiers"))
    if hp_tier == "danger":
        return max(0, min(base_floor, int(hp_cfg.get("danger_min_spend_gold", 5))))
    if hp_tier == "warning":
        return max(0, min(base_floor, int(hp_cfg.get("warning_max_spend_floor", 20))))
    return max(0, base_floor)


def _lookup_pop_multiplier(max_pop: Optional[int], channel: str, policy: Mapping[str, Any]) -> float:
    if max_pop is None:
        return 1.0
    try:
        pop_val = int(max_pop)
    except (TypeError, ValueError):
        return 1.0
    pop_cfg = _as_map(policy.get("pop_multipliers"))
    low_max = int(pop_cfg.get("low_max_pop", 7))
    chan_map = _as_map(pop_cfg.get(channel))
    if pop_val >= 10:
        key = "lv10"
    elif pop_val == 9:
        key = "lv9"
    elif pop_val == 8:
        key = "lv8"
    elif pop_val <= low_max:
        key = "low"
    else:
        return 1.0
    return float(chan_map.get(key, _POP_DEFAULTS.get(channel, {}).get(key, 0.0)))


def _lookup_plane_multiplier(
    stage_info: Optional[StageProgressInfo], channel: str, policy: Mapping[str, Any]
) -> float:
    if stage_info is None:
        return 1.0
    plane_cfg = _as_map(policy.get("plane_multipliers"))
    entry = _as_map(plane_cfg.get(str(max(1, min(3, stage_info.plane)))))
    return float(entry.get(channel, 1.0))


def _lookup_stage_bonus(node_cfg: Mapping[str, Any], map_key: str, stage_code: str) -> float:
    stage_map = node_cfg.get(map_key)
    if not isinstance(stage_map, Mapping):
        return 0.0
    raw_val = stage_map.get(stage_code)
    if raw_val is None:
        return 0.0
    try:
        return float(raw_val)
    except (TypeError, ValueError):
        return 0.0


def _lookup_node_add(
    stage_info: Optional[StageProgressInfo], hp_tier: str, policy: Mapping[str, Any]
) -> float:
    node_cfg = _as_map(policy.get("stage_node_bonuses"))
    if stage_info is None:
        return 0.0
    if stage_info.is_final:
        add_node = float(node_cfg.get("final_stage_roll_add", 1.35))
    elif stage_info.is_boss:
        add_node = float(node_cfg.get(
            "boss_roll_add" if hp_tier == "healthy" else "boss_low_hp_roll_add",
            0.24 if hp_tier == "healthy" else 0.32,
        ))
    elif stage_info.is_encounter:
        add_node = float(node_cfg.get("encounter_roll_add", 0.16))
    else:
        add_node = 0.0
    return add_node + _lookup_stage_bonus(node_cfg, "stage_roll_add", stage_info.stage_code)


def _lookup_exp_node_add(stage_info: Optional[StageProgressInfo], policy: Mapping[str, Any]) -> float:
    node_cfg = _as_map(policy.get("stage_node_bonuses"))
    if stage_info is None or stage_info.is_final:
        return 0.0
    if stage_info.is_boss:
        add_node = float(node_cfg.get("boss_exp_add", 0.12))
    elif stage_info.is_encounter:
        add_node = float(node_cfg.get("encounter_exp_add", 0.08))
    else:
        add_node = 0.0
    return add_node + _lookup_stage_bonus(node_cfg, "stage_exp_add", stage_info.stage_code)


def _roll_willingness(
    base: float,
    policy: Mapping[str, Any],
    hp_cfg: Mapping[str, Any],
    hp_tier: str,
    stage_info: Optional[StageProgressInfo],
    extra_weight: float,
    weight_multiplier: float,
    overflow_add: float = 0.0,
) -> float:
    m_hp = float(_as_map(hp_cfg.get("roll_mult")).get(hp_tier, 1.0))
    add_hp = float(_as_map(hp_cfg.get("roll_add")).get(hp_tier, 0.0))
    add_node = _lookup_node_add(stage_info, hp_tier, policy)
    w = (base + add_hp + add_node + overflow_add + float(extra_weight)) * m_hp * float(weight_multiplier)
    return max(0.0, float(w))


def get_spend_willingness(
    gold: int,
    field_units: Optional[Sequence[Any]] = None,
    *,
    main_bond: Optional[str] = None,
    get_character_bonds: Optional[Callable[[str], Sequence[str]]] = None,
    extract_unit_name: Optional[Callable[[Any], str]] = None,
    extra_weight: float = 0.0,
    weight_multiplier: float = 1.0,
    min_gold_override: Optional[int] = None,
    interest_cap_override: Optional[int] = None,
    hp: Optional[int] = None,
    stage: Optional[str] = None,
    max_pop: Optional[int] = None,
    intent: str = "roll",
    stage_schedule: Optional[Mapping[str, Any]] = None,
) -> float:
    pol = _get_economy_policy()
    min_gold = resolve_effective_min_gold(
        hp=hp, stage=stage, min_gold_override=min_gold_override, stage_schedule=stage_schedule, policy=pol
    )
    if int(gold) <= min_gold:
        return 0.0

    gold_i = int(gold)
    eff_cap = max(0, int(interest_cap_override)) if interest_cap_override is not None else 50
    cap_delta = eff_cap - 50 if interest_cap_override is not None else 0

    w_gold = float(GLOBAL_SETTINGS.economy.spend_willingness_default)
    for threshold, val in GLOBAL_SETTINGS.economy.spend_willingness_tiers:
        if gold < max(0, int(threshold) + cap_delta):
            w_gold = float(val)
            break

    stage_info = parse_stage_progress(stage, stage_schedule, policy=pol)
    hp_tier = classify_hp_tier(hp, policy=pol)
    hp_cfg = _as_map(pol.get("hp_tiers"))
    norm_intent = str(intent or "roll").strip().lower()

    if norm_intent == "exp":
        if stage_info is not None and stage_info.is_final:
            return 0.0
        if max_pop is not None and int(max_pop) >= 10:
            return 0.0
        if hp_tier == "critical" and max_pop is not None and int(max_pop) >= 9:
            return 0.0
        if gold_i < 4:
            return 0.0
        exp_buffer = int(pol.get("exp_interest_buffer", 4))
        if eff_cap == 0:
            w_exp_base = 1.0
        elif gold_i >= eff_cap + exp_buffer:
            w_exp_base = 0.95
        elif hp_tier == "critical":
            w_exp_base = max(w_gold, 0.70)
        elif hp_tier == "danger":
            w_exp_base = w_gold * 1.00
        else:
            w_exp_base = w_gold * (0.80 if hp_tier == "healthy" else 0.95)
        m_plane = _lookup_plane_multiplier(stage_info, "exp", pol)
        m_pop = _lookup_pop_multiplier(max_pop, "exp", pol)
        m_hp = float(_as_map(hp_cfg.get("exp_mult")).get(hp_tier, 1.0))
        add_hp = float(_as_map(hp_cfg.get("exp_add")).get(hp_tier, 0.0)) if m_pop > 0.0 else 0.0
        add_node = _lookup_exp_node_add(stage_info, pol) if m_pop > 0.0 else 0.0
        w = (
            (w_exp_base + float(extra_weight)) * m_plane * m_pop + add_hp + add_node
        ) * m_hp * float(weight_multiplier)
        return max(0.0, float(w))

    if norm_intent == "general" and hp is None and stage is None and max_pop is None:
        return max(0.0, float((w_gold + float(extra_weight)) * float(weight_multiplier)))

    low_max_pop = int((pol.get("pop_multipliers") or {}).get("low_max_pop", 7))
    m_plane = _lookup_plane_multiplier(stage_info, "roll", pol)
    m_pop = _lookup_pop_multiplier(max_pop, "roll", pol)

    if norm_intent == "protagonist_roll":
        if max_pop is not None:
            try:
                if int(max_pop) <= low_max_pop:
                    m_pop = max(m_pop, 1.0)
            except (TypeError, ValueError):
                pass
        return _roll_willingness(
            w_gold * m_plane * m_pop, pol, hp_cfg, hp_tier, stage_info, extra_weight, weight_multiplier
        )

    floor = _ROLL_POP_FLOORS.get(hp_tier)
    if floor is not None:
        m_pop = max(m_pop, floor)
    w_base = w_gold * m_plane * m_pop
    if (
        hp_tier == "healthy"
        and max_pop is not None
        and int(max_pop) <= low_max_pop
        and eff_cap > 0
        and gold_i < eff_cap + 2
        and (stage_info is None or (not stage_info.is_final and not stage_info.is_boss and not stage_info.is_encounter))
    ):
        w_base *= 0.75
    overflow_add = (
        min(0.80, max(0.0, (gold_i - (eff_cap + 15)) * 0.025)) if gold_i >= eff_cap + 20 else 0.0
    )
    return _roll_willingness(
        w_base, pol, hp_cfg, hp_tier, stage_info, extra_weight, weight_multiplier, overflow_add
    )


def check_gold_intention(
    gold: int,
    field_units: Optional[Sequence[Any]] = None,
    *,
    main_bond: Optional[str] = None,
    get_character_bonds: Optional[Callable[[str], Sequence[str]]] = None,
    extract_unit_name: Optional[Callable[[Any], str]] = None,
    extra_weight: float = 0.0,
    weight_multiplier: float = 1.0,
    min_gold_override: Optional[int] = None,
    interest_cap_override: Optional[int] = None,
    hp: Optional[int] = None,
    stage: Optional[str] = None,
    max_pop: Optional[int] = None,
    intent: str = "roll",
    stage_schedule: Optional[Mapping[str, Any]] = None,
) -> bool:
    min_gold = resolve_effective_min_gold(
        hp=hp, stage=stage, min_gold_override=min_gold_override, stage_schedule=stage_schedule
    )
    if int(gold) <= min_gold:
        return False
    w = get_spend_willingness(
        gold,
        field_units=field_units,
        main_bond=main_bond,
        get_character_bonds=get_character_bonds,
        extract_unit_name=extract_unit_name,
        extra_weight=extra_weight,
        weight_multiplier=weight_multiplier,
        min_gold_override=min_gold_override,
        interest_cap_override=interest_cap_override,
        hp=hp,
        stage=stage,
        max_pop=max_pop,
        intent=intent,
        stage_schedule=stage_schedule,
    )
    rnd = random.uniform(*GLOBAL_SETTINGS.economy.gold_intention_random_range)
    return (w * rnd) >= GLOBAL_SETTINGS.economy.gold_intention_threshold


def check_refresh_intention(gold: int, field_units: Optional[Sequence[Any]] = None, **kwargs: Any) -> bool:
    kwargs["intent"] = "roll"
    return check_gold_intention(gold, field_units=field_units, **kwargs)


def check_buy_exp_intention(gold: int, field_units: Optional[Sequence[Any]] = None, **kwargs: Any) -> bool:
    kwargs["intent"] = "exp"
    return check_gold_intention(gold, field_units=field_units, **kwargs)


def check_protagonist_roll_intention(
    gold: int, field_units: Optional[Sequence[Any]] = None, **kwargs: Any
) -> bool:
    kwargs["intent"] = "protagonist_roll"
    return check_gold_intention(gold, field_units=field_units, **kwargs)


__all__ = [
    "StageProgressInfo",
    "parse_stage_progress",
    "classify_hp_tier",
    "resolve_effective_min_gold",
    "get_spend_willingness",
    "check_gold_intention",
    "check_refresh_intention",
    "check_buy_exp_intention",
    "check_protagonist_roll_intention",
]
