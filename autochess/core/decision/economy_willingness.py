# -*- coding: utf-8 -*-
"""
core/decision/economy_willingness.py - 全局金币消费 × HP × 节点数 双通道随机意愿引擎

核心设计：
1. 保留 `willingness * uniform(1.0, 2.0) >= 1.0` 随机概率架构；
2. 拆分双通道消费意愿：
   - `intent="exp"`（买经验升人口）：满息后优先冲 8/9 人口；濒死 (hp<=15) 或 3-7 终局或满级时抑制；
   - `intent="roll"`（付费刷新）：低人口+健康血量时强压低（攒息升人口，移除旧主羁绊<3暴走项）；
     随 8/9+ 人口高费率拐点、HP 四档压力（50/30/15）、遭遇(1-7/2-5/3-5)与首领(1-9/2-7)检定及 3-7 决战分级抬升；
3. 动态保底门槛 `resolve_effective_min_gold`：常规 10G（或策略覆写），濒死 (hp<=15) 或 3-7 自动降为 0G 允许花光；
4. 仅约束付费刷新与商店买经验/刷店分流，绝不限制商店买牌或其他花金币操作。
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from core.settings import GLOBAL_SETTINGS

_DEFAULT_MIN_SPEND_GOLD = 10
_DEFAULT_ENCOUNTER_STAGES = frozenset({"1-7", "2-5", "3-5"})
_DEFAULT_BOSS_STAGES = frozenset({"1-9", "2-7", "3-7"})
_RE_STAGE_CODE = re.compile(r"(\d+)\s*[-－—]\s*(\d+)")


@dataclass(frozen=True)
class StageProgressInfo:
    """规范化后的当前节点进度元数据。"""

    stage_code: str
    plane: int
    node: int
    is_encounter: bool
    is_boss: bool
    is_final: bool


def _get_economy_policy() -> Dict[str, Any]:
    """优先从 DataRepository 热读取 data/season_rules.yaml 的 economy_policy，缺失回退 GLOBAL_SETTINGS。"""
    base = dict(getattr(GLOBAL_SETTINGS.economy, "economy_policy", {}) or {})
    try:
        from core.season.repository import get_data_repository

        sr = get_data_repository().get_season_rules()
        if isinstance(sr, dict) and isinstance(sr.get("economy_policy"), dict):
            raw = sr["economy_policy"]
            for k, v in raw.items():
                if isinstance(v, dict) and isinstance(base.get(k), dict):
                    merged = dict(base[k])
                    for sk, sv in v.items():
                        if isinstance(sv, dict) and isinstance(merged.get(sk), dict):
                            merged[sk] = {**merged[sk], **sv}
                        else:
                            merged[sk] = sv
                    base[k] = merged
                else:
                    base[k] = v
    except Exception:
        pass
    return base


def _load_stage_schedule_cached(stage_schedule: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if isinstance(stage_schedule, dict):
        return stage_schedule
    try:
        from core.season.repository import get_data_repository

        loaded = get_data_repository().get_json("stage_schedule.json", default={})
        if isinstance(loaded, dict):
            return loaded
    except Exception:
        pass
    return {}


def parse_stage_progress(
    stage: Optional[str],
    stage_schedule: Optional[Dict[str, Any]] = None,
    *,
    policy: Optional[Dict[str, Any]] = None,
) -> Optional[StageProgressInfo]:
    """将 'X-Y' 阶段字符串解析为位面号、节点号与遭遇/首领/终局标记。"""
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

    pol = policy if isinstance(policy, dict) else _get_economy_policy()
    final_code = str(pol.get("final_stage_code") or "3-7").strip()
    sched = _load_stage_schedule_cached(stage_schedule)
    enc_set = set(sched.get("encounter_stages") or _DEFAULT_ENCOUNTER_STAGES)
    boss_set = set(sched.get("boss_stages") or _DEFAULT_BOSS_STAGES)

    is_final = (code == final_code) or (plane >= 3 and node >= 7)
    is_boss = (code in boss_set) or is_final
    is_encounter = code in enc_set
    return StageProgressInfo(
        stage_code=code,
        plane=plane,
        node=node,
        is_encounter=is_encounter,
        is_boss=is_boss,
        is_final=is_final,
    )


def classify_hp_tier(hp: Optional[int], policy: Optional[Dict[str, Any]] = None) -> str:
    """将当前血量映射为 healthy / warning / danger / critical 四档。"""
    if hp is None:
        return "healthy"
    try:
        hp_val = int(hp)
    except (TypeError, ValueError):
        return "healthy"
    pol = policy if isinstance(policy, dict) else _get_economy_policy()
    tiers = pol.get("hp_tiers") if isinstance(pol.get("hp_tiers"), dict) else {}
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
    stage_schedule: Optional[Dict[str, Any]] = None,
    policy: Optional[Dict[str, Any]] = None,
) -> int:
    """解析动态保底金币门槛：濒死 (hp<=20) 或终局 (3-7) 清零为 0G，危险档压低至 <=5G，警觉档压低高额覆盖上限。"""
    pol = policy if isinstance(policy, dict) else _get_economy_policy()
    stage_info = parse_stage_progress(stage, stage_schedule, policy=pol)
    hp_tier = classify_hp_tier(hp, policy=pol)

    if (stage_info is not None and stage_info.is_final) or hp_tier == "critical":
        return 0

    default_floor = int(pol.get("default_min_spend_gold", _DEFAULT_MIN_SPEND_GOLD))
    base_floor = int(min_gold_override) if min_gold_override is not None else default_floor
    hp_cfg = pol.get("hp_tiers") if isinstance(pol.get("hp_tiers"), dict) else {}
    if hp_tier == "danger":
        danger_cap = int(hp_cfg.get("danger_min_spend_gold", 5))
        return max(0, min(base_floor, danger_cap))
    if hp_tier == "warning":
        warn_cap = int(hp_cfg.get("warning_max_spend_floor", 20))
        return max(0, min(base_floor, warn_cap))
    return max(0, base_floor)


def _lookup_pop_multiplier(
    max_pop: Optional[int],
    channel: str,
    policy: Dict[str, Any],
) -> float:
    if max_pop is None:
        return 1.0
    try:
        pop_val = int(max_pop)
    except (TypeError, ValueError):
        return 1.0
    pop_cfg = policy.get("pop_multipliers") if isinstance(policy.get("pop_multipliers"), dict) else {}
    low_max = int(pop_cfg.get("low_max_pop", 7))
    chan_map = pop_cfg.get(channel) if isinstance(pop_cfg.get(channel), dict) else {}
    if pop_val >= 10:
        return float(chan_map.get("lv10", 0.0 if channel == "exp" else 1.30))
    if pop_val == 9:
        return float(chan_map.get("lv9", 0.65 if channel == "exp" else 1.20))
    if pop_val == 8:
        return float(chan_map.get("lv8", 1.30 if channel == "exp" else 0.90))
    if pop_val <= low_max:
        return float(chan_map.get("low", 1.55 if channel == "exp" else 0.45))
    return 1.0


def _lookup_plane_multiplier(
    stage_info: Optional[StageProgressInfo],
    channel: str,
    policy: Dict[str, Any],
) -> float:
    if stage_info is None:
        return 1.0
    plane_cfg = policy.get("plane_multipliers") if isinstance(policy.get("plane_multipliers"), dict) else {}
    p_key = str(max(1, min(3, stage_info.plane)))
    entry = plane_cfg.get(p_key) if isinstance(plane_cfg.get(p_key), dict) else {}
    return float(entry.get(channel, 1.0))


def _lookup_node_add(
    stage_info: Optional[StageProgressInfo],
    hp_tier: str,
    policy: Dict[str, Any],
) -> float:
    """按遭遇/首领/终局节点返回付费刷新与主角光环刷新的节点加权增量。"""
    node_cfg = policy.get("stage_node_bonuses") if isinstance(policy.get("stage_node_bonuses"), dict) else {}
    add_node = 0.0
    if stage_info is None:
        return add_node
    if stage_info.is_final:
        add_node += float(node_cfg.get("final_stage_roll_add", 1.20))
    elif stage_info.is_boss:
        if hp_tier != "healthy":
            add_node += float(node_cfg.get("boss_low_hp_roll_add", 0.25))
        else:
            add_node += float(node_cfg.get("boss_roll_add", 0.18))
    elif stage_info.is_encounter:
        add_node += float(node_cfg.get("encounter_roll_add", 0.10))
    return add_node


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
    stage_schedule: Optional[Dict[str, Any]] = None,
) -> float:
    """计算当前金币、HP、节点数与人口状态下的双通道随机消费意愿系数。

    通道说明:
    - intent="roll"（默认）：控制商店付费刷新意愿（低人口+健康血量强压攒息）；
    - intent="protagonist_roll"：主角光环独立付费刷新通道（不吃低人口 0.45 惩罚，更高基础意愿）；
    - intent="exp"：控制买经验升人口意愿（满息后优先冲 8/9 人口，濒死或 3-7 抑制）；
    - intent="general"：兼容纯金币基础曲线（不额外叠加人口/买经验偏向）。
    """
    pol = _get_economy_policy()
    min_gold = resolve_effective_min_gold(
        hp=hp,
        stage=stage,
        min_gold_override=min_gold_override,
        stage_schedule=stage_schedule,
        policy=pol,
    )
    if int(gold) <= min_gold:
        return 0.0

    eff_cap = max(0, int(interest_cap_override)) if interest_cap_override is not None else 50
    cap_delta = eff_cap - 50 if interest_cap_override is not None else 0

    w_gold = float(GLOBAL_SETTINGS.economy.spend_willingness_default)
    for threshold, val in GLOBAL_SETTINGS.economy.spend_willingness_tiers:
        eff_threshold = max(0, int(threshold) + cap_delta)
        if gold < eff_threshold:
            w_gold = float(val)
            break

    stage_info = parse_stage_progress(stage, stage_schedule, policy=pol)
    hp_tier = classify_hp_tier(hp, policy=pol)
    hp_cfg = pol.get("hp_tiers") if isinstance(pol.get("hp_tiers"), dict) else {}
    norm_intent = str(intent or "roll").strip().lower()

    # 1. 买经验通道 (intent == "exp")
    if norm_intent == "exp":
        if (stage_info is not None and stage_info.is_final) or hp_tier == "critical":
            return 0.0
        if max_pop is not None and int(max_pop) >= 10:
            return 0.0
        if int(gold) < 4:
            return 0.0

        exp_buffer = int(pol.get("exp_interest_buffer", 4))
        if eff_cap == 0:
            # 禁息局（如买断制）：无利息留存收益，直接积极买经验冲高等级
            w_exp_base = 1.0
        elif int(gold) >= eff_cap + exp_buffer:
            # 满息溢出余钱：强驱动升级吃高费卡概率
            w_exp_base = 0.95
        else:
            # 尚未满息或买了会跌破满息线：健康血量优先滚满 50G 利息，警觉/危险血量放宽升人口节奏提战力
            w_exp_base = w_gold * (0.80 if hp_tier == "healthy" else 0.95)

        m_plane_exp = _lookup_plane_multiplier(stage_info, "exp", pol)
        m_pop_exp = _lookup_pop_multiplier(max_pop, "exp", pol)
        exp_mult_map = hp_cfg.get("exp_mult") if isinstance(hp_cfg.get("exp_mult"), dict) else {}
        m_hp_exp = float(exp_mult_map.get(hp_tier, 1.0))

        w = (w_exp_base + float(extra_weight)) * m_plane_exp * m_pop_exp * m_hp_exp * float(weight_multiplier)
        return max(0.0, float(w))

    # 2. 兼容通用通道 (无 hp/stage/max_pop 语境时纯按金币阶梯)
    if norm_intent == "general" and hp is None and stage is None and max_pop is None:
        w = (w_gold + float(extra_weight)) * float(weight_multiplier)
        return max(0.0, float(w))

    # 2.5 主角光环独立刷新通道 (intent == "protagonist_roll")：不吃商店低人口 0.45 惩罚，
    # 按保底金币与更高基础意愿判定（调用方 extra_weight=+0.20 提供更高基础意愿）。
    if norm_intent == "protagonist_roll":
        m_plane_p = _lookup_plane_multiplier(stage_info, "roll", pol)
        m_pop_p = _lookup_pop_multiplier(max_pop, "roll", pol)
        low_max_pop = int((pol.get("pop_multipliers") or {}).get("low_max_pop", 7))
        if max_pop is not None:
            try:
                if int(max_pop) <= low_max_pop:
                    m_pop_p = max(m_pop_p, 1.0)
            except (TypeError, ValueError):
                pass
        roll_mult_map = hp_cfg.get("roll_mult") if isinstance(hp_cfg.get("roll_mult"), dict) else {}
        roll_add_map = hp_cfg.get("roll_add") if isinstance(hp_cfg.get("roll_add"), dict) else {}
        m_hp_p = float(roll_mult_map.get(hp_tier, 1.0))
        add_hp_p = float(roll_add_map.get(hp_tier, 0.0))
        add_node_p = _lookup_node_add(stage_info, hp_tier, pol)
        w_base_p = w_gold * m_plane_p * m_pop_p
        w = (w_base_p + add_hp_p + add_node_p + float(extra_weight)) * m_hp_p * float(weight_multiplier)
        return max(0.0, float(w))

    # 3. 付费刷新通道 (intent == "roll")
    m_plane_roll = _lookup_plane_multiplier(stage_info, "roll", pol)
    m_pop_roll = _lookup_pop_multiplier(max_pop, "roll", pol)
    # 低血量时解除/放宽低人口(pop<=7)的 0.45 刷店抑制，避免在 25~45 HP 还死守金币暴毙
    if hp_tier in ("danger", "critical"):
        m_pop_roll = max(m_pop_roll, 1.0)
    elif hp_tier == "warning":
        m_pop_roll = max(m_pop_roll, 0.72)
    roll_mult_map = hp_cfg.get("roll_mult") if isinstance(hp_cfg.get("roll_mult"), dict) else {}
    roll_add_map = hp_cfg.get("roll_add") if isinstance(hp_cfg.get("roll_add"), dict) else {}
    m_hp_roll = float(roll_mult_map.get(hp_tier, 1.0))
    add_hp = float(roll_add_map.get(hp_tier, 0.0))

    add_node = _lookup_node_add(stage_info, hp_tier, pol)

    w_base = w_gold * m_plane_roll * m_pop_roll

    # 低人口 + 健康血量 + 未满息 + 非关键检定节点：额外抑制破息低级 D 牌
    low_max_pop = int((pol.get("pop_multipliers") or {}).get("low_max_pop", 7))
    if (
        hp_tier == "healthy"
        and max_pop is not None
        and int(max_pop) <= low_max_pop
        and eff_cap > 0
        and int(gold) < eff_cap + 2
        and (stage_info is None or (not stage_info.is_final and not stage_info.is_boss and not stage_info.is_encounter))
    ):
        w_base *= 0.75

    # 极高金币溢出保护（如 gold >= interest_cap + 20，或禁息局高金溢出且买经验被禁用/封顶时，防止死囤金币）
    overflow_start = eff_cap + 15
    overflow_add = (
        min(0.80, max(0.0, (int(gold) - overflow_start) * 0.025))
        if int(gold) >= eff_cap + 20
        else 0.0
    )

    # 血量止损、节点战力检定与高金溢出加分不受低级/前期省钱倍率衰减，确保危急时刻、3-7 及高金溢出必然发力
    w = (w_base + add_hp + add_node + overflow_add + float(extra_weight)) * m_hp_roll * float(weight_multiplier)
    return max(0.0, float(w))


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
    stage_schedule: Optional[Dict[str, Any]] = None,
) -> bool:
    """全局金币意向函数：willingness * uniform(1.0, 2.0) >= 1.0；金币 <= 动态保底门槛时固定返回 False。"""
    min_gold = resolve_effective_min_gold(
        hp=hp,
        stage=stage,
        min_gold_override=min_gold_override,
        stage_schedule=stage_schedule,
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


def check_refresh_intention(
    gold: int,
    field_units: Optional[Sequence[Any]] = None,
    **kwargs: Any,
) -> bool:
    """语义化付费刷新意向判定包装（固定 intent='roll'）。"""
    kwargs["intent"] = "roll"
    return check_gold_intention(gold, field_units=field_units, **kwargs)


def check_buy_exp_intention(
    gold: int,
    field_units: Optional[Sequence[Any]] = None,
    **kwargs: Any,
) -> bool:
    """语义化买经验升人口意向判定包装（固定 intent='exp'）。"""
    kwargs["intent"] = "exp"
    return check_gold_intention(gold, field_units=field_units, **kwargs)


def check_protagonist_roll_intention(
    gold: int,
    field_units: Optional[Sequence[Any]] = None,
    **kwargs: Any,
) -> bool:
    """语义化主角光环独立付费刷新意向判定包装（固定 intent='protagonist_roll'）。"""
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
