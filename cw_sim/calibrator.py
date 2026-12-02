# -*- coding: utf-8 -*-
"""
cw_sim/calibrator.py - 双轴战斗公式校准器（真实 A8 SSS 满血样本 + 5 类反例分离度 + 装备集中度单调性）

校准闭环（全部在 A8_20 / A8_18 的 3-7 首领战上检验，见 COMBAT_FORMULA.md §4）：
  1. 正样本：社区 3 份真实 A8 财富造物主 18~20 · SSS 满血通关阵容，要求
     win_prob >= 0.85 且 clear_time_ratio <= 0.80；
  2. 反例：5 类典型崩盘阵容（1★ 杂牌 / 纯辅助无主C / 无生存脆皮 / 缺人口 /
     装备散乱平摊），要求 win_prob <= 0.35；
  3. 正负分离度 separation_gap >= 0.70；
  4. 装备集中度单调性：在**完全相同的阵容与完全相同的装备总量**下，只把装备
     从 1 费挂件逐步搬回主 C，win_prob 必须单调递增（主 C 满装核爆 vs 平摊散装）。
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cw_sim.combat_model import DualAxisCombatModel
from cw_sim.data_loader import SimDataBundle, load_sim_data
from cw_sim.schemas import SimActiveModifiers, SimUnit

# --- 正反例判定阈值（与 COMBAT_FORMULA.md §4 保持一致） ---
POS_MIN_WIN_PROB = 0.85
POS_MAX_CLEAR_TIME_RATIO = 0.80
NEG_MAX_WIN_PROB = 0.35
MIN_SEPARATION_GAP = 0.70

# --- 装备集中度验证板：与真实 A8 SSS 阵容同构（4 个高费核心 + 4 个 1 费挂件） ---
# 主 C 遐蝶 3★ 承载 "满装集中" 变量；其余核心与挂件装备在扫描中保持不变，
# 从而把「装备集中度」隔离成唯一自变量（装备总量恒定 12 件）。
_CONCENTRATION_CARRY: Tuple[str, int] = ("遐蝶", 3)
_CONCENTRATION_CORE: Tuple[Tuple[str, int], ...] = (("刃", 2), ("风堇", 2), ("昔涟", 2))
_CONCENTRATION_FILLERS: Tuple[Tuple[str, int], ...] = (("长夜月", 2), ("火花", 2), ("灵砂", 2))
_CONCENTRATION_SINK: Tuple[str, int] = ("真珠", 2)  # 承载被"匀摊"出去的剩余装备的 1 费挂件
_CONCENTRATION_ITEM_BUDGET = 12


# 社区样本里的简写 → 真实角色全名（觉醒/形态后缀）。缺这一层会让"开拓者/三月七"
# 回退成"3 费无职责无羁绊"，系统性低估社区样本。
_CHARACTER_ALIASES: Dict[str, str] = {
    "开拓者": "开拓者·欢愉",
    "三月七": "三月七·巡猎",
}


def _resolve_spec(bundle: SimDataBundle, role_name: str) -> Optional[Any]:
    """解析角色名，越靠前的来源越可信（全部 miss 才返回 None）。

    1. bundle.resolve_character(name)：代理 1 在 data_loader 提供的统一入口
       （含 aliases.json 与"开拓者 → 开拓者·欢愉"这类前缀根别名），存在即优先；
    2. bundle.characters 精确名；
    3. 中点变体（阮•梅 ↔ 阮·梅）；
    4. _CHARACTER_ALIASES 简写别名（开拓者 → 开拓者·欢愉、三月七 → 三月七·巡猎）；
    5. 前缀根匹配（name 是某角色全名 "·" 之前的部分），按名称排序保证确定性。
    """
    raw = str(role_name or "").strip()
    if not raw:
        return None

    resolver = getattr(bundle, "resolve_character", None)
    if callable(resolver):
        try:
            spec = resolver(raw)
        except Exception:  # noqa: BLE001 - 解析异常不得打断校准
            spec = None
        if spec is not None:
            return spec

    spec = bundle.characters.get(raw)
    if spec is not None:
        return spec

    for variant in (raw.replace("•", "·"), raw.replace("·", "•")):
        spec = bundle.characters.get(variant)
        if spec is not None:
            return spec

    alias = _CHARACTER_ALIASES.get(raw)
    if alias:
        spec = bundle.characters.get(alias)
        if spec is not None:
            return spec

    head = raw.split("·", 1)[0]
    for full_name in sorted(bundle.characters):
        if full_name.split("·", 1)[0] == head:
            return bundle.characters[full_name]
    return None


def _build_unit(bundle: SimDataBundle, uid: int, role_name: str, star: int, item_count: int) -> SimUnit:
    # 统一走 _resolve_spec：官方 resolve_character → 精确名 → 中点变体 → 别名 → 前缀根
    spec = _resolve_spec(bundle, role_name)
    cost = spec.cost if spec else 3
    bonds = spec.bonds if spec else ()
    role_types = spec.role_types if spec else ()
    pref_row = spec.preferred_row if spec else "front"
    zone = "back" if pref_row == "back" else "front"
    rec = list(spec.recommended_items) if spec else []
    items = [rec[k] if k < len(rec) else f"进阶装备_{k}" for k in range(max(0, int(item_count)))]
    return SimUnit(
        uid=uid,
        role_name=spec.name if spec else role_name,
        cost=cost,
        star=star,
        bonds=bonds,
        role_types=role_types,
        preferred_row=pref_row,
        zone=zone,
        slot_idx=uid - 1,
        equipped_items=items,
    )


def _sample_modifiers(bundle: SimDataBundle, sample: Dict[str, Any]) -> SimActiveModifiers:
    """把社区样本的环境/策略/光环/词缀还原成局内修正器（词缀作用于敌方三维）。"""
    mods = SimActiveModifiers(
        selected_adventure=sample.get("adventure"),
        selected_env="calibration_env",
        selected_strategies=["s1", "s2", "s3"],
        selected_halos=[(f"h{k}", r) for k, r in enumerate(sample.get("halo_targets") or [])],
        active_affixes=list(sample.get("affixes") or []),
    )
    for af in mods.active_affixes:
        eff = bundle.affix_effects.get(af, {})
        if eff.get("boss_enemy_mult"):
            mods.boss_enemy_mult *= float(eff["boss_enemy_mult"])
        if eff.get("enemy_hp_mult"):
            mods.enemy_hp_mult *= float(eff["enemy_hp_mult"])
        if eff.get("enemy_atk_mult"):
            mods.enemy_atk_mult *= float(eff["enemy_atk_mult"])
    return mods


def build_concentration_board(bundle: SimDataBundle, carry_items: int) -> Tuple[List[SimUnit], int]:
    """构造装备集中度验证板：装备总量恒定，只改变「主 C 背包」与「1 费挂件」的归属。

    - carry_items = 3：主 C 满装集中（3 件 BiS 成装，挂件仅保留 9 件散装）
    - carry_items = 0：主 C 裸装，全部 12 件装备匀摊到 4 个 1 费挂件（neg_scattered_items）
    """
    k = max(0, min(3, int(carry_items)))
    layout: List[Tuple[str, int, int]] = [(_CONCENTRATION_CARRY[0], _CONCENTRATION_CARRY[1], k)]
    layout += [(name, star, 0) for name, star in _CONCENTRATION_CORE]
    layout += [(name, star, 3) for name, star in _CONCENTRATION_FILLERS]
    layout.append((_CONCENTRATION_SINK[0], _CONCENTRATION_SINK[1], _CONCENTRATION_ITEM_BUDGET - 9 - k))
    units = [_build_unit(bundle, i + 1, name, star, cnt) for i, (name, star, cnt) in enumerate(layout)]
    total_items = sum(len(u.equipped_items) for u in units)
    return units, total_items


def evaluate_concentration_sweep(
    bundle: Optional[SimDataBundle] = None,
    model: Optional[DualAxisCombatModel] = None,
    *,
    max_carry_items: int = 3,
) -> Dict[str, Any]:
    """装备集中度扫描：装备总量恒定 12 件，主 C 从 0 件 → 3 件满装，胜率必须单调递增。"""
    data = bundle or load_sim_data()
    cm = model or DualAxisCombatModel(data)
    rng = random.Random(2026)
    base_mods = SimActiveModifiers(selected_env="env", selected_strategies=["s1", "s2"])

    rows: List[Dict[str, Any]] = []
    for k in range(0, max(1, int(max_carry_items)) + 1):
        units, total_items = build_concentration_board(data, k)
        rep = cm.resolve_battle(
            stage_id="3-7",
            plane=3,
            node_type="boss",
            difficulty="A8_20",
            field_units=units,
            modifiers=base_mods,
            rng=rng,
        )
        rows.append({
            "carry_items": k,
            "carry_item_share": round(k / 3.0, 3),
            "total_items": total_items,
            "team_dps": rep.team_dps,
            "team_ehp": rep.team_ehp,
            "clear_time_ratio": rep.clear_time_ratio,
            "win_prob": rep.win_prob,
        })

    probs = [r["win_prob"] for r in rows]
    monotonic = all(b >= a - 1e-9 for a, b in zip(probs, probs[1:]))
    item_counts = {r["total_items"] for r in rows}
    return {
        "board": "遐蝶3★(主C) + 刃/风堇/昔涟 + 长夜月/火花/灵砂/真珠(1费挂件)",
        "item_budget_constant": len(item_counts) == 1,
        "total_items": rows[0]["total_items"],
        "rows": rows,
        "monotonic_in_win_prob": bool(monotonic),
        "scattered_win_prob": probs[0],
        "concentrated_win_prob": probs[-1],
        "concentration_spread": round(probs[-1] - probs[0], 4),
    }


def evaluate_calibration_suite(
    bundle: Optional[SimDataBundle] = None,
    model: Optional[DualAxisCombatModel] = None,
) -> Dict[str, Any]:
    """用 3 份真实 A8 SSS 样本 + 5 份典型反例阵容验证双轴战斗公式的合理性与分离度。"""
    data = bundle or load_sim_data()
    cm = model or DualAxisCombatModel(data)
    rng = random.Random(2026)

    positives: List[Dict[str, Any]] = []
    for sample in data.community_samples:
        units = [
            _build_unit(
                data,
                i + 1,
                str(u.get("role_name") or ""),
                int(u.get("star", 2) or 2),
                int(u.get("item_count", 0) or 0),
            )
            for i, u in enumerate(sample.get("lineup") or [])
        ]
        mods = _sample_modifiers(data, sample)

        diff = str(sample.get("difficulty_tier") or "A8_20")
        rep = cm.resolve_battle(
            stage_id="3-7",
            plane=3,
            node_type="boss",
            difficulty=diff,
            field_units=units,
            modifiers=mods,
            rng=rng,
        )
        positives.append({
            "id": sample.get("id"),
            "difficulty": diff,
            "win_prob": rep.win_prob,
            "clear_time_ratio": rep.clear_time_ratio,
            "team_dps": rep.team_dps,
            "team_ehp": rep.team_ehp,
            "team_power": rep.team_power,
            "enemy_power": rep.enemy_power,
            "passed": bool(
                rep.win_prob >= POS_MIN_WIN_PROB and rep.clear_time_ratio <= POS_MAX_CLEAR_TIME_RATIO
            ),
            "breakdown": rep.breakdown,
        })

    # 构造 5 类反例阵容（在 A8_20 3-7 首领战应显著弱于真实 SSS 队）
    all_specs = list(data.characters.values())
    low_cost = [s for s in all_specs if s.cost <= 2][:8]
    supports_only = [s for s in all_specs if "主c" not in s.role_types and "输出" not in s.role_types][:8]
    carries_no_sustain = [s for s in all_specs if ("主c" in s.role_types or "输出" in s.role_types) and "生存" not in s.role_types][:8]
    scattered_units, scattered_items = build_concentration_board(data, 0)

    neg_cases: List[Tuple[str, str, Sequence[SimUnit]]] = [
        ("neg_1star_ragtag", "全 1★ 低费杂牌（无升星/无成装）", [_build_unit(data, i + 1, s.name, 1, 0) for i, s in enumerate(low_cost)]),
        ("neg_no_carry_support_only", "纯辅助无主 C（打不死怪）", [_build_unit(data, i + 1, s.name, 2, 1) for i, s in enumerate(supports_only)]),
        ("neg_no_sustain_glass", "8 个纯输出 0 生存（无治疗/无守护，EHP 崩溃）", [_build_unit(data, i + 1, s.name, 2, 1) for i, s in enumerate(carries_no_sustain)]),
        ("neg_underpop_5units", "缺人口 5 单位（前排与羁绊全断档）", [_build_unit(data, i + 1, s.name, 2, 1) for i, s in enumerate(all_specs[:5])]),
        ("neg_scattered_items", "装备散乱平摊给 1 费挂件（主 C 裸装，同 12 件总量）", scattered_units),
    ]
    negatives: List[Dict[str, Any]] = []
    base_mods = SimActiveModifiers(selected_env="env", selected_strategies=["s1", "s2"])
    for name, desc, units in neg_cases:
        rep = cm.resolve_battle(
            stage_id="3-7",
            plane=3,
            node_type="boss",
            difficulty="A8_20",
            field_units=units,
            modifiers=base_mods,
            rng=rng,
        )
        negatives.append({
            "id": name,
            "desc": desc,
            "units": len(units),
            "items": sum(len(u.equipped_items) for u in units),
            "win_prob": rep.win_prob,
            "clear_time_ratio": rep.clear_time_ratio,
            "team_dps": rep.team_dps,
            "team_ehp": rep.team_ehp,
            "team_power": rep.team_power,
            "enemy_power": rep.enemy_power,
            "survival_ratio": rep.breakdown.get("survival_ratio"),
            "survival_factor": rep.breakdown.get("survival_factor"),
            "passed": bool(rep.win_prob <= NEG_MAX_WIN_PROB),
        })

    pos_avg = sum(p["win_prob"] for p in positives) / max(1, len(positives))
    neg_avg = sum(n["win_prob"] for n in negatives) / max(1, len(negatives))
    sep = pos_avg - neg_avg
    sweep = evaluate_concentration_sweep(data, cm)

    positives_ok = all(p["passed"] for p in positives)
    negatives_ok = all(n["passed"] for n in negatives)
    return {
        "positive_avg_win_prob": round(pos_avg, 4),
        "negative_avg_win_prob": round(neg_avg, 4),
        "separation_gap": round(sep, 4),
        "worst_positive_win_prob": round(min(p["win_prob"] for p in positives), 4),
        "max_positive_clear_time_ratio": round(max(p["clear_time_ratio"] for p in positives), 4),
        "worst_negative_win_prob": round(max(n["win_prob"] for n in negatives), 4),
        "thresholds": {
            "pos_min_win_prob": POS_MIN_WIN_PROB,
            "pos_max_clear_time_ratio": POS_MAX_CLEAR_TIME_RATIO,
            "neg_max_win_prob": NEG_MAX_WIN_PROB,
            "min_separation_gap": MIN_SEPARATION_GAP,
        },
        "all_positives_passed": bool(positives_ok),
        "all_negatives_passed": bool(negatives_ok),
        "concentration_sweep": sweep,
        "calibration_passed": bool(
            positives_ok
            and negatives_ok
            and pos_avg >= POS_MIN_WIN_PROB
            and neg_avg <= NEG_MAX_WIN_PROB
            and sep >= MIN_SEPARATION_GAP
            and sweep["monotonic_in_win_prob"]
        ),
        "positives": positives,
        "negatives": negatives,
    }
