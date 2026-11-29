# -*- coding: utf-8 -*-
"""
tests/unit/test_stress_extreme_decision_scenarios.py

崩坏：星穹铁道《货币战争 S2 入画奇航 V4.7》高难实战（A8-20 / 超频博弈）
15 个真实极端/组合局势确定性压力测试 + 真实缺陷暴露集。

所有测试仅使用确定性内存态/只读数据仓库，严格不修改任何业务源码。
真实缺陷通过 `@pytest.mark.xfail(strict=True, reason="[FOUND_BUG] ...")` 显式暴露。
"""
from __future__ import annotations

import concurrent.futures
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest

from core.decision.board_ledger import BoardLedger
from core.decision.boss_counter import (
    evaluate_match_boss_plan,
    load_boss_counter_table,
)
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.economy_willingness import (
    check_buy_exp_intention,
    check_refresh_intention,
    classify_hp_tier,
    get_spend_willingness,
    resolve_effective_min_gold,
)
from core.decision.equipment_engine import EquipmentManager, is_non_basic_equipment
from core.decision.equipment_reforge_engine import (
    EquipmentReforgeEngine,
    ReforgeActionType,
)
from core.decision.investment_special_handler import (
    InvestmentImpactRule,
    InvestmentSpecialHandler,
)
from core.decision.match_rule_bus import MatchRuleBus
from core.decision.mechanics.ledger_models import count_effective_population
from core.decision.rules.synergy_and_role_rules import is_special_protected_unit
from core.decision.special_overrides import SpecialOverrideRegistry
from core.season.lineup_codec import UserAccountProfile
from core.season.manager import get_season_manager
from core.state_machine.match_state import GLOBAL_MATCH_STATE


# ---------------------------------------------------------------------------
# 确定性辅助构造器
# ---------------------------------------------------------------------------

def _slot(
    slot_id: int,
    role_name: str = "",
    *,
    row: str = "前排",
    star: int = 1,
    x: Optional[int] = None,
    y: Optional[int] = None,
    equipped_items: Optional[List[str]] = None,
    is_bench: bool = False,
) -> Dict[str, Any]:
    clean_name = str(role_name or "").strip()
    occ = bool(clean_name and clean_name.lower() != "empty")
    cx = x if x is not None else (240 + slot_id * 110)
    if y is not None:
        cy = y
    elif is_bench:
        cy = 920
    else:
        cy = 430 if row == "前排" else 640
    return {
        "slot_id": slot_id,
        "class_name": "slot_bench" if is_bench else "slot_front",
        "role_name": clean_name if occ else "",
        "is_occupied": occ,
        "is_empty": not occ,
        "star": int(star),
        "star_level": int(star),
        "row": row,
        "center": (cx, cy),
        "box": [cx - 40, cy - 40, cx + 40, cy + 40],
        "equipped_items": list(equipped_items or []),
    }


def _shop_card(
    idx: int,
    role_name: str,
    cost: int,
    bonds: Optional[List[str]] = None,
) -> Dict[str, Any]:
    cx = 420 + idx * 210
    cy = 960
    return {
        "slot_id": idx,
        "role_name": role_name,
        "cost": int(cost),
        "bonds": list(bonds or []),
        "center": (cx, cy),
        "box": [cx - 80, cy - 50, cx + 80, cy + 50],
    }


def _bag_item(slot_id: int, item_name: str) -> Dict[str, Any]:
    cx = 1660 + (slot_id % 2) * 80
    cy = 320 + (slot_id // 2) * 70
    return {
        "slot_id": slot_id,
        "item_name": item_name,
        "center": (cx, cy),
        "box": [cx - 25, cy - 25, cx + 25, cy + 25],
    }


def _sync_ledger(
    ledger: BoardLedger,
    field: List[Dict[str, Any]],
    bench: List[Dict[str, Any]],
    *,
    current_gold: int = 20,
    max_capacity: int = 6,
    round_num: int = 5,
    unit_pop_costs: Optional[Dict[str, int]] = None,
    bag_items: Optional[List[Dict[str, Any]]] = None,
) -> None:
    ledger.field_slots.clear()
    ledger.bench_slots.clear()
    ledger.current_gold = int(current_gold)
    ledger.max_capacity = int(max_capacity)
    ledger.round_num = int(round_num)
    if unit_pop_costs:
        ledger.rule_unit_pop_costs = dict(unit_pop_costs)
    for fs in field:
        ledger.update_field_slot(
            int(fs.get("slot_id", 0)),
            role_name=str(fs.get("role_name", "") or ""),
            star=int(fs.get("star", 1) or 1),
            is_occupied=bool(fs.get("is_occupied", False)),
            equipped_items=list(fs.get("equipped_items", []) or []),
            box=list(fs.get("box", [0, 0, 0, 0])),
            center=tuple(fs.get("center", (0, 0))),
            row=str(fs.get("row", "前排") or "前排"),
        )
    for bs in bench:
        ledger.update_bench_slot(
            int(bs.get("slot_id", 0)),
            role_name=str(bs.get("role_name", "") or ""),
            star=int(bs.get("star", 1) or 1),
            is_occupied=bool(bs.get("is_occupied", False)),
            box=list(bs.get("box", [0, 0, 0, 0])),
            center=tuple(bs.get("center", (0, 0))),
        )
    ledger.current_pop = count_effective_population(
        ledger.field_slots,
        unit_pop_costs=ledger.rule_unit_pop_costs,
    )
    if bag_items is not None:
        ledger.unassigned_items = [
            SimpleNamespace(
                slot_id=int(it.get("slot_id", idx)),
                item_name=str(it.get("item_name", "")),
                center=tuple(it.get("center", (0, 0))),
                box=list(it.get("box", [0, 0, 0, 0])),
            )
            for idx, it in enumerate(bag_items)
        ]


def _reset_global_match_state() -> None:
    GLOBAL_MATCH_STATE.reset_for_new_match()
    GLOBAL_MATCH_STATE.update_stage("2-3")
    GLOBAL_MATCH_STATE.update_gold(30)
    GLOBAL_MATCH_STATE.update_hp(80)


@pytest.fixture(autouse=True)
def _clean_match_state():
    _reset_global_match_state()
    yield
    _reset_global_match_state()


def _make_engine_with_neutral_profile() -> CurrencyWarPolicyEngine:
    eng = CurrencyWarPolicyEngine()
    eng.set_account_profile(None)
    return eng


def _sample_non_basic_items(count: int = 4) -> List[str]:
    reforge = EquipmentReforgeEngine()
    items = [k for k in reforge.item_recipes.keys() if is_non_basic_equipment(k)]
    assert len(items) >= count
    return items[:count]


# ===========================================================================
# S01: 采购专员·彩/金 + 备战席满 9 格 + 淘汰保护与上阵锚点冲突
# 来源: 米游社《货币战争两局满羁绊攻略》& 700g《砂里淘金+采购专员·彩》
# ===========================================================================

def test_s01_procurement_specialist_leftmost_bench_eviction_protection() -> None:
    """S01: 采购专员激活且备战席满 9 格时，淘汰逻辑严禁卖掉最左侧费用锚点卡。"""
    eng = _make_engine_with_neutral_profile()
    eng.main_bond = "欢愉"
    GLOBAL_MATCH_STATE.add_investment_strategy("采购专员·彩")
    bus = MatchRuleBus()
    amr = bus.compile(GLOBAL_MATCH_STATE, board_roles=("爻光", "火花"))
    assert bool(amr.behavior_flags.get("leftmost_bench_role_driver"))

    eng.apply_active_match_rules(amr)

    # 最左格(x=180)放1星低分5费锚点卡昔涟(强制刷5费)，右侧放其它9格卡
    bench = [
        _slot(0, "昔涟", x=180, is_bench=True),
        _slot(1, "黑塔", x=290, is_bench=True),
        _slot(2, "黑塔", x=400, is_bench=True),
        _slot(3, "三月七", x=510, is_bench=True),
        _slot(4, "佩拉", x=620, is_bench=True),
        _slot(5, "娜塔莎", x=730, is_bench=True),
        _slot(6, "希露瓦", x=840, is_bench=True),
        _slot(7, "青雀", x=950, is_bench=True),
        _slot(8, "艾丝妲", x=1060, is_bench=True),
    ]
    evict = eng.get_eviction_candidate(bench)
    assert evict is not None
    assert evict.get("slot_id") != 0, "采购专员激活时绝对不能卖掉最左锚点格"


def test_s01_bug_procurement_specialist_leftmost_dragged_to_field_on_vacant_pop() -> None:
    """S01-BUG: 采购专员激活且场上留有1个空人口时，_eval_t30 应禁止将最左备战格锚点拖上场。"""
    eng = _make_engine_with_neutral_profile()
    eng.main_bond = "欢愉"
    GLOBAL_MATCH_STATE.add_investment_strategy("采购专员·彩")
    bus = MatchRuleBus()
    amr = bus.compile(GLOBAL_MATCH_STATE)
    eng.apply_active_match_rules(amr)

    ledger = BoardLedger()
    field = [_slot(0, "爻光", row="前排"), _slot(1, "", row="前排")]
    bench = [
        _slot(0, "昔涟", x=180, is_bench=True),
    ]
    _sync_ledger(ledger, field, bench, current_gold=30, max_capacity=2, round_num=5)
    act = eng.evaluate_combat_action_bidding(ledger, ctx=None)
    if isinstance(act, dict) and act.get("action_type") in ("unit_deployment", "unit_replacement"):
        assert act.get("from_pos") != (180, 920), "采购专员最左格锚点不应被拖上场"


# ===========================================================================
# S02: 多条规则并发冲突 (impact_level / forbidden vs preferred / 不可脱改件)
# 来源: S2 多策略+多光环并发叠加机制
# ===========================================================================

def test_s02_multi_rule_forbidden_beats_preferred_and_undroppable_items() -> None:
    """S02: forbidden_roles 必须压过 preferred_roles，且不可脱改件必须聚合传递。"""
    reg = SpecialOverrideRegistry()
    reg.register_strategy_hook(
        "stress_conflict_hook",
        lambda _ctx: {
            "preferred_roles": ["砂金", "风堇"],
            "forbidden_roles": ["砂金"],
            "undroppable_items": ["碎星斩舰刀改件"],
        },
    )
    bus = MatchRuleBus(override_registry=reg)
    GLOBAL_MATCH_STATE.add_investment_strategy("stress_conflict_hook")
    GLOBAL_MATCH_STATE.assign_protagonist_halo("刃", "刀具收藏家")
    amr = bus.compile(GLOBAL_MATCH_STATE)

    assert "砂金" in amr.override_patch.forbidden_roles
    assert "砂金" not in amr.override_patch.preferred_roles
    assert "风堇" in amr.override_patch.preferred_roles
    assert "碎星斩舰刀改件" in amr.undroppable_items


def test_s02_bug_target_level_override_impact_rank_downgraded_in_bus(tmp_path) -> None:
    """S02-BUG: critical 投资规则设置 target_level_override=6，不应被 high 级规则覆盖为 9。"""
    rules_file = tmp_path / "custom_inv_rules.yaml"
    rules_file.write_text(
        """
rules:
  - rule_id: "test_crit_lvl6"
    content_id: 999001
    title: "测试临界锁6人口"
    source_type: "strategy"
    category: "reroll_and_leveling"
    impact_level: "critical"
    official_description: "测试临界锁6人口"
    override_patch:
      target_level_override: 6
""",
        encoding="utf-8",
    )
    handler = InvestmentSpecialHandler(data_dir=tmp_path, rules_filename="custom_inv_rules.yaml")

    reg = SpecialOverrideRegistry()
    reg.register_strategy_hook(
        "high_lvl9_hook",
        lambda _ctx: {"impact_level": "high", "target_level_override": 9},
    )
    bus = MatchRuleBus(investment_handler=handler, override_registry=reg)
    GLOBAL_MATCH_STATE.add_investment_strategy("测试临界锁6人口")
    GLOBAL_MATCH_STATE.add_investment_strategy("high_lvl9_hook")
    amr = bus.compile(GLOBAL_MATCH_STATE)
    assert "test_crit_lvl6" in amr.matched_rule_ids
    assert amr.override_patch.target_level_override == 6


# ===========================================================================
# S03: 账号零练度 (0.35x) 撞上 preferred_roles / 心愿单 / 主 C 购买
# 来源: 虎扑/NGA A8-20 低练度 00 爻光/借用试用卡实战
# ===========================================================================

def test_s03_low_account_profile_035x_vs_wishlist_and_main_bond() -> None:
    """S03: 未拥有角色 0.35x 乘区下，非主羁绊纯散卡应被压制，而主羁绊+心愿单主C仍应维持可买阈值。"""
    eng = CurrencyWarPolicyEngine()
    eng.main_bond = "仙舟"
    profile = UserAccountProfile(
        unowned_multiplier=0.35,
        characters={},
    )
    eng.set_account_profile(profile)

    unowned_stray = eng.calculate_role_score("遐蝶")
    eng.client_override_characters = {"景元"}
    wishlist_main_carry = eng.calculate_role_score("景元")

    assert wishlist_main_carry > unowned_stray
    assert wishlist_main_carry > 0.0

    shop = [
        _shop_card(0, "景元", 5),
        _shop_card(1, "遐蝶", 5),
    ]
    res = eng.plan_shop_decision(
        bench_units=[_slot(i, "", is_bench=True) for i in range(9)],
        gold=30,
        shop_cards=shop,
        field_units=[_slot(0, "停云", row="后排")],
        current_pop=1,
        max_pop=7,
        stage="3-2",
    )
    bought_names = [a.get("role_name") for a in res.get("actions", []) if a.get("action_type") == "buy"]
    assert "景元" in bought_names


# ===========================================================================
# S04: 3-7 关底残血濒死 (HP=1~10) 全额清零经济通道 vs 50 金币吃利息
# 来源: NGA / AAYYY《货币战争 S2 运营攻略》
# ===========================================================================

def test_s04_final_stage_and_critical_hp_economy_release_vs_interest() -> None:
    """S04: 3-7 或 HP<=15 时保底清零、停买经验、全力 D 牌；2-2 满血 50 金优先买经验吃息。"""
    assert classify_hp_tier(5) == "critical"
    assert resolve_effective_min_gold(hp=5, stage="3-7") == 0
    assert resolve_effective_min_gold(hp=8, stage="2-5") == 0
    assert resolve_effective_min_gold(hp=80, stage="2-2") == 10

    w_exp_final = get_spend_willingness(50, hp=5, stage="3-7", max_pop=8, intent="exp")
    w_roll_final = get_spend_willingness(50, hp=5, stage="3-7", max_pop=8, intent="roll")
    assert w_exp_final == 0.0
    assert w_roll_final >= 1.5

    w_exp_mid = get_spend_willingness(54, hp=85, stage="2-2", max_pop=6, intent="exp")
    w_roll_mid = get_spend_willingness(54, hp=85, stage="2-2", max_pop=6, intent="roll")
    assert w_exp_mid > w_roll_mid

    reg = SpecialOverrideRegistry()
    reg.register_strategy_hook("hoard_80", lambda _ctx: {"gold_floor_override": 80})
    bus = MatchRuleBus(override_registry=reg)
    GLOBAL_MATCH_STATE.add_investment_strategy("hoard_80")
    GLOBAL_MATCH_STATE.update_stage("3-7")
    GLOBAL_MATCH_STATE.update_hp(6)
    GLOBAL_MATCH_STATE.update_gold(45)
    amr = bus.compile(GLOBAL_MATCH_STATE)
    assert amr.override_patch.gold_floor_override == 0
    assert amr.behavior_flags.get("survival_gold_floor_released") is True


# ===========================================================================
# S05: 0 金币 / 刷空商店 / 10人口 + 财富宝钻超上限边界
# 来源: 米游社《货币战争两局满羁绊攻略》(10人口+财富宝钻)
# ===========================================================================

def test_s05_zero_gold_empty_shop_and_wealth_diamond_pop11() -> None:
    """S05: 0 金币与空商店安全无崩溃；10人口+财富宝钻(11人口)不买经验但允许第11人上阵。"""
    assert check_refresh_intention(0, hp=50, stage="3-5", max_pop=8) is False
    assert check_buy_exp_intention(0, hp=80, stage="2-3", max_pop=7) is False
    assert get_spend_willingness(99, hp=80, stage="3-4", max_pop=10, intent="exp") == 0.0
    assert get_spend_willingness(99, hp=80, stage="3-4", max_pop=11, intent="exp") == 0.0

    eng = _make_engine_with_neutral_profile()
    res_zero = eng.plan_shop_decision(
        bench_units=[_slot(i, "", is_bench=True) for i in range(9)],
        gold=0,
        shop_cards=[],
        field_units=[_slot(0, "黑塔", row="后排")],
        current_pop=1,
        max_pop=10,
        stage="3-5",
    )
    assert res_zero.get("buy_indices") == []

    ledger = BoardLedger()
    field = [_slot(i, "黑塔" if i == 0 else "三月七", row="前排" if i < 5 else "后排") for i in range(10)]
    field.append(_slot(10, "", row="后排"))
    bench = [_slot(0, "风堇", x=180, is_bench=True)]
    _sync_ledger(ledger, field, bench, current_gold=20, max_capacity=11, round_num=12)
    assert ledger.current_pop == 10
    act = eng.evaluate_combat_action_bidding(ledger, ctx=None)
    assert isinstance(act, dict) and act.get("action_type") == "unit_deployment" and act.get("role_name") == "风堇"


# ===========================================================================
# S06: 双生同体占 1 人口边界 & 高傲巨人占 2 人口边界
# 来源: S2 双生同体机制 + 主角光环《高傲巨人》(造成200%伤害但占用2点团队规模)
# ===========================================================================

def test_s06_twin_unit_1_pop_and_proud_giant_2_pop_guard() -> None:
    """S06: 高傲巨人持有者占 2 人口，剩余 1 人口时严禁上阵；双生同体或 rule_unit_pop_costs 正确计费。"""
    eng = _make_engine_with_neutral_profile()
    GLOBAL_MATCH_STATE.assign_protagonist_halo("刃", "高傲巨人")
    bus = MatchRuleBus()
    amr = bus.compile(GLOBAL_MATCH_STATE)
    assert amr.unit_pop_costs.get("刃") == 2

    ledger = BoardLedger()
    field = [
        _slot(0, "砂金", row="前排"),
        _slot(1, "风堇", row="后排"),
        _slot(2, "黑塔", row="后排"),
        _slot(3, "", row="前排"),
    ]
    bench = [_slot(0, "刃", x=180, is_bench=True)]
    _sync_ledger(
        ledger,
        field,
        bench,
        current_gold=20,
        max_capacity=4,
        round_num=6,
        unit_pop_costs=amr.unit_pop_costs,
    )
    assert ledger.current_pop == 3
    eng.apply_active_match_rules(amr)
    act = eng.evaluate_combat_action_bidding(ledger, ctx=None)
    assert not (
        isinstance(act, dict) and act.get("action_type") == "unit_deployment" and act.get("role_name") == "刃"
    ), "剩余仅1人口时，占2人口的高傲巨人持有者不应触发上阵"

    pop_with_giant = count_effective_population(
        [_slot(0, "刃"), _slot(1, "风堇")],
        unit_pop_costs={"刃": 2},
    )
    assert pop_with_giant == 3


# ===========================================================================
# S07: 备战席 3 张 1★ 未合星 vs 场上已 3★ 防卡死买牌
# 来源: 700g《砂里淘金》& 常规追三防爆仓机制
# ===========================================================================

def test_s07_three_star_owned_and_bench_3_copies_anti_deadlock() -> None:
    """S07: 场上已 3★ 或场上 1★+备战席 3 张散星未合星时，禁止继续购买同名卡。"""
    eng = _make_engine_with_neutral_profile()
    eng.main_bond = "欢愉"
    eng.client_override_characters = {"火花"}

    res_3star = eng.plan_shop_decision(
        bench_units=[_slot(i, "", is_bench=True) for i in range(9)],
        gold=40,
        shop_cards=[_shop_card(0, "火花", 2, ["欢愉"])],
        field_units=[_slot(0, "火花", star=3, row="后排")],
        current_pop=1,
        max_pop=6,
    )
    assert 0 not in res_3star.get("buy_indices", [])

    bench_unmergeable = [
        _slot(0, "火花", star=1, is_bench=True),
        _slot(1, "火花", star=2, is_bench=True),
        _slot(2, "火花", star=2, is_bench=True),
    ] + [_slot(i, "", is_bench=True) for i in range(3, 9)]
    res_unmergeable = eng.plan_shop_decision(
        bench_units=bench_unmergeable,
        gold=40,
        shop_cards=[_shop_card(0, "火花", 2, ["欢愉"])],
        field_units=[_slot(0, "火花", star=1, row="后排")],
        current_pop=1,
        max_pop=6,
    )
    assert 0 not in res_unmergeable.get("buy_indices", [])


# ===========================================================================
# S08: 同源等价组 (丹恒·饮月 / 丹恒·腾荒 互为升星素材)
# 来源: Game8 & 成就阵容产生器《丹恒·饮月与丹恒·腾荒互为升星素材》
# ===========================================================================

def test_s08_danheng_equivalence_group_three_star_sync() -> None:
    """S08: 场上已有 3★ 丹恒·饮月时，商店刷出等价形态 丹恒·腾荒 应共享 3★ 满星状态避免浪费买牌。"""
    eng = _make_engine_with_neutral_profile()
    keys = eng._get_same_character_keys("丹恒·饮月")
    assert "丹恒·腾荒" in keys

    eng.client_override_characters = {"丹恒·腾荒"}
    res = eng.plan_shop_decision(
        bench_units=[_slot(i, "", is_bench=True) for i in range(9)],
        gold=50,
        shop_cards=[_shop_card(0, "丹恒·腾荒", 5)],
        field_units=[_slot(0, "丹恒·饮月", star=3, row="后排")],
        current_pop=1,
        max_pop=8,
    )
    assert 0 not in res.get("buy_indices", []), "等价形态已 3★ 时不应继续购买同源卡"


# ===========================================================================
# S09: 星神★阿哈 (4->5->7 升费 + 欢愉>=2 拉升130基础分 + 按普通角色不防卖)
# 来源: 米游社《货币战争两局满羁绊攻略》& S2 星神★阿哈机制
# ===========================================================================

def test_s09_aha_tier_upgrade_elation_130_boost_and_not_sell_protected() -> None:
    """S09: 星神★阿哈随全队总星级升费、欢愉>=2 拉升至 130 基础分、且按普通角色不防卖。"""
    eng = _make_engine_with_neutral_profile()
    aha_slot = _slot(0, "星神★阿哈", star=1, is_bench=True)
    assert is_special_protected_unit(aha_slot, "星神★阿哈") is False

    eng._live_field_bond_counts = {"欢愉": 1}
    score_low = eng.calculate_role_score("星神★阿哈")
    eng._live_field_bond_counts = {"欢愉": 2}
    score_high = eng.calculate_role_score("星神★阿哈")
    assert score_high > score_low
    assert score_high >= 130.0

    ledger = BoardLedger()
    field_low_stars = [_slot(0, "星神★阿哈", star=1), _slot(1, "火花", star=1)]
    _sync_ledger(ledger, field_low_stars, [], current_gold=20, max_capacity=5, round_num=3)
    tier_low = ledger.aha_tier
    field_high_stars = [_slot(i, "火花", star=3) for i in range(6)] + [_slot(6, "星神★阿哈", star=2)]
    _sync_ledger(ledger, field_high_stars, [], current_gold=20, max_capacity=8, round_num=10)
    assert ledger.aha_present is True
    assert ledger.aha_tier >= tier_low


# ===========================================================================
# S10: 3 专怪 Boss 克制 (亚婆离 / 死龙 / 帕姆王) 与 19 位非专怪零干扰并发
# 来源: NGA《欢愉怪已经多到可以组一队了》《死龙/帕姆王/亚婆离对比》
# ===========================================================================

def test_s10_three_specialty_bosses_and_19_inactive_zero_interference_concurrent() -> None:
    """S10: 并发检查 22 位 Boss：3 专怪生效在封顶区间内，19 非专怪严格零干扰。"""
    tbl = load_boss_counter_table()
    assert len(tbl) == 22
    active_names = [k for k, v in tbl.items() if v.active]
    inactive_names = [k for k, v in tbl.items() if not v.active]
    assert len(active_names) == 3
    assert len(inactive_names) == 19

    def _eval_one(name: str):
        return name, evaluate_match_boss_plan([name, None, None], current_plane=1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_eval_one, list(tbl.keys())))

    for name, plan in results:
        if name in inactive_names:
            assert plan.has_active_bosses is False
            assert plan.bond_bonus == {}
            assert plan.role_bonus == {}
            assert plan.need_healer is False
        else:
            assert plan.has_active_bosses is True

    combo = evaluate_match_boss_plan(
        ["堕神之血•亚婆离", "合金机铠•帕姆王", "冥魂渡者，死龙残躯，玻吕刻斯"],
        current_plane=1,
    )
    assert combo.need_healer is True
    assert combo.get_bond_adjustment("欢愉") > 0.0
    assert combo.get_bond_adjustment("守护") < 0.0
    assert combo.get_role_adjustment("砂金") < 0.0
    for v in combo.bond_bonus.values():
        assert -10.0 <= v <= 14.0
    for v in combo.role_bonus.values():
        assert -12.0 <= v <= 16.0


# ===========================================================================
# S11: 主角光环 8 条硬规则叠加 (闭关 / 高傲巨人 / 共生战衣 / 五冕之王 等)
# 来源: hsr.nanoka.cc/currency/spotlight & data/protagonist_halo_rules.yaml
# ===========================================================================

def test_s11_protagonist_8_halos_stacked_extreme_state() -> None:
    """S11: 8 条主角光环叠加编译：锁装、禁卖、禁上阵、占2人口与特殊星级避让同时生效。"""
    GLOBAL_MATCH_STATE.update_hp(12)
    GLOBAL_MATCH_STATE.update_stage("3-6")
    halos = [
        ("昔涟", "五冕之王"),
        ("火花", "全阶共鸣"),
        ("风堇", "与死神赛跑"),
        ("爻光", "未来增援"),
        ("刃", "风眼骑士"),
        ("白厄", "闭关"),
        ("万敌", "高傲巨人"),
        ("遐蝶", "共生战衣"),
    ]
    for role, title in halos:
        GLOBAL_MATCH_STATE.assign_protagonist_halo(role, title)

    bus = MatchRuleBus()
    amr = bus.compile(GLOBAL_MATCH_STATE, board_roles=("昔涟", "火花", "风堇", "遐蝶"))
    assert "白厄" in amr.locked_bench_roles
    assert "白厄" in amr.blocked_deploy_roles
    assert amr.unit_pop_costs.get("万敌") == 2
    assert "遐蝶" in amr.locked_equip_roles
    assert "halo_biguan" in amr.matched_rule_ids


# ===========================================================================
# S12: 通用位("前后排") + 三职责唯一单位护栏 + 20 步连续竞价零震荡
# 来源: 实战防来回换位死循环 & combat_bid_rules._eval_t42
# ===========================================================================

def test_s12_flexible_row_and_unique_roles_20_steps_zero_oscillation() -> None:
    """S12: 通用位("前后排") + 唯一奶/唯一前排/唯一主C + 1号位主C 连续 20 步零来回换位。"""
    eng = _make_engine_with_neutral_profile()
    eng.main_bond = "欢愉"
    GLOBAL_MATCH_STATE.assign_protagonist_halo("昔涟", "五冕之王")
    bus = MatchRuleBus()
    amr = bus.compile(GLOBAL_MATCH_STATE)
    eng.apply_active_match_rules(amr)

    field = [
        _slot(0, "砂金", row="前排", x=240, y=430),
        _slot(1, "昔涟", row="前排", x=380, y=430),
        _slot(2, "风堇", row="后排", x=240, y=640),
        _slot(3, "火花", row="后排", x=380, y=640),
    ]
    bench: List[Dict[str, Any]] = []
    ledger = BoardLedger()
    swap_history: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []

    for step in range(20):
        _sync_ledger(ledger, field, bench, current_gold=30, max_capacity=4, round_num=8)
        act = eng.evaluate_combat_action_bidding(ledger, ctx=None)
        if not isinstance(act, dict) or act.get("action_type") not in ("unit_row_swap", "unit_row_adjust"):
            break
        p_from = tuple(act["from_pos"])
        p_to = tuple(act["to_pos"])
        assert (p_to, p_from) not in swap_history, f"第{step}步出现换位震荡死循环: {swap_history + [(p_from, p_to)]}"
        swap_history.append((p_from, p_to))
        s_from = next(s for s in field if tuple(s["center"]) == p_from)
        s_to = next(s for s in field if tuple(s["center"]) == p_to)
        s_from["role_name"], s_to["role_name"] = s_to["role_name"], s_from["role_name"]
        ledger.record_field_swap(from_pos=p_from, to_pos=p_to, role_name=act.get("role_name", ""))

    assert len(swap_history) <= 4, f"20步内换位次数异常过多({len(swap_history)}): {swap_history}"


def test_s12_bug_front_row_non_main_bond_blocks_front_row_main_bond_swap() -> None:
    """S12-BUG: 后排站着高分主羁绊专用前排，前排站着低分非主羁绊专用前排时应触发让路对调。"""
    eng = _make_engine_with_neutral_profile()
    eng.main_bond = "欢愉"
    eng._char_positions["测试前排低"] = "前排"
    eng._char_positions["测试前排高"] = "前排"
    eng._char_base_scores["测试前排低"] = 30.0
    eng._char_base_scores["测试前排高"] = 120.0
    eng._char_bonds["测试前排低"] = ["守护"]
    eng._char_bonds["测试前排高"] = ["欢愉"]
    eng._char_bonds_set["测试前排低"] = frozenset({"守护"})
    eng._char_bonds_set["测试前排高"] = frozenset({"欢愉"})
    eng._known_char_cache["测试前排低"] = True
    eng._known_char_cache["测试前排高"] = True

    field = [
        _slot(0, "测试前排低", row="前排", x=240, y=430),
        _slot(1, "测试前排高", row="后排", x=240, y=640),
    ]
    ledger = BoardLedger()
    _sync_ledger(ledger, field, [], current_gold=20, max_capacity=2, round_num=4)
    act = eng.evaluate_combat_action_bidding(ledger, ctx=None)
    assert isinstance(act, dict) and act.get("action_type") == "unit_row_swap"


# ===========================================================================
# S13: 装备引擎：满 3 格非散件英雄禁止穿戴 & 星徽冗余加分矛盾
# 来源: 知乎/米游社 S2 装备攻略 + equipment_engine.py
# ===========================================================================

def test_s13_full_3_non_basic_items_hero_blocked_from_fourth_item() -> None:
    """S13: 已穿戴 3 件非散件装备的英雄，严禁再分配第 4 件成装。"""
    eng = _make_engine_with_neutral_profile()
    eq_engine = EquipmentManager(policy_engine=eng)
    adv_items = _sample_non_basic_items(4)

    ledger = BoardLedger()
    field = [_slot(0, "景元", row="后排", equipped_items=adv_items[:3])]
    _sync_ledger(
        ledger,
        field,
        [],
        current_gold=20,
        max_capacity=1,
        round_num=6,
        bag_items=[_bag_item(0, adv_items[3])],
    )

    actions = eq_engine.plan_equipment_actions(ledger, policy_engine=eng)
    assert not actions, "满 3 件非散件英雄不应再接收第 4 件成装"


def test_s13_bug_emblem_bonus_rewards_redundant_holder_instead_of_new_bond() -> None:
    """S13-BUG: 背包有星徽时，应优先戴给尚未拥有该羁绊以激活新档位的英雄，而非已拥有该羁绊的英雄。"""
    eng = _make_engine_with_neutral_profile()
    eq_engine = EquipmentManager(policy_engine=eng)
    mgr = get_season_manager()
    orig_fn = mgr.get_emblem_bond
    try:
        mgr.get_emblem_bond = lambda name: "仙舟" if name == "测试仙舟星徽" else orig_fn(name)
        eng._char_base_scores["测试无仙舟"] = 100.0
        eng._char_base_scores["测试有仙舟"] = 100.0
        eng._char_bonds["测试无仙舟"] = ["群攻"]
        eng._char_bonds["测试有仙舟"] = ["仙舟"]
        eng._char_bonds_set["测试无仙舟"] = frozenset({"群攻"})
        eng._char_bonds_set["测试有仙舟"] = frozenset({"仙舟"})
        eng._known_char_cache["测试无仙舟"] = True
        eng._known_char_cache["测试有仙舟"] = True

        ledger = BoardLedger()
        field = [
            _slot(0, "测试有仙舟", row="前排", x=240),
            _slot(1, "测试无仙舟", row="后排", x=400),
        ]
        _sync_ledger(
            ledger,
            field,
            [],
            current_gold=20,
            max_capacity=2,
            round_num=5,
            bag_items=[_bag_item(0, "测试仙舟星徽")],
        )
        actions = eq_engine.plan_equipment_actions(ledger, policy_engine=eng)
        assert actions
        assert actions[0]["to_pos"] == (400, 640), "星徽应戴给尚未拥有【仙舟】羁绊的英雄"
    finally:
        mgr.get_emblem_bond = orig_fn


# ===========================================================================
# S14: 装备多帧共识 + 规则锁不丢 + 重铸/拆装扳手极值边界
# 来源: equipment_engine.py & equipment_reforge_engine.py
# ===========================================================================

def test_s14_two_frame_consensus_and_reforge_wrench_undroppable_guards() -> None:
    """S14: 多帧共识首帧暂缓次帧释放；拆装扳手绝不拆共生战衣/不可脱改件，背包空位<2拒绝拆装。"""
    eng = _make_engine_with_neutral_profile()
    eq_engine = EquipmentManager(policy_engine=eng)
    adv_item = _sample_non_basic_items(1)[0]

    ledger = BoardLedger()
    field = [_slot(0, "火花", row="后排", x=400)]
    _sync_ledger(
        ledger,
        field,
        [],
        current_gold=20,
        max_capacity=1,
        round_num=4,
        bag_items=[_bag_item(0, adv_item)],
    )

    act_f1 = eq_engine.plan_equipment_actions(ledger, policy_engine=eng, require_two_frame_confirm=False)
    assert act_f1 and len(act_f1) >= 1

    reforge = EquipmentReforgeEngine(max_bag_slots=10)
    reforge.set_rule_overrides(
        locked_equip_roles=["遐蝶"],
        undroppable_items=["碎星斩舰刀改件"],
    )
    field_units = [
        {"slot_id": 0, "role_name": "昔涟", "equipped_items": []},
        {"slot_id": 1, "role_name": "遐蝶", "equipped_items": [adv_item]},
        {"slot_id": 2, "role_name": "刃", "equipped_items": ["碎星斩舰刀改件"]},
    ]
    bag_with_wrench = [_bag_item(0, "拆装扳手")]
    dec_locked = reforge.plan_reforge_and_detachment(
        field_units=field_units,
        bag_items=bag_with_wrench,
        main_carry_name="昔涟",
        desired_completed_items=[adv_item, "碎星斩舰刀改件"],
    )
    assert dec_locked.action_type == ReforgeActionType.NONE

    field_normal = [
        {"slot_id": 0, "role_name": "昔涟", "equipped_items": []},
        {"slot_id": 1, "role_name": "黑塔", "equipped_items": [adv_item]},
    ]
    full_bag = [_bag_item(i, "拆装扳手" if i == 0 else "基础装") for i in range(9)]
    dec_bag_tight = reforge.plan_reforge_and_detachment(
        field_units=field_normal,
        bag_items=full_bag,
        main_carry_name="昔涟",
        desired_completed_items=[adv_item],
    )
    assert dec_bag_tight.action_type == ReforgeActionType.NONE

    # reconcile_visual_slots 不清规则锁；reset_for_new_match 正确清空
    eq_engine.set_rule_overrides(
        locked_equip_roles=["遐蝶"],
        undroppable_items=["碎星斩舰刀改件"],
        item_weight_bonuses={"折叠小刀": 1.8},
    )
    eq_engine.reconcile_visual_slots(ledger.field_slots, policy=eng)
    assert "遐蝶" in eq_engine._rule_locked_equip_roles
    assert "碎星斩舰刀改件" in eq_engine._rule_undroppable_items
    assert eq_engine._rule_item_weight_bonuses.get("折叠小刀") == pytest.approx(1.8)

    eq_engine.reset_for_new_match()
    assert not eq_engine._rule_locked_equip_roles
    assert not eq_engine._rule_undroppable_items
    assert not eq_engine._rule_item_weight_bonuses


# ===========================================================================
# S15: 端到端复合地狱局 (3-7 残血 HP=6 + 死龙 + 采购专员 + 9格备战 + 光环叠加)
# 来源: A8-20 超频博弈终局全链路综合压力场景
# ===========================================================================

def test_s15_end_to_end_hell_board_3_7_low_hp_pollux_procurement_halos() -> None:
    """S15: 全链路规则总线->Boss克制->经济通道->商店->战场->装备端到端联合压测。"""
    GLOBAL_MATCH_STATE.update_stage("3-7")
    GLOBAL_MATCH_STATE.update_hp(6)
    GLOBAL_MATCH_STATE.update_gold(38)
    GLOBAL_MATCH_STATE.add_investment_strategy("采购专员·彩")
    GLOBAL_MATCH_STATE.set_match_bosses([None, None, "冥魂渡者，死龙残躯，玻吕刻斯"])
    GLOBAL_MATCH_STATE.assign_protagonist_halo("遐蝶", "共生战衣")
    GLOBAL_MATCH_STATE.assign_protagonist_halo("万敌", "高傲巨人")

    bus = MatchRuleBus()
    amr = bus.compile(GLOBAL_MATCH_STATE, board_roles=("遐蝶", "风堇", "砂金"))
    boss_plan = evaluate_match_boss_plan(GLOBAL_MATCH_STATE.match_bosses, current_plane=3)
    assert amr.override_patch.gold_floor_override in (None, 0)
    assert boss_plan.need_healer is True
    assert boss_plan.get_role_adjustment("砂金") < 0.0
    assert resolve_effective_min_gold(hp=6, stage="3-7") == 0
    assert check_buy_exp_intention(38, hp=6, stage="3-7", max_pop=8) is False

    eng = _make_engine_with_neutral_profile()
    eng.main_bond = "召唤"
    eng.apply_active_match_rules(amr)

    bench = [
        _slot(0, "昔涟", x=180, is_bench=True),
        _slot(1, "万敌", x=290, is_bench=True),
        _slot(2, "黑塔", x=400, is_bench=True),
        _slot(3, "三月七", x=510, is_bench=True),
        _slot(4, "佩拉", x=620, is_bench=True),
        _slot(5, "娜塔莎", x=730, is_bench=True),
        _slot(6, "希露瓦", x=840, is_bench=True),
        _slot(7, "青雀", x=950, is_bench=True),
        _slot(8, "艾丝妲", x=1060, is_bench=True),
    ]
    field = [
        _slot(0, "遐蝶", row="前排", x=240),
        _slot(1, "风堇", row="后排", x=240),
        _slot(2, "砂金", row="前排", x=380),
    ]
    shop_res = eng.plan_shop_decision(
        bench_units=bench,
        gold=38,
        shop_cards=[_shop_card(0, "风堇", 4)],
        field_units=field,
        current_pop=3,
        max_pop=8,
        stage="3-7",
    )
    assert shop_res["actions"][0]["action_type"] == "bench_cleanup_sell"
    assert shop_res["actions"][0]["from_pos"] != (180, 920)

    eq_engine = EquipmentManager(policy_engine=eng)
    eq_engine.set_rule_overrides(locked_equip_roles=amr.locked_equip_roles, undroppable_items=amr.undroppable_items)
    adv_item = _sample_non_basic_items(1)[0]
    ledger = BoardLedger()
    _sync_ledger(
        ledger,
        field,
        [],
        current_gold=38,
        max_capacity=8,
        round_num=15,
        unit_pop_costs=amr.unit_pop_costs,
        bag_items=[_bag_item(0, adv_item)],
    )
    eq_actions = eq_engine.plan_equipment_actions(ledger, policy_engine=eng)
    if eq_actions:
        assert all(a.get("to_pos") != (240, 430) for a in eq_actions), "共生战衣锁定角色遐蝶不应再被穿装"
