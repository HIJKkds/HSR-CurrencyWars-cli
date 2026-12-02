# -*- coding: utf-8 -*-
"""底层重构硬化回归测试（副羁绊收敛 / 购买门槛 / 统一备战席真源 / 主角光环确定性 Top-1 / 经济通道解耦）。

覆盖三项底层要求：
1. 副羁绊精选 Top-3（删除「备战席/商店刷出即算副羁绊」泛滥条件）；
2. 购买门槛 120.0（ML 反对的无关杂牌 100 + 25 - 20 = 105 绝不被买进）；
3. 统一备战席占用真源 + 满席/购买无效果 1 次即止损；
4. 主角光环确定性 Top-1（唯一锁定主 C 优先，后台纯生存不抢前台输出光环，无互拖乒乓）；
5. 经济通道解耦（protagonist_roll 独立通道不吃低人口 0.45 惩罚且有单节点上限；exp 倾向抬升；
   hp=38 / pop=6 时不会因 danger 直接放弃升人口去低级空刷）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import pytest

from core.decision.board_ledger import BoardLedger, BenchSlotState, FieldSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.economy_willingness import (
    check_protagonist_roll_intention,
    check_refresh_intention,
    get_spend_willingness,
)
from core.decision.rules.combat_bid_rules import CombatBidRules
from core.decision.rules.shop_rules import ShopRules, get_bench_occupancy
from core.decision.rules.synergy_and_role_rules import SynergyAndRoleRules
from core.infra.action import ActionExecutor
from core.season.fuzzy_matcher import ProtagonistHaloMatcher
from core.settings import GLOBAL_SETTINGS
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.nodes.protagonist_node import (
    _MAX_PROTAGONIST_REFRESHES,
    ProtagonistSelectStateNode,
)
from core.state_machine.nodes.shop_node import DecisionMakeNode
from tests.support.builders import build_ctx, det


# ---------------------------------------------------------------------------
# 通用构造器
# ---------------------------------------------------------------------------

def _fresh_engine(main_bond: str = "") -> CurrencyWarPolicyEngine:
    """确定性策略引擎：清空账号画像/阵容模型，避免外部数据抖动。"""
    pe = CurrencyWarPolicyEngine()
    pe.account_profile = None
    pe.main_bond = main_bond
    pe.lineup_model_scorer = None
    pe._active_synergies = {}
    return pe


def _halo_ctx() -> PerceptionContext:
    return build_ctx([
        det("slot_shop", [300, 260, 620, 560], ocr={"raw_text": "泛用超级光环"}),
        det("slot_shop", [900, 260, 1220, 560], ocr={"raw_text": "低分废光环"}),
        det("btn_refresh", [420, 580, 500, 630]),
        det("btn_refresh", [1020, 580, 1100, 630]),
        det("slot_front", [720, 110, 820, 210], name="灵砂", similarity=0.95),
        det("slot_front", [600, 680, 700, 780], name="阿格莱雅", similarity=0.95),
        det("num_gold", [1400, 820, 1520, 900], ocr_text="60"),
        det("btn_battle", [1550, 821, 1750, 901], ocr_text="确认"),
    ])


_HALO_DB: Dict[str, Any] = {
    "default_satisfactory_weight": 80.0,
    "by_title": {
        "低分废光环": {"tier": "T3", "weight": 30.0, "suitable_roles": []},
        "中等废光环": {"tier": "T2", "weight": 55.0, "suitable_roles": []},
        "泛用超级光环": {"tier": "T0", "weight": 95.0, "suitable_roles": []},
    },
}


def _halo_node(tmp_path: Path, pe: CurrencyWarPolicyEngine) -> ProtagonistSelectStateNode:
    db_path = tmp_path / "halos.json"
    db_path.write_text(json.dumps(_HALO_DB, ensure_ascii=False), encoding="utf-8")
    return ProtagonistSelectStateNode(policy_engine=pe, halo_matcher=ProtagonistHaloMatcher(db_path=db_path))


def _occupy_bench(ledger: BoardLedger, count: int, *, slot_count: int = 8) -> None:
    ledger.bench_slots = [
        BenchSlotState(
            slot_id=i + 1,
            center=(200 + i * 100, 800),
            role_name=(f"bench_hero_{i}" if i < count else ""),
            is_occupied=i < count,
        )
        for i in range(slot_count)
    ]


# ===========================================================================
# 1. 购买门槛 120：ML 反对的 105 杂牌不再被买进
# ===========================================================================

class _OpposingMLScorer:
    """伪阵容推理插件：对候选卡一律给 -20 惩罚（模拟 ML 反对）。"""

    is_available = True
    has_guides = False

    def score_candidates(self, board_roles=None, bench_roles=None, candidate_roles=None, **kwargs: Any):
        return {str(n): -20.0 for n in (candidate_roles or ())}


def _ml_opposed_filler_plan(pe: CurrencyWarPolicyEngine, base_score: float) -> Dict[str, Any]:
    """构造 100(基线，可调) + 25(补齐缺失职责) - 20(ML 反对) 的杂牌商店决策。"""
    pe._char_base_scores["黑天鹅"] = float(base_score)
    pe.derive_main_bond = lambda *a, **k: pe.main_bond  # type: ignore[method-assign]
    field_units = [{"name": "遐蝶", "center": (300, 300)}]
    missing = pe.get_missing_lineup_role_types(field_units)
    assert "辅助" in missing, f"测试前提：场上缺辅助职责（实际 {missing}）"
    card = {"role_name": "黑天鹅", "cost": 2, "center": (375, 700), "box": [300, 600, 450, 800]}
    return pe.plan_shop_decision(
        bench_units=[],
        shop_cards=[card],
        field_units=field_units,
        current_gold=40,
        current_pop=10,
        max_pop=10,
        player_hp=90,
        stage="2-4",
    )


def test_buy_threshold_default_120_and_ml_opposed_105_card_not_bought() -> None:
    """默认门槛 120；ML 反对的 105 分无关杂牌（100+25-20）不会被任何购买分支买进。"""
    assert GLOBAL_SETTINGS.shop.buy_score_threshold == 120.0
    pe = _fresh_engine()
    pe.lineup_model_scorer = _OpposingMLScorer()

    score_105 = SynergyAndRoleRules.evaluate_unified_role_score(
        pe, "黑天鹅", stage="mid", ml_bonus=-20.0, ml_weight=1.0, extra_bonus=25.0
    )
    assert score_105 == pytest.approx(105.0), f"测试前提：100+25-20 应等于 105（实际 {score_105}）"

    plan = _ml_opposed_filler_plan(pe, base_score=100.0)
    bought = [a.get("role_name") for a in plan.get("actions", []) if a.get("action_type") == "buy"]
    assert bought == [], f"105 分杂牌（<120）绝不可买进，实际购买: {bought}"
    assert plan.get("buy_indices") == []


def test_buy_threshold_120_allows_scoring_above_threshold() -> None:
    """同一张卡把基线抬到 116（116+25-20=121 > 120）即恢复购买，证明门槛确实生效。"""
    pe = _fresh_engine()
    pe.lineup_model_scorer = _OpposingMLScorer()
    pe._char_base_scores["黑天鹅"] = 116.0
    score_121 = SynergyAndRoleRules.evaluate_unified_role_score(
        pe, "黑天鹅", stage="mid", ml_bonus=-20.0, ml_weight=1.0, extra_bonus=25.0
    )
    assert score_121 > 120.0, f"测试前提：抬升后应超过 120（实际 {score_121}）"
    plan = _ml_opposed_filler_plan(pe, base_score=116.0)
    bought = [a.get("role_name") for a in plan.get("actions", []) if a.get("action_type") == "buy"]
    assert "黑天鹅" in bought


# ===========================================================================
# 2. 副羁绊精选 Top-3：删除「备战席/商店刷出即算副羁绊」泛滥条件
# ===========================================================================

def _support_bond_engine(main_bond: str = "测试主攻") -> CurrencyWarPolicyEngine:
    pe = _fresh_engine(main_bond=main_bond)
    pe._bond_types = {
        main_bond: ("主攻",),
        "辅助A": ("辅助",),
        "辅助B": ("辅助",),
        "辅助C": ("辅助",),
        "辅助D": ("辅助",),
        "辅助E": ("辅助",),
        "辅助F": ("辅助",),
        "陷阱辅助": ("辅助", "陷阱"),
    }
    pe._bond_members = {main_bond: frozenset({"主攻角色"})}
    pe.get_bond_base_weight = lambda b: 1.0  # type: ignore[method-assign]
    pe.resolve_role_name = lambda n: str(n or "")  # type: ignore[method-assign]
    pe.is_placeholder_unit = lambda u: False  # type: ignore[method-assign]
    pe._extract_unit_raw_name = lambda u: (str(u) if isinstance(u, str) else "")  # type: ignore[method-assign]
    role_bonds = {
        "场上A": ["辅助A"], "场上B": ["辅助B"], "场上C": ["辅助C"], "场上D": ["辅助D"],
        "备1": ["辅助E"], "商1": ["辅助F"], "陷阱角色": ["陷阱辅助"],
    }
    pe._get_effective_role_bonds = lambda canon, raw_input=None: list(role_bonds.get(canon, ()))  # type: ignore[method-assign]
    return pe


def test_derive_support_bonds_converges_to_top3_on_board_only() -> None:
    """场上已形成的 4 个辅助羁绊只保留排序最高的 Top-3，且绝不纳入备战席/商店刷出的羁绊。"""
    pe = _support_bond_engine()
    field = ["场上A", "场上B", "场上C", "场上D"]
    bench = ["备1"]
    shop = ["商1"]
    chosen = SynergyAndRoleRules.derive_support_bonds(pe, field, bench, shop, auto_commit=True)
    assert chosen == ["辅助A", "辅助B", "辅助C"], f"必须收敛为 Top-3 场上羁绊: {chosen}"
    assert "辅助E" not in chosen and "辅助F" not in chosen
    assert "陷阱辅助" not in chosen
    assert pe.support_bonds == chosen
    assert pe.secondary_bonds == chosen


def test_derive_support_bonds_ignores_bench_and_shop_only_bonds() -> None:
    """仅备战席/商店刷出（从未上阵）的辅助羁绊不再泛滥入选。"""
    pe = _support_bond_engine()
    chosen = SynergyAndRoleRules.derive_support_bonds(pe, ["场上A"], ["备1"], ["商1"], auto_commit=True)
    assert chosen == ["辅助A"], f"备战席/商店刷出即算副羁绊的泛滥条件必须删除: {chosen}"


# ===========================================================================
# 3. 统一备战席占用真源 + 满席止损
# ===========================================================================

@pytest.mark.parametrize("slot_count,occupied", [(8, 8), (8, 3), (9, 9), (9, 4)])
def test_bench_occupancy_single_source_of_truth(slot_count: int, occupied: int) -> None:
    """get_bench_occupancy 是 is_bench_full 与商店决策唯一共用真源：占用/容量口径完全一致。"""
    pe = _fresh_engine()
    ledger = BoardLedger(policy_engine=pe)
    _occupy_bench(ledger, occupied, slot_count=slot_count)

    occ, cap = get_bench_occupancy(pe, ledger)
    occ_list, cap_list = get_bench_occupancy(pe, ledger.bench_slots)
    assert (occ, cap) == (occupied, slot_count) == (occ_list, cap_list)
    assert CombatBidRules.is_bench_full(pe, ledger) == (occupied >= slot_count)


def test_shop_decision_uses_unified_bench_occupancy_without_buy() -> None:
    """8 槽满席时商店决策按同一真源判定满席：先腾位、绝不输出 buy。"""
    pe = _fresh_engine()
    ledger = BoardLedger(policy_engine=pe)
    _occupy_bench(ledger, 8, slot_count=8)
    ledger.field_slots = [
        FieldSlotState(slot_id=1, row="前排", center=(300, 400), role_name="姬子·启行", is_occupied=True)
    ]
    cards = [
        {"class_name": "slot_shop", "name": "花火", "cost": 2, "center": (375, 700), "box": [300, 600, 450, 800]},
        {"class_name": "slot_shop", "name": "千冶·刃", "cost": 4, "center": (575, 700), "box": [500, 600, 650, 800]},
    ]
    plan = ShopRules.plan_shop_decision(
        pe,
        bench_units=ledger.bench_slots,
        shop_cards=cards,
        field_units=ledger.field_slots,
        current_gold=50,
        board_ledger=ledger,
        ctx=build_ctx(cards + [det("btn_refresh", [250, 800, 350, 900]), det("btn_buy_exp", [100, 800, 200, 900])]),
    )
    actions = plan.get("actions", [])
    assert actions and actions[0]["action_type"] == "bench_cleanup_sell"
    assert plan.get("buy_indices") == []
    assert all(a.get("action_type") != "buy" for a in actions)


def test_shop_node_stops_after_one_ineffective_buy() -> None:
    """买牌无效果（无空位落子）时单帧止损返回 shop_buy_ineffective，绝不连点卡进 UNKNOWN。"""
    pe = _fresh_engine()
    ledger = BoardLedger(policy_engine=pe)
    ledger.current_gold = 40
    ledger.field_slots = [
        FieldSlotState(slot_id=1, row="前排", center=(300, 400), role_name="开拓者", is_occupied=True)
    ]
    node = DecisionMakeNode(policy_engine=pe, board_ledger=ledger)
    forced = {
        "actions": [{
            "action_type": "buy", "shop_index": 0, "role_name": "花火",
            "center": (375, 700), "box": [300, 600, 450, 800], "cost": 2,
        }],
        "buy_indices": [0],
    }
    ctx = build_ctx([
        det("slot_shop", [300, 600, 450, 800], name="花火", similarity=0.95, cost=2),
        det("btn_refresh", [250, 800, 350, 900]),
        det("btn_buy_exp", [100, 800, 200, 900]),
    ])
    with mock.patch.object(pe, "plan_shop_decision", return_value=forced):
        res = node.step(ctx, ActionExecutor(dry_run=True))
    assert res.success is False
    assert res.action_type == "shop_buy_ineffective"


def test_shop_node_never_clicks_buy_when_bench_full() -> None:
    """满席时即便策略误返回 buy 也绝不点卡（防止满席连点把状态机卡进 UNKNOWN）。"""
    pe = _fresh_engine()
    ledger = BoardLedger(policy_engine=pe)
    ledger.current_gold = 40
    _occupy_bench(ledger, 8, slot_count=8)
    ledger.field_slots = [
        FieldSlotState(slot_id=1, row="前排", center=(300, 400), role_name="开拓者", is_occupied=True)
    ]
    node = DecisionMakeNode(policy_engine=pe, board_ledger=ledger)
    forced = {
        "actions": [{
            "action_type": "buy", "shop_index": 0, "role_name": "花火",
            "center": (375, 700), "box": [300, 600, 450, 800], "cost": 2,
        }],
        "buy_indices": [0],
    }
    ctx = build_ctx([
        det("slot_shop", [300, 600, 450, 800], name="花火", similarity=0.95, cost=2),
        det("btn_refresh", [250, 800, 350, 900]),
        det("btn_buy_exp", [100, 800, 200, 900]),
    ])
    with mock.patch.object(pe, "plan_shop_decision", return_value=forced):
        res = node.step(ctx, ActionExecutor(dry_run=True))
    assert res.action_type != "shop_buy"
    assert node._shop_slot_fail_counts == {}


# ===========================================================================
# 4. 主角光环确定性 Top-1：唯一锁定主 C 优先，后台纯生存不抢前台输出光环
# ===========================================================================

def _field_unit(role_name: str, score: float, center: tuple, *, protagonist: bool = False) -> Dict[str, Any]:
    return {
        "det": det("slot_front", [center[0] - 50, center[1] - 50, center[0] + 50, center[1] + 50], name=role_name),
        "role_name": role_name,
        "score": score,
        "center": center,
        "is_protagonist_slot": protagonist,
    }


def test_protagonist_top1_locked_carry_beats_backrow_survivor() -> None:
    """后台纯生存位（符玄，评分更高）绝不和万敌抢主 C / 前台输出光环。"""
    pe = _fresh_engine()
    node = ProtagonistSelectStateNode(policy_engine=pe)
    pool: List[Dict[str, Any]] = [
        _field_unit("符玄", 999.0, (500, 700)),
        _field_unit("万敌", 100.0, (600, 400)),
    ]
    chosen = node._choose_highest_field_role(pool, locked_carry="万敌", offensive=True)
    assert chosen is not None and chosen["role_name"] == "万敌"

    # 未显式锁定主 C 时，仍按 SSOT 职责（万敌=主c/前排）压过后台纯生存
    chosen_no_lock = node._choose_highest_field_role(pool, locked_carry="", offensive=True)
    assert chosen_no_lock is not None and chosen_no_lock["role_name"] == "万敌"


def test_protagonist_top1_defensive_halo_goes_to_survivor() -> None:
    """防御/生存向光环（offensive=False）才允许优先授予生存位，不浪费主 C 光环槽。"""
    pe = _fresh_engine()
    node = ProtagonistSelectStateNode(policy_engine=pe)
    pool: List[Dict[str, Any]] = [
        _field_unit("符玄", 100.0, (500, 700)),
        _field_unit("万敌", 200.0, (600, 400)),
    ]
    chosen = node._choose_highest_field_role(pool, locked_carry="万敌", offensive=False)
    assert chosen is not None and chosen["role_name"] == "符玄"


def test_protagonist_top1_never_targets_second_highest() -> None:
    """旧「取第 2 名」逻辑已删除：确定性 Top-1 永远返回最高优先级角色（不再翻转排名）。"""
    pe = _fresh_engine()
    node = ProtagonistSelectStateNode(policy_engine=pe)
    pool: List[Dict[str, Any]] = [
        _field_unit("阿格莱雅", 300.0, (600, 400)),
        _field_unit("星期日", 220.0, (700, 400)),
        _field_unit("灵砂", 100.0, (770, 160), protagonist=True),
    ]
    for _ in range(5):
        chosen = node._choose_highest_field_role(pool, locked_carry="", offensive=True)
        assert chosen is not None and chosen["role_name"] == "阿格莱雅"
    assert not hasattr(node, "_choose_second_highest_field_role"), "旧第 2 名取人函数必须彻底删除"


def test_protagonist_drag_guard_prevents_ping_pong(tmp_path: Path) -> None:
    """同一目标连续两帧不再重复拖拽：第 2 帧进入等待感知，从数学上杜绝 2-cycle 互拖死循环。"""
    GLOBAL_MATCH_STATE.reset_for_new_match("unit_test_pingpong")
    pe = _fresh_engine(main_bond="奇兽花园")
    node = _halo_node(tmp_path, pe)
    exe = ActionExecutor(dry_run=True)
    ctx = _halo_ctx()

    res_first = node.step(ctx, exe)
    assert res_first.action_type == "protagonist_role_placed"
    assert "阿格莱雅" in res_first.message

    res_second = node.step(ctx, exe)
    assert res_second.action_type == "protagonist_awaiting_placement", res_second.message
    assert "阿格莱雅" in res_second.message
    assert res_second.success is False


# ===========================================================================
# 5. 经济通道解耦：protagonist_roll / exp / danger 低人口不死刷
# ===========================================================================

def test_protagonist_roll_channel_ignores_low_pop_penalty() -> None:
    """独立 protagonist_roll 通道不吃商店低人口 0.45 惩罚，刷新倾向显著高于普通 roll。"""
    w_roll = get_spend_willingness(40, hp=80, stage="2-2", max_pop=6, intent="roll")
    w_prot = get_spend_willingness(
        40, hp=80, stage="2-2", max_pop=6, intent="protagonist_roll", extra_weight=0.20
    )
    assert w_prot > 3.0 * w_roll, f"主角光环通道必须显著更高: prot={w_prot}, roll={w_roll}"
    # 人口 4/6/7 同处 low 区：主角光环通道不被低人口惩罚递减
    for pop in (4, 6, 7):
        assert get_spend_willingness(
            40, hp=80, stage="2-2", max_pop=pop, intent="protagonist_roll", extra_weight=0.20
        ) == pytest.approx(w_prot)
    # 金币越多意愿越高（单调）
    assert get_spend_willingness(
        20, hp=80, stage="2-2", max_pop=6, intent="protagonist_roll", extra_weight=0.20
    ) < w_prot < get_spend_willingness(
        50, hp=80, stage="2-2", max_pop=6, intent="protagonist_roll", extra_weight=0.20
    )


def test_protagonist_roll_intention_higher_than_shop_roll() -> None:
    """同一局面下主角光环刷新意向通过、商店刷新意向不通过（通道解耦）。"""
    with mock.patch("core.decision.economy_willingness.random.uniform", return_value=2.0):
        assert check_protagonist_roll_intention(
            50, hp=80, stage="2-2", max_pop=6, extra_weight=0.20
        ) is True
        assert check_refresh_intention(50, hp=80, stage="2-2", max_pop=6) is False


def test_protagonist_node_uses_dedicated_roll_channel_with_cap(tmp_path: Path) -> None:
    """主角光环节点显式使用 intent=protagonist_roll，并受单节点刷新上限保护。"""
    GLOBAL_MATCH_STATE.reset_for_new_match("unit_test_prot_cap")
    pe = _fresh_engine(main_bond="奇兽花园")
    node = _halo_node(tmp_path, pe)
    exe = ActionExecutor(dry_run=True)
    ctx = build_ctx([
        det("slot_shop", [300, 260, 620, 560], ocr={"raw_text": "低分废光环"}),
        det("slot_shop", [900, 260, 1220, 560], ocr={"raw_text": "中等废光环"}),
        det("btn_refresh", [420, 580, 500, 630]),
        det("btn_refresh", [1020, 580, 1100, 630]),
        det("slot_front", [600, 680, 700, 780], name="阿格莱雅", similarity=0.95),
        det("num_gold", [1400, 820, 1520, 900], ocr_text="60"),
        det("btn_battle", [1550, 821, 1750, 901], ocr_text="确认"),
    ])
    assert _MAX_PROTAGONIST_REFRESHES >= 1

    with mock.patch(
        "core.state_machine.nodes.protagonist_node.check_gold_intention", return_value=True
    ) as patched:
        for _ in range(_MAX_PROTAGONIST_REFRESHES):
            res = node.step(ctx, exe)
            assert res.action_type == "protagonist_rerolled", res.message
        assert patched.call_args.kwargs.get("intent") == "protagonist_roll"
        res_capped = node.step(ctx, exe)

    assert res_capped.action_type != "protagonist_rerolled", "单节点刷新次数必须封顶"
    # 第 5 帧越过刷新上限后完成选定并重置计数，为下一次主角光环选择做准备
    assert res_capped.action_type == "protagonist_selected"
    assert node._protagonist_refresh_count == 0


def test_exp_intention_raised_and_danger_low_pop_prefers_exp_first() -> None:
    """exp 通道倾向抬升；hp=38 / pop=6（危险但低人口）优先尝试升人口而非直接低级空刷。"""
    policy = GLOBAL_SETTINGS.economy.economy_policy
    assert float(policy["hp_tiers"]["exp_mult"]["danger"]) >= 0.70
    assert float(policy["pop_multipliers"]["exp"]["low"]) >= 1.55

    w_exp = get_spend_willingness(38, hp=38, stage="2-4", max_pop=6, intent="exp")
    assert w_exp > 0.55, f"危险档买经验意愿不应被压死（实际 {w_exp}）"

    with mock.patch("core.decision.economy_willingness.random.uniform", return_value=2.0):
        plan = _fresh_engine().plan_shop_decision(
            bench_units=[],
            shop_cards=[],
            field_units=["开拓者"],
            current_gold=38,
            current_pop=6,
            max_pop=6,
            player_hp=38,
            stage="2-4",
        )
    assert plan["actions"][0]["action_type"] == "buy_exp", (
        f"hp=38/pop=6 不得因 danger 直接放弃升人口去低级空刷: {plan['actions'][0]}"
    )


def test_filler_105_not_bought_even_with_danger_low_pop() -> None:
    """危险低人口局面下 105 分杂牌依旧不被买进（门槛 120 与升人口通道同时生效）。"""
    pe = _fresh_engine()
    pe.lineup_model_scorer = _OpposingMLScorer()
    with mock.patch("core.decision.economy_willingness.random.uniform", return_value=1.0):
        plan = _ml_opposed_filler_plan(pe, base_score=100.0)
    bought = [a.get("role_name") for a in plan.get("actions", []) if a.get("action_type") == "buy"]
    assert "黑天鹅" not in bought
