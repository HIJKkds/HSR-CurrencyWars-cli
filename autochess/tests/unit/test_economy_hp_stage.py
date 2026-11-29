# -*- coding: utf-8 -*-
"""
tests/unit/test_economy_hp_stage.py - 金币消费 × HP × 节点数 双通道随机意愿经济模型专项测试
"""
from __future__ import annotations

import pytest

from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.economy_willingness import (
    check_buy_exp_intention,
    check_gold_intention,
    check_refresh_intention,
    classify_hp_tier,
    get_spend_willingness,
    parse_stage_progress,
    resolve_effective_min_gold,
)
from core.decision.special_overrides import ResolvedSpecialOverrides
from core.state_machine.match_state import GLOBAL_MATCH_STATE


def test_parse_stage_progress_and_hp_tiers() -> None:
    st_enc = parse_stage_progress("1-7")
    assert st_enc is not None and st_enc.plane == 1 and st_enc.is_encounter and not st_enc.is_boss
    st_enc2 = parse_stage_progress("2-5")
    assert st_enc2 is not None and st_enc2.plane == 2 and st_enc2.is_encounter
    st_boss = parse_stage_progress("2-7")
    assert st_boss is not None and st_boss.plane == 2 and st_boss.is_boss and not st_boss.is_final
    st_final = parse_stage_progress("3-7")
    assert st_final is not None and st_final.plane == 3 and st_final.is_boss and st_final.is_final

    # HP 安全线 60，四档更早介入保命：>=60 / 40..59 / 21..39 / <=20
    assert classify_hp_tier(100) == "healthy"
    assert classify_hp_tier(60) == "healthy"
    assert classify_hp_tier(59) == "warning"
    assert classify_hp_tier(40) == "warning"
    assert classify_hp_tier(39) == "danger"
    assert classify_hp_tier(21) == "danger"
    assert classify_hp_tier(20) == "critical"
    assert classify_hp_tier(1) == "critical"


def test_dynamic_min_gold_floor_clears_on_critical_hp_or_final_stage() -> None:
    assert resolve_effective_min_gold(hp=80, stage="1-4") == 10
    assert resolve_effective_min_gold(hp=45, stage="2-3") == 10
    assert resolve_effective_min_gold(hp=30, stage="2-4", min_gold_override=30) == 5
    # 濒死 (hp <= 20) 清零保底
    assert resolve_effective_min_gold(hp=20, stage="2-4") == 0
    assert resolve_effective_min_gold(hp=10, stage="1-8", min_gold_override=30) == 0
    # 3-7 终局清零保底
    assert resolve_effective_min_gold(hp=100, stage="3-7") == 0
    assert resolve_effective_min_gold(hp=100, stage="3-7", min_gold_override=50) == 0


def test_early_healthy_saves_interest_and_prefers_exp_over_roll() -> None:
    # 1-3 健康低人口未满息：不再因主羁绊 <3 触发暴走刷店，w_roll 应 <= 0.50 (0% 概率)
    w_roll_early = get_spend_willingness(
        45,
        field_units=["开拓者"],
        main_bond="追击",
        get_character_bonds=lambda _n: ["开拓银轨"],
        hp=100,
        stage="1-3",
        max_pop=5,
        intent="roll",
    )
    assert w_roll_early < 0.30
    assert check_refresh_intention(45, hp=100, stage="1-3", max_pop=5) is False

    # 攒到满息溢出（gold=56）：买经验意愿 >= 1.0 (100% 冲级)，刷店意愿仍强压 (< 0.50)
    w_exp_surplus = get_spend_willingness(56, hp=100, stage="1-6", max_pop=5, intent="exp")
    w_roll_surplus = get_spend_willingness(56, hp=100, stage="1-6", max_pop=5, intent="roll")
    assert w_exp_surplus >= 1.0
    assert w_roll_surplus < 0.50
    assert check_buy_exp_intention(56, hp=100, stage="1-6", max_pop=5) is True
    assert check_refresh_intention(56, hp=100, stage="1-6", max_pop=5) is False


def test_hp_monotonic_pressure_and_critical_all_in() -> None:
    w_healthy = get_spend_willingness(35, hp=80, stage="2-4", max_pop=7, intent="roll")
    w_warning = get_spend_willingness(35, hp=50, stage="2-4", max_pop=7, intent="roll")
    w_danger = get_spend_willingness(35, hp=30, stage="2-4", max_pop=7, intent="roll")
    w_critical = get_spend_willingness(35, hp=15, stage="2-4", max_pop=7, intent="roll")

    assert w_healthy < w_warning < w_danger < w_critical
    assert w_critical >= 1.0

    # 濒死 (hp=12) 哪怕只剩 6 金币也能突破 10G 保底必刷保命，同时抑制买经验
    assert check_refresh_intention(6, hp=12, stage="2-4", max_pop=7) is True
    assert get_spend_willingness(56, hp=12, stage="2-4", max_pop=7, intent="exp") == 0.0
    assert check_buy_exp_intention(56, hp=12, stage="2-4", max_pop=7) is False


def test_encounter_boss_and_final_stage_bonuses() -> None:
    # 遭遇节点 (1-7 / 2-5) > 普通节点，首领节点 (1-9 / 2-7) > 遭遇节点
    w_norm_p1 = get_spend_willingness(45, hp=45, stage="1-6", max_pop=6, intent="roll")
    w_enc_p1 = get_spend_willingness(45, hp=45, stage="1-7", max_pop=6, intent="roll")
    w_boss_p1 = get_spend_willingness(45, hp=45, stage="1-9", max_pop=6, intent="roll")
    assert w_norm_p1 < w_enc_p1 < w_boss_p1

    w_norm_p2 = get_spend_willingness(45, hp=45, stage="2-4", max_pop=7, intent="roll")
    w_enc_p2 = get_spend_willingness(45, hp=45, stage="2-5", max_pop=7, intent="roll")
    w_boss_p2 = get_spend_willingness(45, hp=45, stage="2-7", max_pop=7, intent="roll")
    assert w_norm_p2 < w_enc_p2 < w_boss_p2

    # 3-7 终局：只剩 4 金币也必刷，且绝不买经验浪费
    assert check_refresh_intention(4, hp=90, stage="3-7", max_pop=8) is True
    assert get_spend_willingness(60, hp=90, stage="3-7", max_pop=8, intent="exp") == 0.0


def test_shop_rules_inflection_exp_vs_roll_and_never_blocks_card_buys() -> None:
    GLOBAL_MATCH_STATE.reset_for_new_match("test_econ_shop")
    engine = CurrencyWarPolicyEngine()

    # 1. 低人口健康满息溢出 (2-4, hp=80, max_pop=6, gold=60) 无卡可买 -> 选 buy_exp 冲高等级
    plan_exp = engine.plan_shop_decision(
        bench_units=[],
        shop_cards=[],
        field_units=["开拓者"],
        current_gold=60,
        current_pop=6,
        max_pop=6,
        player_hp=80,
        stage="2-4",
    )
    assert plan_exp["actions"][0]["action_type"] == "buy_exp"

    # 2. 到达 9 人口高费率拐点 (3-2, hp=80, max_pop=9, gold=56) 无卡可买 -> 转选 refresh_shop 搜高费核心/辅助
    plan_lv9 = engine.plan_shop_decision(
        bench_units=[],
        shop_cards=[],
        field_units=["开拓者"],
        current_gold=56,
        current_pop=9,
        max_pop=9,
        player_hp=80,
        stage="3-2",
    )
    assert plan_lv9["actions"][0]["action_type"] == "refresh_shop"

    # 3. 3-7 终局只剩 6G 无卡可买 -> 必刷不买经验
    plan_37 = engine.plan_shop_decision(
        bench_units=[],
        shop_cards=[],
        field_units=["开拓者"],
        current_gold=6,
        current_pop=8,
        max_pop=8,
        player_hp=90,
        stage="3-7",
    )
    assert plan_37["actions"][0]["action_type"] == "refresh_shop"

    # 4. 绝不限制买牌：1-2 健康且只有 12G（此时刷新必然被禁），但商店刷出心愿单/达标高分卡仍直接 buy
    engine.client_override_characters = {"姬子·启行"}
    plan_buy = engine.plan_shop_decision(
        bench_units=[],
        shop_cards=[{"role_name": "姬子·启行", "cost": 4, "center": (500, 900), "box": [450, 820, 550, 980]}],
        field_units=["开拓者"],
        current_gold=12,
        current_pop=4,
        max_pop=4,
        player_hp=100,
        stage="1-2",
    )
    assert plan_buy["actions"][0]["action_type"] == "buy"
    assert plan_buy["buy_indices"] == [0]


def test_special_overrides_no_interest_and_max_level_cap() -> None:
    engine = CurrencyWarPolicyEngine()

    # 禁息 (interest_cap=0)：gold=20, max_pop=6, hp=90 也能立刻积极买经验冲级
    ov_no_int = ResolvedSpecialOverrides(interest_cap_override=0, gold_floor_override=0)
    engine.apply_special_overrides(ov_no_int)
    w_exp_no_int = engine.get_spend_willingness(20, hp=90, stage="2-2", max_pop=6, intent="exp")
    assert w_exp_no_int >= 1.0

    # 硬等级上限 max_level_cap=8：到达 8 人口后禁止继续 buy_exp
    ov_cap8 = ResolvedSpecialOverrides(combat_bidding_overrides={"max_level_cap": 8})
    engine.apply_special_overrides(ov_cap8)
    plan_capped = engine.plan_shop_decision(
        bench_units=[],
        shop_cards=[],
        field_units=["开拓者"],
        current_gold=60,
        current_pop=8,
        max_pop=8,
        player_hp=90,
        stage="2-4",
    )
    assert plan_capped["actions"][0]["action_type"] != "buy_exp"
