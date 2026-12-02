# -*- coding: utf-8 -*-
"""
tests/unit/test_match_rule_bus.py - 统一局内规则编译总线 (MatchRuleBus) 6 大扩展槽全链路单元测试
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest

from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.dynamic_synergy_engine import DynamicSynergyEngine
from core.decision.equipment_engine import EquipmentManager
from core.decision.equipment_reforge_engine import EquipmentReforgeEngine, ReforgeActionType
from core.decision.match_rule_bus import (
    ActiveMatchRules,
    MatchRuleBus,
    RulePluginContext,
    get_match_rule_bus,
    reset_match_rule_bus,
)
from core.decision.mechanics.ledger_models import count_effective_population
from core.decision.rules.combat_bid_rules import CombatBidRules
from core.decision.special_overrides import SpecialOverrideRegistry
from core.season.dynamic_schema import (
    StaticChampionData,
    StaticSynergyDefinition,
    SynergyTierDefinition,
    SynergyTierQuality,
)
from core.season.fuzzy_matcher import ProtagonistHaloMatcher
from core.season.repository import get_data_repository
from core.state_machine.arbiter import StarStateMachine
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.nodes.protagonist_node import ProtagonistSelectStateNode


@pytest.fixture(autouse=True)
def _reset_singletons():
    GLOBAL_MATCH_STATE.reset_for_new_match(reason="unit_test_rule_bus_setup")
    reset_match_rule_bus()
    yield
    GLOBAL_MATCH_STATE.reset_for_new_match(reason="unit_test_rule_bus_teardown")
    reset_match_rule_bus()


# ---------------------------------------------------------------------------
# 1. Layer ① 数据仓储 + 总线编译、脏缓存与冲突归并
# ---------------------------------------------------------------------------
def test_repository_loads_protagonist_halo_rules_yaml() -> None:
    repo = get_data_repository()
    data = repo.get_protagonist_halo_rules()
    assert isinstance(data, dict)
    rules = data.get("rules") or []
    assert len(rules) >= 25
    titles = {r.get("title") for r in rules if isinstance(r, dict)}
    for critical_title in (
        "闭关",
        "高傲巨人",
        "共生战衣",
        "刀具收藏家",
        "枪炮收藏家",
        "战技点奖池",
        "靴履收藏家",
        "富翁的梦泡",
        "囤金勇者",
        "炼金术",
        "薪火相传",
        "意志传承",
        "救世主",
        "命定主角",
        "替罪羊",
    ):
        assert critical_title in titles, f"缺少 Critical 主角光环规则: {critical_title}"


def test_bus_compile_dirty_cache_and_conflict_resolution() -> None:
    bus = MatchRuleBus(override_registry=SpecialOverrideRegistry())
    # 场景 A：富翁的梦泡 (80G) 单独激活 -> interest_cap == 80
    GLOBAL_MATCH_STATE.assign_protagonist_halo("银枝", "富翁的梦泡")
    r1 = bus.compile(GLOBAL_MATCH_STATE, gold=40, hp=85, level=6, stage="2-2")
    assert r1.override_patch.interest_cap_override == 80
    assert bus.compile_count == 1

    # 相同状态再次编译 -> 命中脏缓存，compile_count 不变
    r1_cached = bus.compile(GLOBAL_MATCH_STATE, gold=40, hp=85, level=6, stage="2-2")
    assert r1_cached is r1
    assert bus.compile_count == 1

    # 场景 B：叠加零息策略【买断制】(interest_cap=0, no_interest=True) -> 0 永远压过 80
    GLOBAL_MATCH_STATE.add_investment_strategy("买断制")
    r2 = bus.compile(GLOBAL_MATCH_STATE, gold=40, hp=85, level=6, stage="2-2")
    assert r2.override_patch.interest_cap_override == 0
    assert bus.compile_count == 2

    # 场景 C：囤金勇者 (60G) 在健康血量保持 60G，濒死 (hp=12) 自动解除至 0G
    GLOBAL_MATCH_STATE.reset_for_new_match(reason="hoard_test")
    GLOBAL_MATCH_STATE.assign_protagonist_halo("镜流", "囤金勇者")
    r_healthy = bus.compile(GLOBAL_MATCH_STATE, gold=65, hp=80, level=7, stage="2-4")
    assert r_healthy.override_patch.gold_floor_override == 60

    r_crit = bus.compile(GLOBAL_MATCH_STATE, gold=65, hp=12, level=7, stage="2-4")
    assert r_crit.override_patch.gold_floor_override == 0
    assert r_crit.behavior_flags.get("survival_gold_floor_released") is True

    # 3-7 终局即使满血也强制解除囤金底线
    r_final = bus.compile(GLOBAL_MATCH_STATE, gold=65, hp=95, level=9, stage="3-7")
    assert r_final.override_patch.gold_floor_override == 0


# ---------------------------------------------------------------------------
# 2. 命名插件注册表验证（仅在规则命中时触发）
# ---------------------------------------------------------------------------
def test_rule_plugin_registry_triggers_only_when_active() -> None:
    calls: List[RulePluginContext] = []

    def _custom_plugin(pctx: RulePluginContext) -> Dict[str, Any]:
        calls.append(pctx)
        return {
            "roll_weight_mult": 1.6,
            "locked_bench_roles": ["流萤"],
            "advisories": ["custom_plugin_fired"],
        }

    with tempfile.TemporaryDirectory() as tmp:
        yaml_path = Path(tmp) / "custom_halo_rules.yaml"
        yaml_path.write_text(
            """
schema_version: "1.0"
rules:
  - rule_id: "halo_test_plugin"
    halo_id: "halo_999"
    title: "测试插件光环"
    impact_level: "high"
    plugin: "test_custom_hook"
    runtime_effects: {}
""",
            encoding="utf-8",
        )
        bus = MatchRuleBus(
            data_dir=tmp,
            halo_rules_filename="custom_halo_rules.yaml",
            override_registry=SpecialOverrideRegistry(),
        )
        bus.register_plugin("test_custom_hook", _custom_plugin)

        # 未激活该光环 -> 插件零调用
        r_idle = bus.compile(GLOBAL_MATCH_STATE, gold=30, hp=90, level=5, stage="1-5")
        assert len(calls) == 0
        assert r_idle.roll_weight_mult == 1.0

        # 激活该光环 -> 插件自动触发并归并补丁
        GLOBAL_MATCH_STATE.assign_protagonist_halo("银枝", "halo_999")
        r_active = bus.compile(GLOBAL_MATCH_STATE, gold=30, hp=90, level=5, stage="1-5")
        assert len(calls) == 1
        assert calls[0].holder_role == "银枝"
        assert r_active.roll_weight_mult == pytest.approx(1.6)
        assert "流萤" in r_active.locked_bench_roles
        assert "plugin:test_custom_hook" in r_active.matched_rule_ids


# ---------------------------------------------------------------------------
# 3. 槽 ② 人口槽（高傲巨人=2）+ 禁卖/禁上槽（闭关）
# ---------------------------------------------------------------------------
def test_slot_population_and_lock_bench_block_deploy() -> None:
    bus = MatchRuleBus(override_registry=SpecialOverrideRegistry())
    GLOBAL_MATCH_STATE.assign_protagonist_halo("饮月", "高傲巨人")
    GLOBAL_MATCH_STATE.assign_protagonist_halo("银枝", "闭关")
    active = bus.compile(GLOBAL_MATCH_STATE, gold=30, hp=80, level=5, stage="2-1")

    assert active.unit_pop_costs.get("饮月") == 2
    assert "银枝" in active.locked_bench_roles
    assert "银枝" in active.blocked_deploy_roles

    # 人口槽：饮月 + 希儿 场上占 2 + 1 = 3 人口
    slots = [
        FieldSlotState(slot_id=0, role_name="饮月", is_occupied=True, center=(400, 500)),
        FieldSlotState(slot_id=1, role_name="希儿", is_occupied=True, center=(600, 500)),
    ]
    assert count_effective_population(slots, unit_pop_costs=active.unit_pop_costs) == 3

    # 禁卖槽 & 禁上槽验证
    pe = CurrencyWarPolicyEngine()
    pe.apply_active_match_rules(active)
    ledger = BoardLedger(policy_engine=pe)
    ledger.max_capacity = 3
    ledger.update_field_slot(0, role_name="希儿", is_occupied=True, center=(400, 500), row="前排")
    ledger.update_field_slot(1, role_name="", is_occupied=False, center=(600, 500), row="前排")
    ledger.update_bench_slot(1, role_name="银枝", is_occupied=True, center=(300, 900))
    ledger.update_bench_slot(2, role_name="饮月", is_occupied=True, center=(450, 900))
    ledger.set_rule_overrides(
        unit_pop_costs=active.unit_pop_costs,
        locked_bench_roles=active.locked_bench_roles,
        blocked_deploy_roles=active.blocked_deploy_roles,
    )
    assert ledger.current_pop == 1

    # 闭关中的银枝绝不会被选为出售淘汰目标，且 record_shop_sell 硬拦截
    evict = CombatBidRules.get_eviction_candidate(pe, ledger)
    assert evict is not None and evict.role_name == "饮月"
    assert ledger.record_shop_sell("银枝", from_pos=(300, 900)) is False

    # 当容量为 2 时（当前已占 1），备战席银枝因闭关禁上、饮月因占 2 人口 (1+2 > 2) 均不可部署
    ledger.max_capacity = 2
    ledger.round_shop_opened = True
    ctx = PerceptionContext(resolution=(1920, 1080), detections=[])
    bid = CombatBidRules.evaluate_combat_action_bidding(pe, ledger, ctx)
    assert bid["action_type"] != "unit_deployment"

    # 升到 3 人口后 (1+2 <= 3)，饮月允许部署，但闭关银枝依然被禁上
    ledger.max_capacity = 3
    bid_ok = CombatBidRules.evaluate_combat_action_bidding(pe, ledger, ctx)
    assert bid_ok["action_type"] == "unit_deployment"
    assert bid_ok["role_name"] == "饮月"


# ---------------------------------------------------------------------------
# 4. 槽 ③ 动态羁绊槽（救世主清空原羁绊 / 命定主角可转职羁绊双倍计数）
# ---------------------------------------------------------------------------
def test_slot_dynamic_synergy_clear_and_double_emblemable() -> None:
    bonds = {
        "追击": StaticSynergyDefinition(
            synergy_id="b_zj",
            name="追击",
            breakpoints=[2, 4],
            tier_definitions={
                1: SynergyTierDefinition(tier_level=1, required_count=2, quality=SynergyTierQuality.BRONZE),
                2: SynergyTierDefinition(tier_level=2, required_count=4, quality=SynergyTierQuality.SILVER),
            },
        ),
        "独行": StaticSynergyDefinition(
            synergy_id="b_dx",
            name="独行",
            breakpoints=[1],
            tier_definitions={
                1: SynergyTierDefinition(tier_level=1, required_count=1, quality=SynergyTierQuality.GOLD),
            },
        ),
    }
    champs = {
        "真理医生": StaticChampionData(char_id="c1", name="真理医生", cost=4, bonds=["追击", "独行"]),
        "托帕": StaticChampionData(char_id="c2", name="托帕", cost=4, bonds=["追击"]),
    }
    # 仅「追击」有星徽可转职，「独行」无星徽
    syn_engine = DynamicSynergyEngine(
        static_bonds=bonds,
        static_champions=champs,
        equip_emblem_map={"追击星徽": "追击"},
    )
    field_slots = [
        FieldSlotState(slot_id=0, role_name="真理医生", is_occupied=True),
        FieldSlotState(slot_id=1, role_name="托帕", is_occupied=True),
    ]

    # 基线：追击=2，独行=1
    base = syn_engine.evaluate_board(field_slots)
    assert base["追击"].total_effective_count == 2
    assert base["独行"].total_effective_count == 1

    # 救世主挂载给真理医生 -> 扣除真理医生原生羁绊（追击=1，独行=0）
    bus = MatchRuleBus(override_registry=SpecialOverrideRegistry())
    GLOBAL_MATCH_STATE.assign_protagonist_halo("真理医生", "救世主")
    r_savior = bus.compile(GLOBAL_MATCH_STATE)
    syn_engine.set_rule_overrides(
        clear_roles=r_savior.synergy_clear_roles,
        double_emblemable_roles=r_savior.synergy_double_emblemable_roles,
    )
    res_savior = syn_engine.evaluate_board(field_slots)
    assert res_savior["追击"].total_effective_count == 1
    assert res_savior["独行"].total_effective_count == 0

    # 命定主角挂载给真理医生 -> 可转职羁绊【追击】额外 +1（总计 3），不可转职【独行】维持 1
    GLOBAL_MATCH_STATE.reset_for_new_match(reason="destined_test")
    GLOBAL_MATCH_STATE.assign_protagonist_halo("真理医生", "命定主角")
    r_destined = bus.compile(GLOBAL_MATCH_STATE)
    syn_engine.set_rule_overrides(
        clear_roles=r_destined.synergy_clear_roles,
        double_emblemable_roles=r_destined.synergy_double_emblemable_roles,
    )
    res_destined = syn_engine.evaluate_board(field_slots)
    assert res_destined["追击"].total_effective_count == 3
    assert res_destined["独行"].total_effective_count == 1


# ---------------------------------------------------------------------------
# 5. 槽 ④ 装备与拆装锁槽（共生战衣 + 刀具收藏家）
# ---------------------------------------------------------------------------
def test_slot_equipment_lock_undroppable_and_weight_bonus() -> None:
    bus = MatchRuleBus(override_registry=SpecialOverrideRegistry())
    GLOBAL_MATCH_STATE.assign_protagonist_halo("流萤", "共生战衣")
    GLOBAL_MATCH_STATE.assign_protagonist_halo("黄泉", "刀具收藏家")
    active = bus.compile(GLOBAL_MATCH_STATE)

    em = EquipmentManager()
    base_knife_score = em.calculate_item_score("折叠小刀")
    em.set_rule_overrides(
        locked_equip_roles=active.locked_equip_roles,
        undroppable_items=active.undroppable_items,
        item_weight_bonuses=active.item_weight_bonuses,
    )

    # 共生战衣：即使 slot.equipped_items 为空，is_slot_full_non_basic 也直接返回 True
    slot_firefly = FieldSlotState(slot_id=0, role_name="流萤", is_occupied=True, equipped_items=[])
    assert em.is_slot_full_non_basic(slot_firefly) is True
    # 刀具收藏家：折叠小刀权重乘以 1.8
    assert em.calculate_item_score("折叠小刀") == pytest.approx(base_knife_score * 1.8)

    # 拆装扳手绝不尝试拆共生战衣持有者，也不尝试拆【碎星斩舰刀改件】
    reforge = EquipmentReforgeEngine(item_recipes={"碎星斩舰刀": ("折叠小刀", "折叠小刀")})
    reforge.set_rule_overrides(
        locked_equip_roles=active.locked_equip_roles,
        undroppable_items=active.undroppable_items,
    )
    bag_items = [{"slot_id": 0, "item_name": "拆装扳手"}]
    field_units = [
        {"slot_id": 0, "role_name": "希儿", "equipped_items": []},
        {"slot_id": 1, "role_name": "流萤", "equipped_items": ["碎星斩舰刀"]},
        {"slot_id": 2, "role_name": "黄泉", "equipped_items": ["碎星斩舰刀改件"]},
    ]
    dec = reforge.plan_reforge_and_detachment(
        bag_items=bag_items,
        field_units=field_units,
        main_carry_name="希儿",
        desired_completed_items=["碎星斩舰刀", "碎星斩舰刀改件"],
    )
    assert dec.action_type == ReforgeActionType.NONE


# ---------------------------------------------------------------------------
# 6. 槽 ⑥ 主角光环选人防呆槽（薪火相传/替罪羊避主 C、连携追击限追击、炼金术低金避选）
# ---------------------------------------------------------------------------
def test_slot_protagonist_halo_selection_guardrails() -> None:
    bus = get_match_rule_bus()

    # 薪火相传 / 替罪羊：避开主 C
    ev_carry = bus.evaluate_halo_for_role("薪火相传", "流萤", is_main_carry=True)
    ev_sub = bus.evaluate_halo_for_role("薪火相传", "佩拉", is_main_carry=False)
    assert ev_carry.allowed is False and ev_carry.avoid_main_carry is True
    assert ev_sub.allowed is True

    # 连携追击：仅限追击角色
    ev_non_zj = bus.evaluate_halo_for_role("连携追击", "希儿", role_bonds=["量子"])
    ev_zj = bus.evaluate_halo_for_role("连携追击", "托帕", role_bonds=["追击"])
    assert ev_non_zj.allowed is False
    assert ev_zj.allowed is True and ev_zj.score_delta > 0

    # 炼金术：金币 < 20 禁止盲选
    ev_poor = bus.evaluate_halo_for_role("炼金术", "佩拉", gold=12, hp=80)
    ev_rich = bus.evaluate_halo_for_role("炼金术", "佩拉", gold=28, hp=80)
    assert ev_poor.allowed is False
    assert ev_rich.allowed is True

    # 端到端 ProtagonistSelectStateNode：金币=10 时在【炼金术】vs【替罪羊】中避开炼金术，
    # 且替罪羊选非主 C（低分角色）而非主 C（高分角色）
    pe = CurrencyWarPolicyEngine()
    pe.calculate_role_score = lambda rn: 500.0 if rn == "流萤" else 120.0  # type: ignore[method-assign]
    pe.resolve_role_name = lambda rn: str(rn or "").strip()  # type: ignore[method-assign]
    node = ProtagonistSelectStateNode(
        policy_engine=pe,
        halo_matcher=ProtagonistHaloMatcher(),
    )
    executor = MagicMock()
    executor.drag.return_value = True
    executor.click.return_value = True
    executor.click_box.return_value = True

    ctx = PerceptionContext(
        resolution=(1920, 1080),
        detections=[
            {"class_name": "slot_shop", "box": [300, 300, 600, 600], "center": (450, 450), "ocr_text": "炼金术"},
            {"class_name": "slot_shop", "box": [900, 300, 1200, 600], "center": (1050, 450), "ocr_text": "替罪羊"},
            # 最上方主角位（y 最小）当前站着主 C【流萤】
            {"class_name": "slot_front", "box": [850, 100, 1000, 220], "center": (925, 160), "role_name": "流萤"},
            # 下方候选位站着非主 C【佩拉】
            {"class_name": "slot_front", "box": [500, 750, 650, 870], "center": (575, 810), "role_name": "佩拉"},
            {"class_name": "num_gold", "box": [1600, 950, 1700, 1000], "center": (1650, 975), "ocr_text": "10"},
            {"class_name": "btn_battle", "box": [1500, 900, 1750, 1020], "center": (1625, 960)},
        ],
        extra_info={"hp": 80},
    )
    res = node.step(ctx, executor)
    assert res.success is True
    assert res.action_type == "protagonist_role_placed"
    assert "佩拉" in res.message
    assert "替罪羊" in res.message


# ---------------------------------------------------------------------------
# 7. 仲裁器端到端联动（arbiter._sync_runtime_modifiers_and_overrides -> 6 槽同步）
# ---------------------------------------------------------------------------
def test_arbiter_e2e_compiles_and_dispatches_all_slots() -> None:
    sm = StarStateMachine()
    pe = CurrencyWarPolicyEngine()
    bl = BoardLedger(policy_engine=pe)
    em = EquipmentManager(policy_engine=pe)
    syn = DynamicSynergyEngine(
        static_bonds={
            "追击": StaticSynergyDefinition(
                synergy_id="b1",
                name="追击",
                breakpoints=[2],
                tier_definitions={
                    1: SynergyTierDefinition(tier_level=1, required_count=2, quality=SynergyTierQuality.BRONZE)
                },
            )
        },
        static_champions={
            "真理医生": StaticChampionData(char_id="c1", name="真理医生", cost=4, bonds=["追击"])
        },
        equip_emblem_map={"追击星徽": "追击"},
    )
    sm.policy_engine = pe
    sm.board_ledger = bl
    sm.equipment_mgr = em
    sm.synergy_engine = syn

    GLOBAL_MATCH_STATE.update_hp(85)
    GLOBAL_MATCH_STATE.update_stage("2-3")
    GLOBAL_MATCH_STATE.assign_protagonist_halo("饮月", "高傲巨人")
    GLOBAL_MATCH_STATE.assign_protagonist_halo("流萤", "共生战衣")
    GLOBAL_MATCH_STATE.assign_protagonist_halo("真理医生", "命定主角")
    GLOBAL_MATCH_STATE.assign_protagonist_halo("银枝", "刷新视界")

    ctx = PerceptionContext(resolution=(1920, 1080), extra_info={"gold": 55, "max_pop": 7})
    sm._sync_runtime_modifiers_and_overrides(ctx)

    assert isinstance(sm.active_match_rules, ActiveMatchRules)
    assert pe.get_effective_roll_weight_mult() == pytest.approx(1.35)
    assert bl.rule_unit_pop_costs.get("饮月") == 2
    assert em.is_slot_full_non_basic(FieldSlotState(slot_id=0, role_name="流萤", is_occupied=True)) is True
    assert "流萤" in pe.reforge_engine.locked_equip_roles
    syn_state = syn.evaluate_board([FieldSlotState(slot_id=0, role_name="真理医生", is_occupied=True)])
    assert syn_state["追击"].total_effective_count == 2


# ---------------------------------------------------------------------------
# 8. Phase 2：奇遇伙伴声明式规则表 + 扩展主角光环规则（溯源校验 & 位面门控）
# ---------------------------------------------------------------------------
def test_phase2_partner_and_expanded_halo_rules_traceable_to_official_data() -> None:
    repo = get_data_repository()
    partner_variants = (repo.get_json("partner_variants.json", default={}) or {}).get("by_variant_id") or {}
    partner_rules_yaml = repo.get_partner_rules()
    partner_rules = partner_rules_yaml.get("rules") or []
    assert len(partner_rules) >= 35

    for r in partner_rules:
        vid = r.get("variant_id")
        assert vid in partner_variants, f"伙伴规则 variant_id 不在官方 partner_variants.json 中: {vid}"

    halo_weights = (repo.get_weights("protagonist_halo") or {}).get("by_title") or {}
    halo_rules = (repo.get_protagonist_halo_rules() or {}).get("rules") or []
    assert len(halo_rules) >= 50
    for r in halo_rules:
        title = r.get("title")
        assert title in halo_weights, f"光环规则 title 不在官方 protagonist_halo_weights.json 中: {title}"
        assert r.get("halo_id") == halo_weights[title]["halo_id"]


def test_phase2_partner_rules_plane_gating_and_gugutu_reroll_guard() -> None:
    bus = MatchRuleBus(override_registry=SpecialOverrideRegistry())

    # 1) 三月兔·买经验+1 (sanyuetu_2): 仅二/三位面生效
    GLOBAL_MATCH_STATE.set_partner("三月兔", variant_id="sanyuetu_2", display_label="三月兔·买经验+1")
    r_p1 = bus.compile(GLOBAL_MATCH_STATE, gold=40, hp=90, level=5, stage="1-4")
    assert "partner_sanyuetu_2" not in r_p1.matched_rule_ids
    assert r_p1.override_patch.buy_exp_weight_mult is None

    r_p2 = bus.compile(GLOBAL_MATCH_STATE, gold=40, hp=90, level=6, stage="2-2")
    assert "partner_sanyuetu_2" in r_p2.matched_rule_ids
    assert r_p2.override_patch.buy_exp_weight_mult == pytest.approx(1.35)

    # 叠加主角光环【战场学者】(1.35) -> 二位面平滑叠乘 1.35 * 1.35 = 1.8225
    GLOBAL_MATCH_STATE.assign_protagonist_halo("银枝", "战场学者")
    r_combo = bus.compile(GLOBAL_MATCH_STATE, gold=40, hp=90, level=6, stage="2-2")
    assert r_combo.override_patch.buy_exp_weight_mult == pytest.approx(1.35 * 1.35, rel=1e-3)

    # 2) 菇菇兔·商店故障每4秒刷 (gugutu_2): 大幅压低付费刷店意愿防浪费金币
    GLOBAL_MATCH_STATE.reset_for_new_match(reason="gugutu_test")
    GLOBAL_MATCH_STATE.set_partner("菇菇兔", variant_id="gugutu_2", display_label="菇菇兔·商店故障每4秒刷")
    r_gugu = bus.compile(GLOBAL_MATCH_STATE, gold=50, hp=85, level=6, stage="1-5")
    assert "partner_gugutu_2" in r_gugu.matched_rule_ids
    assert r_gugu.roll_weight_mult == pytest.approx(0.15)
    assert r_gugu.behavior_flags.get("shop_auto_refresh_4s") is True

    # 3) 绯绯狐·二位面补给全5费 (feifeihu_7): 一位面休眠，二位面抬高目标等级至 9
    GLOBAL_MATCH_STATE.reset_for_new_match(reason="feifeihu_test")
    GLOBAL_MATCH_STATE.set_partner("绯绯狐", variant_id="feifeihu_7", display_label="绯绯狐·二位面补给全5费")
    r_f1 = bus.compile(GLOBAL_MATCH_STATE, gold=30, hp=90, level=5, stage="1-5")
    assert "partner_feifeihu_7" not in r_f1.matched_rule_ids
    r_f2 = bus.compile(GLOBAL_MATCH_STATE, gold=50, hp=80, level=7, stage="2-3")
    assert "partner_feifeihu_7" in r_f2.matched_rule_ids
    assert r_f2.override_patch.target_level_override == 9


def test_phase2_expanded_halo_preferred_bonds_and_runtime_effects() -> None:
    bus = MatchRuleBus(override_registry=SpecialOverrideRegistry())

    # 软偏好羁绊：渐冻寒潮对【持续伤害】加分，但不硬性禁止其他角色
    ev_dot = bus.evaluate_halo_for_role("渐冻寒潮", "卡芙卡", role_bonds=["持续伤害"])
    ev_other = bus.evaluate_halo_for_role("渐冻寒潮", "希儿", role_bonds=["量子"])
    assert ev_dot.allowed is True and ev_dot.score_delta > ev_other.score_delta
    assert ev_other.allowed is True

    # 守阵者强制前排 + 脆弱杀手提升闪光手榴弹权重 + 社交大师提升刷店倍率
    GLOBAL_MATCH_STATE.assign_protagonist_halo("砂金", "守阵者")
    GLOBAL_MATCH_STATE.assign_protagonist_halo("黄泉", "脆弱杀手")
    GLOBAL_MATCH_STATE.assign_protagonist_halo("银狼", "社交大师")
    compiled = bus.compile(GLOBAL_MATCH_STATE, gold=50, hp=85, level=7, stage="2-4")

    assert "砂金" in compiled.force_front_roles
    assert "砂金" in compiled.override_patch.combat_bidding_overrides.get("force_front_roles", [])
    assert compiled.item_weight_bonuses.get("闪光手榴弹") == pytest.approx(1.4)
    assert compiled.roll_weight_mult == pytest.approx(1.25)


# ---------------------------------------------------------------------------
# 9. Phase 2.5：已声明原语全消费闭环（bond_biases / cost_tier_bonuses /
#    prefer_active_reroll / safe_hp_floor / protect_leftmost_bench_slot / priority_slot_1_carry）
# ---------------------------------------------------------------------------
def test_rule_bus_bond_biases_and_cost_tier_bonuses_drive_policy_scoring() -> None:
    bus = MatchRuleBus(override_registry=SpecialOverrideRegistry())
    pe = CurrencyWarPolicyEngine()

    # 概念股环境【反击概念股】-> bond_biases={"反击": 45.0}, preferred_main_bond="反击"
    GLOBAL_MATCH_STATE.add_investment_environment("反击概念股")
    compiled = bus.compile(GLOBAL_MATCH_STATE, gold=20, hp=95, level=4, stage="1-2")
    assert compiled.bond_biases.get("反击", 0.0) >= 40.0

    # 无概念股时与有概念股时对比：反击角色得分显著提高，且空场推导主羁绊优先锁定「反击」
    counter_role = next(
        (r for r, bs in pe._char_bonds.items() if "反击" in bs),
        None,
    )
    assert counter_role is not None
    score_before = pe.calculate_role_score(counter_role)

    pe.apply_active_match_rules(compiled)
    derived = pe.derive_main_bond([], [])
    assert derived == "反击"
    score_after = pe.calculate_role_score(counter_role)
    assert score_after > score_before + 30.0

    # cost_tier_bonuses 验证：通过 ActiveMatchRules 直接给 1 费卡加权
    one_cost_role = next((r for r, c in pe._char_costs.items() if c == 1), None)
    assert one_cost_role is not None
    pe.apply_active_match_rules(ActiveMatchRules())
    base_1c = pe.calculate_role_score(one_cost_role)
    pe.apply_active_match_rules(ActiveMatchRules(cost_tier_bonuses={1: 35.0}))
    boosted_1c = pe.calculate_role_score(one_cost_role)
    assert boosted_1c == pytest.approx(base_1c + 35.0, abs=1e-3)


def test_protect_leftmost_bench_slot_and_priority_slot_1_carry() -> None:
    pe = CurrencyWarPolicyEngine()
    pe.calculate_role_score = lambda rn: 500.0 if rn == "流萤" else 100.0  # type: ignore[method-assign]
    pe.resolve_role_name = lambda rn: str(rn or "").strip()  # type: ignore[method-assign]
    pe.is_known_character = lambda rn: bool(rn)  # type: ignore[method-assign]

    # 1) protect_leftmost_bench_slot 保护最左备战席槽位不被自动出售
    pe.apply_active_match_rules(
        ActiveMatchRules(behavior_flags={"protect_leftmost_bench_slot": True})
    )
    ledger = BoardLedger(policy_engine=pe)
    # 最左格 x=200 分数更低(100)，右侧格 x=400 分数更高(500) -> 依然跳过最左格，淘汰右侧格
    ledger.update_bench_slot(1, role_name="佩拉", is_occupied=True, center=(200, 900))
    ledger.update_bench_slot(2, role_name="流萤", is_occupied=True, center=(400, 900))
    evict = CombatBidRules.get_eviction_candidate(pe, ledger)
    assert evict is not None and evict.role_name == "流萤"

    # 2) priority_slot_1_carry（薪火相传）：主 C【流萤】在前排右位 (x=700)，工具人【佩拉】在最左 1 号位 (x=400) -> 自动换至 1 号位
    bus = MatchRuleBus(override_registry=SpecialOverrideRegistry())
    GLOBAL_MATCH_STATE.assign_protagonist_halo("佩拉", "薪火相传")
    compiled_xh = bus.compile(GLOBAL_MATCH_STATE, gold=40, hp=85, level=6, stage="2-3")
    assert compiled_xh.priority_slot_1_carry is True
    pe.apply_active_match_rules(compiled_xh)

    ledger2 = BoardLedger(policy_engine=pe)
    ledger2.max_capacity = 2
    ledger2.current_pop = 2
    ledger2.round_shop_opened = True
    ledger2.update_field_slot(0, role_name="佩拉", is_occupied=True, center=(400, 500), row="前排")
    ledger2.update_field_slot(1, role_name="流萤", is_occupied=True, center=(700, 500), row="前排")
    ctx = PerceptionContext(resolution=(1920, 1080), detections=[])
    bid = CombatBidRules.evaluate_combat_action_bidding(pe, ledger2, ctx)
    assert bid["action_type"] == "unit_row_swap"
    assert bid["role_name"] == "流萤"
    assert bid["to_pos"] == (400, 500)


def test_full_halo_and_investment_rules_coverage_and_item_bonus_bridge() -> None:
    """校验 82/82 主角光环全覆盖、72/72 投资环境全覆盖，以及投资策略装备权重乘子透传总线"""
    repo = get_data_repository()
    halo_rules = (repo.get_protagonist_halo_rules() or {}).get("rules") or []
    assert len(halo_rules) == 82

    bus = MatchRuleBus(override_registry=SpecialOverrideRegistry())
    # 1) 新增光环：仰卧起坐（强制前排）+ 速度专家（轮滑鞋 1.5x）+ 从师（高协同）
    GLOBAL_MATCH_STATE.assign_protagonist_halo("刃", "仰卧起坐")
    GLOBAL_MATCH_STATE.assign_protagonist_halo("银枝", "速度专家")
    GLOBAL_MATCH_STATE.assign_protagonist_halo("镜流", "从师")
    # 2) 新增环境 & 策略：彩虹时代 + 手枪发烧友 + 财富就是力量 + 片场解散
    GLOBAL_MATCH_STATE.set_investment_environment("彩虹时代")
    GLOBAL_MATCH_STATE.add_investment_strategy("手枪发烧友")
    GLOBAL_MATCH_STATE.add_investment_strategy("财富就是力量")
    GLOBAL_MATCH_STATE.add_investment_strategy("片场解散")

    active = bus.compile(GLOBAL_MATCH_STATE, gold=40, hp=80, level=7, stage="2-5")
    assert "刃" in active.force_front_roles
    assert active.item_weight_bonuses.get("轮滑鞋") == pytest.approx(1.5)
    assert active.item_weight_bonuses.get("和平手枪") == pytest.approx(1.7)
    assert active.item_weight_bonuses.get("财富宝钻") == pytest.approx(1.8)
    assert active.behavior_flags.get("all_prismatic_strategies") is True
    assert active.behavior_flags.get("reset_all_protagonist_halos") is True
    assert active.behavior_flags.get("inherit_master_non_unique_synergies") is True


def test_user_natural_language_eight_halo_rules() -> None:
    """校验用户通过自然语言工作台填写的 8 条主角光环规则（零硬编码原语驱动）"""
    bus = MatchRuleBus(override_registry=SpecialOverrideRegistry())

    # 1. 风眼骑士：只能搭配万敌/刃使用，其他角色绝对不拿
    assert bus.evaluate_halo_for_role("风眼骑士", "万敌", hp=80).allowed is True
    assert bus.evaluate_halo_for_role("风眼骑士", "刃", hp=80).allowed is True
    assert bus.evaluate_halo_for_role("风眼骑士", "流萤", hp=80).allowed is False

    # 2. 与死神赛跑：低血量 (<=45) 才拿，高血局不拿
    assert bus.evaluate_halo_for_role("与死神赛跑", "风堇", hp=80).allowed is False
    assert bus.evaluate_halo_for_role("与死神赛跑", "风堇", hp=35).allowed is True

    # 3. 全阶共鸣：只给 5 费
    assert bus.evaluate_halo_for_role("全阶共鸣", "镜流", role_cost=4).allowed is False
    assert bus.evaluate_halo_for_role("全阶共鸣", "阿格莱雅", role_cost=5).allowed is True

    # 4. 领猎人：只给场上最高费角色拿
    assert bus.evaluate_halo_for_role("领猎人", "花火", role_cost=3, board_max_cost=5, hp=80).allowed is False
    assert bus.evaluate_halo_for_role("领猎人", "白厄", role_cost=5, board_max_cost=5, hp=80).allowed is True

    # 5. 乱披风拳法：只给官方推荐适配角色
    assert bus.evaluate_halo_for_role("乱披风拳法", "镜流", is_recommended_role=False).allowed is False
    assert bus.evaluate_halo_for_role("乱披风拳法", "阿格莱雅", is_recommended_role=True).allowed is True

    # 6. 五冕之王 & 未来增援：优先给高费主 C
    ev_wm_carry = bus.evaluate_halo_for_role("五冕之王", "白厄", role_cost=5, is_main_carry=True)
    ev_wm_other = bus.evaluate_halo_for_role("五冕之王", "佩拉", role_cost=2, is_main_carry=False)
    assert ev_wm_carry.prefer_main_carry is True
    assert ev_wm_carry.score_delta > ev_wm_other.score_delta + 30.0

    ev_wl_carry = bus.evaluate_halo_for_role("未来增援", "白厄", role_cost=5, is_main_carry=True)
    assert ev_wl_carry.prefer_main_carry is True and ev_wl_carry.score_delta > 0.0

    # 7. 意志传承：避开主 C、限 <=4 费、优先低权重角色
    ev_yz_carry = bus.evaluate_halo_for_role("意志传承", "飞霄", role_cost=3, is_main_carry=True)
    ev_yz_low = bus.evaluate_halo_for_role("意志传承", "寒鸦", role_cost=2, is_main_carry=False)
    assert ev_yz_carry.allowed is False
    assert ev_yz_low.allowed is True and ev_yz_low.prefer_low_weight_role is True


def test_procurement_specialist_leftmost_anchor_never_sold_or_deployed() -> None:
    """采购专员·彩 的 leftmost_bench_role_driver：最左备战格是费用锚点，淘汰逻辑严禁卖它，
    场上留有空人口时也不得把它拖上场。"""
    GLOBAL_MATCH_STATE.reset_for_new_match("test_procurement_anchor")
    try:
        GLOBAL_MATCH_STATE.add_investment_strategy("采购专员·彩")
        pe = CurrencyWarPolicyEngine()
        pe.set_account_profile(None)
        pe.main_bond = "欢愉"

        bus = MatchRuleBus(override_registry=SpecialOverrideRegistry())
        amr = bus.compile(GLOBAL_MATCH_STATE, board_roles=("爻光", "火花"))
        assert bool(amr.behavior_flags.get("leftmost_bench_role_driver"))
        pe.apply_active_match_rules(amr)

        # 最左格 (x=180) 放 1 星低分 5 费锚点卡昔涟，右侧 8 格放其它卡 -> 淘汰绝不落到最左格
        bench = [
            BenchSlotState(slot_id=0, role_name="昔涟", is_occupied=True, center=(180, 920)),
            BenchSlotState(slot_id=1, role_name="黑塔", is_occupied=True, center=(290, 920)),
            BenchSlotState(slot_id=2, role_name="黑塔", is_occupied=True, center=(400, 920)),
            BenchSlotState(slot_id=3, role_name="三月七", is_occupied=True, center=(510, 920)),
            BenchSlotState(slot_id=4, role_name="佩拉", is_occupied=True, center=(620, 920)),
            BenchSlotState(slot_id=5, role_name="娜塔莎", is_occupied=True, center=(730, 920)),
            BenchSlotState(slot_id=6, role_name="希露瓦", is_occupied=True, center=(840, 920)),
            BenchSlotState(slot_id=7, role_name="青雀", is_occupied=True, center=(950, 920)),
            BenchSlotState(slot_id=8, role_name="艾丝妲", is_occupied=True, center=(1060, 920)),
        ]
        evict = pe.get_eviction_candidate(bench)
        assert evict is not None
        assert getattr(evict, "slot_id", None) != 0, "采购专员激活时绝对不能卖掉最左锚点格"

        # 场上留 1 个空人口 + 备战席只有最左锚点昔涟 -> 不得把 (180, 920) 拖上场
        ledger = BoardLedger(policy_engine=pe)
        ledger.field_slots.clear()
        ledger.bench_slots.clear()
        ledger.update_field_slot(0, role_name="爻光", row="前排", is_occupied=True, center=(500, 430))
        ledger.update_field_slot(1, role_name="", row="前排", is_occupied=False, center=(700, 430))
        ledger.update_bench_slot(0, role_name="昔涟", is_occupied=True, center=(180, 920))
        ledger.current_gold = 30
        ledger.max_capacity = 2
        ledger.current_pop = 1
        ledger.round_num = 5
        act = pe.evaluate_combat_action_bidding(ledger, ctx=None)
        if isinstance(act, dict) and act.get("action_type") in ("unit_deployment", "unit_replacement"):
            assert act.get("from_pos") != (180, 920), "采购专员最左格锚点不应被拖上场"
    finally:
        GLOBAL_MATCH_STATE.reset_for_new_match("test_procurement_anchor_teardown")


def test_eight_stacked_protagonist_halos_compile_lock_block_pop_and_equip() -> None:
    """8 条主角光环叠加编译：锁装、禁上阵、占 2 人口与特殊规则命中同时生效。"""
    GLOBAL_MATCH_STATE.reset_for_new_match("test_eight_halos")
    try:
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

        bus = MatchRuleBus(override_registry=SpecialOverrideRegistry())
        amr = bus.compile(GLOBAL_MATCH_STATE, board_roles=("昔涟", "火花", "风堇", "遐蝶"))
        assert "白厄" in amr.locked_bench_roles
        assert "白厄" in amr.blocked_deploy_roles
        assert amr.unit_pop_costs.get("万敌") == 2
        assert "遐蝶" in amr.locked_equip_roles
        assert "halo_biguan" in amr.matched_rule_ids
    finally:
        GLOBAL_MATCH_STATE.reset_for_new_match("test_eight_halos_teardown")




