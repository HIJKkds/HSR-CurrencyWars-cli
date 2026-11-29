# -*- coding: utf-8 -*-
"""
tests/unit/test_audit_quickfixes_20261129.py - Batch 2 底层规则覆写断层/跨局重置/空句柄定点修复回归。

覆盖（对应 audit §5.1 #1~#5 + §2.3 P2）：
1. equipment_engine 真正读取 _rule_undroppable_items；
2. bond_biases 正负偏置语义统一（负偏置不再静默丢弃）；
3. match_rule_bus impact_level 回查 + 编译失败告警计数 + max_level_cap 双处写入一致；
4. combat_bid_rules 看门狗 unit_row_adjust/unit_row_swap 键名对齐；
5. lifecycle 中途重进补调 equipment_mgr.reset_for_new_match()；
6. lineup_commitment 主 C 兜底排除纯辅助/生存；
7. action 空句柄裸点安全跳过；
8. shop_node 买经验扣费去硬编码。
"""
from __future__ import annotations

import logging
import types
from pathlib import Path
from unittest import mock

import pytest

from core.decision.board_ledger import BoardLedger, FieldSlotState, ItemSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import EquipmentManager
from core.decision.match_rule_bus import ActiveMatchRules, MatchRuleBus
from core.decision.mechanics.lineup_commitment import LineupCommitmentManager
from core.decision.rules.combat_bid_rules import CombatBidRules
from core.decision.special_overrides import ResolvedSpecialOverrides, SpecialOverrideRegistry
from core.infra.action import ActionExecutor
from core.state_machine._runner.lifecycle import MatchLifecycleCoordinator
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.nodes.shop_node import _resolve_buy_exp_cost


def _fresh_engine() -> CurrencyWarPolicyEngine:
    pe = CurrencyWarPolicyEngine()
    pe.account_profile = None
    pe.lineup_model_scorer = None
    return pe


# ---------------------------------------------------------------------------
# 1. 死字段 _rule_undroppable_items 修复
# ---------------------------------------------------------------------------
def test_undroppable_items_are_actually_read_by_equipment_engine():
    em = EquipmentManager()
    em.set_rule_overrides(undroppable_items=["折叠小刀"])
    assert em._is_item_undroppable("折叠小刀") is True
    assert em._is_item_undroppable("高周波电锯") is False

    pe = _fresh_engine()
    # can_equip_item_on_role 拒绝不可脱改件
    assert em.can_equip_item_on_role("折叠小刀", "飞霄", policy_engine=pe, equipped_items=[]) is False

    # plan_equipment_actions 跳过不可脱改件（不再产出穿戴动作）
    ledger = BoardLedger()
    ledger.round_num = 1
    ledger.field_slots = [
        FieldSlotState(slot_id=0, role_name="飞霄", is_occupied=True, center=(500, 400), row="前排"),
    ]
    ledger.unassigned_items = [ItemSlotState(slot_id=1, item_name="折叠小刀", center=(1500, 300))]
    actions = em.plan_equipment_actions(ledger, policy_engine=pe)
    assert not actions


# ---------------------------------------------------------------------------
# 2. bond_biases 正负偏置语义统一
# ---------------------------------------------------------------------------
def test_negative_bond_bias_not_silently_dropped():
    # 飞霄(仙舟舰队+追击) + 托帕&账账(千星商会+追击)：追击 2 人 => 2.0 分，其余各 1.0 分
    field = [
        FieldSlotState(slot_id=0, role_name="飞霄", is_occupied=True, center=(500, 400), row="前排"),
        FieldSlotState(slot_id=1, role_name="托帕&账账", is_occupied=True, center=(700, 400), row="前排"),
    ]
    base_pe = _fresh_engine()
    assert base_pe.derive_main_bond(field, []) == "追击"

    neg_pe = _fresh_engine()
    neg_pe.active_match_rules = ActiveMatchRules(bond_biases={"追击": -90.0})
    chosen = neg_pe.derive_main_bond(field, [])
    assert chosen != "追击"


# ---------------------------------------------------------------------------
# 3. impact_level 回查 + 编译失败告警计数 + max_level_cap 双处写入一致
# ---------------------------------------------------------------------------
def test_override_registry_target_level_rank_reads_declared_impact_level(tmp_path: Path):
    yaml_path = tmp_path / "special_overrides.yaml"
    yaml_path.write_text(
        "rules:\n"
        "  - rule_id: crit_rule\n"
        "    overrides:\n"
        "      impact_level: critical\n"
        "      target_level_override: 5\n",
        encoding="utf-8",
    )
    reg = SpecialOverrideRegistry(config_path=yaml_path)
    bus = MatchRuleBus(override_registry=reg)

    resolved = ResolvedSpecialOverrides(matched_rule_ids=["crit_rule"], target_level_override=5)
    assert bus._override_registry_target_level_rank(resolved) == 3  # critical

    # hook 标签无对应 YAML 规则 -> 保持 high 默认 rank 2（向后兼容）
    resolved_hook = ResolvedSpecialOverrides(matched_rule_ids=["hook:strategy:x"], target_level_override=9)
    assert bus._override_registry_target_level_rank(resolved_hook) == 2


def test_compile_failure_counted_and_logged(caplog):
    class _Boom:
        def assess(self, **_kwargs):
            raise RuntimeError("boom")

    bus = MatchRuleBus(investment_handler=_Boom())
    assert bus.compile_failure_count == 0
    with caplog.at_level(logging.WARNING, logger="MatchRuleBus"):
        with pytest.raises(RuntimeError):
            bus.compile(GLOBAL_MATCH_STATE)
    assert bus.compile_failure_count == 1
    assert any("编译失败" in rec.message for rec in caplog.records)


def test_max_level_cap_synced_across_both_sinks():
    reg = SpecialOverrideRegistry()
    bus = MatchRuleBus(override_registry=reg)
    bus.register_plugin("cap_plugin", lambda _ctx: {"behavior_flags": {"max_level_cap": 0}})
    amr = bus.compile(GLOBAL_MATCH_STATE, extra={"active_plugins": ["cap_plugin"]})
    # 非法/缺失的硬上限被清理为 None，两处消费端一致
    assert amr.behavior_flags.get("max_level_cap") is None
    assert amr.override_patch.combat_bidding_overrides.get("max_level_cap") is None


# ---------------------------------------------------------------------------
# 4. 看门狗动作键名对齐
# ---------------------------------------------------------------------------
def test_row_adjust_and_swap_tiers_both_registered():
    from core.decision.mechanics.bid_scheduler import ActionBidScheduler

    pe = _fresh_engine()
    em = EquipmentManager(policy_engine=pe)
    ledger = BoardLedger(policy_engine=pe, equipment_mgr=em)
    ledger.round_num = 1
    ctx = PerceptionContext(resolution=(1920, 1080), detections=[])

    captured: dict = {}
    orig_init = ActionBidScheduler.__init__

    def spy_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        captured["scheduler"] = self

    with mock.patch.object(ActionBidScheduler, "__init__", spy_init):
        CombatBidRules.evaluate_combat_action_bidding(pe, ledger, ctx)

    names = [entry[2] for entry in captured["scheduler"]._tiers]
    assert "unit_row_adjust" in names
    assert "unit_row_swap" in names


# ---------------------------------------------------------------------------
# 5. 跨局中途重进重置补漏
# ---------------------------------------------------------------------------
def test_lifecycle_reset_calls_equipment_mgr():
    em = EquipmentManager()
    em.set_rule_overrides(undroppable_items=["碎星斩舰刀改件"], locked_equip_roles=["风堇"])
    assert em._rule_undroppable_items
    assert em._rule_locked_equip_roles

    sm = types.SimpleNamespace(equipment_mgr=em, nodes={}, synergy_engine=None)
    ledger = types.SimpleNamespace(round_num=1, equipment_mgr=em)
    runner = types.SimpleNamespace(
        _last_recorded_round=-1,
        _last_partner_key=None,
        state_machine=sm,
        board_ledger=ledger,
        policy_engine=None,
        session_store=None,
    )
    MatchLifecycleCoordinator.reset_runtime_for_new_match(runner)
    assert not em._rule_undroppable_items
    assert not em._rule_locked_equip_roles


# ---------------------------------------------------------------------------
# 6. 单主 C 兜底排除纯辅助/生存
# ---------------------------------------------------------------------------
def test_select_primary_carry_excludes_pure_support_and_survival():
    pe = _fresh_engine()
    cb = {
        "is_carry_role": lambda name: "主c" in (pe.get_character_role_types(name) or ()),
        "role_position": lambda name: pe.get_role_position_type(name),
    }
    # 翡翠(辅助)/帕姆王(辅助)/风堇(辅助+生存) 全为非主 C -> 返回空串（不设主 C）
    assert LineupCommitmentManager.select_primary_carry(("翡翠", "帕姆王"), (), **cb) == ""
    assert LineupCommitmentManager.select_primary_carry(("风堇",), ("风堇",), **cb) == ""
    # 主 C 定位角色仍正常选出
    assert LineupCommitmentManager.select_primary_carry(("阿格莱雅",), ("阿格莱雅",), **cb) == "阿格莱雅"
    # 未注入定位回调时保持向后兼容回退
    assert LineupCommitmentManager.select_primary_carry(("风堇",), ("风堇",)) == "风堇"


# ---------------------------------------------------------------------------
# 7. 空句柄裸点修复
# ---------------------------------------------------------------------------
def test_empty_handle_click_skips_safely():
    exe = ActionExecutor(dry_run=False, require_foreground=True)
    with mock.patch.object(exe, "get_game_hwnd", return_value=None):
        rec = exe.click(100, 100, is_capture_coords=True, cap_w=2560, cap_h=1440)
    assert rec.get("skipped") is True
    assert rec.get("reason") == "window_not_found"


# ---------------------------------------------------------------------------
# 8. 买经验扣费去硬编码
# ---------------------------------------------------------------------------
def test_buy_exp_cost_uses_constant_and_ssot():
    assert _resolve_buy_exp_cost(None) == 4

    class _PE:
        def get_effective_buy_exp_cost(self):
            return 2

    assert _resolve_buy_exp_cost(_PE()) == 2
