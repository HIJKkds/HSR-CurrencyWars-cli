# -*- coding: utf-8 -*-
"""Stage 2 P1 决策一致性与业务公约彻底收口回归测试。"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.rules.combat_bid_rules import CombatBidRules
from core.decision.rules.shop_rules import ShopRules
from core.decision.rules.synergy_and_role_rules import (
    SynergyAndRoleRules,
    is_special_protected_unit,
)
from core.settings import GLOBAL_SETTINGS
from core.state_machine.nodes.protagonist_node import (
    ProtagonistSelectStateNode,
    _is_special_protagonist_excluded,
)


def test_aha_special_entity_flag_not_trusted_and_protagonist_no_det_passthrough() -> None:
    # 1. is_special_protected_unit 不再直接信任 is_special_entity=True
    assert is_special_protected_unit({"role_name": "星神★阿哈", "is_special_entity": True}) is False
    assert is_special_protected_unit({"role_name": "流萤", "is_special_entity": True}) is False
    with patch(
        "core.decision.rules.synergy_and_role_rules.get_trait_registry"
    ) as mock_reg:
        mock_reg.return_value.is_protected_from_sell.return_value = True
        assert is_special_protected_unit({"role_name": "受保护实体"}) is True
        mock_reg.return_value.is_protected_from_sell.assert_called_once_with("受保护实体")

    # 2. protagonist_node 不再透传 det.get('is_special')
    assert _is_special_protagonist_excluded("流萤", {"is_special": True}) is False
    with patch(
        "core.state_machine.nodes.protagonist_node.get_trait_registry"
    ) as mock_pt_reg:
        mock_pt_reg.return_value.is_special_entity.return_value = True
        assert _is_special_protagonist_excluded("特殊实体", {"is_special": False}) is True
        mock_pt_reg.return_value.is_special_entity.assert_called_once_with("特殊实体")


def test_client_override_bonds_deterministic_and_trap_filtered() -> None:
    pe = CurrencyWarPolicyEngine()
    pe.client_override_bonds = {"陷阱羁绊", "量子", "开拓银轨"}
    with patch.object(
        SynergyAndRoleRules,
        "is_trap_bond",
        side_effect=lambda _e, b: b == "陷阱羁绊",
    ):
        mb = pe.derive_main_bond([], [])
    # 排序后在 ['开拓银轨', '量子'] 中确定性选取字典序首项
    assert mb == sorted(["开拓银轨", "量子"])[0]


def test_derive_main_bond_fixes_transition_deadzone_and_passes_emblem_counts() -> None:
    pe = CurrencyWarPolicyEngine()
    pe.main_bond = "开拓银轨"
    pe._active_synergies = {
        "量子": SimpleNamespace(emblem_holders=["佩拉"], wildcard_count=1),
    }
    captured: dict = {}

    class _MockScorer:
        has_guides = True

        def suggest_dual_bonds(
            self,
            *,
            board_roles,
            bench_roles,
            stage_plane,
            environment,
            strategies,
            items,
            offensive_bonds,
            overlapping_support_fn,
            emblem_counts=None,
        ):
            captured["emblem_counts"] = dict(emblem_counts or {})
            return {"main_bond": "量子", "confidence": 0.9}

    pe.lineup_model_scorer = _MockScorer()
    # 构造 1.25 < board_max < 2.0 场景：无环境/策略信号，已锁开拓银轨，但新羁绊与旧羁绊竞争
    with patch(
        "core.decision.lineup_model_scorer.collect_live_match_context",
        return_value={"stage_plane": 1, "environment": "", "strategies": (), "items": ()},
    ), patch.object(
        SynergyAndRoleRules,
        "get_offensive_bonds",
        return_value=["开拓银轨", "量子"],
    ):
        # 场上 1 个开拓银轨(1.0) + 备战 1 个开拓银轨(0.5) -> board_max = 1.5 (原死区)
        # 量子靠星徽/通配计数和模型介入应不再落入死区
        pe.derive_main_bond(
            [{"role_name": "三月七"}],
            [{"role_name": "丹恒"}],
        )
    assert captured.get("emblem_counts", {}).get("量子") == 2

    # 验证当棋盘上某主攻羁绊正好 1.5 分(1.25 < 1.5 < 2.0) 时，模型建议的不同主羁绊可以加分介入
    pe2 = CurrencyWarPolicyEngine()
    pe2.main_bond = "开拓银轨"
    pe2.lineup_model_scorer = _MockScorer()
    pe2._char_bonds = {"A": ["开拓银轨"], "B": ["开拓银轨"], "C": ["量子"], "D": ["量子"]}
    pe2._char_base_scores = {"A": 60.0, "B": 60.0, "C": 60.0, "D": 60.0}
    pe2._alias_map = {"a": "A", "b": "B", "c": "C", "d": "D"}
    pe2._norm_char_map = {"a": "A", "b": "B", "c": "C", "d": "D"}
    pe2._known_char_cache.update({"A": True, "B": True, "C": True, "D": True})
    with patch(
        "core.decision.lineup_model_scorer.collect_live_match_context",
        return_value={"stage_plane": 1, "environment": "", "strategies": (), "items": ()},
    ), patch.object(
        SynergyAndRoleRules,
        "get_offensive_bonds",
        return_value=["开拓银轨", "量子"],
    ):
        # 开拓银轨: 场上1(1.0)+备战1(0.5)=1.5; 量子: 场上1(1.0)+备战1(0.5)=1.5 -> 模型建议量子 +0.45 胜出
        chosen = pe2.derive_main_bond(
            [{"role_name": "A"}, {"role_name": "C"}],
            [{"role_name": "B"}, {"role_name": "D"}],
        )
    assert chosen == "量子"


def test_account_multiplier_does_not_crush_explicit_preferred_or_wishlist() -> None:
    pe = CurrencyWarPolicyEngine()
    pe._char_base_scores["流萤"] = 60.0
    pe._char_bonds["流萤"] = ["击破"]
    pe.special_overrides = SimpleNamespace(
        preferred_roles={"流萤"},
        forbidden_roles=set(),
        role_score_multipliers={},
        role_score_bonuses={},
        combat_bidding_overrides={},
    )
    pe.account_profile = SimpleNamespace(
        compute_account_multiplier=lambda *_args, **_kwargs: 0.35
    )
    score = pe.evaluate_personalized_role_score("流萤")
    # 60 * 0.35 = 21 + 200 = 221 >> 100 买卡门槛
    assert score >= 200.0

    pe.client_override_characters = {"流萤"}
    score_wish = pe.evaluate_personalized_role_score("流萤")
    assert score_wish >= 1200.0


def test_bond_biases_take_max_instead_of_unbounded_sum() -> None:
    pe = CurrencyWarPolicyEngine()
    pe.account_profile = None
    pe.main_bond = ""
    pe._char_base_scores["多羁绊卡"] = 50.0
    pe._char_bonds["多羁绊卡"] = ["羁绊A", "羁绊B"]
    pe._resolve_cache["多羁绊卡"] = "多羁绊卡"
    pe.special_overrides = SimpleNamespace(
        preferred_roles=set(),
        forbidden_roles=set(),
        role_score_multipliers={},
        role_score_bonuses={},
        combat_bidding_overrides={"bond_biases": {"羁绊A": 30.0, "羁绊B": 40.0}},
    )
    s = pe.calculate_role_score("多羁绊卡")
    # 仅叠加 max(30.0, 40.0) = 40.0，而非 30+40=70
    assert s == 90.0


def test_eviction_candidate_tiers_main_over_support_over_none() -> None:
    pe = CurrencyWarPolicyEngine()
    pe.account_profile = None
    pe.main_bond = "主攻A"
    pe.support_bonds = ["辅助B"]
    pe.support_bond = "辅助B"
    pe._char_bonds = {"主卡": ["主攻A"], "辅卡": ["辅助B"], "杂卡": ["其他"]}
    pe._char_base_scores = {"主卡": 40.0, "辅卡": 90.0, "杂卡": 95.0}
    pe._resolve_cache.update({"主卡": "主卡", "辅卡": "辅卡", "杂卡": "杂卡"})
    pe._known_char_cache.update({"主卡": True, "辅卡": True, "杂卡": True})
    pe.get_protected_support_names = lambda *_a, **_kw: set()

    bench = [
        BenchSlotState(slot_id=1, role_name="主卡", is_occupied=True, center=(200, 800)),
        BenchSlotState(slot_id=2, role_name="辅卡", is_occupied=True, center=(300, 800)),
        BenchSlotState(slot_id=3, role_name="杂卡", is_occupied=True, center=(400, 800)),
    ]
    # 无羁绊杂卡应最先被淘汰，其次辅助卡，最后主羁绊卡
    ev1 = CombatBidRules.get_eviction_candidate(pe, bench, field_slots=[])
    assert ev1 is not None and ev1.role_name == "杂卡"
    ev2 = CombatBidRules.get_eviction_candidate(pe, bench[:2], field_slots=[])
    assert ev2 is not None and ev2.role_name == "辅卡"


def test_eval_t42_respects_guide_back_prior_and_protects_pure_front() -> None:
    pe = CurrencyWarPolicyEngine()
    pe.account_profile = None
    pe.main_bond = "开拓银轨"
    pe._char_positions = {"通用角色": "前后排", "纯前排": "前排"}
    pe._char_base_scores = {"通用角色": 120.0, "纯前排": 60.0}
    pe._char_bonds = {"通用角色": ["开拓银轨"], "纯前排": ["其他"]}
    pe._resolve_cache.update({"通用角色": "通用角色", "纯前排": "纯前排"})
    pe._known_char_cache.update({"通用角色": True, "纯前排": True})

    # 场景 1: 攻略先验推荐通用角色站后排，且前排有空位 -> _eval_t42 不得将其拖回前排
    mock_scorer = MagicMock()
    mock_scorer.is_available = False
    mock_scorer.has_guides = True
    mock_scorer.get_guide_row_preference.return_value = "后排"
    pe.lineup_model_scorer = mock_scorer

    pe._char_positions["前排坦克"] = "前排"
    pe._char_base_scores["前排坦克"] = 100.0
    pe._char_bonds["前排坦克"] = ["开拓银轨"]
    pe._resolve_cache["前排坦克"] = "前排坦克"
    pe._known_char_cache["前排坦克"] = True
    ledger = BoardLedger(policy_engine=pe)
    ledger.current_pop = 2
    ledger.max_capacity = 3
    ledger.field_slots = [
        FieldSlotState(slot_id=1, row="前排", center=(300, 300), role_name="前排坦克", is_occupied=True),
        FieldSlotState(slot_id=2, row="前排", center=(400, 300), role_name="", is_occupied=False),
        FieldSlotState(slot_id=3, row="后排", center=(300, 500), role_name="通用角色", is_occupied=True),
    ]
    bid1 = CombatBidRules.evaluate_combat_action_bidding(pe, ledger, None)
    assert bid1.get("action_type") != "unit_row_adjust"

    # 场景 2: 前排为纯前排非主羁绊，后排为主羁绊通用位（攻略推前排） -> 禁止把纯前排误换到后排
    mock_scorer.get_guide_row_preference.return_value = "前排"
    ledger2 = BoardLedger(policy_engine=pe)
    ledger2.current_pop = 2
    ledger2.max_capacity = 2
    ledger2.field_slots = [
        FieldSlotState(slot_id=1, row="前排", center=(300, 300), role_name="纯前排", is_occupied=True),
        FieldSlotState(slot_id=2, row="后排", center=(300, 500), role_name="通用角色", is_occupied=True),
    ]
    bid2 = CombatBidRules.evaluate_combat_action_bidding(pe, ledger2, None)
    assert bid2.get("action_type") != "unit_row_swap"


def test_shop_rules_multi_support_field_full_cur_p_and_three_star_anti_deadlock() -> None:
    pe = CurrencyWarPolicyEngine()
    pe.account_profile = None
    pe.main_bond = "主攻X"
    pe.support_bonds = ["辅助1", "辅助2"]
    pe.support_bond = "辅助1"
    pe.get_active_support_bonds = lambda: ("辅助1", "辅助2")
    pe.lineup_model_scorer = None
    pe.derive_main_bond = lambda *_a, **_kw: pe.main_bond
    pe._char_bonds["双辅卡"] = ["辅助2"]
    pe._char_base_scores["双辅卡"] = 110.0
    pe._char_costs["双辅卡"] = 1
    pe._resolve_cache["双辅卡"] = "双辅卡"
    pe._known_char_cache["双辅卡"] = True

    # 1. 消费全量 get_active_support_bonds()：命中辅助2也能触发搭配辅助羁绊理由
    res_sup = ShopRules.plan_shop_decision(
        pe,
        bench_units=[],
        gold=10,
        shop_cards=[{"role_name": "双辅卡", "cost": 1, "center": (400, 900), "box": [350, 850, 450, 950]}],
        field_units=[{"role_name": "主攻角"}],
        max_pop=4,
        current_pop=1,
        round_num=3,
    )
    assert res_sup["actions"][0]["action_type"] == "buy"
    assert "辅助2" in res_sup["actions"][0]["reason"]

    # 2. field_full 使用有效人口 cur_p >= max_p（2人但 cur_p=1 < max_p=2 -> 不视为 field_full）
    pe.runtime_modifiers = SimpleNamespace(
        suppress_reroll_below_target=False,
        target_level=9,
        safe_hp_floor=35,
        tempo_mode="auto",
        buy_exp_weight_mult=1.5,
        cost_tier_bonus={},
        bond_bonus={},
        high_cost_support_bonus=0.0,
    )
    res_pop = ShopRules._evaluate_shop_refresh_or_exp(
        pe,
        effective_gold=10,
        max_p=2,
        cur_p=1,
        player_hp=80,
        occupied_field_units=[{"role_name": "A"}, {"role_name": "B"}],
        deployable_bench_std_names=set(),
        eff_tempo="auto",
        settings=GLOBAL_SETTINGS,
    )
    # cur_p=1 < max_p=2 且无 bench_waiting，因此 0 费刷新之外默认不触发 field_full 买经验
    assert res_pop["actions"][0]["action_type"] != "buy_exp"

    # 3. 三星防卡死：场上已 3★ 拦截不再买；备战席 3 张 1★ 待合不误拦
    pe.runtime_modifiers = None
    pe._char_base_scores["流萤"] = 150.0
    pe._char_costs["流萤"] = 1
    pe._resolve_cache["流萤"] = "流萤"
    pe._known_char_cache["流萤"] = True
    res_3star = ShopRules.plan_shop_decision(
        pe,
        bench_units=[],
        gold=10,
        shop_cards=[{"role_name": "流萤", "cost": 1, "center": (400, 900), "box": [350, 850, 450, 950]}],
        field_units=[{"role_name": "流萤", "star": 3}],
        max_pop=4,
        current_pop=1,
        round_num=3,
    )
    assert res_3star["buy_indices"] == []

    res_3x1 = ShopRules.plan_shop_decision(
        pe,
        bench_units=[
            {"role_name": "流萤", "star": 1},
            {"role_name": "流萤", "star": 1},
            {"role_name": "流萤", "star": 1},
        ],
        gold=10,
        shop_cards=[{"role_name": "流萤", "cost": 1, "center": (400, 900), "box": [350, 850, 450, 950]}],
        field_units=[{"role_name": "流萤", "star": 1}],
        max_pop=4,
        current_pop=1,
        round_num=3,
    )
    assert res_3x1["buy_indices"] == [0]


def test_ssot_onnx_bounds_and_protagonist_unified_scoring() -> None:
    pe = CurrencyWarPolicyEngine()
    if pe.lineup_model_scorer is not None:
        assert pe.lineup_model_scorer.max_pos_bonus == float(GLOBAL_SETTINGS.bench.lineup_model_max_bonus)
        assert pe.lineup_model_scorer.max_neg_penalty == float(GLOBAL_SETTINGS.bench.lineup_model_max_penalty)

    with patch("core.decision.lineup_model_scorer.LineupModelScorer") as mock_lms:
        mock_lms.return_value.is_available = True
        assert pe.enable_lineup_model() is True
        _, kw = mock_lms.call_args
        assert kw["max_pos_bonus"] == float(GLOBAL_SETTINGS.bench.lineup_model_max_bonus)
        assert kw["max_neg_penalty"] == float(GLOBAL_SETTINGS.bench.lineup_model_max_penalty)

    pe.account_profile = SimpleNamespace(compute_account_multiplier=lambda *_a, **_kw: 0.5)
    pe._char_base_scores["测试角"] = 100.0
    pe._char_bonds["测试角"] = []
    pe._resolve_cache["测试角"] = "测试角"
    node = ProtagonistSelectStateNode(policy_engine=pe)
    assert node._score_role("测试角") == pe._score_role_effective("测试角")
