# -*- coding: utf-8 -*-
"""M1 Features 3-5 tests: AccountProfile, RuntimeModifiers, SpecialOverrideRegistry (14 points), & 巡海游侠 temporary bonds."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.dynamic_synergy_engine import DynamicSynergyEngine
from core.decision.special_overrides import (
    ResolvedSpecialOverrides,
    SpecialOverrideContext,
    SpecialOverrideRegistry,
)
from core.infra.action import ActionExecutor
from core.season.lineup_codec import UserAccountProfile
from core.season.manager import get_season_manager
from core.state_machine.arbiter import build_currency_war_state_machine
from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.nodes.shop_node import DecisionMakeNode
from core.state_machine.nodes.special_multi_select_node import SpecialMultiSelectStateNode
from core.state_machine.nodes.supply_node import SupplyStateNode
from core.state_machine.session_store import MatchSessionStore, RuntimePolicyModifiers


class TestM1DecisionAndOverrides(unittest.TestCase):
    def setUp(self):
        GLOBAL_MATCH_STATE.reset_for_new_match("test_m1_decision_setup")

    def tearDown(self):
        GLOBAL_MATCH_STATE.reset_for_new_match("test_m1_decision_teardown")

    def test_account_profile_autoload_and_template_filtering(self):
        prof = UserAccountProfile.load()
        self.assertEqual(prof.characters, {})
        pe = CurrencyWarPolicyEngine()
        self.assertIsNotNone(pe.account_profile)
        self.assertEqual(pe.account_profile.characters, {})

    def test_runtime_modifiers_honored_across_policy_methods(self):
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "开拓银轨"
        rm = RuntimePolicyModifiers(
            interest_cap=70,
            min_spend_gold_floor=40,
            buy_exp_weight_mult=0.0,
            reroll_cost_effective=0,
            cost_tier_bonus={1: 25.0},
            bond_bonus={"开拓银轨": 40.0},
            tempo_mode="fast_9",
            target_level=9,
            suppress_reroll_below_target=False,
        )
        pe.apply_runtime_modifiers(rm)

        # Interest tier & gold floor
        self.assertEqual(pe.get_interest_tier(70), 7)
        self.assertEqual(pe.get_spend_willingness(35), 0.0)
        self.assertFalse(pe.check_gold_intention(40))
        self.assertGreater(pe.get_spend_willingness(80), 0.0)

        # Free reroll (reroll_cost=0) even at low gold & buy_exp_weight_mult=0 suppresses buy_exp
        bl = BoardLedger()
        bl.current_gold = 3
        bl.current_pop = 4
        bl.max_capacity = 5
        shop_cards = [
            {"class_name": "slot_shop", "name": "未知卡", "center": (400, 800), "box": [350, 750, 450, 850]}
        ]
        plan = pe.plan_shop_decision(
            bench_units=[],
            shop_cards=shop_cards,
            field_units=[],
            current_gold=3,
            current_pop=4,
            max_pop=5,
            board_ledger=bl,
        )
        self.assertEqual(plan["actions"][0]["action_type"], "refresh_shop")
        self.assertEqual(plan["actions"][0]["reroll_cost"], 0)

        # DecisionMakeNode deducts dynamic reroll_cost (0 and 1 instead of hardcoded 2)
        node = DecisionMakeNode(policy_engine=pe, board_ledger=bl)
        ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "name": "未知卡", "center": (400, 800), "box": [350, 750, 450, 850]},
                {"class_name": "btn_refresh", "center": (200, 800), "box": [160, 770, 240, 830]},
            ]
        )
        res_free = node.step(ctx, ActionExecutor(dry_run=True))
        self.assertEqual(res_free.action_type, "shop_refreshed")
        self.assertEqual(bl.current_gold, 3)

        rm_cost1 = RuntimePolicyModifiers(
            min_spend_gold_floor=0,
            reroll_cost_effective=1,
            buy_exp_weight_mult=0.0,
            tempo_mode="roll_5",
            suppress_reroll_below_target=False,
        )
        pe.apply_runtime_modifiers(rm_cost1)
        bl.current_gold = 100
        res_c1 = node.step(ctx, ActionExecutor(dry_run=True))
        self.assertEqual(res_c1.action_type, "shop_refreshed")
        self.assertEqual(bl.current_gold, 99)

    def test_special_override_registry_yaml_and_python_hooks(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ypath = Path(tmpdir) / "special_overrides.yaml"
            ypath.write_text(
                """
schema_version: "1.0"
rules:
  - rule_id: "low_hp_pivot"
    enabled: true
    priority: 10
    when:
      partner_variants: ["feifeihu_1"]
      stages: ["2-"]
      max_hp: 40
    overrides:
      gold_floor_override: 0
      reroll_cost_override: 0
      suppress_reroll_below_target: false
      forbidden_roles: ["阿兰"]
      preferred_roles: ["流萤"]
      role_score_bonuses:
        "流萤": 150.0
  - rule_id: "_ignored_template"
    enabled: true
    overrides:
      gold_floor_override: 999
""",
                encoding="utf-8",
            )
            reg = SpecialOverrideRegistry(config_path=ypath)

            def _partner_hook(c: SpecialOverrideContext):
                return {"role_score_multipliers": {"流萤": 1.5}}

            def _env_hook(c: SpecialOverrideContext):
                return {"supply_priority_keywords": {"星徽": 90.0}}

            def _broken_hook(c: SpecialOverrideContext):
                raise RuntimeError("boom")

            reg.register_partner_hook("feifeihu_1", _partner_hook)
            reg.register_environment_hook("红钻贵族", _env_hook)
            reg.register_partner_hook("*", _broken_hook)

            # Hooks must survive reload()
            reg.reload()

            ctx_match = SpecialOverrideContext(
                partner_name="绯绯狐",
                partner_variant_id="feifeihu_1",
                partner_display_label="绯绯狐1号",
                environments=("红钻贵族",),
                stage="2-3",
                hp=35,
                gold=20,
                level=6,
            )
            resolved = reg.resolve(ctx_match)
            self.assertIsInstance(resolved, ResolvedSpecialOverrides)
            self.assertEqual(resolved.gold_floor_override, 0)
            self.assertEqual(resolved.reroll_cost_override, 0)
            self.assertIn("阿兰", resolved.forbidden_roles)
            self.assertIn("流萤", resolved.preferred_roles)
            self.assertAlmostEqual(resolved.role_score_multipliers.get("流萤"), 1.5)
            self.assertEqual(resolved.supply_priority_keywords.get("星徽"), 90.0)
            self.assertIn("low_hp_pivot", resolved.matched_rule_ids)
            self.assertNotIn("_ignored_template", resolved.matched_rule_ids)

    def test_special_overrides_applied_in_policy_supply_combat_and_multi_select(self):
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "开拓银轨"
        pe.apply_special_overrides(
            {
                "forbidden_roles": ["阿兰"],
                "preferred_roles": ["丹恒"],
                "role_score_bonuses": {"丹恒": 80.0},
                "supply_priority_keywords": {"特殊星徽": 500.0},
                "combat_bidding_overrides": {
                    "disable_field_low_score_sell": True,
                    "disable_shop_open": True,
                    "protected_roles": ["阿兰"],
                    "force_back_roles": ["刃"],
                },
                "special_multi_select_preferences": {
                    "dreamweave_bonus_roles": ["流萤"],
                    "dreamweave_role_weights": {"流萤": 999.0},
                },
            }
        )
        self.assertEqual(pe.calculate_role_score("阿兰"), 0.0)
        self.assertGreater(pe.calculate_role_score("丹恒"), 200.0)

        # Shop ignores forbidden role even if affordable
        shop_plan = pe.plan_shop_decision(
            bench_units=[],
            shop_cards=[
                {"class_name": "slot_shop", "name": "阿兰", "cost": 1, "center": (300, 800), "box": [250, 750, 350, 850]},
                {"class_name": "slot_shop", "name": "丹恒", "cost": 1, "center": (500, 800), "box": [450, 750, 550, 850]},
            ],
            field_units=[],
            current_gold=10,
            current_pop=1,
            max_pop=5,
        )
        bought = [a["role_name"] for a in shop_plan["actions"] if a["action_type"] == "buy"]
        self.assertNotIn("阿兰", bought)
        self.assertIn("丹恒", bought)

        # Supply honors supply_priority_keywords
        sup_node = SupplyStateNode(policy_engine=pe)
        sup_ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_item", "name": "普通散件", "center": (300, 500), "box": [260, 460, 340, 540], "ocr_text": "普通散件"},
                {"class_name": "slot_item", "name": "特殊星徽", "center": (700, 500), "box": [660, 460, 740, 540], "ocr_text": "特殊星徽"},
                {"class_name": "btn_battle", "center": (900, 800), "box": [840, 770, 960, 830], "ocr_text": "确认"},
            ]
        )
        sup_res = sup_node.step(sup_ctx, ActionExecutor(dry_run=True))
        self.assertTrue(sup_res.success)
        self.assertIn("特殊星徽", sup_res.message)

        # Combat bidding honors disable_field_low_score_sell & disable_shop_open & protected_roles
        bl = BoardLedger()
        bl.current_gold = 50
        bl.current_pop = 1
        bl.max_capacity = 5
        bl.update_field_slot(0, "阿兰", box=[400, 300, 480, 380], center=(440, 340), row="前排")
        bidding = pe.evaluate_combat_action_bidding(
            bl,
            PerceptionContext(
                detections=[
                    {"class_name": "num_gold", "center": (100, 900), "box": [70, 880, 130, 920]},
                    {"class_name": "btn_battle", "center": (1600, 900), "box": [1520, 860, 1680, 940], "ocr_text": "出战"},
                ]
            ),
        )
        self.assertEqual(bidding["action_type"], "combat_started")

        # SpecialMultiSelect honors dreamweave_bonus_roles + force_safe_exit
        sms_node = SpecialMultiSelectStateNode(policy_engine=pe, board_ledger=bl)
        dw_ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "center": (300, 400), "box": [220, 320, 380, 480], "ocr_text": "流萤"},
                {"class_name": "slot_shop", "center": (600, 400), "box": [520, 320, 680, 480], "ocr_text": "黄泉"},
                {"class_name": "btn_battle", "center": (900, 750), "box": [840, 720, 960, 780], "ocr_text": "确认"},
            ]
        )
        dw_res = sms_node.step(dw_ctx, ActionExecutor(dry_run=True))
        self.assertEqual(dw_res.action_type, "special_dreamweave_picked")
        self.assertIn("流萤", dw_res.message)

        pe.apply_special_overrides({"special_multi_select_preferences": {"force_safe_exit": True}})
        exit_res = sms_node.step(dw_ctx, ActionExecutor(dry_run=True))
        self.assertEqual(exit_res.action_type, "special_override_exit")

    def test_galaxy_ranger_temporary_bond_full_loop_and_season_interactions(self):
        # 1) SeasonAssetManager.get_bond_special_interactions()
        mgr = get_season_manager()
        interactions = mgr.get_bond_special_interactions()
        for expected_bond in ("巡海游侠", "梦境交织", "开拓银轨", "黑市主理人", "盗火行者", "欢愉", "幻月游戏"):
            self.assertIn(expected_bond, interactions)

        # 2) Full reactive loop: SpecialMultiSelect -> BoardLedger -> Arbiter -> DynamicSynergyEngine -> PolicyEngine & GLOBAL_MATCH_STATE
        bl = BoardLedger()
        bl.update_field_slot(0, "不死途", box=[300, 300, 380, 380], center=(340, 340), row="前排")
        bl.update_field_slot(1, "流萤", box=[500, 300, 580, 380], center=(540, 340), row="前排")
        bl.update_field_slot(2, "阿格莱雅", box=[700, 300, 780, 380], center=(740, 340), row="前排")
        sm = build_currency_war_state_machine(dry_run=True, board_ledger=bl)
        pe = sm.policy_engine
        pe.apply_special_overrides(
            {"special_multi_select_preferences": {"ranger_preferred_roles": ["流萤"]}}
        )
        sms_node = sm.get_state(StateID.SPECIAL_MULTI_SELECT)
        ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "center": (300, 400), "box": [220, 320, 380, 480], "ocr_text": "流萤"},
                {"class_name": "slot_shop", "center": (600, 400), "box": [520, 320, 680, 480], "ocr_text": "阿格莱雅"},
                {"class_name": "slot_shop", "center": (900, 400), "box": [820, 320, 980, 480], "ocr_text": "刃"},
                {"class_name": "btn_battle", "center": (900, 750), "box": [840, 720, 960, 780], "ocr_text": "确认"},
            ]
        )
        res = sms_node.step(ctx, ActionExecutor(dry_run=True))
        self.assertEqual(res.action_type, "special_ranger_picked")
        self.assertIn("流萤", bl.get_temporary_bond_roles("巡海游侠"))

        active = sm.synergy_engine.get_active_synergies()
        ranger_state = active.get("巡海游侠")
        self.assertIsNotNone(ranger_state)
        self.assertEqual(ranger_state.total_effective_count, 2)
        self.assertGreaterEqual(ranger_state.active_tier_level, 2)
        self.assertTrue(GLOBAL_MATCH_STATE.has_synergy("巡海游侠"))

        # Snapshot round-trip & clear()
        snap = bl.to_snapshot_dict()
        self.assertIn("巡海游侠", snap.get("empowered_synergy_roles", {}))
        bl2 = BoardLedger()
        self.assertTrue(bl2.restore_from_snapshot(snap))
        self.assertIn("流萤", bl2.get_temporary_bond_roles("巡海游侠"))
        bl2.clear()
        self.assertEqual(bl2.get_empowered_synergy_roles(), {})

    def test_content_id_and_title_alias_resolution_and_arbiter_live_ctx(self):
        from core.decision.special_overrides import get_special_override_registry

        captured_contexts = []
        reg = get_special_override_registry()

        def _env_hook(ov_ctx: SpecialOverrideContext):
            captured_contexts.append(ov_ctx)
            return {"reroll_cost_override": 1}

        def _strat_hook(ov_ctx: SpecialOverrideContext):
            return {"gold_floor_override": 0}

        reg.register_environment_hook("反击概念股", _env_hook)
        reg.register_strategy_hook("战术义眼", _strat_hook)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                store = MatchSessionStore(session_dir=tmpdir)
                store.start_new_match()
                sm = build_currency_war_state_machine(dry_run=True, session_store=store)
                # Store numeric content_ids in GLOBAL_MATCH_STATE (as shared_helpers does)
                GLOBAL_MATCH_STATE.set_investment_environment("8617")
                GLOBAL_MATCH_STATE.add_investment_strategy("8546")
                GLOBAL_MATCH_STATE.update_hp(25)

                # Default BoardLedger has (current_gold=0, max_capacity=5); live ctx must take precedence (including gold=0)
                ctx_live = PerceptionContext(extra_info={"gold": 65, "max_pop": 8, "hp": 25})
                sm._sync_runtime_modifiers_and_overrides(ctx_live)
                self.assertTrue(captured_contexts)
                last_ctx = captured_contexts[-1]
                self.assertEqual(last_ctx.gold, 65)
                self.assertEqual(last_ctx.level, 8)
                self.assertEqual(last_ctx.hp, 25)
                self.assertIn("8617", last_ctx.environments)
                self.assertIn("反击概念股", last_ctx.environments)
                self.assertIn("8546", last_ctx.strategies)
                self.assertIn("战术义眼", last_ctx.strategies)
                self.assertEqual(sm.policy_engine.get_effective_reroll_cost(), 1)
                self.assertEqual(sm.policy_engine.get_effective_gold_floor(), 0)

                # Live gold=0 must NOT fall back to stale BoardLedger gold
                sm.board_ledger.current_gold = 55
                ctx_zero = PerceptionContext(extra_info={"gold": 0, "max_pop": 7})
                sm._sync_runtime_modifiers_and_overrides(ctx_zero)
                self.assertEqual(captured_contexts[-1].gold, 0)
                self.assertEqual(captured_contexts[-1].level, 7)

                # MatchSessionStore.compute_runtime_modifiers resolves content_id -> title in env_map/strat_map
                from core.state_machine import session_store as ss_mod
                orig_cfg = ss_mod._MODIFIERS_CONFIG_CACHE
                try:
                    ss_mod._MODIFIERS_CONFIG_CACHE = {
                        "environment_modifiers": {
                            "反击概念股": {
                                "interest_cap_delta": 10,
                                "min_spend_gold_floor": None,
                                "buy_exp_weight_mult": 1.0,
                                "reroll_cost_override": None,
                                "cost_tier_bonus": {},
                                "bond_bonus": {"反击": 25.0},
                            }
                        },
                        "strategy_modifiers": {
                            "战术义眼": {
                                "interest_cap_delta": 0,
                                "min_spend_gold_floor": None,
                                "buy_exp_weight_mult": 1.0,
                                "reroll_cost_override": 1,
                                "cost_tier_bonus": {},
                                "bond_bonus": {"能量": 15.0},
                            }
                        },
                    }
                    mods = store.compute_runtime_modifiers(match_state=GLOBAL_MATCH_STATE)
                    self.assertEqual(mods.interest_cap, 60)
                    self.assertEqual(mods.reroll_cost_effective, 1)
                    self.assertEqual(mods.bond_bonus.get("反击"), 25.0)
                    self.assertEqual(mods.bond_bonus.get("能量"), 15.0)
                finally:
                    ss_mod._MODIFIERS_CONFIG_CACHE = orig_cfg
                    store.close()
        finally:
            reg.unregister_environment_hook("反击概念股", _env_hook)
            reg.unregister_strategy_hook("战术义眼", _strat_hook)

    def test_shop_decision_honors_zero_and_low_hp_for_emergency_reroll(self):
        pe = CurrencyWarPolicyEngine()
        pe.apply_runtime_modifiers(
            RuntimePolicyModifiers(
                tempo_mode="fast_9",
                target_level=9,
                suppress_reroll_below_target=True,
                safe_hp_floor=35,
                min_spend_gold_floor=0,
                buy_exp_weight_mult=0.0,
                reroll_cost_effective=2,
            )
        )
        bl = BoardLedger()
        bl.current_gold = 60
        bl.current_pop = 5
        bl.max_capacity = 6
        shop_cards = [
            {"class_name": "slot_shop", "name": "未知卡", "center": (400, 800), "box": [350, 750, 450, 850]}
        ]

        # 1) Explicit player_hp=0 must NOT be coerced to 100
        plan_hp0 = pe.plan_shop_decision(
            bench_units=[],
            shop_cards=shop_cards,
            field_units=[],
            current_gold=60,
            current_pop=5,
            max_pop=6,
            board_ledger=bl,
            player_hp=0,
        )
        self.assertEqual(plan_hp0["actions"][0]["action_type"], "refresh_shop")

        # 2) DecisionMakeNode reads GLOBAL_MATCH_STATE.hp=20 (< safe_hp_floor=35) and executes shop_refreshed
        GLOBAL_MATCH_STATE.update_hp(20)
        node = DecisionMakeNode(policy_engine=pe, board_ledger=bl)
        ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "name": "未知卡", "center": (400, 800), "box": [350, 750, 450, 850]},
                {"class_name": "btn_refresh", "center": (200, 800), "box": [160, 770, 240, 830]},
            ],
            extra_info={"hp": 20},
        )
        res = node.step(ctx, ActionExecutor(dry_run=True))
        self.assertEqual(res.action_type, "shop_refreshed")

    def test_session_store_alias_deduplication_and_safe_hp_floor_zero(self):
        from core.state_machine import session_store as ss_mod

        orig_cfg = ss_mod._MODIFIERS_CONFIG_CACHE
        try:
            ss_mod._MODIFIERS_CONFIG_CACHE = {
                "environment_modifiers": {
                    "反击概念股": {
                        "interest_cap_delta": 10,
                        "min_spend_gold_floor": None,
                        "buy_exp_weight_mult": 1.0,
                        "reroll_cost_override": None,
                        "cost_tier_bonus": {4: 5.0},
                        "bond_bonus": {"反击": 25.0},
                    }
                },
                "strategy_modifiers": {
                    "战术义眼": {
                        "interest_cap_delta": 5,
                        "min_spend_gold_floor": None,
                        "buy_exp_weight_mult": 2.0,
                        "reroll_cost_override": 1,
                        "cost_tier_bonus": {5: 8.0},
                        "bond_bonus": {"能量": 15.0},
                    }
                },
            }

            with tempfile.TemporaryDirectory() as tmpdir:
                # Case 1: ID-only in GLOBAL_MATCH_STATE
                GLOBAL_MATCH_STATE.reset_for_new_match("alias_case1")
                GLOBAL_MATCH_STATE.set_investment_environment("8617")
                GLOBAL_MATCH_STATE.add_investment_strategy("8546")
                store1 = MatchSessionStore(session_dir=Path(tmpdir) / "s1")
                store1.start_new_match()
                mods_id_only = store1.compute_runtime_modifiers(match_state=GLOBAL_MATCH_STATE)
                self.assertEqual(mods_id_only.interest_cap, 65)
                self.assertAlmostEqual(mods_id_only.buy_exp_weight_mult, 2.0)
                self.assertEqual(mods_id_only.bond_bonus, {"反击": 25.0, "能量": 15.0})
                self.assertEqual(mods_id_only.cost_tier_bonus, {4: 5.0, 5: 8.0})

                # Case 2: record_event(title) + GLOBAL_MATCH_STATE(ID) before & after sync_from_match_state
                store2 = MatchSessionStore(session_dir=Path(tmpdir) / "s2")
                store2.start_new_match()
                store2.record_event("env_selected", {"title": "反击概念股"})
                store2.record_event("strategy_selected", {"title": "战术义眼"})
                mods_before_sync = store2.compute_runtime_modifiers(match_state=GLOBAL_MATCH_STATE)
                self.assertEqual(mods_before_sync, mods_id_only)

                store2.sync_from_match_state(GLOBAL_MATCH_STATE)
                st2 = store2.get_state()
                self.assertEqual(st2["investment_environments"], ["反击概念股"])
                self.assertEqual(st2["investment_strategies"], ["战术义眼"])
                mods_after_sync = store2.compute_runtime_modifiers(match_state=GLOBAL_MATCH_STATE)
                self.assertEqual(mods_after_sync, mods_id_only)

                # Case 3: GLOBAL_MATCH_STATE.investment_strategies contains both ID and title
                GLOBAL_MATCH_STATE.add_investment_strategy("战术义眼")
                store3 = MatchSessionStore(session_dir=Path(tmpdir) / "s3")
                store3.start_new_match()
                mods_both_in_gms = store3.compute_runtime_modifiers(match_state=GLOBAL_MATCH_STATE)
                self.assertEqual(mods_both_in_gms, mods_id_only)
        finally:
            ss_mod._MODIFIERS_CONFIG_CACHE = orig_cfg

        # safe_hp_floor=0 must NOT be coerced to 35 in CurrencyWarPolicyEngine
        pe = CurrencyWarPolicyEngine()
        pe.apply_runtime_modifiers(
            RuntimePolicyModifiers(
                tempo_mode="fast_9",
                target_level=9,
                suppress_reroll_below_target=True,
                safe_hp_floor=0,
                min_spend_gold_floor=0,
                buy_exp_weight_mult=0.0,
                reroll_cost_effective=2,
            )
        )
        bl = BoardLedger()
        bl.current_gold = 60
        bl.current_pop = 5
        bl.max_capacity = 6
        shop_cards = [
            {"class_name": "slot_shop", "name": "未知卡", "center": (400, 800), "box": [350, 750, 450, 850]}
        ]
        # player_hp=1 > safe_hp_floor=0 -> reroll remains suppressed (shop_close); if coerced to 35 it would refresh_shop
        plan_hp1 = pe.plan_shop_decision(
            bench_units=[],
            shop_cards=shop_cards,
            field_units=[],
            current_gold=60,
            current_pop=5,
            max_pop=6,
            board_ledger=bl,
            player_hp=1,
        )
        self.assertEqual(plan_hp1["actions"][0]["action_type"], "shop_close")
        # player_hp=0 <= safe_hp_floor=0 -> emergency reroll allowed
        plan_hp0 = pe.plan_shop_decision(
            bench_units=[],
            shop_cards=shop_cards,
            field_units=[],
            current_gold=60,
            current_pop=5,
            max_pop=6,
            board_ledger=bl,
            player_hp=0,
        )
        self.assertEqual(plan_hp0["actions"][0]["action_type"], "refresh_shop")


if __name__ == "__main__":
    unittest.main()
