# -*- coding: utf-8 -*-
"""
tests/unit/test_season_refactor_and_perf.py - 「货币战争：入画奇航」赛季增量改造、持久化、点击修复与推理加速综合验证套件
"""
from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.dynamic_synergy_engine import DynamicSynergyEngine
from core.infra.action import ActionExecutor, ClickMode
from core.perception.recognizer import LiveGameRecognizer, encode_frame_to_bytes_io
from core.season.manager import get_season_manager
from core.season.recommender import Recommender
from core.settings import GLOBAL_SETTINGS
from core.state_machine.arbiter import build_currency_war_state_machine
from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes import ProtagonistSelectStateNode
from core.state_machine.runner import CurrencyWarGameRunner
from core.state_machine.scorer import MultiModalScorer
from core.state_machine.session_store import MatchSessionStore
from core.state_machine.subtasks.interaction import click_target


class TestSimulatedClickFix(unittest.TestCase):
    """验证模拟点击被无效化 Bug 修复"""

    def test_runner_and_engine_runner_default_dry_run_is_false(self):
        runner = CurrencyWarGameRunner()
        self.assertFalse(runner.dry_run, "CurrencyWarGameRunner 默认应启用真实点击 (dry_run=False)")
        self.assertFalse(runner.executor.dry_run, "Runner 内部 ActionExecutor 默认应启用真实点击")

    def test_click_does_not_prematurely_park_cursor_by_default(self):
        exe = ActionExecutor(dry_run=False, default_mode=ClickMode.PHYSICAL, use_clip_cursor=False)
        with mock.patch.object(ActionExecutor, "_send_inputs", return_value=1), \
             mock.patch.object(ActionExecutor, "check_kill_switch"), \
             mock.patch.object(ActionExecutor, "get_game_hwnd", return_value=12345), \
             mock.patch.object(ActionExecutor, "ensure_foreground_focus", return_value=True), \
             mock.patch.object(ActionExecutor, "park_cursor_safely") as mock_park, \
             mock.patch("time.sleep"):
            exe.click(500, 500)
            mock_park.assert_not_called()

            exe.click(500, 500, park_cursor=True)
            mock_park.assert_called_once()

    def test_click_target_fallback_passes_capture_coords(self):
        called_kwargs = {}

        class _OnlyClickExec:
            def click(self, x, y, **kwargs):
                called_kwargs["pos"] = (x, y)
                called_kwargs.update(kwargs)
                return True

        ctx = PerceptionContext(resolution=(1920, 1080))
        ok = click_target(_OnlyClickExec(), {"center": (640, 360)}, ctx=ctx)
        self.assertTrue(ok)
        self.assertEqual(called_kwargs.get("pos"), (640, 360))
        self.assertTrue(called_kwargs.get("is_capture_coords"))
        self.assertEqual(called_kwargs.get("cap_w"), 1920)
        self.assertEqual(called_kwargs.get("cap_h"), 1080)


class TestSeasonConfigDecoupling(unittest.TestCase):
    """验证外部配置文件 season_rules.yaml 解耦与硬编码清理"""

    def test_season_rules_yaml_loaded_by_manager(self):
        mgr = get_season_manager()
        self.assertIn("开拓银轨", mgr.get_candidate_main_bonds())
        self.assertEqual(mgr.get_hero_root_mapping().get("千冶·刃"), "刃")
        self.assertGreaterEqual(len(mgr.get_same_hero_equiv_groups()), 4)
        self.assertEqual(mgr.get_high_cost_support_roles(), ())

    def test_recommender_dynamic_bond_tiers(self):
        rec = Recommender()
        self.assertGreater(len(rec.bond_tiers), 0)
        self.assertNotEqual(rec.bond_tiers_source, "builtin")


class TestMatchSessionStorePersistence(unittest.TestCase):
    """验证单局全程状态持久化与崩溃恢复"""

    def test_atomic_snapshot_and_event_log_and_restore(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = MatchSessionStore(session_dir=tmpdir)
            store.start_new_match(assigned_partner="三月兔", season_id="season_2")
            store.record_event("env_selected", {"title": "红钻贵族"}, round_num=1)
            store.record_event("strategy_selected", {"title": "利息上调"}, round_num=2)
            store.record_event("protagonist_selected", {"selected": "阿格莱雅"}, round_num=3)

            bl = BoardLedger()
            bl.current_gold = 48
            bl.current_pop = 6
            bl.max_capacity = 7
            bl.round_num = 3
            bl.update_bench_slot(1, "阿格莱雅", star=2, box=[100, 800, 180, 900], center=(140, 850))

            pe = CurrencyWarPolicyEngine()
            pe.main_bond = "开拓银轨"
            pe.secondary_bonds = ["千星商会"]

            store.sync_from_runtime(board_ledger=bl, policy_engine=pe, current_state="combat")

            # 模拟崩溃重启后从磁盘恢复
            store2 = MatchSessionStore(session_dir=tmpdir)
            recoverable = store2.load_recoverable_session()
            self.assertIsNotNone(recoverable)
            self.assertEqual(recoverable["assigned_partner"], "三月兔")
            self.assertIn("红钻贵族", recoverable["investment_environments"])
            self.assertIn("利息上调", recoverable["investment_strategies"])

            bl2 = BoardLedger()
            pe2 = CurrencyWarPolicyEngine()
            self.assertTrue(store2.restore_to_runtime(board_ledger=bl2, policy_engine=pe2))
            self.assertEqual(bl2.current_gold, 48)
            self.assertEqual(bl2.round_num, 3)
            self.assertEqual(pe2.main_bond, "开拓银轨")
            self.assertEqual(pe2.secondary_bonds, ["千星商会"])


class TestNewIndependentStateNodes(unittest.TestCase):
    """验证独立主角光环选择节点 (StateID.PROTAGONIST_SELECT) 已注册，且虚构对话节点已清理"""

    def test_state_machine_registers_protagonist_and_excludes_dialogue(self):
        sm = build_currency_war_state_machine(dry_run=True)
        self.assertFalse(hasattr(StateID, "DIALOGUE"))
        self.assertIn(StateID.PROTAGONIST_SELECT, sm.nodes)
        self.assertIsInstance(sm.get_state(StateID.PROTAGONIST_SELECT), ProtagonistSelectStateNode)


class TestMemoryImageFlowAndStaticSkip(unittest.TestCase):
    """验证去磁盘化纯内存图像流转与静止帧差分跳过"""

    def test_encode_frame_to_bytes_io_in_memory(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        buf = encode_frame_to_bytes_io(frame, ext=".jpg")
        self.assertIsInstance(buf, io.BytesIO)
        self.assertGreater(len(buf.getvalue()), 0)

    def test_static_frame_detection(self):
        rec = LiveGameRecognizer.__new__(LiveGameRecognizer)
        frame = np.full((180, 320, 3), 120, dtype=np.uint8)
        self.assertFalse(rec.is_static_frame(frame))
        self.assertTrue(rec.is_static_frame(frame.copy()))
        changed = frame.copy()
        changed[:, :] = 250
        self.assertFalse(rec.is_static_frame(changed))


class TestFourArchitecturalUpgrades(unittest.TestCase):
    """验证四大高阶架构设计：三域装备矩阵DP、最小状态实时算子、账号练度与速升节奏、米游社攻略导入"""

    def test_synthesis_matrix_and_three_pool_equipment_plan(self):
        from core.decision.equipment_reforge_engine import EquipmentReforgeEngine, SynthesisMatrixCompiler
        from core.decision.equipment_engine import EquipmentManager

        recipes = {
            "Adv_Alpha": ("Basic_1", "Basic_2"),
            "Adv_Beta": ("Basic_2", "Basic_3"),
        }
        compiler = SynthesisMatrixCompiler(recipes)
        self.assertEqual(compiler.lookup_recipe("Basic_1", "Basic_2"), "Adv_Alpha")
        self.assertEqual(compiler.lookup_recipe("Basic_2", "Basic_1"), "Adv_Alpha")
        self.assertEqual(compiler.get_components("Adv_Beta"), ("Basic_2", "Basic_3"))

        eng = EquipmentReforgeEngine(item_recipes=recipes)
        plan = eng.solve_three_pool_equipment_plan(
            bag_items=[
                {"slot_id": 0, "item_name": "Basic_2"},
                {"slot_id": 1, "item_name": "czbs"},
            ],
            field_units=[
                {"slot_id": 0, "role_name": "Role_Carry", "star": 2, "equipped_items": ["Basic_1"]},
                {"slot_id": 1, "role_name": "Role_Temp", "star": 1, "equipped_items": ["Adv_Beta"]},
            ],
            role_preferences={"Role_Carry": ["Adv_Alpha", "Adv_Beta"]},
            role_weights={"Role_Carry": 200.0, "Role_Temp": 20.0},
        )
        self.assertIsNotNone(plan.get("top_action"))
        self.assertEqual(plan["top_action"]["priority"], 1)

        em = EquipmentManager()
        em.apply_character_equipment_overrides({"Role_Carry": ["Adv_Alpha", "Adv_Beta"]})
        self.assertEqual(em._character_preferences.get("Role_Carry"), ["Adv_Alpha", "Adv_Beta"])

    def test_minimal_match_state_and_runtime_modifiers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = MatchSessionStore(session_dir=tmpdir)
            store.start_new_match(assigned_partner="三月兔", season_id="season_2")
            min_st = store.get_minimal_state()
            self.assertEqual(min_st.assigned_partner_id, "三月兔")

            mods = store.compute_runtime_modifiers()
            self.assertEqual(mods.tempo_mode, "auto")
            self.assertEqual(mods.interest_cap, 50)
            self.assertFalse(mods.suppress_reroll_below_target)

    def test_account_profile_and_miyoushe_blueprint_import_hub(self):
        from core.season.lineup_codec import (
            RoleAccountStatus,
            StrategyImportHub,
            UserAccountProfile,
        )
        from core.decision.equipment_engine import EquipmentManager

        profile = UserAccountProfile(
            characters={
                "Role_Transition_Owned": RoleAccountStatus(owned=True, eidolon=2, signature_lightcone=True, investment_score=1.4),
                "Role_Transition_Unowned": RoleAccountStatus(owned=False),
            }
        )
        mult_owned = profile.compute_account_multiplier("Role_Transition_Owned", is_transition_carry=True)
        mult_unowned = profile.compute_account_multiplier("Role_Transition_Unowned", is_transition_carry=True)
        self.assertGreater(mult_owned, 1.5)
        self.assertLessEqual(mult_unowned, 0.4)

        card_payload = {
            "title": "【测试阵容】高费强辅体系",
            "units": [
                {"role_id": "Role_Carry_A", "is_core_carry": True, "target_star": 3, "recommended_items": ["Adv_1", "Adv_2"]},
                {"role_id": "Role_Support_5Cost", "is_core_carry": False, "target_star": 2, "recommended_items": ["Adv_3"]},
            ],
            "target_bond_counts": {"Bond_Alpha": 6, "Bond_Beta": 3},
            "source_share_code": "OFFICIAL_CODE_123",
        }
        bp = StrategyImportHub.from_miyoushe_card(card_payload)
        self.assertEqual(bp.carry, "Role_Carry_A")
        self.assertEqual(len(bp.units), 2)

        pe = CurrencyWarPolicyEngine()
        em = EquipmentManager()
        pe.set_account_profile(profile)
        applied = StrategyImportHub.apply_blueprint(bp, policy_engine=pe, equipment_mgr=em, account_profile=profile)
        self.assertEqual(applied["tempo_tag"], bp.tempo_tag)
        self.assertEqual(em._character_preferences.get("Role_Carry_A"), ["Adv_1", "Adv_2"])

    def test_high_cost_support_explicit_designation_only(self):
        """验证高费辅助仅在用户显式指定时生效，绝不按费用或治疗/守护羁绊自动兜底"""
        import dataclasses
        from core.season.lineup_codec import (
            BlueprintUnitSpec,
            RoleAccountStatus,
            StrategyImportHub,
            TacticalBlueprint,
            UserAccountProfile,
        )
        from core.state_machine.session_store import RuntimePolicyModifiers

        pe = CurrencyWarPolicyEngine()
        pe.set_high_cost_support_roles([])
        rm = RuntimePolicyModifiers(high_cost_support_bonus=45.0, suppress_reroll_below_target=True)
        pe.apply_runtime_modifiers(rm)

        empty_settings = dataclasses.replace(
            GLOBAL_SETTINGS,
            bench=dataclasses.replace(GLOBAL_SETTINGS.bench, high_cost_support_roles=()),
        )
        sand_settings = dataclasses.replace(
            GLOBAL_SETTINGS,
            bench=dataclasses.replace(GLOBAL_SETTINGS.bench, high_cost_support_roles=("砂金",)),
        )

        # 默认未指定任何高费辅助：4费带「治疗」「守护」羁绊的角色均不得自动获得 +45.0 加分
        with mock.patch("core.decision.currency_war_policy.GLOBAL_SETTINGS", empty_settings):
            self.assertFalse(pe.is_designated_high_cost_support("藿藿"))
            self.assertFalse(pe.is_designated_high_cost_support("砂金"))
            self.assertFalse(pe.is_designated_high_cost_support("风堇"))

            base_hh = pe.calculate_role_score("藿藿")
            base_sj = pe.calculate_role_score("砂金")
            base_fj = pe.calculate_role_score("风堇")
            self.assertEqual(pe.evaluate_personalized_role_score("藿藿", stage="late"), base_hh)
            self.assertEqual(pe.evaluate_personalized_role_score("砂金", stage="late"), base_sj)
            self.assertEqual(pe.evaluate_personalized_role_score("风堇", stage="mid"), base_fj)

            # 1. 通过 pe.set_high_cost_support_roles 显式指定「藿藿」
            pe.set_high_cost_support_roles(["藿藿"])
            self.assertTrue(pe.is_designated_high_cost_support("藿藿"))
            self.assertFalse(pe.is_designated_high_cost_support("砂金"))
            self.assertAlmostEqual(
                pe.evaluate_personalized_role_score("藿藿", stage="late"),
                round(base_hh + 45.0, 4),
            )
            self.assertAlmostEqual(
                pe.evaluate_personalized_role_score("砂金", stage="late"),
                base_sj,
            )

        # 2. 通过 GLOBAL_SETTINGS.bench.high_cost_support_roles 显式指定「砂金」并验证账号档案高费辅助判定
        pe.set_high_cost_support_roles([])
        profile = UserAccountProfile(
            characters={
                "砂金": RoleAccountStatus(owned=True, eidolon=1, signature_lightcone=True, investment_score=1.3),
                "藿藿": RoleAccountStatus(owned=True, eidolon=1, signature_lightcone=True, investment_score=1.3),
            }
        )
        pe.set_account_profile(profile)
        with mock.patch("core.decision.currency_war_policy.GLOBAL_SETTINGS", sand_settings):
            self.assertTrue(pe.is_designated_high_cost_support("砂金"))
            self.assertFalse(pe.is_designated_high_cost_support("藿藿"))

            expected_sj_mult = profile.compute_account_multiplier("砂金", is_high_cost_support=True)
            expected_hh_mult = profile.compute_account_multiplier("藿藿", is_high_cost_support=False)
            self.assertAlmostEqual(
                pe.evaluate_personalized_role_score("砂金", stage="late"),
                round((base_sj + 45.0) * expected_sj_mult, 4),
            )
            self.assertAlmostEqual(
                pe.evaluate_personalized_role_score("藿藿", stage="late"),
                round(base_hh * expected_hh_mult, 4),
            )

        # 3. 通过 BlueprintUnitSpec(is_high_cost_support=True) 显式指定
        pe2 = CurrencyWarPolicyEngine()
        pe2.set_high_cost_support_roles([])
        bp = TacticalBlueprint(
            name="S2 显式高费辅助测试",
            carry="阿格莱雅",
            core_bonds=["奇兽花园", "连击"],
            units=[
                BlueprintUnitSpec(role_id="阿格莱雅", cost=5, is_core_carry=True),
                BlueprintUnitSpec(role_id="风堇", cost=4, is_core_carry=False, is_high_cost_support=True),
                BlueprintUnitSpec(role_id="白厄", cost=5, is_core_carry=False, is_high_cost_support=False),
            ],
        )
        with mock.patch("core.decision.currency_war_policy.GLOBAL_SETTINGS", empty_settings):
            summary = StrategyImportHub.apply_blueprint(bp, policy_engine=pe2, account_profile=profile)
            self.assertTrue(pe2.is_designated_high_cost_support("风堇"))
            self.assertFalse(pe2.is_designated_high_cost_support("白厄"))
            self.assertAlmostEqual(
                summary["account_multipliers"]["风堇"],
                profile.compute_account_multiplier("风堇", is_high_cost_support=True),
            )
            self.assertAlmostEqual(
                summary["account_multipliers"]["白厄"],
                profile.compute_account_multiplier("白厄", is_high_cost_support=False),
            )


if __name__ == "__main__":
    unittest.main()
