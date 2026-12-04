# -*- coding: utf-8 -*-
"""Smoke, calibration, and adversarial mechanics regression suite for cw_sim (unittest + pytest)."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


class CwSimRegressionTests(unittest.TestCase):
    def test_load_and_run_episode_and_pool_conservation(self):
        from cw_sim.agents import HeuristicSelfPlayAgent
        from cw_sim.data_loader import load_sim_data
        from cw_sim.environment import SimConfig, SimEnvironment

        bundle = load_sim_data()
        self.assertGreaterEqual(len(bundle.characters), 50)
        self.assertGreaterEqual(len(bundle.bond_tiers), 20)
        for seed in (42, 43, 44):
            env = SimEnvironment(bundle, SimConfig(difficulty="standard", seed=seed))
            agent = HeuristicSelfPlayAgent()
            rounds = 0
            while not env.done and rounds < 40:
                env.step_round(agent)
                rounds += 1
            self.assertTrue(env.done and rounds > 0)
            self.assertEqual(env.pool_accounting()["delta"], 0)

    def test_combat_and_guide_prior_and_cli(self):
        from cw_sim.combat_model import CombatModel
        from cw_sim.data_loader import load_sim_data
        from cw_sim.guide_prior import build_guide_structure_prior

        bundle = load_sim_data()
        self.assertIsNotNone(CombatModel(bundle))
        self.assertTrue(callable(build_guide_structure_prior))
        res = subprocess.run(
            [sys.executable, "-m", "cw_sim.cli", "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res.returncode, 0)

    def test_scapegoat_returns_pool_copies_items_and_gold(self):
        from cw_sim.data_loader import load_sim_data
        from cw_sim.environment import SimConfig, StandaloneCurrencyWarEnv
        from cw_sim.schemas import CombatReport

        bundle = load_sim_data()
        env = StandaloneCurrencyWarEnv(SimConfig(difficulty="A8_20", seed=7), bundle=bundle)
        spec = next(iter(bundle.characters.values()))
        env.pool.consume_copy(spec.name, 3)
        victim = env._make_unit(spec, zone="front", slot_idx=0)
        victim.star = 2
        victim.equipped_items = ["折叠小刀"]
        env.field_units.append(victim)
        env.modifiers.selected_halos.append(("替罪羊", spec.name))

        class _NoopAgent:
            def act_prep(self, *a, **kw):
                return []
            def choose_modal_card(self, kind, options, e):
                return options[0]

        orig_resolve = env.combat_model.resolve_battle
        def _forced_loss(**kwargs):
            rep = orig_resolve(**kwargs)
            return CombatReport(
                won=False, hp_loss=10, win_prob=0.0, team_dps=rep.team_dps, team_ehp=rep.team_ehp,
                team_power=rep.team_power, enemy_power=rep.enemy_power, clear_time_ratio=2.0,
                active_bonds=rep.active_bonds, breakdown=rep.breakdown,
            )

        env.combat_model.resolve_battle = _forced_loss  # type: ignore[method-assign]
        gold_before = env.total_gold_earned
        env.step_round(_NoopAgent())
        self.assertEqual(env.pool_accounting()["delta"], 0)
        self.assertIn("折叠小刀", env.bag_items)
        self.assertGreater(env.total_gold_earned, gold_before)

    def test_crystal_drop_beyond_pool_does_not_fabricate_copies(self):
        from cw_sim.data_loader import load_sim_data
        from cw_sim.environment import SimConfig, StandaloneCurrencyWarEnv
        from cw_sim.schemas import SimMineralOrb

        bundle = load_sim_data()
        env = StandaloneCurrencyWarEnv(
            SimConfig(difficulty="standard", seed=9, realism="ideal", realism_overrides={"mineral_miss_prob": 1.0}),
            bundle=bundle,
        )
        spec = next(iter(bundle.characters.values()))
        env.pool.consume_copy(spec.name, env.pool.copies_left(spec.name))
        self.assertEqual(env.pool.copies_left(spec.name), 0)
        env.open_mineral_orbs([SimMineralOrb(kind="hero", value=spec.name, drawn_from_pool=False)])
        self.assertEqual(env.pool.copies_left(spec.name), 0)

    def test_effect_parser_affix_fallback_and_modal_mult_stacking(self):
        from cw_sim.effect_parser import parse_affix_effect, parse_modal_effect

        unknown_affix = parse_affix_effect({"name": "未知测试词缀", "description": "某种未知负面效果"})
        self.assertNotIn("generic_buff", unknown_affix)
        self.assertGreater(unknown_affix.get("enemy_hp_mult", 1.0), 1.0)

        modal = parse_modal_effect("测试", "获得2个【财富宝钻】，并提高全队伤害")
        self.assertGreater(modal["team_dps_mult"], 1.06)

    def test_primary_carry_selection_is_unified_across_eval_and_affix(self):
        from cw_sim.combat_model import DualAxisCombatModel
        from cw_sim.data_loader import load_sim_data
        from cw_sim.schemas import SimActiveModifiers, SimUnit

        bundle = load_sim_data()
        cm = DualAxisCombatModel(bundle)
        carries = [s for s in bundle.characters.values() if "主c" in s.role_types or "输出" in s.role_types]
        c1, c2 = carries[0], carries[1]
        u_halo = SimUnit(uid=1, role_name=c1.name, cost=c1.cost, star=2, bonds=c1.bonds, role_types=c1.role_types, zone="front")
        u_star = SimUnit(uid=2, role_name=c2.name, cost=c2.cost, star=3, bonds=c2.bonds, role_types=c2.role_types, zone="back")
        mods = SimActiveModifiers(selected_halos=[("光环", c1.name)], active_affixes=["霸占舞台"])
        _, _, _, _, _, notes = cm.evaluate_affix_negative_penalties(
            field_units=[u_halo, u_star], active_bonds={}, modifiers=mods, plane=3, node_type="combat",
        )
        self.assertNotIn("霸占舞台:光环未给主C", notes)

    def test_calibrator_sim_obs_uses_deployed_field_units_for_pop(self):
        from cw_sim.calibrator import summarize_sim_traces

        trace = SimpleNamespace(
            plane=1, hp_after=95, hp_before=100, gold_end=10, level=6,
            field_units=[{"role": "A"}, {"role": "B"}, {"role": "C"}],
            active_bonds={"连击": 2}, combat=None,
        )
        summary = SimpleNamespace(traces=[trace], rank_grade="SSS", final_hp=95)
        report = summarize_sim_traces([summary])
        self.assertEqual(report["pop"]["mean"], 3.0)
        self.assertEqual(report["pop_cap"]["mean"], 6.0)


if __name__ == "__main__":
    unittest.main()
