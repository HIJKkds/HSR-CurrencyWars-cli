# -*- coding: utf-8 -*-
"""Comprehensive verification suite for S2 Currency Wars calibration & RL-ready mechanics."""
from __future__ import annotations

import random
import unittest

from cw_sim.agents import HeuristicSelfPlayAgent
from cw_sim.combat.engine import initial_enemy_difficulty_for_rank, resolve_combat_battle
from cw_sim.data_loader import load_sim_data
from cw_sim.effect_parser import parse_adventure_effect, parse_modal_effect
from cw_sim.environment import SimConfig, SimEnvironment, StandaloneCurrencyWarEnv


class TestS2MechanicsCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_sim_data()

    def test_stage_flow_and_economy_hard_fixes(self) -> None:
        by_id = {st["stage_id"]: st for st in self.bundle.stage_flow}
        self.assertEqual(by_id["1-8"]["node_type"], "reward")
        self.assertEqual(by_id["2-2"]["node_type"], "combat")
        self.assertIn("strategy_select", by_id["2-2"]["triggers_modal"])
        self.assertEqual(by_id["2-3"]["node_type"], "supply")
        self.assertEqual(by_id["2-3"]["triggers_modal"], ["supply"])
        self.assertEqual(by_id["2-6"]["node_type"], "reward")
        self.assertNotIn("tea_break", by_id["2-6"]["triggers_modal"])
        self.assertEqual(by_id["3-2"]["node_type"], "combat")
        self.assertIn("strategy_select", by_id["3-2"]["triggers_modal"])
        self.assertIn("protagonist_halo", by_id["3-4"]["triggers_modal"])
        self.assertEqual(by_id["3-6"]["node_type"], "reward")
        self.assertNotIn("tea_break", by_id["3-6"]["triggers_modal"])

        exp_tbl = self.bundle.economy["exp_to_next_level"]
        self.assertEqual(exp_tbl["8"], 72)
        self.assertEqual(exp_tbl["9"], 84)
        self.assertEqual(self.bundle.economy["boss_clear_exp_bonus"], 10)
        # 4-star sell refund strictly for 1-cost and 2-cost only
        self.assertIn("4", self.bundle.economy["sell_refund_table"]["1"])
        self.assertIn("4", self.bundle.economy["sell_refund_table"]["2"])
        self.assertNotIn("4", self.bundle.economy["sell_refund_table"]["3"])
        self.assertNotIn("4", self.bundle.economy["sell_refund_table"]["5"])

    def test_tiered_card_pool_and_non_shop_roles(self) -> None:
        env = StandaloneCurrencyWarEnv(SimConfig(difficulty="standard", seed=101), bundle=self.bundle)
        self.assertEqual(env.pool.copies_by_cost[1], 30)
        self.assertEqual(env.pool.copies_by_cost[2], 25)
        self.assertEqual(env.pool.copies_by_cost[3], 18)
        self.assertEqual(env.pool.copies_by_cost[4], 10)
        self.assertEqual(env.pool.copies_by_cost[5], 9)
        rng = random.Random(7)
        for lv in (5, 7, 9, 10):
            for _ in range(30):
                slots = env.pool.roll_shop(lv, rng)
                for s in slots:
                    self.assertNotIn(s.role_name, ("帕姆王", "丹恒·腾荒"))
                env.pool.return_unpurchased_shop(slots)
        self.assertEqual(env.pool_accounting()["delta"], 0)

    def test_zero_approx_fallbacks_across_all_modals_and_48_partners(self) -> None:
        for kind, cards in (
            ("env", self.bundle.env_cards),
            ("strategy", self.bundle.strategy_cards),
            ("halo", self.bundle.halo_cards),
        ):
            for c in cards:
                title = str(c.get("title") or c.get("name") or "")
                desc = str(c.get("description") or c.get("desc") or c.get("effect") or "")
                eff = parse_modal_effect(title, desc, kind=kind)
                self.assertFalse(eff.get("approx", False), f"{kind} '{title}' fell back to approx")
        self.assertGreaterEqual(len(self.bundle.partner_rules), 48)
        for label in self.bundle.partner_rules:
            peff = parse_adventure_effect(label)
            self.assertIn("partner_flags", peff, f"partner '{label}' missing partner_flags")

    def test_overclock_gambit_disables_interest_and_boss_gives_10_exp(self) -> None:
        env_oc = StandaloneCurrencyWarEnv(SimConfig(difficulty="standard", seed=5, game_mode="overclock"), bundle=self.bundle)
        env_oc.gold = 50
        self.assertEqual(env_oc.compute_interest(), 0)

        env_std = StandaloneCurrencyWarEnv(SimConfig(difficulty="standard", seed=5, game_mode="standard"), bundle=self.bundle)
        env_std.gold = 50
        self.assertEqual(env_std.compute_interest(), 5)
        # 富翁的梦泡 raises interest cap to 8
        env_std.gold = 80
        env_std.apply_protagonist_halo("富翁的梦泡", "", "")
        self.assertEqual(env_std.compute_interest(), 8)

    def test_protagonist_halos_runtime_mechanics(self) -> None:
        env = StandaloneCurrencyWarEnv(SimConfig(difficulty="standard", seed=12), bundle=self.bundle)
        # Deploy 2 units
        specs = [sp for sp in self.bundle.characters.values() if sp.cost <= 2 and sp.name not in env.pool.non_shop_roles][:3]
        u0 = env._make_unit(specs[0], zone="front", slot_idx=0)
        u1 = env._make_unit(specs[1], zone="front", slot_idx=1)
        u2 = env._make_unit(specs[2], zone="front", slot_idx=2)
        env.field_units.extend([u0, u1, u2])

        # 高傲巨人: pop_cost becomes 2
        pop_before = env.current_pop
        env.apply_protagonist_halo("高傲巨人", "", u0.role_name)
        self.assertEqual(u0.pop_cost, 2)
        self.assertEqual(env.current_pop, pop_before + 1)

        # 闭关: moves holder to bench, unsellable & cannot deploy
        env.apply_protagonist_halo("闭关", "", u1.role_name)
        self.assertIn(u1, env.bench_units)
        self.assertTrue(u1.halo_locked_bench)
        self.assertFalse(env.deploy_unit(u1.uid))
        self.assertEqual(env.sell_unit(u1.uid), 0)

        # 共生战衣: equips locked items
        env.apply_protagonist_halo("共生战衣", "", u2.role_name)
        self.assertTrue(u2.equipment_locked)
        self.assertGreaterEqual(len(u2.equipped_items), 1)

        # 救世主 & 命定主角 bond counting
        u0.clear_native_synergies = True
        b_after_savior = env.combat_model.compute_active_bonds([u0])
        self.assertEqual(b_after_savior, {})
        u0.clear_native_synergies = False
        u0.emblemable_synergy_mult = 2
        b_after_destined = env.combat_model.compute_active_bonds([u0])
        self.assertTrue(any(v >= 2 for v in b_after_destined.values()))

    def test_dynamic_tea_break_and_wc50_scaling_and_realistic_rollout(self) -> None:
        # Tea break should ONLY appear when companion has tea_break_stages
        env_no_tb = StandaloneCurrencyWarEnv(
            SimConfig(difficulty="A8_20", seed=17, adventure="汪汪丹·单次败北保底"), bundle=self.bundle
        )
        by_id = {st["stage_id"]: st for st in self.bundle.stage_flow}
        _, modals_16_no = env_no_tb._effective_stage_modals_and_type(by_id["1-6"])
        self.assertNotIn("tea_break", modals_16_no)

        env_tb = StandaloneCurrencyWarEnv(
            SimConfig(difficulty="A8_20", seed=17, adventure="姬奇猫·品尝咖啡"), bundle=self.bundle
        )
        _, modals_16_yes = env_tb._effective_stage_modals_and_type(by_id["1-6"])
        self.assertIn("tea_break", modals_16_yes)

        # WC 1 < WC 20 < WC 50 scaling
        self.assertLess(initial_enemy_difficulty_for_rank("A8_1"), initial_enemy_difficulty_for_rank("A8_20"))
        self.assertLess(initial_enemy_difficulty_for_rank("A8_20"), initial_enemy_difficulty_for_rank("A8_50"))
        self.assertLess(self.bundle.difficulty_tier("A8_1")["enemy_hp_mult"], self.bundle.difficulty_tier("A8_20")["enemy_hp_mult"])
        self.assertLess(self.bundle.difficulty_tier("A8_20")["enemy_hp_mult"], self.bundle.difficulty_tier("A8_50")["enemy_hp_mult"])

        # Multi-seed realistic rollout preserves pool conservation across 48 partner pool
        for seed in (100, 101, 102, 103, 104):
            env = SimEnvironment(self.bundle, SimConfig(difficulty="A8_20", seed=seed, realism="realistic"))
            summary = env.run_episode(HeuristicSelfPlayAgent())
            self.assertTrue(env.done)
            self.assertGreater(summary.rounds_played, 0)
            self.assertEqual(env.pool_accounting()["delta"], 0, f"pool leak on seed={seed}")


if __name__ == "__main__":
    unittest.main()
