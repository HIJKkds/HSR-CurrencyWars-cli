# -*- coding: utf-8 -*-
"""cw_sim/tests/test_auto_battle.py - Unit tests for the data-driven Currency Wars S2 combat engine."""
from __future__ import annotations

import random
import unittest
from pathlib import Path
from types import SimpleNamespace

from cw_sim.auto_battle import (
    get_enemy_difficulty_scale,
    initial_enemy_difficulty_for_rank,
    resolve_sim_battle,
)
from cw_sim.combat.engine import build_combat_unit, resolve_combat_battle
from cw_sim.combat.bond_registry import build_bond_combat_effects
from cw_sim.combat.skill_parser import load_all_character_kits
from cw_sim.environment import StandaloneCurrencyWarEnv
from cw_sim.schemas import SimActiveModifiers, SimConfig


class TestDataDrivenCombatEngine(unittest.TestCase):
    def test_bwiki_currency_wars_skill_overrides(self) -> None:
        kits = load_all_character_kits()
        bond_eff = build_bond_combat_effects({})

        # 1. Welt frontline: AoE + 4 extra bounce hits, star-scaled 72%/90%/130%
        w1 = build_combat_unit(1, "瓦尔特", 1, "front", (), (), bond_eff, kits)
        w3 = build_combat_unit(2, "瓦尔特", 3, "front", (), (), bond_eff, kits)
        self.assertEqual(w1.resolved_skill.tag, "AoEAttack")
        self.assertEqual(w1.resolved_extra_bounce_hits, 4)
        self.assertAlmostEqual(w1.resolved_skill.main_mult, 0.72, places=2)
        self.assertAlmostEqual(w3.resolved_skill.main_mult, 1.30, places=2)

        # 2. Welt backline: 100%/125%/180% & fixed speed 138 * 160%/200%/240%
        wb3 = build_combat_unit(3, "瓦尔特", 3, "back", (), (), bond_eff, kits)
        self.assertAlmostEqual(wb3.resolved_skill.main_mult, 1.80, places=2)
        self.assertGreater(wb3.base_spd, 300.0)

        # 3. Jing Yuan summon speed 120/180/240 & mult 120%/150%/216% (front) / 200%/250%/360% (back)
        jy3_f = build_combat_unit(4, "景元", 3, "front", (), (), bond_eff, kits)
        jy3_b = build_combat_unit(5, "景元", 3, "back", (), (), bond_eff, kits)
        self.assertAlmostEqual(jy3_f.resolved_summon_spd, 240.0, places=1)
        self.assertAlmostEqual(jy3_f.resolved_summon_mult, 2.16, places=2)
        self.assertAlmostEqual(jy3_b.resolved_summon_mult, 3.60, places=2)

        # 4. Firefly: permanent enhanced + AoE Supernova Overload + 80%/100%/120% Super-Break
        ff3 = build_combat_unit(6, "流萤", 3, "front", (), (), bond_eff, kits)
        self.assertTrue(ff3.always_enhanced)
        self.assertEqual(ff3.resolved_ult.tag, "AoEAttack")
        self.assertAlmostEqual(ff3.resolved_ult.super_break_mult, 1.20, places=2)

        # 5. Feiying backline: Blast 400%/500%/720% main, 200%/250%/360% adj
        fy3_b = build_combat_unit(7, "绯英", 3, "back", (), (), bond_eff, kits)
        self.assertEqual(fy3_b.resolved_skill.tag, "Blast")
        self.assertAlmostEqual(fy3_b.resolved_skill.main_mult, 7.20, places=2)
        self.assertAlmostEqual(fy3_b.resolved_skill.adj_mult, 3.60, places=2)

        # 6. Shielder detection (Aventurine & Dan Heng Permansor Terrae)
        self.assertTrue(kits["砂金"].is_shielder)
        self.assertTrue(kits["丹恒·腾荒"].is_shielder)
        self.assertFalse(kits["丹恒·饮月"].is_shielder)

    def test_enemy_difficulty_scale_d89_anchor(self) -> None:
        self.assertEqual(initial_enemy_difficulty_for_rank("A8_20"), 89)
        hp1, atk1, spd1 = get_enemy_difficulty_scale(89, 1)
        hp3, atk3, spd3 = get_enemy_difficulty_scale(89, 3)
        self.assertAlmostEqual(hp1, 32.81, delta=0.5)
        self.assertAlmostEqual(atk1, 1.89, delta=0.02)
        self.assertAlmostEqual(spd1, 1.712, delta=0.02)
        self.assertAlmostEqual(hp3, 288.73, delta=3.0)
        self.assertAlmostEqual(atk3, 2.07, delta=0.02)
        self.assertAlmostEqual(spd3, 2.068, delta=0.02)

    def test_modifiers_and_bonds_affect_combat(self) -> None:
        units = [
            SimpleNamespace(role_name="瓦尔特", star=2, row="front", equipped_items=["量产型装甲"], emblem_bonds=[], item_stacks=0),
            SimpleNamespace(role_name="桂乃芬", star=2, row="front", equipped_items=[], emblem_bonds=[], item_stacks=0),
        ]
        r_plain = resolve_combat_battle(units, {}, "boss", 2, 5, "A8_20", seed=7)
        r_buffed = resolve_combat_battle(
            units,
            {"群攻": 6, "小小巨人": 4},
            "boss",
            2,
            5,
            "A8_20",
            modifiers=SimActiveModifiers(team_dps_mult=1.8, team_ehp_mult=1.5),
            seed=7,
        )
        self.assertGreater(r_buffed["team_dps"], r_plain["team_dps"] * 1.4)

    def test_zero_subjective_scoring_in_combat_and_rl_vocab(self) -> None:
        banned = ("is_trap", "early_trap", "community_tier", "is_viable_late_carry")
        root = Path(__file__).resolve().parents[2]
        targets = [
            root / "cw_sim" / "auto_battle.py",
            root / "cw_sim" / "combat_model.py",
            root / "cw_sim" / "combat" / "engine.py",
            root / "cw_sim" / "combat" / "skill_parser.py",
            root / "cw_sim" / "agents.py",
        ]
        for p in targets:
            # Check non-comment lines
            code_lines = [l for l in p.read_text(encoding="utf-8").splitlines() if not l.strip().startswith("#")]
            code_body = "\n".join(code_lines)
            for tok in banned:
                self.assertNotIn(tok, code_body, f"Found banned subjective scoring token '{tok}' in {p.name}")

    def test_standalone_env_end_to_end_with_auto_battle(self) -> None:
        env = StandaloneCurrencyWarEnv(SimConfig(difficulty="A8_20", seed=2026))
        obs = env.start_episode(seed=2026)
        self.assertEqual(env._seq_phase, "card_modal_pick")
        # Pick 1-1 opening investment environment
        obs, _, done, _ = env.step({"type": "modal_pick", "index": 0})
        self.assertFalse(done)
        self.assertTrue(bool(env.modifiers.selected_env))
        # Buy affordable shop units and end prep to run first combat
        for i, sl in enumerate(env.shop_slots):
            if sl and not sl.purchased and env.gold >= sl.cost:
                env.step({"type": "buy_slot", "index": i})
        obs, _, _, info = env.step({"type": "end_prep"})
        rep = info.get("combat_report")
        self.assertIsNotNone(rep)
        self.assertIn("won", rep)
        self.assertIn("hp_loss", rep)


if __name__ == "__main__":
    unittest.main()


    def test_s2_p0_fixes_and_enemy_affix_mechanics(self):
        from types import SimpleNamespace
        from cw_sim.combat.skill_parser import load_all_character_kits
        from cw_sim.combat.equip_registry import aggregate_unit_equips
        from cw_sim.combat.engine import resolve_combat_battle, _spawn_enemies
        from cw_sim.combat.bond_registry import build_bond_combat_effects
        from cw_sim.schemas import SimActiveModifiers, SimConfig
        from cw_sim.environment import CurrencyWarsSimEnv
        import random

        # 1. Canonical name mapping: 开拓者·欢愉 / 三月七·巡猎 / 帕姆王 must NOT fall back to 星神★阿哈
        kits = load_all_character_kits()
        self.assertEqual(kits["开拓者·欢愉"].name, "开拓者·欢愉")
        self.assertEqual(kits["开拓者·欢愉"].base_type, "Elation")
        self.assertEqual(kits["三月七·巡猎"].name, "三月七·巡猎")
        self.assertEqual(kits["三月七·巡猎"].base_type, "Rogue")
        self.assertEqual(kits["帕姆王"].name, "帕姆王")
        self.assertEqual(kits["帕姆王"].skill.tag, "AoEAttack")

        # 2. Privilege suffix '·特权' must preserve & boost stats (not zero out)
        base_eq = aggregate_unit_equips(["火力风暴潮"])
        priv_eq = aggregate_unit_equips(["火力风暴潮·特权"])
        self.assertGreater(priv_eq.front_str_pct, base_eq.front_str_pct)
        self.assertGreater(aggregate_unit_equips(["击破星徽"]).break_dmg, 1.0)
        self.assertGreater(aggregate_unit_equips(["能量星徽"]).emblem_ult_energy_refund, 0.0)

        # 3. enemy_speed_pct percentage-point unit fix (20.0 -> 1.2x, NOT 21x)
        beff = build_bond_combat_effects({})
        e0, _ = _spawn_enemies(1, 1, "combat", 89, beff, random.Random(7), enemy_spd_pct=0.0)
        e20, _ = _spawn_enemies(1, 1, "combat", 89, beff, random.Random(7), enemy_spd_pct=20.0)
        ratio = e20[0].base_spd / max(1.0, e0[0].base_spd)
        self.assertTrue(1.15 <= ratio <= 1.25, f"Unexpected speed ratio: {ratio}")

        # 4. Twin unit 1-pop rule & S2 win streak & 吸星魔王 meta-rule
        env = CurrencyWarsSimEnv(SimConfig(difficulty="A8_20", affixes=["沉重脚步", "应激反应", "吸星魔王"], seed=11))
        self.assertEqual(env.modifiers.active_affixes, ["吸星魔王"])
        self.assertGreater(env.modifiers.boss_enemy_mult, 1.5)
        self.assertEqual(env.compute_win_streak_bonus(1), 1)
        self.assertEqual(env.compute_win_streak_bonus(3), 2)
        self.assertEqual(env.compute_win_streak_bonus(5), 3)
        self.assertEqual(env.exp_to_next_level(3), 4)
        self.assertEqual(env.exp_to_next_level(4), 6)
        u_il = env._make_unit(env.bundle.characters["丹恒·饮月"], zone="front")
        u_th = env._make_unit(env.bundle.characters["丹恒·腾荒"], zone="back")
        env.field_units = [u_il, u_th]
        self.assertEqual(env.current_pop, 1)

        # 5. Combat engine tracks breaks_triggered & handles active_affixes (免死金牌 / 时间刺客)
        units = [
            SimpleNamespace(role_name="流萤", star=3, row="front", equipped_items=["火力风暴潮", "击破星徽"], emblem_bonds=["击破"], item_stacks={}),
            SimpleNamespace(role_name="开拓者·欢愉", star=2, row="front", equipped_items=["胜利之旗"], emblem_bonds=[], item_stacks={}),
            SimpleNamespace(role_name="帕姆王", star=2, row="back", equipped_items=["火力风暴潮·特权"], emblem_bonds=[], item_stacks={}),
            SimpleNamespace(role_name="砂金", star=2, row="front", equipped_items=["光能盾牌"], emblem_bonds=[], item_stacks={}),
        ]
        mods = SimActiveModifiers(enemy_difficulty=89, active_affixes=["免死金牌", "净化身心", "时间刺客"])
        r = resolve_combat_battle(units, {"击破": 2}, "boss", 1, 9, "A8_20", modifiers=mods, seed=42)
        self.assertGreater(r["breaks_triggered"], 0)
        self.assertLessEqual(r["av_budget"], 180.0)
