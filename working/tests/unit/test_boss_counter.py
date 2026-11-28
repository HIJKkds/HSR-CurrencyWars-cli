# -*- coding: utf-8 -*-
"""tests/unit/test_boss_counter.py - 全部 22 位 S2 首领机制克制表契约校验与对局决策集成测试。"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from core.decision.boss_counter import (
    evaluate_match_boss_plan,
    load_boss_counter_table,
    resolve_boss_counter_profile,
)
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.mechanics.ledger_models import FieldSlotState
from core.state_machine.match_state import GLOBAL_MATCH_STATE

WORKING_ROOT = Path(__file__).resolve().parents[2]


class TestBossCounterCatalogAndDecision(unittest.TestCase):
    def tearDown(self) -> None:
        GLOBAL_MATCH_STATE.set_match_bosses([None, None, None])

    def test_all_22_bwiki_bosses_covered_with_valid_canonical_refs(self) -> None:
        bwiki = json.loads((WORKING_ROOT / "data" / "bwiki_bosses.json").read_text(encoding="utf-8"))
        table = load_boss_counter_table()
        self.assertEqual(len(table), 22)

        chars_raw = json.loads((WORKING_ROOT / "data" / "characters.json").read_text(encoding="utf-8"))
        valid_roles = {
            str(c["name"]).replace("•", "·").replace("・", "·")
            for c in (chars_raw if isinstance(chars_raw, list) else [])
            if isinstance(c, dict) and c.get("name")
        }
        bonds_raw = json.loads((WORKING_ROOT / "data" / "bonds.json").read_text(encoding="utf-8"))
        if isinstance(bonds_raw, dict) and "bonds" in bonds_raw:
            bonds_raw = bonds_raw["bonds"]
        valid_bonds = {str(b["name"]).strip() for b in bonds_raw if isinstance(b, dict) and b.get("name")}

        active_names = []
        for comp in bwiki.get("competitors", []):
            for bname in comp.get("boss_names", []):
                prof = resolve_boss_counter_profile(bname, table=table)
                self.assertIsNotNone(prof, f"Missing counter profile for boss: {bname}")
                if prof.active:
                    active_names.append(prof.boss_name)
                    self.assertTrue(prof.counter_bonds, f"No counter_bonds for active boss {bname}")
                for b in list(prof.counter_bonds) + list(prof.avoid_bonds):
                    self.assertIn(b, valid_bonds, f"Invalid bond '{b}' in boss '{bname}'")
                for r in list(prof.counter_roles) + list(prof.avoid_roles):
                    self.assertIn(r, valid_roles, f"Invalid role '{r}' in boss '{bname}'")
        self.assertEqual(
            set(active_names),
            {"堕神之血•亚婆离", "冥魂渡者，死龙残躯，玻吕刻斯", "合金机铠•帕姆王"},
        )

    def test_empty_bosses_is_strictly_zero_delta(self) -> None:
        GLOBAL_MATCH_STATE.set_match_bosses([None, None, None])
        plan = evaluate_match_boss_plan(current_plane=1)
        self.assertFalse(plan.has_active_bosses)
        self.assertEqual(plan.get_bond_adjustment("欢愉"), 0.0)
        self.assertEqual(plan.get_role_adjustment("星神★阿哈"), 0.0)

    def test_yaboli_boosts_elation_and_elation_guides(self) -> None:
        GLOBAL_MATCH_STATE.set_match_bosses(["可可利亚", "史瓦罗", "堕神之血•亚婆离"])
        plan = evaluate_match_boss_plan(current_plane=1)
        self.assertTrue(plan.has_active_bosses)
        self.assertGreater(plan.get_bond_adjustment("欢愉"), 8.0)
        self.assertGreater(plan.get_role_adjustment("星神★阿哈"), 10.0)
        self.assertGreater(plan.get_role_adjustment("银狼LV.999"), 10.0)

        pe = CurrencyWarPolicyEngine()
        base_ah = pe.calculate_role_score("银狼LV.999")
        GLOBAL_MATCH_STATE.set_match_bosses([None, None, None])
        neutral_ah = pe.calculate_role_score("银狼LV.999")
        self.assertGreater(base_ah, neutral_ah)

    def test_pollux_requires_healer_and_penalizes_pure_shield(self) -> None:
        GLOBAL_MATCH_STATE.set_match_bosses([None, None, "冥魂渡者，死龙残躯，玻吕刻斯"])
        plan = evaluate_match_boss_plan(current_plane=1)
        self.assertTrue(plan.need_healer)
        self.assertGreater(plan.get_bond_adjustment("治疗"), 8.0)
        self.assertLess(plan.get_bond_adjustment("守护"), 0.0)
        self.assertLess(plan.get_role_adjustment("砂金"), 0.0)

        pe = CurrencyWarPolicyEngine()
        field = [FieldSlotState(slot_id=1, role_name="瓦尔特", is_occupied=True, center=(400, 400))]
        pe.derive_main_bond(field, [])
        # 即使场上还没有治疗角色，遇到死龙玻吕刻斯也会把【治疗】纳入软加权辅助羁绊池
        self.assertIn("治疗", pe.get_active_support_bonds())

        huohuo_vs_pollux = pe.calculate_role_score("藿藿")
        aven_vs_pollux = pe.calculate_role_score("砂金")
        GLOBAL_MATCH_STATE.set_match_bosses([None, None, None])
        huohuo_neutral = pe.calculate_role_score("藿藿")
        aven_neutral = pe.calculate_role_score("砂金")
        self.assertGreater(huohuo_vs_pollux, huohuo_neutral)
        self.assertLess(aven_vs_pollux, aven_neutral)

    def test_pompom_king_active_and_other_19_bosses_strictly_ignored(self) -> None:
        plan_pm = evaluate_match_boss_plan([None, "合金机铠•帕姆王", None], current_plane=2)
        self.assertTrue(plan_pm.has_active_bosses)
        self.assertGreater(plan_pm.get_bond_adjustment("欢愉"), 8.0)
        self.assertGreater(plan_pm.get_role_adjustment("银狼LV.999"), 10.0)

        # 其余非专怪首领（如可可利亚 / 杰帕德 / 史瓦罗 / 盗火行者 / 赞达尔 / 无量塔绘世等）严格零干扰
        plan_other = evaluate_match_boss_plan(
            ["可可利亚", "「石心十人」诡弈砂金", "第一位天才，隐德来希，赞达尔"],
            current_plane=1,
        )
        self.assertFalse(plan_other.has_active_bosses)
        self.assertEqual(plan_other.bond_bonus, {})
        self.assertEqual(plan_other.role_bonus, {})
        self.assertFalse(plan_other.need_healer)
        self.assertFalse(plan_other.need_cleanse)


if __name__ == "__main__":
    unittest.main()
