# -*- coding: utf-8 -*-
"""cw_sim/auto_battle.py - Thin adapter to the data-driven cw_sim.combat engine.

All legacy heuristic/tier/trap scoring formulas have been removed.
Combat is resolved 100% from real HSR Nanoka skill data, BWIKI Currency Wars S2
star/row skill overrides, 29 bond mechanics, and 65 item/emblem hooks.
"""
from __future__ import annotations

import random
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .combat.engine import (
    get_enemy_difficulty_scale,
    initial_enemy_difficulty_for_rank,
    resolve_combat_battle,
)
from .schemas import CombatReport, SimActiveModifiers, SimUnit


def get_difficulty_plane_scale(difficulty: Any, plane: int) -> Tuple[float, float, float]:
    """Compatibility helper returning (hp_mult, atk_mult, spd_mult) for a rank & plane."""
    d = initial_enemy_difficulty_for_rank(difficulty)
    return get_enemy_difficulty_scale(d, plane)


def resolve_sim_battle(
    *,
    stage_id: str,
    plane: int,
    node_type: str,
    difficulty: str,
    field_units: Sequence[SimUnit],
    modifiers: SimActiveModifiers,
    rng: Optional[random.Random] = None,
    extra_enemy_mult: float = 1.0,
    bag_item_count: int = 0,
    round_index: int = 1,
    account_profile: Optional[Mapping[str, Any]] = None,
    active_bonds: Optional[Dict[str, int]] = None,
) -> CombatReport:
    """Resolve a simulator battle using the data-driven cw_sim.combat engine."""
    r = rng or random.Random(42)
    node_in_plane = 3
    if "-" in str(stage_id):
        try:
            node_in_plane = max(1, min(7, int(str(stage_id).split("-")[1])))
        except ValueError:
            node_in_plane = 3

    class _UnitView:
        __slots__ = ("role_name", "star", "row", "equipped_items", "emblem_bonds", "item_stacks", "is_aeon_aha", "cost", "slot_idx")

        def __init__(self, u: SimUnit) -> None:
            self.role_name = str(u.role_name)
            self.star = int(u.star or 1)
            self.row = str(getattr(u, "zone", "front") or "front")
            self.equipped_items = tuple(getattr(u, "equipped_items", ()) or ())
            self.emblem_bonds = tuple(getattr(u, "emblem_bonds", ()) or ())
            self.is_aeon_aha = bool(getattr(u, "is_aeon_aha", False))
            self.cost = int(getattr(u, "cost", 1) or 1)
            self.slot_idx = int(getattr(u, "slot_idx", 0) or 0)
            st = getattr(u, "item_stacks", 0)
            self.item_stacks = (
                int(sum(v for v in st.values() if isinstance(v, (int, float))))
                if isinstance(st, dict)
                else int(st or 0)
            )

    views = [_UnitView(u) for u in field_units]
    res = resolve_combat_battle(
        field_units=views,
        active_bonds=dict(active_bonds or {}),
        node_type=str(node_type or "combat").lower(),
        plane=int(plane),
        node_in_plane=node_in_plane,
        difficulty=difficulty,
        modifiers=modifiers,
        seed=r.randint(1, 10_000_000),
        extra_enemy_mult=float(extra_enemy_mult),
        account_profile=account_profile,
    )

    team_dps = round(float(res["team_dps"]), 2)
    team_ehp = round(float(res["team_ehp"]), 2)
    av_budget = max(1.0, float(res["av_budget"]))
    av_used = float(res["av_used"])
    return CombatReport(
        won=bool(res["won"]),
        hp_loss=int(res["hp_loss"]),
        win_prob=1.0 if res["won"] else round(float(res["progress"]), 4),
        team_dps=team_dps,
        team_ehp=team_ehp,
        team_power=round(team_dps + 0.25 * team_ehp, 2),
        enemy_power=round(float(res["progress"]) * 100.0, 2),
        clear_time_ratio=round(av_used / av_budget, 4),
        active_bonds=dict(res["active_bonds"]),
        breakdown={
            "progress": float(res["progress"]),
            "av_elapsed": av_used,
            "ally_deaths": float(res["ally_deaths"]),
            "enemy_turns": float(res.get("enemy_turns", 0)),
            "ults_cast": float(res.get("ults_cast", 0)),
            "breaks_triggered": float(res.get("breaks_triggered", 0)),
            "affix_triggers": 0.0,
            "fail_wiped": 1.0 if res["wiped"] else 0.0,
        },
    )


__all__ = [
    "get_difficulty_plane_scale",
    "get_enemy_difficulty_scale",
    "initial_enemy_difficulty_for_rank",
    "resolve_sim_battle",
]
