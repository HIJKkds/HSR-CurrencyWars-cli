# -*- coding: utf-8 -*-
"""cw_sim/combat_model.py - Clean bond-counting & battle resolution bridge (no heuristic role scoring)."""
from __future__ import annotations

import random
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .auto_battle import resolve_sim_battle
from .data_loader import SimDataBundle, load_sim_data
from .schemas import CombatReport, SimActiveModifiers, SimUnit


def canonical_affix_name(name: str) -> str:
    return str(name or "").strip()


def match_cross_row_rule(
    role_name: str,
    zone: str,
    all_field_units: Sequence[SimUnit],
    bundle: Optional[SimDataBundle] = None,
) -> bool:
    """Check if a unit's cross-row placement satisfies its SSOT cross_row_rules."""
    if bundle is None:
        return False
    cmeta = (bundle.characters or {}).get(role_name) or {}
    rules = cmeta.get("cross_row_rules") if isinstance(cmeta, dict) else getattr(cmeta, "cross_row_rules", ()) or ()
    if not rules:
        return False
    field_names = {u.role_name for u in all_field_units}
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        target_row = str(rule.get("target_row") or rule.get("row") or "").strip().lower()
        if target_row and target_row != str(zone or "").strip().lower():
            continue
        req = rule.get("requires_ally") or rule.get("with_ally") or ""
        if not req or str(req) in field_names:
            return True
    return False


class DualAxisCombatModel:
    """Computes active bonds (including emblems) and delegates battle to cw_sim.combat."""

    def __init__(self, bundle: Optional[SimDataBundle] = None) -> None:
        self.bundle = bundle or load_sim_data()

    def compute_active_bonds(self, field_units: Sequence[SimUnit]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        seen_roles = set()
        for u in field_units:
            rname = str(u.role_name)
            if rname not in seen_roles:
                seen_roles.add(rname)
                cmeta = (self.bundle.characters or {}).get(rname) or {}
                for b in ((cmeta.get("bonds") or ()) if isinstance(cmeta, dict) else (getattr(cmeta, "bonds", ()) or ())):
                    counts[str(b)] = counts.get(str(b), 0) + 1
            for eb in (getattr(u, "emblem_bonds", ()) or ()):
                counts[str(eb)] = counts.get(str(eb), 0) + 1
        return counts

    def resolve_battle(
        self,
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
    ) -> CombatReport:
        active_bonds = self.compute_active_bonds(field_units)
        return resolve_sim_battle(
            stage_id=stage_id,
            plane=plane,
            node_type=node_type,
            difficulty=difficulty,
            field_units=field_units,
            modifiers=modifiers,
            rng=rng,
            extra_enemy_mult=extra_enemy_mult,
            bag_item_count=bag_item_count,
            round_index=round_index,
            account_profile=account_profile,
            active_bonds=active_bonds,
        )
