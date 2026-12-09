# -*- coding: utf-8 -*-
"""cw_sim/agents.py - Clean baseline agents (ZERO subjective role tier/trap/guide scoring)."""
from __future__ import annotations

import random
from typing import Any, Dict, Optional, Sequence

DEFAULT_POLICY_DNA: Dict[str, float] = {
    "target_interest_gold": 30.0,
    "refresh_budget_ratio": 0.35,
    "exp_buy_priority": 0.45,
}


class RandomBaselineAgent:
    """Uniform random legal-action baseline agent for simulator smoke & stress testing."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(int(seed))

    def choose_modal_option(self, env: Any, kind: str, options: Sequence[Dict[str, Any]]) -> int:
        if not options:
            return 0
        return self.rng.randrange(len(options))

    def act_prep_phase(self, env: Any) -> None:
        for idx, slot in enumerate(list(env.shop_slots or ())):
            if slot and not slot.purchased and env.gold >= slot.cost:
                env.buy_shop_slot(idx)
        for u in list(env.bench_units):
            if env.current_pop < env.max_pop:
                env.deploy_unit(u.uid)
        for bi in range(len(env.bag_items) - 1, -1, -1):
            if env.field_units:
                env.equip_bag_item(bi, env.field_units[0].uid)


class HeuristicSelfPlayAgent:
    """Simple objective baseline agent using ONLY cost, star, and active bond counts.

    All subjective role ranking and heuristic guide priors have been removed.
    """

    def __init__(self, dna: Optional[Dict[str, float]] = None, seed: int = 42) -> None:
        self.dna = dict(DEFAULT_POLICY_DNA)
        if dna:
            self.dna.update(dna)
        self.rng = random.Random(int(seed))

    def choose_modal_option(self, env: Any, kind: str, options: Sequence[Dict[str, Any]]) -> int:
        if not options:
            return 0
        return 0

    def act_prep_phase(self, env: Any) -> None:
        owned_names = {u.role_name for u in list(env.field_units) + list(env.bench_units)}
        owned_bonds: Dict[str, int] = {}
        for u in env.field_units:
            for b in getattr(u, "effective_bonds", ()) or ():
                owned_bonds[b] = owned_bonds.get(b, 0) + 1

        for idx, slot in enumerate(list(env.shop_slots or ())):
            if not slot or slot.purchased or env.gold < slot.cost:
                continue
            cmeta = (env.bundle.characters or {}).get(slot.role_name)
            cbonds = (cmeta.get("bonds") if isinstance(cmeta, dict) else getattr(cmeta, "bonds", ())) if cmeta else ()
            if slot.role_name in owned_names or any(b in owned_bonds for b in cbonds) or env.current_pop < env.max_pop:
                env.buy_shop_slot(idx)
                owned_names.add(slot.role_name)

        while env.current_pop < env.max_pop and env.bench_units:
            best_u = max(env.bench_units, key=lambda u: (u.star, u.cost))
            if not env.deploy_unit(best_u.uid):
                break

        if env.field_units:
            carry_u = max(env.field_units, key=lambda u: (u.star, u.cost))
            for bi in range(len(env.bag_items) - 1, -1, -1):
                if not env.equip_bag_item(bi, carry_u.uid):
                    for fu in env.field_units:
                        if env.equip_bag_item(bi, fu.uid):
                            break

        floor_gold = int(self.dna.get("target_interest_gold", 30.0))
        while env.level < env.max_level and env.gold >= floor_gold + 4:
            if not env.buy_exp():
                break
