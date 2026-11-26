# -*- coding: utf-8 -*-
"""
core/decision/rules - Layer III business rules for synergy derivation,
role scoring, shop purchasing, supply bundle selection, and combat action bidding.
"""
from __future__ import annotations

from core.decision.rules.combat_bid_rules import CombatBidRules
from core.decision.rules.shop_rules import (
    ShopRules,
    evaluate_environment_options_canonical,
    evaluate_strategy_options_canonical,
    parse_refresh_count,
    resolve_eval_stage,
    resolve_sell_anchor,
    score_cards_with_matcher,
    score_strategy_card_canonical,
)
from core.decision.rules.supply_rules import SupplyRules
from core.decision.rules.synergy_and_role_rules import (
    SynergyAndRoleRules,
    get_effective_role_bonds,
    is_special_protected_unit,
    normalize_name_key,
)

__all__ = [
    "SynergyAndRoleRules",
    "get_effective_role_bonds",
    "is_special_protected_unit",
    "normalize_name_key",
    "ShopRules",
    "resolve_sell_anchor",
    "resolve_eval_stage",
    "score_cards_with_matcher",
    "score_strategy_card_canonical",
    "evaluate_environment_options_canonical",
    "evaluate_strategy_options_canonical",
    "parse_refresh_count",
    "SupplyRules",
    "CombatBidRules",
]
