# -*- coding: utf-8 -*-
"""Minimal serialization & action-guard exports for v4 architecture."""
from core.decision.board_ledger import BoardLedger, count_effective_population
from core.decision.mechanics.equipment_catalog import (
    EquipmentCatalog, is_clickable_special_item, is_functional_item,
)
from core.decision.mechanics.ledger_models import (
    BenchSlotState, FieldSlotState, ItemSlotState, SpecialEntityTrait, StarLevel,
)
from core.decision.unified_v3_guard import (
    UNIFIED_ACTION_DIM, build_unified_affordance_mask, decode_unified_action,
)

__all__ = [
    "BenchSlotState", "BoardLedger", "EquipmentCatalog", "FieldSlotState",
    "ItemSlotState", "SpecialEntityTrait", "StarLevel", "UNIFIED_ACTION_DIM",
    "build_unified_affordance_mask", "count_effective_population",
    "decode_unified_action", "is_clickable_special_item", "is_functional_item",
]
