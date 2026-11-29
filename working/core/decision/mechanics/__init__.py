# -*- coding: utf-8 -*-
"""
core/decision/mechanics - Layer II generic board, ledger, trait, equipment,
and action-bidding mechanics (zero season/role/item/bond hardcoding).
"""
from __future__ import annotations

from core.decision.mechanics.bid_scheduler import (
    ActionBid,
    ActionBidScheduler,
    ActionCooldownTracker,
    BidScheduler,
)
from core.decision.mechanics.equipment_catalog import (
    EquipmentCatalog,
    get_consumable_constraints,
    get_equipment_role_constraints,
    get_item_kind,
    is_basic_equipment,
    is_clickable_special_item,
    is_consumable_item,
    is_functional_item,
    is_non_basic_equipment,
    is_wearable_equipment,
    matches_item_set,
    normalize_equip_name,
)
from core.decision.mechanics.equipment_tracker import (
    EquipmentTracker,
    center_grid,
)
from core.decision.mechanics.ledger_models import (
    BenchSlotState,
    DiscrepancyArbiter,
    FieldSlotState,
    ItemSlotState,
    SlotContainer,
    count_effective_population,
    extract_name_and_center,
    is_special_role,
    match_slot_by_pos,
    new_instance_id,
)
from core.decision.mechanics.ledger_snapshot import (
    LedgerSnapshotSerializer,
    export_ledger_snapshot,
    restore_ledger_snapshot,
)
from core.decision.mechanics.ledger_sync import (
    LedgerPerceptionSyncer,
)
from core.decision.mechanics.lineup_commitment import (
    GuideCandidate,
    LineupCommitmentManager,
    LineupCommitmentState,
)
from core.decision.mechanics.traits import (
    SpecialEntityTrait,
    StarLevel,
    TraitRegistry,
    UnitTraitSpec,
    get_trait_registry,
)

__all__ = [
    "StarLevel",
    "UnitTraitSpec",
    "TraitRegistry",
    "SpecialEntityTrait",
    "get_trait_registry",
    "DiscrepancyArbiter",
    "FieldSlotState",
    "BenchSlotState",
    "ItemSlotState",
    "SlotContainer",
    "new_instance_id",
    "is_special_role",
    "extract_name_and_center",
    "match_slot_by_pos",
    "count_effective_population",
    "LedgerPerceptionSyncer",
    "LineupCommitmentManager",
    "LineupCommitmentState",
    "GuideCandidate",
    "LedgerSnapshotSerializer",
    "export_ledger_snapshot",
    "restore_ledger_snapshot",
    "ActionBid",
    "ActionBidScheduler",
    "ActionCooldownTracker",
    "BidScheduler",
    "EquipmentCatalog",
    "EquipmentTracker",
    "center_grid",
    "normalize_equip_name",
    "matches_item_set",
    "get_item_kind",
    "is_functional_item",
    "is_clickable_special_item",
    "is_consumable_item",
    "get_consumable_constraints",
    "get_equipment_role_constraints",
    "is_wearable_equipment",
    "is_basic_equipment",
    "is_non_basic_equipment",
]
