# -*- coding: utf-8 -*-
"""
core/decision/mechanics/ledger_models.py - Generic board ledger data models,
Bayesian temporal discrepancy arbiter, slot container, and population counting.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.decision.mechanics.traits import (
    SpecialEntityTrait,
    StarLevel,
    TraitRegistry,
    get_trait_registry,
)
from core.settings import extract_slot_center, extract_slot_role_name

logger = logging.getLogger("BoardLedger.Models")


def new_instance_id(role_name: str) -> str:
    prefix = (role_name or "unit").strip() or "unit"
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def is_special_role(
    role_name: str,
    trait_registry: Optional[TraitRegistry] = None,
) -> bool:
    clean = str(role_name or "").strip()
    if not clean:
        return False
    reg = trait_registry or get_trait_registry()
    return reg.is_special_entity(clean)


class DiscrepancyArbiter:
    """
    Dynamic Bayesian Confidence Arbiter:
    Q(s, t) = w_ledger(t) * I[s = S_ledger] + w_visual(t) * P(Visual = s) + w_ocr(t) * P(OCR = s)
    """

    def __init__(self, k_consecutive: int = 3, conf_thresh: float = 0.85) -> None:
        self.k_consecutive = k_consecutive
        self.conf_thresh = conf_thresh
        self._history: Dict[str, Tuple[int, int]] = {}

    def arbitrate(
        self,
        instance_id: str,
        ledger_star: int,
        visual_probs: Optional[Dict[int, float]] = None,
        ocr_cost_match: Optional[Dict[int, float]] = None,
    ) -> int:
        visual_probs = visual_probs or {ledger_star: 1.0}
        ocr_cost_match = ocr_cost_match or {ledger_star: 1.0}

        best_vis_star = max(visual_probs.keys(), key=lambda s: visual_probs[s])
        best_vis_conf = visual_probs.get(best_vis_star, 0.0)

        prev_cand, count = self._history.get(instance_id, (ledger_star, 0))
        if best_vis_star != ledger_star and best_vis_conf >= self.conf_thresh:
            if best_vis_star == prev_cand:
                count += 1
            else:
                count = 1
            self._history[instance_id] = (best_vis_star, count)
        else:
            self._history[instance_id] = (ledger_star, 0)
            count = 0

        if count >= self.k_consecutive:
            w_ledger = 0.20
            w_vis = 0.65
            w_ocr = 0.15
        else:
            w_ledger = 0.60
            w_vis = 0.30
            w_ocr = 0.10

        scores: Dict[int, float] = {}
        for s in (StarLevel.STAR_1, StarLevel.STAR_2, StarLevel.STAR_3, StarLevel.STAR_4):
            indicator = 1.0 if (s == ledger_star) else 0.0
            p_vis = visual_probs.get(s, 0.0)
            p_ocr = ocr_cost_match.get(s, 0.0)
            scores[s] = w_ledger * indicator + w_vis * p_vis + w_ocr * p_ocr

        arbitrated = max(scores.keys(), key=lambda s: scores[s])
        if count >= self.k_consecutive and arbitrated != ledger_star:
            logger.info(
                "Bayesian arbiter self-heal: entity %s %d* -> %d* after %d frames",
                instance_id,
                ledger_star,
                arbitrated,
                count,
            )
            self._history[instance_id] = (arbitrated, 0)
        return arbitrated

    def clear(self) -> None:
        """Reset per-instance arbitration history."""
        self._history.clear()


@dataclass
class FieldSlotState:
    """Field board slot state (0..N)."""

    slot_id: int = 0
    box: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    center: Tuple[int, int] = (0, 0)
    row: str = "前排"
    role_name: str = ""
    star: int = 1
    is_occupied: bool = False
    equipped_items: List[str] = field(default_factory=list)
    is_placeholder: bool = False
    instance_id: str = ""
    is_special_entity: bool = False
    special_tier: int = 1
    visual_items_synced: bool = False
    optimistic_buy_until: float = 0.0

    def __post_init__(self) -> None:
        if self.is_occupied and self.role_name and not self.instance_id:
            self.instance_id = new_instance_id(self.role_name)
        if is_special_role(self.role_name):
            self.is_special_entity = True
            self.star = int(StarLevel.NON_STAR)

    @property
    def is_empty(self) -> bool:
        return not self.is_occupied or not self.role_name or self.role_name.strip().lower() in ("empty", "空")


@dataclass
class BenchSlotState:
    """Bench slot state (1..9)."""

    slot_id: int = 0
    box: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    center: Tuple[int, int] = (0, 0)
    role_name: str = ""
    star: int = 1
    is_occupied: bool = False
    equipped_items: List[str] = field(default_factory=list)
    instance_id: str = ""
    is_special_entity: bool = False
    special_tier: int = 1
    visual_items_synced: bool = False
    optimistic_buy_until: float = 0.0

    def __post_init__(self) -> None:
        if self.is_occupied and self.role_name and not self.instance_id:
            self.instance_id = new_instance_id(self.role_name)
        if is_special_role(self.role_name):
            self.is_special_entity = True
            self.star = int(StarLevel.NON_STAR)

    @property
    def is_empty(self) -> bool:
        return not self.is_occupied or not self.role_name or self.role_name.strip().lower() in ("empty", "空")


@dataclass
class ItemSlotState:
    """Equipment bag slot state."""

    slot_id: int = 0
    item_name: str = ""
    box: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    center: Tuple[int, int] = (0, 0)

    def __init__(
        self,
        slot_id: int = 0,
        item_name: str = "",
        box: Optional[List[int]] = None,
        center: Tuple[int, int] = (0, 0),
    ) -> None:
        self.slot_id = int(slot_id)
        self.item_name = item_name
        self.box = list(box) if box is not None else [0, 0, 0, 0]
        self.center = center


class SlotContainer(list):
    """List-backed slot container supporting standard int indexing and `get_by_id`."""

    def __init__(self, items: Optional[Sequence[Any]] = None) -> None:
        super().__init__(items or [])
        self._map: Dict[Any, Any] = {}
        self._rebuild_map()

    def get_by_id(self, slot_id: Any) -> Any:
        return self._map.get(slot_id)

    def append(self, item: Any) -> None:
        super().append(item)
        sid = getattr(item, "slot_id", None)
        if sid is not None:
            self._map[sid] = item

    def extend(self, iterable: Any) -> None:
        items = list(iterable)
        super().extend(items)
        for it in items:
            sid = getattr(it, "slot_id", None)
            if sid is not None:
                self._map[sid] = it

    def insert(self, index: int, item: Any) -> None:
        super().insert(index, item)
        sid = getattr(item, "slot_id", None)
        if sid is not None:
            self._map[sid] = item

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, slice)):
            return super().__getitem__(key)
        return self._map.get(key)

    def __setitem__(self, index: Any, value: Any) -> None:
        if isinstance(index, slice):
            super().__setitem__(index, value)
            self._rebuild_map()
            return
        if isinstance(index, int):
            n = len(self)
            if index < -n or index >= n:
                raise IndexError("list assignment index out of range")
            old_item = super().__getitem__(index)
            old_sid = getattr(old_item, "slot_id", None)
            new_sid = getattr(value, "slot_id", None)
            if old_sid is not None and old_sid != new_sid:
                self._map.pop(old_sid, None)
            super().__setitem__(index, value)
            if new_sid is not None:
                self._map[new_sid] = value
            return
        raise TypeError(f"SlotContainer indices must be integers or slices, not {type(index).__name__}")

    def pop(self, index: int = -1) -> Any:
        item = super().pop(index)
        self._rebuild_map()
        return item

    def remove(self, value: Any) -> None:
        super().remove(value)
        self._rebuild_map()

    def __delitem__(self, index: Any) -> None:
        super().__delitem__(index)
        self._rebuild_map()

    def _rebuild_map(self) -> None:
        self._map = {
            getattr(it, "slot_id", None): it
            for it in self
            if getattr(it, "slot_id", None) is not None
        }

    def values(self) -> List[Any]:
        return list(self)

    def clear(self) -> None:
        super().clear()
        self._map.clear()


def extract_name_and_center(d: Dict[str, Any]) -> Tuple[str, Tuple[int, int]]:
    return extract_slot_role_name(d), extract_slot_center(d)


def match_slot_by_pos(slots: Sequence[Any], pt: Tuple[int, int], tol: float) -> Optional[Any]:
    """Match a slot by exact center first, falling back to nearest neighbor within `tol`."""
    if not pt or pt == (0, 0):
        return None
    px, py = pt
    for s in slots:
        if getattr(s, "center", None) == pt:
            return s
    tol_sq = tol * tol
    best_slot = None
    min_dist_sq = float("inf")
    for s in slots:
        c = getattr(s, "center", None)
        if c and c != (0, 0):
            dx = c[0] - px
            if -tol <= dx <= tol:
                dy = c[1] - py
                if -tol <= dy <= tol:
                    dist_sq = dx * dx + dy * dy
                    if dist_sq <= tol_sq and dist_sq < min_dist_sq:
                        min_dist_sq = dist_sq
                        best_slot = s
    return best_slot


def count_effective_population(
    field_slots: Sequence[Any],
    trait_registry: Optional[TraitRegistry] = None,
    unit_pop_costs: Optional[Dict[str, int]] = None,
) -> int:
    """Count occupied board population deduplicated by TraitRegistry twin unit groups
    and adjusted by optional rule-driven per-unit population costs."""
    reg = trait_registry or get_trait_registry()
    return reg.count_effective_population(field_slots, unit_pop_costs=unit_pop_costs)


__all__ = [
    "StarLevel",
    "SpecialEntityTrait",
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
]
