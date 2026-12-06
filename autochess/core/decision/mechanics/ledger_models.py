# -*- coding: utf-8 -*-
"""core/decision/mechanics/ledger_models.py - board ledger data models, star arbiter, slot container, population."""
from __future__ import annotations

import logging; import uuid; from dataclasses import dataclass, field; from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.decision.mechanics.traits import SpecialEntityTrait, StarLevel, TraitRegistry, get_trait_registry; from core.settings import extract_slot_center, extract_slot_role_name

logger = logging.getLogger("BoardLedger.Models")

def new_instance_id(role_name: str) -> str: prefix = (role_name or "unit").strip() or "unit"; return f"{prefix}_{uuid.uuid4().hex[:8]}"

def is_special_role(role_name: str, trait_registry: Optional[TraitRegistry] = None) -> bool:
    clean = str(role_name or "").strip()
    if not clean: return False
    reg = trait_registry or get_trait_registry(); return reg.is_special_entity(clean)

class DiscrepancyArbiter:
    """Bayesian arbiter: Q(s,t) = w_ledger*I(s=S_ledger) + w_visual*P_vis + w_ocr*P_ocr."""
    def __init__(self, k_consecutive: int = 3, conf_thresh: float = 0.85) -> None: self.k_consecutive = k_consecutive; self.conf_thresh = conf_thresh; self._history: Dict[str, Tuple[int, int]] = {}
    def arbitrate(self, instance_id: str, ledger_star: int, visual_probs: Optional[Dict[int, float]] = None, ocr_cost_match: Optional[Dict[int, float]] = None) -> int:
        visual_probs = visual_probs or {ledger_star: 1.0}; ocr_cost_match = ocr_cost_match or {ledger_star: 1.0}
        best_vis_star = max(visual_probs.keys(), key=lambda s: visual_probs[s]); best_vis_conf = visual_probs.get(best_vis_star, 0.0)
        prev_cand, count = self._history.get(instance_id, (ledger_star, 0))
        if best_vis_star != ledger_star and best_vis_conf >= self.conf_thresh: count = count + 1 if best_vis_star == prev_cand else 1; self._history[instance_id] = (best_vis_star, count)
        else: self._history[instance_id] = (ledger_star, 0); count = 0
        if count >= self.k_consecutive: w_ledger, w_vis, w_ocr = 0.20, 0.65, 0.15
        else: w_ledger, w_vis, w_ocr = 0.60, 0.30, 0.10
        scores = {s: w_ledger * (1.0 if s == ledger_star else 0.0) + w_vis * visual_probs.get(s, 0.0)
                  + w_ocr * ocr_cost_match.get(s, 0.0)
                  for s in (StarLevel.STAR_1, StarLevel.STAR_2, StarLevel.STAR_3, StarLevel.STAR_4)}
        arbitrated = max(scores.keys(), key=lambda s: scores[s])
        if count >= self.k_consecutive and arbitrated != ledger_star:
            logger.info("Bayesian arbiter self-heal: entity %s %d* -> %d* after %d frames", instance_id, ledger_star, arbitrated, count); self._history[instance_id] = (arbitrated, 0)
        return arbitrated
    def clear(self) -> None: self._history.clear()

class _SlotStateMixin:
    def __post_init__(self) -> None:
        if self.is_occupied and self.role_name and not self.instance_id: self.instance_id = new_instance_id(self.role_name)
        if is_special_role(self.role_name): self.is_special_entity = True; self.star = int(StarLevel.NON_STAR)
    @property
    def is_empty(self) -> bool: return not self.is_occupied or not self.role_name or self.role_name.strip().lower() in ("empty", "空")

@dataclass
class FieldSlotState(_SlotStateMixin):
    slot_id: int = 0; box: List[int] = field(default_factory=lambda: [0, 0, 0, 0]); center: Tuple[int, int] = (0, 0); row: str = "前排"; role_name: str = ""; star: int = 1; is_occupied: bool = False
    equipped_items: List[str] = field(default_factory=list); is_placeholder: bool = False; instance_id: str = ""; is_special_entity: bool = False; special_tier: int = 1
    visual_items_synced: bool = False; optimistic_buy_until: float = 0.0; low_confidence: bool = False

@dataclass
class BenchSlotState(_SlotStateMixin):
    slot_id: int = 0; box: List[int] = field(default_factory=lambda: [0, 0, 0, 0]); center: Tuple[int, int] = (0, 0); role_name: str = ""; star: int = 1
    is_occupied: bool = False; equipped_items: List[str] = field(default_factory=list); is_placeholder: bool = False; instance_id: str = ""; is_special_entity: bool = False; special_tier: int = 1
    visual_items_synced: bool = False; optimistic_buy_until: float = 0.0; low_confidence: bool = False

@dataclass
class ItemSlotState:
    slot_id: int = 0; item_name: str = ""; box: List[int] = field(default_factory=lambda: [0, 0, 0, 0]); center: Tuple[int, int] = (0, 0)
    def __init__(self, slot_id: int = 0, item_name: str = "", box: Optional[List[int]] = None, center: Tuple[int, int] = (0, 0)) -> None:
        self.slot_id = int(slot_id); self.item_name = item_name; self.box = list(box) if box is not None else [0, 0, 0, 0]; self.center = center

class SlotContainer(list):
    """List-backed slot container supporting standard int indexing and `get_by_id`."""
    def __init__(self, items: Optional[Sequence[Any]] = None) -> None: super().__init__(items or []); self._map: Dict[Any, Any] = {}; self._rebuild_map()
    def _index(self, item: Any) -> None:
        sid = getattr(item, "slot_id", None)
        if sid is not None: self._map[sid] = item
    def _rebuild_map(self) -> None: self._map = {getattr(it, "slot_id", None): it for it in self if getattr(it, "slot_id", None) is not None}
    def get_by_id(self, slot_id: Any) -> Any: return self._map.get(slot_id)
    def values(self) -> List[Any]: return list(self)
    def append(self, item: Any) -> None: super().append(item); self._index(item)
    def extend(self, iterable: Any) -> None:
        items = list(iterable); super().extend(items)
        for it in items: self._index(it)
    def insert(self, index: int, item: Any) -> None: super().insert(index, item); self._index(item)
    def pop(self, index: int = -1) -> Any: item = super().pop(index); self._rebuild_map(); return item
    def remove(self, value: Any) -> None: super().remove(value); self._rebuild_map()
    def __delitem__(self, index: Any) -> None: super().__delitem__(index); self._rebuild_map()
    def clear(self) -> None: super().clear(); self._map.clear()
    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, slice)): return super().__getitem__(key)
        return self._map.get(key)
    def __setitem__(self, index: Any, value: Any) -> None:
        if isinstance(index, slice): super().__setitem__(index, value); self._rebuild_map(); return
        if not isinstance(index, int): raise TypeError(f"SlotContainer indices must be integers or slices, not {type(index).__name__}")
        n = len(self)
        if index < -n or index >= n: raise IndexError("list assignment index out of range")
        old_sid, new_sid = getattr(super().__getitem__(index), "slot_id", None), getattr(value, "slot_id", None)
        if old_sid is not None and old_sid != new_sid: self._map.pop(old_sid, None)
        super().__setitem__(index, value)
        if new_sid is not None: self._map[new_sid] = value

def extract_name_and_center(d: Dict[str, Any]) -> Tuple[str, Tuple[int, int]]: return extract_slot_role_name(d), extract_slot_center(d)

def match_slot_by_pos(slots: Sequence[Any], pt: Tuple[int, int], tol: float) -> Optional[Any]:
    """Exact center match first, then nearest neighbour within `tol`."""
    if not pt or pt == (0, 0): return None
    px, py = pt
    for s in slots:
        if getattr(s, "center", None) == pt: return s
    tol_sq = tol * tol; best_slot = None; min_dist_sq = float("inf")
    for s in slots:
        c = getattr(s, "center", None)
        if not c or c == (0, 0): continue
        dx = c[0] - px
        if not -tol <= dx <= tol: continue
        dy = c[1] - py
        if not -tol <= dy <= tol: continue
        dist_sq = dx * dx + dy * dy
        if dist_sq <= tol_sq and dist_sq < min_dist_sq: min_dist_sq = dist_sq; best_slot = s
    return best_slot

def count_effective_population(field_slots: Sequence[Any], trait_registry: Optional[TraitRegistry] = None, unit_pop_costs: Optional[Dict[str, int]] = None) -> int:
    """Occupied board population deduplicated by TraitRegistry twin unit groups."""
    reg = trait_registry or get_trait_registry(); return reg.count_effective_population(field_slots, unit_pop_costs=unit_pop_costs)

__all__ = ["StarLevel", "SpecialEntityTrait", "DiscrepancyArbiter", "FieldSlotState", "BenchSlotState",
           "ItemSlotState", "SlotContainer", "new_instance_id", "is_special_role",
           "extract_name_and_center", "match_slot_by_pos", "count_effective_population"]
