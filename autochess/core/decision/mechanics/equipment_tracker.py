# -*- coding: utf-8 -*-
"""core/decision/mechanics/equipment_tracker.py - equipment possession, 2-frame bag stability, bounce blacklist."""
from __future__ import annotations

import collections
import logging
import threading
import time
from typing import AbstractSet, Any, Dict, List, Optional, Sequence, Set, Tuple

from core.decision.mechanics._duck import _first, _get
from core.decision.mechanics.equip_consensus import DirtyMask, MultiFrameEquipConsensus
from core.decision.mechanics.equipment_catalog import EquipmentCatalog
from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("EquipmentTracker")
RECENT_EQUIP_TTL_S = 180.0


def center_grid(center: Any) -> Tuple[int, int]:
    """Fold a pixel center coordinate into a coarse grid cell key."""
    divisor = max(1, int(GLOBAL_SETTINGS.equipment.cell_grouping_divisor))
    try:
        return (int(center[0]) // divisor, int(center[1]) // divisor)
    except (TypeError, ValueError, IndexError): return (0, 0)


def _slot_char(slot: Any) -> str:
    return str(_first(slot, "character_id", "role_name", default=""))


def _push_field_equipments(role_name: str, items: List[str]) -> None:
    try:
        from core.state_machine.match_state import GLOBAL_MATCH_STATE
        if hasattr(GLOBAL_MATCH_STATE, "update_field_character_equipments"): GLOBAL_MATCH_STATE.update_field_character_equipments(role_name, items)
    except Exception: pass


class EquipmentTracker:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.tried_click_cells: Set[Tuple[int, int]] = set()
        self.tried_equip_pairs: Set[Tuple[str, Tuple[int, int]]] = set()
        self.suspect_full: Set[Tuple[int, int]] = set()
        self.fail_strikes: Dict[Tuple[int, int], int] = {}
        self.hero_equipped_items: Dict[Any, List[str]] = {}
        self.hero_equipped_items_by_role: Dict[str, List[str]] = {}
        self.equip_consensus: MultiFrameEquipConsensus = MultiFrameEquipConsensus()
        self.prev_frame_bag_names: collections.Counter = collections.Counter()
        self.recent_equips: Dict[Tuple[str, str], float] = {}
        self.reset_for_new_match()

    def reset_for_new_match(self) -> None:
        with self._lock:
            self.last_round_num = -1
            self.last_unassigned_count = -1
            self.tried_click_cells.clear()
            self.tried_equip_pairs.clear()
            self.suspect_full.clear()
            self.fail_strikes.clear()
            self.pending_pair = None
            self.pending_unassigned = -1
            self.hero_equipped_items.clear()
            self.hero_equipped_items_by_role.clear()
            self.equip_consensus.reset()
            self.pending_dirty_mask = DirtyMask.ALL
            self.prev_frame_bag_names.clear()
            self.has_prev_frame_bag = False
            self.recent_equips.clear()

    def _drop_inactive_roles(self, active_roles: AbstractSet[str]) -> None:
        for role in [r for r in self.hero_equipped_items_by_role if r not in active_roles]: del self.hero_equipped_items_by_role[role]

    def reset_for_round(self, cur_round: int, active_roles: AbstractSet[str],
                        reset_two_frame_bag: bool = False) -> None:
        with self._lock:
            if cur_round == self.last_round_num: return
            self.last_round_num = cur_round
            self.last_unassigned_count = -1
            self.tried_click_cells.clear()
            self.tried_equip_pairs.clear()
            self.suspect_full.clear()
            self.fail_strikes.clear()
            if reset_two_frame_bag:
                self.prev_frame_bag_names.clear()
                self.has_prev_frame_bag = False
            self._drop_inactive_roles(active_roles)
            self.pending_pair = None
            self.pending_unassigned = -1

    def prune_inactive_roles(self, active_roles: AbstractSet[str]) -> None:
        with self._lock:
            self._drop_inactive_roles(active_roles)
            for key in [k for k in self.recent_equips if k[0] and k[0] not in active_roles]: self.recent_equips.pop(key, None)

    @staticmethod
    def _role_keys(role_name: str, catalog: Optional[EquipmentCatalog], policy: Any) -> Set[str]:
        raw = str(role_name or "").strip()
        if not raw: return set()
        keys = {raw}
        if catalog is not None:
            res = catalog.resolve_character_name(raw, default_policy=policy)
            if res: keys.add(res)
        if policy is not None and hasattr(policy, "resolve_role_name"):
            try:
                res2 = policy.resolve_role_name(raw)
                if res2: keys.add(str(res2).strip())
            except Exception: pass
        return keys

    def clear_role_equipment_memory(self, role_name: str, *, center: Optional[Any] = None,
                                    catalog: Optional[EquipmentCatalog] = None,
                                    policy: Optional[Any] = None) -> None:
        """拆装扳手剥离角色装备后清空其陈旧穿戴记忆、写后记忆与满槽弹回黑名单。"""
        role_keys = self._role_keys(role_name, catalog, policy)
        tgrid = center_grid(center) if center is not None else (0, 0)
        with self._lock:
            for rk in role_keys:
                self.hero_equipped_items_by_role.pop(rk, None)
                self.equip_consensus.invalidate_role(rk)
            for key in [k for k in self.recent_equips if k[0] in role_keys]: self.recent_equips.pop(key, None)
            if tgrid != (0, 0):
                self.hero_equipped_items.pop(tgrid, None)
                self.suspect_full.discard(tgrid)
                self.fail_strikes.pop(tgrid, None)
                self.tried_equip_pairs.difference_update({p for p in self.tried_equip_pairs if p[1] == tgrid})
            if self.pending_pair is not None:
                p_grid = self.pending_pair[1]
                p_role = self.pending_pair[2] if len(self.pending_pair) > 2 else ""
                if (tgrid != (0, 0) and p_grid == tgrid) or (p_role and p_role in role_keys):
                    self.pending_pair = None
                    self.pending_unassigned = -1
        for rk in role_keys: _push_field_equipments(rk, [])

    def record_recent_equip(self, role_name: str, item_name: str, *, ts: Optional[float] = None) -> None:
        role = str(role_name or "").strip()
        item = str(item_name or "").strip()
        if not role or not item: return
        with self._lock: self.recent_equips[(role, item)] = float(ts if ts is not None else time.monotonic())

    def recent_equips_for_role(self, role_name: str, *, ts: Optional[float] = None,
                               ttl_s: float = RECENT_EQUIP_TTL_S) -> List[str]:
        role = str(role_name or "").strip()
        if not role: return []
        now = float(ts if ts is not None else time.monotonic())
        out: List[str] = []
        with self._lock:
            for (r_name, item), ts0 in sorted(self.recent_equips.items(), key=lambda kv: kv[1]):
                if r_name == role and not (ttl_s > 0 and (now - ts0) > float(ttl_s)) and item and item not in out: out.append(item)
        return out

    @staticmethod
    def extract_bag_item_name(item: Any, catalog: EquipmentCatalog) -> str:
        raw = item.strip() if isinstance(item, str) else str(_get(item, "item_name", "")).strip()
        if not raw or raw.lower() == "empty": return ""
        return catalog.resolve_equipment_name(raw) or raw

    def verify_bag_item_stability(self, current_items: List[Any], catalog: EquipmentCatalog,
                                  require_two_frame_confirm: bool = False) -> List[Any]:
        items_list = list(current_items or [])
        item_names = [self.extract_bag_item_name(it, catalog) for it in items_list]
        current_counts: collections.Counter = collections.Counter(n for n in item_names if n)
        with self._lock:
            prev_counts = self.prev_frame_bag_names
            has_prev = self.has_prev_frame_bag or bool(prev_counts)
            self.prev_frame_bag_names = current_counts
            self.has_prev_frame_bag = True
        if not require_two_frame_confirm or not has_prev: return items_list
        remaining = prev_counts.copy()
        confirmed: List[Any] = []
        for it, name in zip(items_list, item_names):
            if name and remaining[name] > 0:
                confirmed.append(it)
                remaining[name] -= 1
        return confirmed

    def get_hero_equipped_items(self, slot: Any, catalog: EquipmentCatalog,
                                policy: Optional[Any] = None) -> List[str]:
        detected = getattr(slot, "equipped_items", None) or ()
        vis_synced = bool(getattr(slot, "visual_items_synced", False))
        slot_id = getattr(slot, "slot_id", None)
        char_name = catalog.resolve_character_name(_slot_char(slot), default_policy=policy)
        target_grid = center_grid(getattr(slot, "center", (0, 0)))
        recent = tuple(self.recent_equips_for_role(char_name)) if char_name else ()
        if vis_synced: sources = (detected, recent)
        else:
            with self._lock:
                tracked_role = tuple(self.hero_equipped_items_by_role.get(char_name, ())) if char_name else ()
                consensus_role = tuple(self.equip_consensus.get_confirmed(char_name)) if char_name else ()
                tracked_grid: Sequence[str] = ()
                if not char_name:
                    keys = ([slot_id] if slot_id is not None else []) + ([target_grid] if target_grid != (0, 0) else [])
                    tracked_grid = next((tuple(self.hero_equipped_items[k]) for k in keys if k in self.hero_equipped_items), ())
            temp: Sequence[str] = ()
            if char_name:
                try:
                    from core.state_machine.match_state import GLOBAL_MATCH_STATE
                    rec = (getattr(GLOBAL_MATCH_STATE, "field_characters", None) or {}).get(char_name)
                    if rec is not None: temp = tuple(str(e).strip() for e in (getattr(rec, "equipments", None) or ()) if e and str(e).strip())
                except Exception: temp = ()
            sources = (temp, consensus_role, detected, tracked_role, tracked_grid, recent)
        order: List[str] = []
        seen: Set[str] = set()
        counts: Dict[str, int] = {}
        resolve_eq = catalog.resolve_equipment_name
        for src in sources:
            if not src: continue
            per: Dict[str, int] = {}
            for it in src:
                if not it: continue
                s_it = str(it).strip()
                if not s_it or s_it == "empty": continue
                canon = resolve_eq(s_it) or s_it
                if canon not in seen:
                    seen.add(canon)
                    order.append(canon)
                per[canon] = per.get(canon, 0) + 1
                if per[canon] > counts.get(canon, 0): counts[canon] = per[canon]
        max_items = GLOBAL_SETTINGS.equipment.max_non_basic_per_hero
        merged: List[str] = []
        for canon in order:
            merged.extend([canon] * counts[canon])
            if len(merged) >= max_items:
                merged = merged[:max_items]
                break
        if vis_synced and target_grid != (0, 0):
            with self._lock: self.hero_equipped_items[target_grid] = list(merged)
        return merged

    def reconcile_visual_slots(self, slots: Sequence[Any], catalog: EquipmentCatalog,
                               policy: Optional[Any] = None) -> None:
        """Synchronize tracked per-grid and per-role memory with unoccluded visual slots."""
        synced: Dict[str, List[str]] = {}
        unsynced: Set[str] = set()
        resolve_eq = catalog.resolve_equipment_name
        with self._lock:
            for slot in slots or ():
                if not getattr(slot, "is_occupied", False) or getattr(slot, "is_placeholder", False): continue
                char_name = catalog.resolve_character_name(_slot_char(slot), default_policy=policy)
                if not getattr(slot, "visual_items_synced", False):
                    if char_name: unsynced.add(char_name)
                    continue
                resolved: List[str] = []
                for it in getattr(slot, "equipped_items", None) or ():
                    s_it = str(it or "").strip()
                    if s_it and s_it != "empty": resolved.append(resolve_eq(s_it) or s_it)
                tgrid = center_grid(getattr(slot, "center", (0, 0)))
                if tgrid != (0, 0): self.hero_equipped_items[tgrid] = list(resolved)
                if char_name:
                    bucket = synced.setdefault(char_name, [])
                    max_items = max(1, int(GLOBAL_SETTINGS.equipment.max_non_basic_per_hero))
                    for eq in resolved:
                        if len(bucket) >= max_items:
                            break
                        bucket.append(eq)
            for role_name, items in synced.items():
                if role_name in unsynced: continue
                confirmed = self.equip_consensus.observe_role(role_name, items)
                effective = confirmed if confirmed else items
                if effective:
                    self.hero_equipped_items_by_role[role_name] = list(effective)
                    _push_field_equipments(role_name, list(effective))
                else:
                    self.hero_equipped_items_by_role.pop(role_name, None)

    def is_slot_full_non_basic(self, slot: Any, catalog: EquipmentCatalog,
                               policy: Optional[Any] = None) -> bool:
        if not slot or not getattr(slot, "is_occupied", False) or not getattr(slot, "role_name", ""): return False
        items = self.get_hero_equipped_items(slot, catalog, policy=policy)
        return sum(1 for it in items if not catalog.is_basic_item(it)) >= GLOBAL_SETTINGS.equipment.max_non_basic_per_hero

    def reconcile_pending_equip(self, actionable_count: int, catalog: EquipmentCatalog) -> None:
        with self._lock:
            if self.pending_pair is None or self.pending_unassigned < 0: return
            last_item, target_grid = self.pending_pair[0], self.pending_pair[1]
            target_role = self.pending_pair[2] if len(self.pending_pair) > 2 else ""
            if actionable_count >= self.pending_unassigned:
                strikes = self.fail_strikes.get(target_grid, 0) + 1
                self.fail_strikes[target_grid] = strikes
                if strikes >= 2 and target_grid not in self.suspect_full:
                    self.suspect_full.add(target_grid)
                    logger.warning("Repeated bounced equip drags; marking slot full blacklist: %s (role: %s)",
                                   target_grid, target_role)
            else:
                self.fail_strikes.clear()
                self.suspect_full.clear()
                self.tried_equip_pairs.clear()
                self.hero_equipped_items[target_grid] = self._equip_into(self.hero_equipped_items.get(target_grid, []), last_item, catalog)
                if target_role:
                    self.hero_equipped_items_by_role[target_role] = self._equip_into(
                        self.hero_equipped_items_by_role.get(target_role, []), last_item, catalog)
                    self.record_recent_equip(target_role, last_item)
            self.pending_pair = None
            self.pending_unassigned = -1

    @staticmethod
    def _equip_into(items: List[str], last_item: str, catalog: EquipmentCatalog) -> List[str]:
        tracked = list(items)
        if catalog.is_basic_item(last_item):
            existing_basic = [x for x in tracked if catalog.is_basic_item(x)]
            if existing_basic:
                tracked.remove(existing_basic[0])
                tracked.append(catalog.synthesize_items(existing_basic[0], last_item) or last_item)
                return tracked
        tracked.append(last_item)
        return tracked

    def record_pending_equip(self, item_name: str, target_grid: Tuple[int, int], target_role: str,
                             actionable_count: int) -> None:
        with self._lock:
            self.tried_equip_pairs.add((item_name, target_grid))
            self.pending_pair = (item_name, target_grid, target_role)
            self.pending_unassigned = actionable_count

    def mark_click_tried(self, cell_key: Tuple[int, int]) -> bool:
        with self._lock:
            if cell_key in self.tried_click_cells: return False
            self.tried_click_cells.add(cell_key)
            return True

    def update_unassigned_count(self, actionable_count: int) -> None:
        with self._lock:
            if self.last_unassigned_count != -1 and actionable_count < self.last_unassigned_count: self.tried_equip_pairs.clear()
            self.last_unassigned_count = actionable_count


__all__ = ["EquipmentTracker", "center_grid"]
