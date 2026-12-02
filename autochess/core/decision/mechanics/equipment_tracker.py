# -*- coding: utf-8 -*-
"""
core/decision/mechanics/equipment_tracker.py - Stateful equipment possession,
2-frame bag item stability, bounce blacklisting, and synthesis tracking.
"""
from __future__ import annotations

import collections
import logging
import threading
from typing import AbstractSet, Any, Dict, List, Optional, Sequence, Set, Tuple

import time

from core.decision.mechanics.equip_consensus import DirtyMask, MultiFrameEquipConsensus
from core.decision.mechanics.equipment_catalog import EquipmentCatalog
from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("EquipmentTracker")

# 刚成功穿戴的装备记忆 TTL：部分装备（黄金大饭店菜品等小图标）视觉识别长期缺失，
# 必须用「实际拖拽成功」的写后记忆兜底，否则会反复重复穿戴同一件装备触发看门狗。
RECENT_EQUIP_TTL_S = 180.0


def center_grid(center: Any) -> Tuple[int, int]:
    """Fold a pixel center coordinate into a coarse grid cell key."""
    divisor = max(1, int(GLOBAL_SETTINGS.equipment.cell_grouping_divisor))
    try:
        return (int(center[0]) // divisor, int(center[1]) // divisor)
    except (TypeError, ValueError, IndexError):
        return (0, 0)


class EquipmentTracker:
    """
    Thread-safe tracker for per-hero equipped memory, bounce blacklisting,
    and 2-frame bag item confirmation.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.last_round_num: int = -1
        self.last_unassigned_count: int = -1
        self.tried_click_cells: Set[Tuple[int, int]] = set()
        self.tried_equip_pairs: Set[Tuple[str, Tuple[int, int]]] = set()
        self.suspect_full: Set[Tuple[int, int]] = set()
        self.fail_strikes: Dict[Tuple[int, int], int] = {}
        self.pending_pair: Optional[Tuple[str, Tuple[int, int], str]] = None
        self.pending_unassigned: int = -1

        self.hero_equipped_items: Dict[Any, List[str]] = {}
        self.hero_equipped_items_by_role: Dict[str, List[str]] = {}
        self.equip_consensus: MultiFrameEquipConsensus = MultiFrameEquipConsensus()
        self.pending_dirty_mask: DirtyMask = DirtyMask.ALL
        self.prev_frame_bag_names: collections.Counter = collections.Counter()
        self.has_prev_frame_bag: bool = False
        # (角色标准名, 装备标准名) -> 成功穿戴时间戳（monotonic）
        self.recent_equips: Dict[Tuple[str, str], float] = {}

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

    def reset_for_round(
        self,
        cur_round: int,
        active_roles: AbstractSet[str],
        reset_two_frame_bag: bool = False,
    ) -> None:
        with self._lock:
            if cur_round != self.last_round_num:
                self.last_round_num = cur_round
                self.last_unassigned_count = -1
                self.tried_click_cells.clear()
                self.tried_equip_pairs.clear()
                self.suspect_full.clear()
                self.fail_strikes.clear()
                if reset_two_frame_bag:
                    self.prev_frame_bag_names.clear()
                    self.has_prev_frame_bag = False
                for r in list(self.hero_equipped_items_by_role.keys()):
                    if r not in active_roles:
                        del self.hero_equipped_items_by_role[r]
                self.pending_pair = None
                self.pending_unassigned = -1

    def prune_inactive_roles(self, active_roles: AbstractSet[str]) -> None:
        with self._lock:
            for r in list(self.hero_equipped_items_by_role.keys()):
                if r not in active_roles:
                    del self.hero_equipped_items_by_role[r]
            for key in list(self.recent_equips.keys()):
                if key[0] and key[0] not in active_roles:
                    self.recent_equips.pop(key, None)

    def record_recent_equip(self, role_name: str, item_name: str, *, ts: Optional[float] = None) -> None:
        """记录一次已确认成功的穿戴（写后记忆），供视觉漏检时兜底避免重复穿戴。"""
        role = str(role_name or "").strip()
        item = str(item_name or "").strip()
        if not role or not item:
            return
        now = float(ts if ts is not None else time.monotonic())
        with self._lock:
            self.recent_equips[(role, item)] = now

    def recent_equips_for_role(
        self,
        role_name: str,
        *,
        ts: Optional[float] = None,
        ttl_s: float = RECENT_EQUIP_TTL_S,
    ) -> List[str]:
        """返回该角色在 TTL 内已确认穿上的装备（按时间先后去重）。"""
        role = str(role_name or "").strip()
        if not role:
            return []
        now = float(ts if ts is not None else time.monotonic())
        out: List[str] = []
        with self._lock:
            for (r_name, item), ts0 in sorted(self.recent_equips.items(), key=lambda kv: kv[1]):
                if r_name != role:
                    continue
                if ttl_s > 0 and (now - ts0) > float(ttl_s):
                    continue
                if item and item not in out:
                    out.append(item)
        return out

    @staticmethod
    def extract_bag_item_name(item: Any, catalog: EquipmentCatalog) -> str:
        if isinstance(item, str):
            raw = item.strip()
        elif isinstance(item, dict):
            raw = str(item.get("item_name", "")).strip()
        else:
            raw = str(getattr(item, "item_name", "")).strip()
        if not raw or raw.lower() == "empty":
            return ""
        return catalog.resolve_equipment_name(raw) or raw

    def verify_bag_item_stability(
        self,
        current_items: List[Any],
        catalog: EquipmentCatalog,
        require_two_frame_confirm: bool = False,
    ) -> List[Any]:
        items_list = list(current_items or [])
        current_counts: collections.Counter = collections.Counter()
        item_names: List[str] = []
        for it in items_list:
            name = self.extract_bag_item_name(it, catalog)
            item_names.append(name)
            if name:
                current_counts[name] += 1

        with self._lock:
            prev_counts = self.prev_frame_bag_names
            has_prev = self.has_prev_frame_bag or bool(prev_counts)
            self.prev_frame_bag_names = current_counts
            self.has_prev_frame_bag = True

        if not require_two_frame_confirm or not has_prev:
            return items_list

        remaining = prev_counts.copy()
        confirmed: List[Any] = []
        for it, name in zip(items_list, item_names):
            if name and remaining[name] > 0:
                confirmed.append(it)
                remaining[name] -= 1
        return confirmed

    def get_hero_equipped_items(
        self,
        slot: Any,
        catalog: EquipmentCatalog,
        policy: Optional[Any] = None,
    ) -> List[str]:
        """Return hero equipped items.

        When ``slot.visual_items_synced`` is True (an unoccluded visual frame
        already populated ``slot.equipped_items`` directly), visual detections
        are authoritative and stale tracked memory is not merged back in.
        """
        detected = getattr(slot, "equipped_items", None) or ()
        is_vis_synced = bool(getattr(slot, "visual_items_synced", False))
        slot_id = getattr(slot, "slot_id", None)
        raw_char = getattr(slot, "character_id", None) or getattr(slot, "role_name", "") or ""
        char_name = catalog.resolve_character_name(str(raw_char), default_policy=policy)
        target_grid = center_grid(getattr(slot, "center", (0, 0)))

        # 写后记忆：成功穿戴但视觉长期漏检的装备（黄金大饭店菜品等小图标）必须参与合并，
        # 否则规划器会认为目标仍缺该装备而反复穿戴，触发 ProgressWatchdog 动作熔断。
        recent_role_items: Sequence[str] = tuple(self.recent_equips_for_role(char_name)) if char_name else ()

        tracked_role: Sequence[str] = ()
        consensus_role: Sequence[str] = ()
        tracked_grid: Sequence[str] = ()
        temp_table_items: Sequence[str] = ()

        if is_vis_synced:
            sources: Sequence[Sequence[str]] = (detected, recent_role_items)
        else:
            with self._lock:
                tracked_role = (
                    tuple(self.hero_equipped_items_by_role.get(char_name, ())) if char_name else ()
                )
                consensus_role = (
                    tuple(self.equip_consensus.get_confirmed(char_name)) if char_name else ()
                )
                if not char_name:
                    if slot_id is not None and slot_id in self.hero_equipped_items:
                        tracked_grid = tuple(self.hero_equipped_items.get(slot_id, ()))
                    elif target_grid != (0, 0) and target_grid in self.hero_equipped_items:
                        tracked_grid = tuple(self.hero_equipped_items.get(target_grid, ()))
            # 优先读取局内临时表 (GLOBAL_MATCH_STATE) 中已确认的多帧共识装备，再合并视觉与记忆
            if char_name:
                try:
                    from core.state_machine.match_state import GLOBAL_MATCH_STATE

                    fc_map = getattr(GLOBAL_MATCH_STATE, "field_characters", None) or {}
                    rec = fc_map.get(char_name)
                    if rec is not None:
                        eqs = getattr(rec, "equipments", None) or ()
                        temp_table_items = tuple(str(e).strip() for e in eqs if e and str(e).strip())
                except Exception:
                    temp_table_items = ()
            sources = (temp_table_items, consensus_role, detected, tracked_role, tracked_grid, recent_role_items)

        seen_order: List[str] = []
        seen_set: Set[str] = set()
        max_counts: Dict[str, int] = {}
        resolve_eq = catalog.resolve_equipment_name

        for src in sources:
            if not src:
                continue
            src_counts: Dict[str, int] = {}
            for it in src:
                if not it:
                    continue
                s_it = str(it).strip()
                if not s_it or s_it == "empty":
                    continue
                canon = resolve_eq(s_it) or s_it
                if canon:
                    if canon not in seen_set:
                        seen_set.add(canon)
                        seen_order.append(canon)
                    cnt = src_counts.get(canon, 0) + 1
                    src_counts[canon] = cnt
                    if cnt > max_counts.get(canon, 0):
                        max_counts[canon] = cnt

        merged: List[str] = []
        max_items = GLOBAL_SETTINGS.equipment.max_non_basic_per_hero
        for canon in seen_order:
            merged.extend([canon] * max_counts[canon])
            if len(merged) >= max_items:
                merged = merged[:max_items]
                break

        if is_vis_synced and target_grid != (0, 0):
            with self._lock:
                self.hero_equipped_items[target_grid] = list(merged)

        return merged

    def reconcile_visual_slots(
        self,
        slots: Sequence[Any],
        catalog: EquipmentCatalog,
        policy: Optional[Any] = None,
    ) -> None:
        """Synchronize tracked per-grid and per-role memory with unoccluded visual slots."""
        synced_role_items: Dict[str, List[str]] = {}
        unsynced_roles: Set[str] = set()
        resolve_eq = catalog.resolve_equipment_name

        with self._lock:
            for slot in slots or ():
                if not getattr(slot, "is_occupied", False) or getattr(slot, "is_placeholder", False):
                    continue
                raw_char = getattr(slot, "character_id", None) or getattr(slot, "role_name", "") or ""
                char_name = catalog.resolve_character_name(str(raw_char), default_policy=policy)
                if not getattr(slot, "visual_items_synced", False):
                    if char_name:
                        unsynced_roles.add(char_name)
                    continue
                resolved: List[str] = []
                for it in getattr(slot, "equipped_items", None) or ():
                    s_it = str(it or "").strip()
                    if not s_it or s_it == "empty":
                        continue
                    resolved.append(resolve_eq(s_it) or s_it)
                tgrid = center_grid(getattr(slot, "center", (0, 0)))
                if tgrid != (0, 0):
                    self.hero_equipped_items[tgrid] = list(resolved)
                if char_name:
                    bucket = synced_role_items.setdefault(char_name, [])
                    for eq in resolved:
                        if eq not in bucket:
                            bucket.append(eq)

            for role_name, items in synced_role_items.items():
                if role_name in unsynced_roles:
                    continue
                confirmed = self.equip_consensus.observe_role(role_name, items)
                effective = confirmed if confirmed else items
                if effective:
                    self.hero_equipped_items_by_role[role_name] = list(effective)
                    try:
                        from core.state_machine.match_state import GLOBAL_MATCH_STATE

                        if hasattr(GLOBAL_MATCH_STATE, "update_field_character_equipments"):
                            GLOBAL_MATCH_STATE.update_field_character_equipments(role_name, list(effective))
                    except Exception:
                        pass
                else:
                    self.hero_equipped_items_by_role.pop(role_name, None)

    def is_slot_full_non_basic(
        self,
        slot: Any,
        catalog: EquipmentCatalog,
        policy: Optional[Any] = None,
    ) -> bool:
        if not slot or not getattr(slot, "is_occupied", False) or not getattr(slot, "role_name", ""):
            return False
        curr_items = self.get_hero_equipped_items(slot, catalog, policy=policy)
        non_basic_count = sum(1 for it in curr_items if not catalog.is_basic_item(it))
        return non_basic_count >= GLOBAL_SETTINGS.equipment.max_non_basic_per_hero

    def reconcile_pending_equip(
        self,
        actionable_count: int,
        catalog: EquipmentCatalog,
    ) -> None:
        with self._lock:
            if self.pending_pair is None or self.pending_unassigned < 0:
                return
            last_item = self.pending_pair[0]
            target_grid = self.pending_pair[1]
            target_role = self.pending_pair[2] if len(self.pending_pair) > 2 else ""

            if actionable_count >= self.pending_unassigned:
                strikes = self.fail_strikes.get(target_grid, 0) + 1
                self.fail_strikes[target_grid] = strikes
                if strikes >= 2 and target_grid not in self.suspect_full:
                    self.suspect_full.add(target_grid)
                    logger.warning(
                        "Repeated bounced equip drags; marking slot full blacklist: %s (role: %s)",
                        target_grid,
                        target_role,
                    )
            else:
                self.fail_strikes.clear()
                self.suspect_full.clear()
                self.tried_equip_pairs.clear()

                def _update_items_list(items: List[str]) -> List[str]:
                    tracked = list(items)
                    if catalog.is_basic_item(last_item):
                        existing_basic = [x for x in tracked if catalog.is_basic_item(x)]
                        if existing_basic:
                            b = existing_basic[0]
                            syn = catalog.synthesize_items(b, last_item)
                            tracked.remove(b)
                            tracked.append(syn or last_item)
                        else:
                            tracked.append(last_item)
                    else:
                        tracked.append(last_item)
                    return tracked

                self.hero_equipped_items[target_grid] = _update_items_list(
                    self.hero_equipped_items.get(target_grid, [])
                )
                if target_role:
                    self.hero_equipped_items_by_role[target_role] = _update_items_list(
                        self.hero_equipped_items_by_role.get(target_role, [])
                    )
                    # 写后记忆：视觉可能长期漏检（黄金大饭店菜品等小图标），成功穿戴必须被记住
                    self.record_recent_equip(target_role, last_item)

            self.pending_pair = None
            self.pending_unassigned = -1

    def record_pending_equip(
        self,
        item_name: str,
        target_grid: Tuple[int, int],
        target_role: str,
        actionable_count: int,
    ) -> None:
        with self._lock:
            self.tried_equip_pairs.add((item_name, target_grid))
            self.pending_pair = (item_name, target_grid, target_role)
            self.pending_unassigned = actionable_count

    def mark_click_tried(self, cell_key: Tuple[int, int]) -> bool:
        with self._lock:
            if cell_key in self.tried_click_cells:
                return False
            self.tried_click_cells.add(cell_key)
            return True

    def update_unassigned_count(self, actionable_count: int) -> None:
        with self._lock:
            if self.last_unassigned_count != -1 and actionable_count < self.last_unassigned_count:
                self.tried_equip_pairs.clear()
            self.last_unassigned_count = actionable_count


__all__ = [
    "EquipmentTracker",
    "center_grid",
]
