# -*- coding: utf-8 -*-
"""
core/decision/mechanics/ledger_snapshot.py - Immutable-style JSON snapshot serialization
and restoration for BoardLedger state (thread-safe via ledger RLock).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from core.decision.mechanics.ledger_models import (
    BenchSlotState,
    FieldSlotState,
    ItemSlotState,
    StarLevel,
    is_special_role,
)
from core.decision.mechanics.traits import TraitRegistry, get_trait_registry
from core.settings import GLOBAL_SETTINGS


def _ser_box(box: Any) -> List[int]:
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        return [int(v) for v in box[:4]]
    return [0, 0, 0, 0]


def _ser_center(center: Any) -> List[int]:
    if isinstance(center, (list, tuple)) and len(center) >= 2:
        return [int(center[0]), int(center[1])]
    return [0, 0]


def _parse_box(raw: Any) -> List[int]:
    if isinstance(raw, (list, tuple)) and len(raw) >= 4:
        return [int(v) for v in raw[:4]]
    return [0, 0, 0, 0]


def _parse_center(raw: Any) -> Tuple[int, int]:
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        return (int(raw[0]), int(raw[1]))
    return (0, 0)


class LedgerSnapshotSerializer:
    """Thread-safe exporter and restorer for JSON-serializable board snapshots."""

    def __init__(self, trait_registry: Optional[TraitRegistry] = None) -> None:
        self._trait_registry = trait_registry

    def to_snapshot_dict(self, ledger: Any) -> Dict[str, Any]:
        lock = getattr(ledger, "_lock", None)
        if lock is not None:
            with lock:
                return self._export_locked(ledger)
        return self._export_locked(ledger)

    def _export_locked(self, ledger: Any) -> Dict[str, Any]:
        return {
            "current_gold": int(ledger.current_gold),
            "current_pop": int(ledger.current_pop),
            "max_capacity": int(ledger.max_capacity),
            "round_num": int(ledger.round_num),
            "round_shop_opened": bool(ledger.round_shop_opened),
            "max_bench_capacity": int(ledger.max_bench_capacity),
            "blocked_deploy_roles": sorted(ledger.blocked_deploy_roles),
            "empowered_synergy_roles": {
                str(b): sorted(roles)
                for b, roles in ledger.empowered_synergy_roles.items()
                if roles
            },
            "aha_present": bool(ledger.aha_present),
            "aha_tier": int(ledger.aha_tier),
            "aha_props_inventory": list(ledger.aha_props_inventory or []),
            "field_slots": [
                {
                    "slot_id": int(s.slot_id),
                    "box": _ser_box(s.box),
                    "center": _ser_center(s.center),
                    "row": str(s.row),
                    "role_name": str(s.role_name),
                    "star": int(s.star),
                    "is_occupied": bool(s.is_occupied),
                    "equipped_items": list(s.equipped_items or []),
                    "is_placeholder": bool(s.is_placeholder),
                    "instance_id": str(getattr(s, "instance_id", "")),
                    "is_special_entity": bool(getattr(s, "is_special_entity", False)),
                    "special_tier": int(getattr(s, "special_tier", 1)),
                }
                for s in ledger.field_slots
            ],
            "bench_slots": [
                {
                    "slot_id": int(s.slot_id),
                    "box": _ser_box(s.box),
                    "center": _ser_center(s.center),
                    "role_name": str(s.role_name),
                    "star": int(s.star),
                    "is_occupied": bool(s.is_occupied),
                    "equipped_items": list(s.equipped_items or []),
                    "instance_id": str(getattr(s, "instance_id", "")),
                    "is_special_entity": bool(getattr(s, "is_special_entity", False)),
                    "special_tier": int(getattr(s, "special_tier", 1)),
                }
                for s in ledger.bench_slots
            ],
            "item_slots": [
                {
                    "slot_id": int(it.slot_id),
                    "item_name": str(it.item_name),
                    "box": _ser_box(it.box),
                    "center": _ser_center(it.center),
                }
                for it in ledger.item_slots
            ],
            "unassigned_items": [
                {
                    "slot_id": int(it.get("slot_id", idx) if isinstance(it, dict) else getattr(it, "slot_id", idx)),
                    "item_name": str(it.get("item_name", "") if isinstance(it, dict) else getattr(it, "item_name", it)),
                    "box": _ser_box(it.get("box") if isinstance(it, dict) else getattr(it, "box", None)),
                    "center": _ser_center(it.get("center") if isinstance(it, dict) else getattr(it, "center", None)),
                }
                for idx, it in enumerate(ledger.unassigned_items)
            ],
        }

    def restore_from_snapshot(self, ledger: Any, snapshot: Dict[str, Any]) -> bool:
        if not isinstance(snapshot, dict) or not snapshot:
            return False
        reg = self._trait_registry or get_trait_registry()
        lock = getattr(ledger, "_lock", None)
        if lock is not None:
            with lock:
                return self._restore_locked(ledger, snapshot, reg)
        return self._restore_locked(ledger, snapshot, reg)

    def _restore_locked(self, ledger: Any, snapshot: Dict[str, Any], reg: TraitRegistry) -> bool:
        if "current_gold" in snapshot:
            ledger.current_gold = int(snapshot["current_gold"] or 0)
        if "current_pop" in snapshot:
            ledger.current_pop = int(snapshot["current_pop"] or 0)
        if "max_capacity" in snapshot:
            ledger.max_capacity = int(snapshot["max_capacity"] or 5)
        if "round_num" in snapshot:
            ledger.round_num = int(snapshot["round_num"] or 1)
        if "round_shop_opened" in snapshot:
            ledger.round_shop_opened = bool(snapshot["round_shop_opened"])
        if "max_bench_capacity" in snapshot:
            ledger.max_bench_capacity = int(snapshot["max_bench_capacity"] or GLOBAL_SETTINGS.bench.default_capacity)
        if isinstance(snapshot.get("blocked_deploy_roles"), (list, set, tuple)):
            ledger.blocked_deploy_roles = {str(r) for r in snapshot["blocked_deploy_roles"] if r}

        raw_emp = snapshot.get("empowered_synergy_roles")
        if isinstance(raw_emp, dict):
            ledger.empowered_synergy_roles = {
                str(b).strip(): {str(r).strip() for r in roles if str(r).strip()}
                for b, roles in raw_emp.items()
                if str(b).strip() and isinstance(roles, (list, set, tuple))
            }
            ledger.empowered_synergy_roles = {
                b: rs for b, rs in ledger.empowered_synergy_roles.items() if rs
            }

        if "aha_present" in snapshot:
            ledger.aha_present = bool(snapshot["aha_present"])
        if "aha_tier" in snapshot:
            ledger.aha_tier = int(snapshot["aha_tier"] or 4)
        if isinstance(snapshot.get("aha_props_inventory"), list):
            ledger.aha_props_inventory = [str(x) for x in snapshot["aha_props_inventory"] if x]

        if "field_slots" in snapshot and isinstance(snapshot["field_slots"], list):
            ledger.field_slots.clear()
            for idx, raw in enumerate(snapshot["field_slots"]):
                if not isinstance(raw, dict):
                    continue
                r_name = str(raw.get("role_name", ""))
                is_spec = bool(raw.get("is_special_entity", False)) or is_special_role(r_name, reg)
                raw_star = raw.get("star")
                st_val = int(StarLevel.NON_STAR) if is_spec else (int(raw_star) if raw_star is not None else 1)
                ledger.field_slots.append(
                    FieldSlotState(
                        slot_id=int(raw.get("slot_id", idx)),
                        box=_parse_box(raw.get("box")),
                        center=_parse_center(raw.get("center")),
                        row=str(raw.get("row", "前排")),
                        role_name=r_name,
                        star=st_val,
                        is_occupied=bool(raw.get("is_occupied", False)),
                        equipped_items=[str(x) for x in (raw.get("equipped_items") or []) if x],
                        is_placeholder=bool(raw.get("is_placeholder", False)),
                        instance_id=str(raw.get("instance_id", "")),
                        is_special_entity=is_spec,
                        special_tier=int(raw.get("special_tier", 1) or 1),
                    )
                )

        if "bench_slots" in snapshot and isinstance(snapshot["bench_slots"], list):
            ledger.bench_slots.clear()
            for idx, raw in enumerate(snapshot["bench_slots"]):
                if not isinstance(raw, dict):
                    continue
                r_name = str(raw.get("role_name", ""))
                is_spec = bool(raw.get("is_special_entity", False)) or is_special_role(r_name, reg)
                raw_star = raw.get("star")
                st_val = int(StarLevel.NON_STAR) if is_spec else (int(raw_star) if raw_star is not None else 1)
                ledger.bench_slots.append(
                    BenchSlotState(
                        slot_id=int(raw.get("slot_id", idx + 1)),
                        box=_parse_box(raw.get("box")),
                        center=_parse_center(raw.get("center")),
                        role_name=r_name,
                        star=st_val,
                        is_occupied=bool(raw.get("is_occupied", False)),
                        equipped_items=[str(x) for x in (raw.get("equipped_items") or []) if x],
                        instance_id=str(raw.get("instance_id", "")),
                        is_special_entity=is_spec,
                        special_tier=int(raw.get("special_tier", 1) or 1),
                    )
                )

        if "item_slots" in snapshot and isinstance(snapshot["item_slots"], list):
            ledger.item_slots.clear()
            for idx, raw in enumerate(snapshot["item_slots"]):
                if not isinstance(raw, dict):
                    continue
                ledger.item_slots.append(
                    ItemSlotState(
                        slot_id=int(raw.get("slot_id", idx)),
                        item_name=str(raw.get("item_name", "")),
                        box=_parse_box(raw.get("box")),
                        center=_parse_center(raw.get("center")),
                    )
                )

        if "unassigned_items" in snapshot and isinstance(snapshot["unassigned_items"], list):
            ledger.unassigned_items.clear()
            for idx, raw in enumerate(snapshot["unassigned_items"]):
                if isinstance(raw, dict):
                    ledger.unassigned_items.append(
                        ItemSlotState(
                            slot_id=int(raw.get("slot_id", idx)),
                            item_name=str(raw.get("item_name", "")),
                            box=_parse_box(raw.get("box")),
                            center=_parse_center(raw.get("center")),
                        )
                    )
                elif raw:
                    ledger.unassigned_items.append(ItemSlotState(slot_id=idx, item_name=str(raw)))

        ledger._last_deploy_attempt = None
        ledger._optimistic_buy_until = 0.0
        ledger._bench_miss_frames = 0
        ledger.arbiter.clear()
        ledger._notify_board_changed()
        return True


_DEFAULT_SERIALIZER = LedgerSnapshotSerializer()


def export_ledger_snapshot(ledger: Any) -> Dict[str, Any]:
    return _DEFAULT_SERIALIZER.to_snapshot_dict(ledger)


def restore_ledger_snapshot(ledger: Any, snapshot: Dict[str, Any]) -> bool:
    return _DEFAULT_SERIALIZER.restore_from_snapshot(ledger, snapshot)


__all__ = [
    "LedgerSnapshotSerializer",
    "export_ledger_snapshot",
    "restore_ledger_snapshot",
]
