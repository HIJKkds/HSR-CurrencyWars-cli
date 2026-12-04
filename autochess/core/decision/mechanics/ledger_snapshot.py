# -*- coding: utf-8 -*-
"""core/decision/mechanics/ledger_snapshot.py - JSON snapshot serialization/restoration for BoardLedger."""
from __future__ import annotations

from contextlib import nullcontext; from typing import Any, Dict, List, Optional, Tuple

from core.decision.mechanics.ledger_models import BenchSlotState, FieldSlotState, ItemSlotState, StarLevel, is_special_role
from core.decision.mechanics.traits import TraitRegistry, get_trait_registry; from core.settings import GLOBAL_SETTINGS

def _ser_box(box: Any) -> List[int]: return [int(v) for v in box[:4]] if isinstance(box, (list, tuple)) and len(box) >= 4 else [0, 0, 0, 0]

def _ser_center(center: Any) -> List[int]: return [int(center[0]), int(center[1])] if isinstance(center, (list, tuple)) and len(center) >= 2 else [0, 0]

def _parse_box(raw: Any) -> List[int]: return [int(v) for v in raw[:4]] if isinstance(raw, (list, tuple)) and len(raw) >= 4 else [0, 0, 0, 0]

def _parse_center(raw: Any) -> Tuple[int, int]: return (int(raw[0]), int(raw[1])) if isinstance(raw, (list, tuple)) and len(raw) >= 2 else (0, 0)

def _locked(ledger: Any) -> Any:
    lock = getattr(ledger, "_lock", None)
    return lock if lock is not None else nullcontext()

def _ser_slot(s: Any, *, field: bool = False) -> Dict[str, Any]:
    body: Dict[str, Any] = {"slot_id": int(s.slot_id), "box": _ser_box(s.box), "center": _ser_center(s.center)}
    if field: body["row"] = str(s.row)
    body.update(role_name=str(s.role_name), star=int(s.star), is_occupied=bool(s.is_occupied), equipped_items=list(s.equipped_items or []))
    if field: body["is_placeholder"] = bool(s.is_placeholder)
    body.update(instance_id=str(getattr(s, "instance_id", "")), is_special_entity=bool(getattr(s, "is_special_entity", False)), special_tier=int(getattr(s, "special_tier", 1))); return body

def _parse_slot(raw: Dict[str, Any], idx: int, reg: TraitRegistry, *, bench: bool = False) -> Any:
    r_name = str(raw.get("role_name", "")); is_spec = bool(raw.get("is_special_entity", False)) or is_special_role(r_name, reg)
    raw_star = raw.get("star"); star = int(StarLevel.NON_STAR) if is_spec else (int(raw_star) if raw_star is not None else 1)
    common = dict(slot_id=int(raw.get("slot_id", idx + 1 if bench else idx)), box=_parse_box(raw.get("box")),
                  center=_parse_center(raw.get("center")), role_name=r_name, star=star,
                  is_occupied=bool(raw.get("is_occupied", False)),
                  equipped_items=[str(x) for x in (raw.get("equipped_items") or []) if x],
                  instance_id=str(raw.get("instance_id", "")), is_special_entity=is_spec,
                  special_tier=int(raw.get("special_tier", 1) or 1))
    if bench: return BenchSlotState(**common)
    return FieldSlotState(row=str(raw.get("row", "前排")), is_placeholder=bool(raw.get("is_placeholder", False)), **common)

def _parse_item(raw: Dict[str, Any], idx: int) -> ItemSlotState:
    return ItemSlotState(slot_id=int(raw.get("slot_id", idx)), item_name=str(raw.get("item_name", "")), box=_parse_box(raw.get("box")), center=_parse_center(raw.get("center")))

def _ser_item(it: Any) -> Dict[str, Any]: return {"slot_id": int(it.slot_id), "item_name": str(it.item_name), "box": _ser_box(it.box), "center": _ser_center(it.center)}

def _ser_unassigned(idx: int, it: Any) -> Dict[str, Any]:
    if isinstance(it, dict): sid, name, box, center = it.get("slot_id", idx), it.get("item_name", ""), it.get("box"), it.get("center")
    else: sid, name = getattr(it, "slot_id", idx), getattr(it, "item_name", it); box, center = getattr(it, "box", None), getattr(it, "center", None)
    return {"slot_id": int(sid), "item_name": str(name), "box": _ser_box(box), "center": _ser_center(center)}

_SCALARS = (("current_gold", lambda v: int(v or 0)), ("current_pop", lambda v: int(v or 0)),
            ("max_capacity", lambda v: int(v or 5)), ("round_num", lambda v: int(v or 1)),
            ("round_shop_opened", bool), ("max_bench_capacity", lambda v: int(v or GLOBAL_SETTINGS.bench.default_capacity)),
            ("aha_present", bool), ("aha_tier", lambda v: int(v or 4)))

class LedgerSnapshotSerializer:
    def __init__(self, trait_registry: Optional[TraitRegistry] = None) -> None: self._trait_registry = trait_registry
    def to_snapshot_dict(self, ledger: Any) -> Dict[str, Any]:
        with _locked(ledger): return self._export_locked(ledger)
    def _export_locked(self, ledger: Any) -> Dict[str, Any]:
        return {
            "current_gold": int(ledger.current_gold), "current_pop": int(ledger.current_pop),
            "max_capacity": int(ledger.max_capacity), "round_num": int(ledger.round_num),
            "round_shop_opened": bool(ledger.round_shop_opened), "max_bench_capacity": int(ledger.max_bench_capacity),
            "blocked_deploy_roles": sorted(ledger.blocked_deploy_roles),
            "empowered_synergy_roles": {str(b): sorted(roles) for b, roles in ledger.empowered_synergy_roles.items() if roles},
            "aha_present": bool(ledger.aha_present), "aha_tier": int(ledger.aha_tier),
            "aha_props_inventory": list(ledger.aha_props_inventory or []),
            "field_slots": [_ser_slot(s, field=True) for s in ledger.field_slots],
            "bench_slots": [_ser_slot(s) for s in ledger.bench_slots], "item_slots": [_ser_item(it) for it in ledger.item_slots],
            "unassigned_items": [_ser_unassigned(idx, it) for idx, it in enumerate(ledger.unassigned_items)]}
    def restore_from_snapshot(self, ledger: Any, snapshot: Dict[str, Any]) -> bool:
        if not isinstance(snapshot, dict) or not snapshot: return False
        reg = self._trait_registry or get_trait_registry()
        with _locked(ledger): return self._restore_locked(ledger, snapshot, reg)
    def _restore_locked(self, ledger: Any, snapshot: Dict[str, Any], reg: TraitRegistry) -> bool:
        for key, conv in _SCALARS:
            if key in snapshot: setattr(ledger, key, conv(snapshot[key]))
        if isinstance(snapshot.get("blocked_deploy_roles"), (list, set, tuple)): ledger.blocked_deploy_roles = {str(r) for r in snapshot["blocked_deploy_roles"] if r}
        raw_emp = snapshot.get("empowered_synergy_roles")
        if isinstance(raw_emp, dict):
            ledger.empowered_synergy_roles = {str(b).strip(): {str(r).strip() for r in roles if str(r).strip()}
                                              for b, roles in raw_emp.items() if str(b).strip() and isinstance(roles, (list, set, tuple))}
            ledger.empowered_synergy_roles = {b: rs for b, rs in ledger.empowered_synergy_roles.items() if rs}
        if isinstance(snapshot.get("aha_props_inventory"), list): ledger.aha_props_inventory = [str(x) for x in snapshot["aha_props_inventory"] if x]
        for key, decoder in (("field_slots", lambda raw, i: _parse_slot(raw, i, reg)),
                             ("bench_slots", lambda raw, i: _parse_slot(raw, i, reg, bench=True)),
                             ("item_slots", _parse_item)):
            raws = snapshot.get(key)
            if key in snapshot and isinstance(raws, list):
                container = getattr(ledger, key)
                container.clear()
                for idx, raw in enumerate(raws):
                    if isinstance(raw, dict): container.append(decoder(raw, idx))
        raws = snapshot.get("unassigned_items")
        if "unassigned_items" in snapshot and isinstance(raws, list):
            ledger.unassigned_items.clear()
            for idx, raw in enumerate(raws):
                if isinstance(raw, dict): ledger.unassigned_items.append(_parse_item(raw, idx))
                elif raw: ledger.unassigned_items.append(ItemSlotState(slot_id=idx, item_name=str(raw)))
        ledger._last_deploy_attempt = None; ledger._optimistic_buy_until = 0.0; ledger._bench_miss_frames = 0; ledger.arbiter.clear(); ledger._notify_board_changed(); return True

_DEFAULT_SERIALIZER = LedgerSnapshotSerializer()

def export_ledger_snapshot(ledger: Any) -> Dict[str, Any]: return _DEFAULT_SERIALIZER.to_snapshot_dict(ledger)

def restore_ledger_snapshot(ledger: Any, snapshot: Dict[str, Any]) -> bool: return _DEFAULT_SERIALIZER.restore_from_snapshot(ledger, snapshot)

__all__ = ["LedgerSnapshotSerializer", "export_ledger_snapshot", "restore_ledger_snapshot"]
