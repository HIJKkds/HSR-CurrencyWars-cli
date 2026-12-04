# -*- coding: utf-8 -*-
"""core/decision/mechanics/equip_transfer_reservation.py - 神装定向转移预留台账。"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("EquipTransferReservation")

DEFAULT_TTL_ROUNDS = 2
DEFAULT_TTL_S = 180.0


def _norm_role(value: Any) -> str:
    return "".join(str(value or "").split()).strip().lower()


@dataclass
class EquipReservation:
    item_name: str
    target_role: str
    source_role: str
    created_ts: float = 0.0
    created_round: int = -1
    ttl_s: float = DEFAULT_TTL_S
    ttl_rounds: int = DEFAULT_TTL_ROUNDS
    reason: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def is_expired(self, now: float, round_num: Optional[int] = None) -> bool:
        if self.created_ts > 0 and (now - self.created_ts) > float(self.ttl_s): return True
        return (round_num is not None and self.created_round > 0
                and int(round_num) - int(self.created_round) > int(self.ttl_rounds))

    def to_dict(self) -> Dict[str, Any]:
        return {"item_name": self.item_name, "target_role": self.target_role, "source_role": self.source_role,
                "created_ts": self.created_ts, "created_round": self.created_round, "ttl_s": self.ttl_s,
                "ttl_rounds": self.ttl_rounds, "reason": self.reason}


class EquipTransferLedger:
    def __init__(self, *, ttl_rounds: int = DEFAULT_TTL_ROUNDS, ttl_s: float = DEFAULT_TTL_S,
                 role_resolver: Optional[Callable[[str], str]] = None) -> None:
        self._lock = threading.RLock()
        self.ttl_rounds = max(0, int(ttl_rounds))
        self.ttl_s = max(0.0, float(ttl_s))
        self._role_resolver = role_resolver
        self._reservations: Dict[str, EquipReservation] = {}

    def set_role_resolver(self, resolver: Optional[Callable[[str], str]]) -> None:
        with self._lock: self._role_resolver = resolver

    def _canon_role(self, role_name: Any) -> str:
        raw = str(role_name or "").strip()
        if not raw or self._role_resolver is None: return raw
        try:
            resolved = str(self._role_resolver(raw) or "").strip()
        except Exception: return raw
        return resolved or raw

    @staticmethod
    def _item_key(item_name: Any) -> str:
        return "".join(str(item_name or "").split())

    def _same_role(self, a: Any, b: Any) -> bool:
        ca, cb = self._canon_role(a), self._canon_role(b)
        return bool(ca and cb and (ca == cb or _norm_role(ca) == _norm_role(cb)))

    def reserve(self, item_name: str, target_role: str, source_role: str, *, round_num: Optional[int] = None,
                ts: Optional[float] = None, reason: str = "") -> Optional[EquipReservation]:
        key, target, source = self._item_key(item_name), self._canon_role(target_role), self._canon_role(source_role)
        if not key or not target or not source: return None
        now = float(ts if ts is not None else time.monotonic())
        try:
            rnd = int(round_num) if round_num is not None else -1
        except (TypeError, ValueError): rnd = -1
        res = EquipReservation(item_name=key, target_role=target, source_role=source, created_ts=now,
                               created_round=rnd, ttl_s=self.ttl_s, ttl_rounds=self.ttl_rounds,
                               reason=str(reason or ""))
        with self._lock: self._reservations[key] = res
        logger.info("equip transfer reservation: %s reserved for target carry [%s]; source role [%s] is excluded"
                    " (TTL=%s rounds/%.0fs)", key, target, source, self.ttl_rounds, self.ttl_s)
        return res

    def prune(self, *, round_num: Optional[int] = None, ts: Optional[float] = None) -> List[str]:
        now = float(ts if ts is not None else time.monotonic())
        with self._lock:
            removed = [k for k, r in list(self._reservations.items()) if r.is_expired(now, round_num)]
            for key in removed: self._reservations.pop(key, None)
        return removed

    def on_round_change(self, round_num: Any, *, ts: Optional[float] = None) -> None:
        try:
            rnd = int(round_num)
        except (TypeError, ValueError): return
        self.prune(round_num=rnd, ts=ts)

    def clear(self, reason: str = "") -> None:
        with self._lock:
            if self._reservations: logger.debug("equip transfer reservations cleared (reason=%s, count=%d)", reason, len(self._reservations))
            self._reservations.clear()

    def get(self, item_name: str, *, ts: Optional[float] = None,
            round_num: Optional[int] = None) -> Optional[EquipReservation]:
        key = self._item_key(item_name)
        if not key: return None
        now = float(ts if ts is not None else time.monotonic())
        with self._lock:
            res = self._reservations.get(key)
            if res is None: return None
            if res.is_expired(now, round_num):
                self._reservations.pop(key, None)
                return None
            return res

    def is_reserved(self, item_name: str, *, ts: Optional[float] = None,
                    round_num: Optional[int] = None) -> bool:
        return self.get(item_name, ts=ts, round_num=round_num) is not None

    def is_source_excluded(self, item_name: str, role_name: str, *, ts: Optional[float] = None,
                           round_num: Optional[int] = None) -> bool:
        res = self.get(item_name, ts=ts, round_num=round_num)
        return res is not None and self._same_role(role_name, res.source_role)

    def is_target(self, item_name: str, role_name: str, *, ts: Optional[float] = None,
                  round_num: Optional[int] = None) -> bool:
        res = self.get(item_name, ts=ts, round_num=round_num)
        return res is not None and self._same_role(role_name, res.target_role)

    def on_target_equipped(self, item_name: str, role_name: str, *, ts: Optional[float] = None) -> bool:
        key = self._item_key(item_name)
        with self._lock:
            res = self._reservations.get(key)
            if res is None or not self._same_role(role_name, res.target_role): return False
            self._reservations.pop(key, None)
        logger.info("equip transfer reservation completed: %s equipped on target carry [%s]", key, res.target_role)
        return True

    def active_reservations(self, *, ts: Optional[float] = None,
                            round_num: Optional[int] = None) -> List[EquipReservation]:
        self.prune(round_num=round_num, ts=ts)
        with self._lock: return list(self._reservations.values())

    def snapshot(self, *, ts: Optional[float] = None,
                 round_num: Optional[int] = None) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in self.active_reservations(ts=ts, round_num=round_num)]


_DEFAULT_LEDGER_LOCK = threading.RLock()
_DEFAULT_LEDGER: Optional[EquipTransferLedger] = None


def get_default_equip_transfer_ledger() -> EquipTransferLedger:
    global _DEFAULT_LEDGER
    with _DEFAULT_LEDGER_LOCK:
        if _DEFAULT_LEDGER is None: _DEFAULT_LEDGER = EquipTransferLedger()
        return _DEFAULT_LEDGER


def reset_default_equip_transfer_ledger() -> None:
    global _DEFAULT_LEDGER
    with _DEFAULT_LEDGER_LOCK: _DEFAULT_LEDGER = None


__all__ = ["DEFAULT_TTL_ROUNDS", "DEFAULT_TTL_S", "EquipReservation", "EquipTransferLedger", "get_default_equip_transfer_ledger", "reset_default_equip_transfer_ledger"]
