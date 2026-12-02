# -*- coding: utf-8 -*-
"""
core/decision/mechanics/equip_transfer_reservation.py - 神装定向转移预留台账

拆装扳手从过渡角色剥离核心神装转移给主 C 后，必须在底层留下「定向转移预留」：
1. 被剥离的神装优先分配给目标主 C（target_role）；
2. 预留期内严禁重新穿回被剥离的 source_role（斩断 拆装扳手 <-> 穿装 死循环）；
3. 预留带合理 TTL（默认 2 回合 / 180s），主 C 实际穿上、回合推进超期或新对局开启后自动清除。

该台账为纯内存、可注入时间与角色归一化函数，便于单测；生产由
`CurrencyWarPolicyEngine.equip_transfer_ledger` 持有，并同时注入
`EquipmentReforgeEngine`（写入方）与 `EquipmentManager`（消费方）。
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

logger = logging.getLogger("EquipTransferReservation")

# 默认预留有效期：两回合或 180 秒（先到者失效）
DEFAULT_TTL_ROUNDS = 2
DEFAULT_TTL_S = 180.0


def _norm_role(value: Any) -> str:
    """轻量归一化：去空白、统一小写，兼容中英文别名差异的最底层兜底。"""
    return "".join(str(value or "").split()).strip().lower()


@dataclass
class EquipReservation:
    """单条神装定向转移预留记录。"""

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
        if self.created_ts > 0 and (now - self.created_ts) > float(self.ttl_s):
            return True
        if (
            round_num is not None
            and self.created_round > 0
            and int(round_num) - int(self.created_round) > int(self.ttl_rounds)
        ):
            return True
        return False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_name": self.item_name,
            "target_role": self.target_role,
            "source_role": self.source_role,
            "created_ts": self.created_ts,
            "created_round": self.created_round,
            "ttl_s": self.ttl_s,
            "ttl_rounds": self.ttl_rounds,
            "reason": self.reason,
        }


class EquipTransferLedger:
    """线程安全的神装定向转移预留台账（按装备名唯一，后写覆盖先写）。"""

    def __init__(
        self,
        *,
        ttl_rounds: int = DEFAULT_TTL_ROUNDS,
        ttl_s: float = DEFAULT_TTL_S,
        role_resolver: Optional[Callable[[str], str]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self.ttl_rounds = max(0, int(ttl_rounds))
        self.ttl_s = max(0.0, float(ttl_s))
        self._role_resolver = role_resolver
        self._reservations: Dict[str, EquipReservation] = {}

    # ------------------------------------------------------------------
    # 基础工具
    # ------------------------------------------------------------------
    def set_role_resolver(self, resolver: Optional[Callable[[str], str]]) -> None:
        """注入策略引擎的角色归一化函数（拼音/别名 -> 标准中文名）。"""
        with self._lock:
            self._role_resolver = resolver

    def _canon_role(self, role_name: Any) -> str:
        raw = str(role_name or "").strip()
        if not raw:
            return ""
        resolver = self._role_resolver
        if resolver is not None:
            try:
                resolved = str(resolver(raw) or "").strip()
                if resolved:
                    raw = resolved
            except Exception:
                pass
        return raw

    @staticmethod
    def _item_key(item_name: Any) -> str:
        return "".join(str(item_name or "").split())

    def _same_role(self, a: Any, b: Any) -> bool:
        ca, cb = self._canon_role(a), self._canon_role(b)
        if not ca or not cb:
            return False
        return ca == cb or _norm_role(ca) == _norm_role(cb)

    # ------------------------------------------------------------------
    # 写入 / 清理
    # ------------------------------------------------------------------
    def reserve(
        self,
        item_name: str,
        target_role: str,
        source_role: str,
        *,
        round_num: Optional[int] = None,
        ts: Optional[float] = None,
        reason: str = "",
    ) -> Optional[EquipReservation]:
        """登记一条神装定向转移预留；参数非法时返回 None。"""
        key = self._item_key(item_name)
        target = self._canon_role(target_role)
        source = self._canon_role(source_role)
        if not key or not target or not source:
            return None
        now = float(ts if ts is not None else time.monotonic())
        try:
            rnd = int(round_num) if round_num is not None else -1
        except (TypeError, ValueError):
            rnd = -1
        reservation = EquipReservation(
            item_name=key,
            target_role=target,
            source_role=source,
            created_ts=now,
            created_round=rnd,
            ttl_s=self.ttl_s,
            ttl_rounds=self.ttl_rounds,
            reason=str(reason or ""),
        )
        with self._lock:
            self._reservations[key] = reservation
        logger.info(
            "equip transfer reservation: %s reserved for target carry [%s]; source role [%s] is excluded (TTL=%s rounds/%.0fs)",
            key,
            target,
            source,
            self.ttl_rounds,
            self.ttl_s,
        )
        return reservation

    def prune(
        self,
        *,
        round_num: Optional[int] = None,
        ts: Optional[float] = None,
    ) -> List[str]:
        """清理过期预留，返回被清理的装备名列表。"""
        now = float(ts if ts is not None else time.monotonic())
        removed: List[str] = []
        with self._lock:
            for key, res in list(self._reservations.items()):
                if res.is_expired(now, round_num):
                    self._reservations.pop(key, None)
                    removed.append(key)
        return removed

    def on_round_change(self, round_num: Any, *, ts: Optional[float] = None) -> None:
        """回合推进时按 TTL 清理过期预留（回合跳跃过大视为过期）。"""
        try:
            rnd = int(round_num)
        except (TypeError, ValueError):
            return
        self.prune(round_num=rnd, ts=ts)

    def clear(self, reason: str = "") -> None:
        with self._lock:
            if self._reservations:
                logger.debug("equip transfer reservations cleared (reason=%s, count=%d)", reason, len(self._reservations))
            self._reservations.clear()

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def get(self, item_name: str, *, ts: Optional[float] = None, round_num: Optional[int] = None) -> Optional[EquipReservation]:
        key = self._item_key(item_name)
        if not key:
            return None
        now = float(ts if ts is not None else time.monotonic())
        with self._lock:
            res = self._reservations.get(key)
            if res is None:
                return None
            if res.is_expired(now, round_num):
                self._reservations.pop(key, None)
                return None
            return res

    def is_reserved(self, item_name: str, *, ts: Optional[float] = None, round_num: Optional[int] = None) -> bool:
        return self.get(item_name, ts=ts, round_num=round_num) is not None

    def is_source_excluded(
        self,
        item_name: str,
        role_name: str,
        *,
        ts: Optional[float] = None,
        round_num: Optional[int] = None,
    ) -> bool:
        """该角色是否因刚被剥离该神装而禁止重新穿戴（斩断拆装死循环）。"""
        res = self.get(item_name, ts=ts, round_num=round_num)
        if res is None:
            return False
        return self._same_role(role_name, res.source_role)

    def is_target(
        self,
        item_name: str,
        role_name: str,
        *,
        ts: Optional[float] = None,
        round_num: Optional[int] = None,
    ) -> bool:
        """该角色是否是这件预留神装的期望接收者（目标主 C）。"""
        res = self.get(item_name, ts=ts, round_num=round_num)
        if res is None:
            return False
        return self._same_role(role_name, res.target_role)

    def on_target_equipped(
        self,
        item_name: str,
        role_name: str,
        *,
        ts: Optional[float] = None,
    ) -> bool:
        """目标主 C 已实际穿上该神装 -> 预留完成，立即清除。"""
        key = self._item_key(item_name)
        with self._lock:
            res = self._reservations.get(key)
            if res is None:
                return False
            if not self._same_role(role_name, res.target_role):
                return False
            self._reservations.pop(key, None)
        logger.info("equip transfer reservation completed: %s equipped on target carry [%s]", key, res.target_role)
        return True

    def active_reservations(self, *, ts: Optional[float] = None, round_num: Optional[int] = None) -> List[EquipReservation]:
        self.prune(round_num=round_num, ts=ts)
        with self._lock:
            return list(self._reservations.values())

    def snapshot(self, *, ts: Optional[float] = None, round_num: Optional[int] = None) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in self.active_reservations(ts=ts, round_num=round_num)]


_DEFAULT_LEDGER_LOCK = threading.RLock()
_DEFAULT_LEDGER: Optional[EquipTransferLedger] = None


def get_default_equip_transfer_ledger() -> EquipTransferLedger:
    """进程级默认预留台账（生产由 CurrencyWarPolicyEngine 显式持有并注入两侧引擎）。"""
    global _DEFAULT_LEDGER
    with _DEFAULT_LEDGER_LOCK:
        if _DEFAULT_LEDGER is None:
            _DEFAULT_LEDGER = EquipTransferLedger()
        return _DEFAULT_LEDGER


def reset_default_equip_transfer_ledger() -> None:
    """重置进程级默认台账（测试隔离 / 跨局重置用）。"""
    global _DEFAULT_LEDGER
    with _DEFAULT_LEDGER_LOCK:
        _DEFAULT_LEDGER = None


__all__ = [
    "DEFAULT_TTL_ROUNDS",
    "DEFAULT_TTL_S",
    "EquipReservation",
    "EquipTransferLedger",
    "get_default_equip_transfer_ledger",
    "reset_default_equip_transfer_ledger",
]