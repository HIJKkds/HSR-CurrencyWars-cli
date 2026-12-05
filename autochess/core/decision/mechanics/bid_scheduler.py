# -*- coding: utf-8 -*-
"""Generic action bidding scheduler and anti-loop click/drag cooldown tracker."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import AbstractSet, Any, Callable, Dict, List, Optional, Tuple

from core.decision._duck import _int

_TARGET_KEYS = ("target_key", "role_name", "item_name", "target_name", "slot_id")
_DragKey = Tuple[str, str, Tuple[int, int], Tuple[int, int]]


@dataclass
class ActionBid:
    """Normalized bid candidate produced by a tactical evaluator."""

    tier: float
    action_type: str
    payload: Dict[str, Any] = field(default_factory=dict)
    priority_tiebreaker: Tuple[Any, ...] = ()
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = dict(self.payload)
        out.setdefault("tier", self.tier)
        out.setdefault("action_type", self.action_type)
        if self.reason and "reason" not in out:
            out["reason"] = self.reason
        return out


class ActionBidScheduler:
    """Generic priority-tier action bid scheduler."""

    def __init__(self) -> None:
        self._tiers: List[Tuple[float, int, str, Callable[[Any], Optional[ActionBid]], bool]] = []
        self._seq: int = 0
        self.last_suppressed_skips: List[str] = []

    def register_tier(
        self,
        name: str,
        tier: float,
        evaluator: Callable[[Any], Optional[ActionBid]],
        *,
        enabled: bool = True,
    ) -> None:
        self._tiers = [entry for entry in self._tiers if entry[2] != name]
        self._seq += 1
        self._tiers.append((float(tier), self._seq, name, evaluator, bool(enabled)))
        self._tiers.sort(key=lambda e: (e[0], e[1]))

    def unregister_tier(self, name: str) -> None:
        self._tiers = [entry for entry in self._tiers if entry[2] != name]

    @staticmethod
    def _bid_target_key(bid: ActionBid) -> str:
        """目标键（target_key/role_name/item_name/target_name/slot_id 首个非空值）。"""
        payload = bid.payload or {}
        if not isinstance(payload, dict):
            return ""
        for key in _TARGET_KEYS:
            val = payload.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
        return ""

    @classmethod
    def _is_bid_suppressed(cls, bid: ActionBid, suppressed: AbstractSet[str]) -> bool:
        """动作级熔断：action_type 或 action_type:目标键 复合键命中即屏蔽。"""
        if not suppressed:
            return False
        action = str(bid.action_type or "").strip()
        if not action:
            return False
        if action in suppressed:
            return True
        target_key = cls._bid_target_key(bid)
        return bool(target_key) and f"{action}:{target_key}" in suppressed

    def select(
        self,
        context: Any,
        *,
        disabled_actions: Optional[AbstractSet[str]] = None,
        suppressed_actions: Optional[AbstractSet[str]] = None,
    ) -> Optional[ActionBid]:
        return self.evaluate(
            context, disabled_actions=disabled_actions, suppressed_actions=suppressed_actions
        )

    def evaluate(
        self,
        context: Any,
        *,
        disabled_actions: Optional[AbstractSet[str]] = None,
        suppressed_actions: Optional[AbstractSet[str]] = None,
    ) -> Optional[ActionBid]:
        disabled = disabled_actions or frozenset()
        suppressed = suppressed_actions or frozenset()
        self.last_suppressed_skips = []
        best_bid: Optional[ActionBid] = None
        for tier, _seq, name, evaluator, enabled in self._tiers:
            if not enabled or name in disabled:
                continue
            bid = evaluator(context)
            if bid is None or bid.action_type in disabled:
                continue
            if self._is_bid_suppressed(bid, suppressed):
                self.last_suppressed_skips.append(str(bid.action_type))
                continue
            if best_bid is None or (bid.tier, bid.priority_tiebreaker) < (
                best_bid.tier,
                best_bid.priority_tiebreaker,
            ):
                best_bid = bid
                # Tiers are sorted ascending: an exact registered-tier hit cannot be beaten.
                if abs(best_bid.tier - tier) < 1e-9:
                    return best_bid
        return best_bid

    def evaluate_to_dict(
        self,
        context: Any,
        *,
        disabled_actions: Optional[AbstractSet[str]] = None,
        suppressed_actions: Optional[AbstractSet[str]] = None,
        default_bid: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        bid = self.evaluate(
            context, disabled_actions=disabled_actions, suppressed_actions=suppressed_actions
        )
        if bid is not None:
            return bid.to_dict()
        return dict(default_bid) if default_bid is not None else {"tier": 999.0, "action_type": "idle"}


class ActionCooldownTracker:
    """Per-round click and drag attempt deduplication / cooldown tracker.

    线程安全：所有读写都在同一把 RLock 下完成（probe 与 commit 之间存在并发窗口）。
    计时统一使用 ``time.monotonic()``，避免系统时钟回拨/校准导致冷却永久失效或立刻过期。
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.clicked_cells: Dict[Tuple[int, int], float] = {}
        self.unknown_clicked_cells: set = set()
        self.click_key_counts: Dict[Tuple[int, int], int] = {}
        self.click_key_ts: Dict[Tuple[int, int], float] = {}
        self.drag_attempt_counts: Dict[_DragKey, int] = {}
        self.drag_attempt_ts: Dict[_DragKey, float] = {}
        self.click_round: int = -1

    @staticmethod
    def cell_grid(center: Tuple[int, int], divisor: int = 40) -> Tuple[int, int]:
        try:
            divisor = int(divisor)
        except (TypeError, ValueError):
            divisor = 40
        if divisor <= 0:
            divisor = 40
        try:
            return (int(center[0]) // divisor, int(center[1]) // divisor)
        except (TypeError, ValueError, IndexError):
            return (0, 0)

    def reset_for_round(self, round_num: Any) -> None:
        r = _int(round_num, -1)
        with self._lock:
            if r == self.click_round:
                return
            self.click_round = r
            for ledger in (
                self.clicked_cells,
                self.unknown_clicked_cells,
                self.click_key_counts,
                self.click_key_ts,
                self.drag_attempt_counts,
                self.drag_attempt_ts,
            ):
                ledger.clear()

    def _click_ledger_state(
        self,
        center: Tuple[int, int],
        whitelist: bool,
        cooldown_s: float,
        max_clicks: int = 10,
    ) -> Tuple[Tuple[int, int], Tuple[int, int], bool]:
        """点击账本唯一真源（只读）：返回 (cell_40, cell_20, blocked)。调用方需持有 self._lock。"""
        key = self.cell_grid(center)
        try:
            key20 = (int(center[0]) // 20, int(center[1]) // 20)
        except (TypeError, ValueError, IndexError):
            key20 = (0, 0)
        now = time.monotonic()
        if whitelist:
            last = self.clicked_cells.get(key, 0.0)
            return key, key20, bool(last > 0.0 and (now - last) < cooldown_s)
        if key in self.unknown_clicked_cells:
            return key, key20, True
        cnt = self.click_key_counts.get(key20, 0)
        if cnt <= 0 or cnt > max_clicks:
            last = self.clicked_cells.get(key, 0.0)
            return key, key20, bool(last > 0.0 and (now - last) < cooldown_s)
        return key, key20, bool((now - self.click_key_ts.get(key20, 0.0)) < cooldown_s)

    def click_allowed(
        self,
        center: Tuple[int, int],
        whitelist: bool,
        cooldown_s: float = 1.0,
        *,
        probe: bool = False,
        max_clicks: int = 10,
    ) -> bool:
        """probe=True 严格只读（不写计数器/时间戳），仅 commit_click 消耗点击预算。"""
        with self._lock:
            _key, _key20, blocked = self._click_ledger_state(center, whitelist, cooldown_s, max_clicks)
            if blocked:
                return False
            if probe:
                return True
            return self._commit_click_locked(
                center, whitelist=whitelist, cooldown_s=cooldown_s, max_clicks=max_clicks
            )

    def commit_click(
        self,
        center: Tuple[int, int],
        whitelist: bool = True,
        cooldown_s: float = 1.0,
        *,
        max_clicks: int = 10,
    ) -> bool:
        with self._lock:
            return self._commit_click_locked(
                center, whitelist=whitelist, cooldown_s=cooldown_s, max_clicks=max_clicks
            )

    def _commit_click_locked(
        self,
        center: Tuple[int, int],
        whitelist: bool,
        cooldown_s: float,
        max_clicks: int,
    ) -> bool:
        key, key20, blocked = self._click_ledger_state(center, whitelist, cooldown_s, max_clicks)
        if blocked:
            return False
        now = time.monotonic()
        if whitelist:
            self.clicked_cells[key] = now
        else:
            self.unknown_clicked_cells.add(key)
        self.click_key_counts[key20] = self.click_key_counts.get(key20, 0) + 1
        self.click_key_ts[key20] = now
        return True

    def is_click_on_cooldown(
        self,
        pos: Tuple[int, int],
        whitelist: bool = False,
        cooldown_s: float = 1.0,
        max_clicks: int = 10,
    ) -> bool:
        with self._lock:
            return self._click_ledger_state(pos, whitelist, cooldown_s, max_clicks)[2]

    def drag_key(
        self,
        action_tag: str,
        resolved_role_name: str,
        from_pos: Tuple[int, int],
        to_pos: Tuple[int, int],
    ) -> Tuple[str, str, Tuple[int, int], Tuple[int, int]]:
        return (
            str(action_tag or ""),
            str(resolved_role_name or ""),
            self.cell_grid(from_pos),
            self.cell_grid(to_pos),
        )

    def drag_allowed(
        self,
        action_tag: str,
        resolved_role_name: str,
        from_pos: Tuple[int, int],
        to_pos: Tuple[int, int],
        max_attempts: int = 2,
        cooldown_s: float = 8.0,
        *,
        probe: bool = False,
    ) -> bool:
        with self._lock:
            key = self.drag_key(action_tag, resolved_role_name, from_pos, to_pos)
            now = time.monotonic()
            if (
                self.drag_attempt_counts.get(key, 0) >= max_attempts
                and (now - self.drag_attempt_ts.get(key, 0.0)) < cooldown_s
            ):
                return False
            if probe:
                return True
            return self._commit_drag_locked(
                action_tag,
                resolved_role_name,
                from_pos,
                to_pos,
                max_attempts=max_attempts,
                cooldown_s=cooldown_s,
            )

    def commit_drag(
        self,
        action_tag: str,
        resolved_role_name: str,
        from_pos: Tuple[int, int],
        to_pos: Tuple[int, int],
        max_attempts: int = 2,
        cooldown_s: float = 8.0,
    ) -> bool:
        with self._lock:
            return self._commit_drag_locked(
                action_tag,
                resolved_role_name,
                from_pos,
                to_pos,
                max_attempts=max_attempts,
                cooldown_s=cooldown_s,
            )

    def _commit_drag_locked(
        self,
        action_tag: str,
        resolved_role_name: str,
        from_pos: Tuple[int, int],
        to_pos: Tuple[int, int],
        max_attempts: int,
        cooldown_s: float,
    ) -> bool:
        key = self.drag_key(action_tag, resolved_role_name, from_pos, to_pos)
        now = time.monotonic()
        cnt = self.drag_attempt_counts.get(key, 0)
        if cnt < max_attempts:
            self.drag_attempt_counts[key] = cnt + 1
        elif (now - self.drag_attempt_ts.get(key, 0.0)) >= cooldown_s:
            self.drag_attempt_counts[key] = 1
        else:
            return False
        self.drag_attempt_ts[key] = now
        return True


# 向后/向前兼容别名：通用竞价调度器亦可简称为 BidScheduler
BidScheduler = ActionBidScheduler

__all__ = [
    "ActionBid",
    "ActionBidScheduler",
    "ActionCooldownTracker",
    "BidScheduler",
]
