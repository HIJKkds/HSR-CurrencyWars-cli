# -*- coding: utf-8 -*-
"""
core/decision/mechanics/bid_scheduler.py - Generic action bidding scheduler and
anti-loop click/drag cooldown tracker.

Zero stage, role, item, or bond hardcoding.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import AbstractSet, Any, Callable, Dict, List, Optional, Tuple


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
        # 最近一次 evaluate 中因动作熔断而被跳过的 action_type 列表（供调用方打 INFO 日志）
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
        """提取竞价载荷中的目标键，用于可选的按目标槽位熔断。"""
        payload = bid.payload or {}
        if not isinstance(payload, dict):
            return ""
        for key in ("target_key", "role_name", "item_name", "target_name", "slot_id"):
            val = payload.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
        return ""

    @classmethod
    def _is_bid_suppressed(cls, bid: ActionBid, suppressed: AbstractSet[str]) -> bool:
        """动作级熔断判定：支持按 action_type 与可选的 action_type:目标键 复合键。"""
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
        """向后兼容别名：等价于 evaluate(...)，便于调用方使用 select 语义。"""
        return self.evaluate(
            context,
            disabled_actions=disabled_actions,
            suppressed_actions=suppressed_actions,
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
        for _tier, _seq, name, evaluator, enabled in self._tiers:
            if not enabled or name in disabled:
                continue
            bid = evaluator(context)
            if bid is None or bid.action_type in disabled:
                continue
            # 动作熔断：跳过卡死动作，继续评估下一低优先级 Tier，顺延执行首个合法动作
            if self._is_bid_suppressed(bid, suppressed):
                self.last_suppressed_skips.append(str(bid.action_type))
                continue
            if best_bid is None or (bid.tier, bid.priority_tiebreaker) < (
                best_bid.tier,
                best_bid.priority_tiebreaker,
            ):
                best_bid = bid
                # Since tiers are sorted ascending, an exact-tier match without cross-tier
                # tiebreaker override can short-circuit immediately when equal to registered tier.
                if abs(best_bid.tier - _tier) < 1e-9:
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
            context,
            disabled_actions=disabled_actions,
            suppressed_actions=suppressed_actions,
        )
        if bid is not None:
            return bid.to_dict()
        return dict(default_bid) if default_bid is not None else {"tier": 999.0, "action_type": "idle"}


class ActionCooldownTracker:
    """Per-round click and drag attempt deduplication / cooldown tracker."""

    def __init__(self) -> None:
        self.clicked_cells: Dict[Tuple[int, int], float] = {}
        self.unknown_clicked_cells: set[Tuple[int, int]] = set()
        self.click_key_counts: Dict[Tuple[int, int], int] = {}
        self.click_key_ts: Dict[Tuple[int, int], float] = {}
        self.drag_attempt_counts: Dict[Tuple[str, str, Tuple[int, int], Tuple[int, int]], int] = {}
        self.drag_attempt_ts: Dict[Tuple[str, str, Tuple[int, int], Tuple[int, int]], float] = {}
        self.click_round: int = -1

    @staticmethod
    def cell_grid(center: Tuple[int, int], divisor: int = 40) -> Tuple[int, int]:
        try:
            return (int(center[0]) // divisor, int(center[1]) // divisor)
        except (TypeError, ValueError, IndexError):
            return (0, 0)

    def reset_for_round(self, round_num: Any) -> None:
        try:
            r = int(round_num)
        except (TypeError, ValueError):
            r = -1
        if r != self.click_round:
            self.click_round = r
            self.clicked_cells.clear()
            self.unknown_clicked_cells.clear()
            self.click_key_counts.clear()
            self.click_key_ts.clear()
            self.drag_attempt_counts.clear()
            self.drag_attempt_ts.clear()

    def click_allowed(
        self,
        center: Tuple[int, int],
        whitelist: bool,
        cooldown_s: float = 1.0,
    ) -> bool:
        key = self.cell_grid(center)
        key20 = (int(center[0]) // 20, int(center[1]) // 20)
        if whitelist:
            now = time.time()
            last = self.clicked_cells.get(key, 0.0)
            if now - last < cooldown_s:
                return False
            self.clicked_cells[key] = now
            self.click_key_counts[key20] = self.click_key_counts.get(key20, 0) + 1
            self.click_key_ts[key20] = now
            return True
        if key in self.unknown_clicked_cells:
            return False
        self.unknown_clicked_cells.add(key)
        self.click_key_counts[key20] = self.click_key_counts.get(key20, 0) + 1
        self.click_key_ts[key20] = time.time()
        return True

    def is_click_on_cooldown(
        self,
        pos: Tuple[int, int],
        whitelist: bool = False,
        cooldown_s: float = 1.0,
        max_clicks: int = 10,
    ) -> bool:
        key = (int(pos[0]) // 20, int(pos[1]) // 20)
        cnt = self.click_key_counts.get(key, 0)
        if cnt <= 0 or cnt > max_clicks:
            key_grid = self.cell_grid(pos)
            last = self.clicked_cells.get(key_grid, 0.0)
            return (time.time() - last) < cooldown_s if last > 0 else False
        return (time.time() - self.click_key_ts.get(key, 0.0)) < cooldown_s

    def drag_allowed(
        self,
        action_tag: str,
        resolved_role_name: str,
        from_pos: Tuple[int, int],
        to_pos: Tuple[int, int],
        max_attempts: int = 2,
        cooldown_s: float = 8.0,
    ) -> bool:
        key = (action_tag, resolved_role_name, self.cell_grid(from_pos), self.cell_grid(to_pos))
        now = time.time()
        last_ts = self.drag_attempt_ts.get(key, 0.0)
        cnt = self.drag_attempt_counts.get(key, 0)
        if cnt >= max_attempts:
            if (now - last_ts) >= cooldown_s:
                self.drag_attempt_counts[key] = 1
                self.drag_attempt_ts[key] = now
                return True
            return False
        self.drag_attempt_counts[key] = cnt + 1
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
