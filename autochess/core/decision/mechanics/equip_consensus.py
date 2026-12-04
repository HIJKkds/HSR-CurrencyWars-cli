# -*- coding: utf-8 -*-
"""core/decision/mechanics/equip_consensus.py - multi-frame visual equipment consensus and action dirty-ROI masks."""
from __future__ import annotations

import collections
import threading
from enum import IntFlag
from typing import Any, Deque, Dict, List, Mapping, Sequence, Tuple

from core.decision.mechanics._duck import _float

_NULL_NAMES = ("empty", "none", "null")
_IDLE_TOKENS = ("idle", "wait", "noop", "observe", "skip", "none")
_MOVE_TOKENS = ("swap", "deploy", "move", "row", "place", "drag")


class DirtyMask(IntFlag):
    NONE = 0
    SHOP = 1 << 0
    BENCH = 1 << 1
    FIELD = 1 << 2
    EQUIP = 1 << 3
    GOLD = 1 << 4
    STAGE = 1 << 5
    ALL = SHOP | BENCH | FIELD | EQUIP | GOLD | STAGE


_MASK_RULES = (
    (("equip", "synth", "reforge", "click_item", "wrench", "anvil"), DirtyMask.EQUIP | DirtyMask.FIELD),
    (("buy_exp", "level_up", "exp"), DirtyMask.GOLD | DirtyMask.STAGE | DirtyMask.FIELD),
    (("refresh", "reroll"), DirtyMask.SHOP | DirtyMask.GOLD),
    (("sell", "evict", "cleanup"), DirtyMask.BENCH | DirtyMask.FIELD | DirtyMask.GOLD),
)
_BUY_MASK = DirtyMask.SHOP | DirtyMask.BENCH | DirtyMask.FIELD | DirtyMask.GOLD
_MOVE_MASK = DirtyMask.FIELD | DirtyMask.BENCH


def dirty_mask_for_action(action_type: str) -> DirtyMask:
    act = str(action_type or "").strip().lower()
    if not act or any(tok in act for tok in _IDLE_TOKENS): return DirtyMask.NONE
    for tokens, mask in _MASK_RULES:
        if any(tok in act for tok in tokens): return mask
    if "buy" in act: return _BUY_MASK
    return _MOVE_MASK if any(tok in act for tok in _MOVE_TOKENS) else DirtyMask.ALL


def _norm_entry(entry: Any) -> Tuple[str, float]:
    if isinstance(entry, tuple) and len(entry) >= 2: return str(entry[0] or "").strip(), _float(entry[1], 0.80)
    return str(entry or "").strip(), 0.80


class MultiFrameEquipConsensus:
    def __init__(self, *, window_size: int = 3, min_votes: int = 2, min_conf_threshold: float = 0.65,
                 high_conf_threshold: float = 0.88, max_items_per_role: int = 3) -> None:
        self._lock = threading.RLock()
        self.window_size = max(1, int(window_size))
        self.min_votes = max(1, min(int(min_votes), self.window_size))
        self.min_conf_threshold = float(min_conf_threshold)
        self.high_conf_threshold = float(high_conf_threshold)
        self.max_items_per_role = max(1, int(max_items_per_role))
        self._history: Dict[str, Deque[Tuple[Tuple[str, float], ...]]] = {}
        self._confirmed: Dict[str, List[str]] = {}

    def reset(self) -> None:
        with self._lock: self._history.clear(); self._confirmed.clear()

    def invalidate_role(self, role_key: str) -> None:
        rk = str(role_key or "").strip()
        if rk:
            with self._lock: self._history.pop(rk, None); self._confirmed.pop(rk, None)

    def invalidate_all(self) -> None:
        with self._lock: self._history.clear()

    def get_confirmed(self, role_key: str) -> List[str]:
        rk = str(role_key or "").strip()
        if not rk: return []
        with self._lock: return list(self._confirmed.get(rk, ()))

    def snapshot_confirmed(self) -> Dict[str, List[str]]:
        with self._lock: return {k: list(v) for k, v in self._confirmed.items() if v}

    def observe_role(self, role_key: str, observations: Sequence[Tuple[str, float] | str], *,
                     force_commit: bool = False) -> List[str]:
        rk = str(role_key or "").strip()
        if not rk: return []
        obs = tuple((name, conf) for name, conf in map(_norm_entry, observations or ())
                    if name and name.lower() not in _NULL_NAMES and conf >= self.min_conf_threshold)
        with self._lock:
            dq = self._history.get(rk)
            if dq is None:
                dq = collections.deque(maxlen=self.window_size)
                self._history[rk] = dq
            dq.append(obs)
            votes: Dict[str, int] = {}
            mult: Dict[str, int] = {}
            peak: Dict[str, float] = {}
            order: List[str] = []
            for frame in dq:
                per = collections.Counter(name for name, _ in frame)
                for name, conf in frame:
                    if conf > peak.get(name, 0.0): peak[name] = conf
                    if name not in votes: order.append(name)
                for name, cnt in per.items():
                    votes[name] = votes.get(name, 0) + 1
                    if cnt > mult.get(name, 0): mult[name] = cnt
            out: List[str] = []
            for name in order:
                seen = force_commit or votes.get(name, 0) >= self.min_votes
                if seen or peak.get(name, 0.0) >= self.high_conf_threshold:
                    out.extend([name] * (mult.get(name, 1) if seen else 1))
                    if len(out) >= self.max_items_per_role:
                        out = out[: self.max_items_per_role]
                        break
            if out or force_commit or (len(dq) >= self.min_votes and not any(dq)): self._confirmed[rk] = list(out)
            return list(self._confirmed.get(rk, ()))

    def observe_frame(self, role_observations: Mapping[str, Sequence[Tuple[str, float] | str]], *,
                      force_commit: bool = False) -> Dict[str, List[str]]:
        return {str(rk): self.observe_role(str(rk), obs, force_commit=force_commit)
                for rk, obs in (role_observations or {}).items()}


__all__ = ["DirtyMask", "MultiFrameEquipConsensus", "dirty_mask_for_action"]