# -*- coding: utf-8 -*-
"""
core/decision/mechanics/equip_consensus.py - Generic multi-frame visual equipment consensus
and action-semantic Dirty-ROI mask tracker (Layer II domain-agnostic mechanics).
"""
from __future__ import annotations

import collections
import threading
from enum import IntFlag
from typing import Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


class DirtyMask(IntFlag):
    """Bitmask of screen/state regions invalidated by a simulated input action."""

    NONE = 0
    SHOP = 1 << 0
    BENCH = 1 << 1
    FIELD = 1 << 2
    EQUIP = 1 << 3
    GOLD = 1 << 4
    STAGE = 1 << 5
    ALL = SHOP | BENCH | FIELD | EQUIP | GOLD | STAGE


def dirty_mask_for_action(action_type: str) -> DirtyMask:
    """Map an executed state-machine action_type to the minimal DirtyMask regions requiring refresh."""
    act = str(action_type or "").strip().lower()
    if not act or any(tok in act for tok in ("idle", "wait", "noop", "observe", "skip", "none")):
        return DirtyMask.NONE
    if any(tok in act for tok in ("equip", "synth", "reforge", "click_item", "wrench", "anvil")):
        return DirtyMask.EQUIP | DirtyMask.FIELD
    if any(tok in act for tok in ("buy_exp", "level_up", "exp")):
        return DirtyMask.GOLD | DirtyMask.STAGE | DirtyMask.FIELD
    if any(tok in act for tok in ("refresh", "reroll")):
        return DirtyMask.SHOP | DirtyMask.GOLD
    if any(tok in act for tok in ("sell", "evict", "cleanup")):
        return DirtyMask.BENCH | DirtyMask.FIELD | DirtyMask.GOLD
    if "buy" in act:
        return DirtyMask.SHOP | DirtyMask.BENCH | DirtyMask.FIELD | DirtyMask.GOLD
    if any(tok in act for tok in ("swap", "deploy", "move", "row", "place", "drag")):
        return DirtyMask.FIELD | DirtyMask.BENCH
    return DirtyMask.ALL


class MultiFrameEquipConsensus:
    """Sliding-window multi-frame majority-vote filter for visual per-role equipment observations.

    Prevents transient single-frame OCR/DeepMetric flickers from corrupting the match temp table,
    while allowing high-confidence (>= high_conf_threshold) single-frame updates after actions.
    """

    def __init__(
        self,
        *,
        window_size: int = 3,
        min_votes: int = 2,
        min_conf_threshold: float = 0.65,
        high_conf_threshold: float = 0.88,
        max_items_per_role: int = 3,
    ) -> None:
        self._lock = threading.RLock()
        self.window_size = max(1, int(window_size))
        self.min_votes = max(1, min(int(min_votes), self.window_size))
        self.min_conf_threshold = float(min_conf_threshold)
        self.high_conf_threshold = float(high_conf_threshold)
        self.max_items_per_role = max(1, int(max_items_per_role))
        self._history: Dict[str, Deque[Tuple[Tuple[str, float], ...]]] = {}
        self._confirmed: Dict[str, List[str]] = {}

    def reset(self) -> None:
        with self._lock:
            self._history.clear()
            self._confirmed.clear()

    def invalidate_role(self, role_key: str) -> None:
        rk = str(role_key or "").strip()
        if not rk:
            return
        with self._lock:
            self._history.pop(rk, None)
            self._confirmed.pop(rk, None)

    def invalidate_all(self) -> None:
        """Clear sliding history after an equipment action while keeping last confirmed until new votes arrive."""
        with self._lock:
            self._history.clear()

    def observe_role(
        self,
        role_key: str,
        observations: Sequence[Tuple[str, float] | str],
        *,
        force_commit: bool = False,
    ) -> List[str]:
        """Record one frame's visual equipment list for `role_key` and return confirmed consensus list."""
        rk = str(role_key or "").strip()
        if not rk:
            return []

        norm_obs: List[Tuple[str, float]] = []
        for entry in observations or ():
            if isinstance(entry, tuple) and len(entry) >= 2:
                name = str(entry[0] or "").strip()
                try:
                    conf = float(entry[1])
                except (TypeError, ValueError):
                    conf = 0.80
            else:
                name = str(entry or "").strip()
                conf = 0.80
            if not name or name.lower() in ("empty", "none", "null"):
                continue
            if conf < self.min_conf_threshold:
                continue
            norm_obs.append((name, conf))

        with self._lock:
            dq = self._history.get(rk)
            if dq is None:
                dq = collections.deque(maxlen=self.window_size)
                self._history[rk] = dq
            dq.append(tuple(norm_obs))

            # Count frame presence and peak confidence per item across the window
            frame_votes: Dict[str, int] = {}
            max_multiplicity: Dict[str, int] = {}
            peak_conf: Dict[str, float] = {}
            order: List[str] = []

            for frame_items in dq:
                per_frame_cnt: Dict[str, int] = {}
                for it_name, conf in frame_items:
                    per_frame_cnt[it_name] = per_frame_cnt.get(it_name, 0) + 1
                    if conf > peak_conf.get(it_name, 0.0):
                        peak_conf[it_name] = conf
                    if it_name not in frame_votes:
                        order.append(it_name)
                for it_name, cnt in per_frame_cnt.items():
                    frame_votes[it_name] = frame_votes.get(it_name, 0) + 1
                    if cnt > max_multiplicity.get(it_name, 0):
                        max_multiplicity[it_name] = cnt

            confirmed: List[str] = []
            for it_name in order:
                votes = frame_votes.get(it_name, 0)
                pconf = peak_conf.get(it_name, 0.0)
                if force_commit or votes >= self.min_votes or pconf >= self.high_conf_threshold:
                    # Only multiply count when seen repeatedly across frames
                    mult = max_multiplicity.get(it_name, 1) if (force_commit or votes >= self.min_votes) else 1
                    confirmed.extend([it_name] * mult)
                    if len(confirmed) >= self.max_items_per_role:
                        confirmed = confirmed[: self.max_items_per_role]
                        break

            # Require >= min_votes consecutive empty frames to wipe an existing confirmed record
            if confirmed or force_commit or (len(dq) >= self.min_votes and all(len(fr) == 0 for fr in dq)):
                self._confirmed[rk] = list(confirmed)
            return list(self._confirmed.get(rk, ()))

    def observe_frame(
        self,
        role_observations: Mapping[str, Sequence[Tuple[str, float] | str]],
        *,
        force_commit: bool = False,
    ) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for rk, obs in (role_observations or {}).items():
            out[str(rk)] = self.observe_role(str(rk), obs, force_commit=force_commit)
        return out

    def get_confirmed(self, role_key: str) -> List[str]:
        rk = str(role_key or "").strip()
        if not rk:
            return []
        with self._lock:
            return list(self._confirmed.get(rk, ()))

    def snapshot_confirmed(self) -> Dict[str, List[str]]:
        with self._lock:
            return {k: list(v) for k, v in self._confirmed.items() if v}


__all__ = [
    "DirtyMask",
    "MultiFrameEquipConsensus",
    "dirty_mask_for_action",
]
