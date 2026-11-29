# -*- coding: utf-8 -*-
"""
core/perception/_recognizer/slot_temporal_tracker.py - L3 跨帧时序投票 & 槽位身份迟滞锁

实机日志中 zgnqg <-> kldl <-> bl、jy <-> shen <-> jq 反复拖拽的根因不是「单帧识别错」，
而是「同一槽位在相邻帧给出不同 Top1，决策层每帧都跟着改」。本模块提供跨帧身份迟滞：

1. 按归一化空间坐标分桶（默认 5.5% 画面宽高一个桶，兼容 1080p / 2K / 4K）；
2. 槽位已稳定锁定 A 时，若观测到 B：
   - 仅当 B 具备高置信 + 高 Margin（默认 sim >= 0.88 且 margin >= 0.16）
     或 连续 2 帧观测一致为 B，才切换锁定；
   - 否则保留 A，并置 temporal_stabilized=True，彻底消除单帧闪烁导致的来回拖拽；
3. 槽位变空 / 连续多帧消失 / 离开备战界面超时 / 对局切换 => 自动清理，杜绝跨回合残留旧身份。
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

logger = logging.getLogger("LiveGameRecognizer")

_EMPTY_NAMES = frozenset({"", "empty", "none", "null", "unknown"})

DEFAULT_SWITCH_SIM = 0.88
DEFAULT_SWITCH_MARGIN = 0.16
DEFAULT_SWITCH_PROB = 0.90
DEFAULT_SWITCH_COS_GAP = 0.10
DEFAULT_CONFIRM_FRAMES = 2
DEFAULT_BUCKET = 0.055
DEFAULT_EMPTY_CLEAR_FRAMES = 2
DEFAULT_STALE_SECONDS = 20.0
DEFAULT_MAX_SLOTS = 64


def is_empty_identity(name: Any) -> bool:
    """判断识别结果是否等价于「空槽」。"""
    s = str(name or "").strip()
    if not s:
        return True
    low = s.lower()
    if low in _EMPTY_NAMES or "empty" in low:
        return True
    for token in _EMPTY_NAMES:
        if token and s == token:
            return True
    return False


def normalize_bucket_key(
    class_name: str,
    cx: float,
    cy: float,
    frame_w: float,
    frame_h: float,
    bucket: float = DEFAULT_BUCKET,
) -> Tuple[str, int, int]:
    """把像素坐标归一化为 (类别, 列桶, 行桶)；分辨率无关。"""
    w = float(frame_w) if frame_w else 0.0
    h = float(frame_h) if frame_h else 0.0
    if w <= 0.0 or h <= 0.0:
        return (str(class_name or ""), -1, -1)
    step = max(0.01, float(bucket))
    col = int(round((float(cx) / w) / step))
    row = int(round((float(cy) / h) / step))
    return (str(class_name or ""), col, row)


class SlotTemporalTracker:
    """槽位身份迟滞锁（线程安全）。"""

    def __init__(
        self,
        *,
        switch_sim: float = DEFAULT_SWITCH_SIM,
        switch_margin: float = DEFAULT_SWITCH_MARGIN,
        switch_prob: float = DEFAULT_SWITCH_PROB,
        switch_cos_gap: float = DEFAULT_SWITCH_COS_GAP,
        confirm_frames: int = DEFAULT_CONFIRM_FRAMES,
        bucket: float = DEFAULT_BUCKET,
        empty_clear_frames: int = DEFAULT_EMPTY_CLEAR_FRAMES,
        stale_seconds: float = DEFAULT_STALE_SECONDS,
        max_slots: int = DEFAULT_MAX_SLOTS,
    ) -> None:
        self.switch_sim = float(switch_sim)
        self.switch_margin = float(switch_margin)
        self.switch_prob = float(switch_prob)
        self.switch_cos_gap = float(switch_cos_gap)
        self.confirm_frames = max(1, int(confirm_frames))
        self.bucket = float(bucket)
        self.empty_clear_frames = max(1, int(empty_clear_frames))
        self.stale_seconds = float(stale_seconds)
        self.max_slots = max(4, int(max_slots))
        self._lock = threading.RLock()
        self._slots: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
        self._idle_since: Optional[float] = None
        self._generation: int = 0
        self._frame_shape: Optional[Tuple[int, int]] = None
        self.stats: Dict[str, int] = {"switch": 0, "stabilized": 0, "reset": 0, "expired": 0}

    # -- 生命周期 ---------------------------------------------------------
    def reset(self, reason: str = "") -> None:
        """清空全部槽位锁定（对局切换 / 界面大幅切变 / 手动重置）。"""
        with self._lock:
            had = bool(self._slots)
            self._slots.clear()
            self._idle_since = None
            self._generation += 1
            if had:
                self.stats["reset"] += 1
                logger.debug("SlotTemporalTracker 重置: %s", reason or "manual")

    def begin_frame(self, frame_w: float, frame_h: float, *, ts: Optional[float] = None) -> None:
        """帧级入口：分辨率突变（窗口缩放 / 换分辨率）自动清空，避免旧桶错位。"""
        shape = (int(frame_w or 0), int(frame_h or 0))
        with self._lock:
            prev = self._frame_shape
            if prev is None:
                self._frame_shape = shape
                self._expire_locked(ts)
                return
            if prev != shape and prev[0] > 0 and shape[0] > 0:
                ratio = max(shape[0] / float(prev[0]), prev[0] / float(shape[0]))
                ratio_y = max(shape[1] / float(prev[1]), prev[1] / float(shape[1])) if prev[1] and shape[1] else 1.0
                if max(ratio, ratio_y) >= 1.15:
                    self._slots.clear()
                    self._generation += 1
                    self.stats["reset"] += 1
            self._frame_shape = shape
            self._expire_locked(ts)

    def _expire_locked(self, ts: Optional[float]) -> None:
        now = float(ts) if ts is not None else time.time()
        if self._idle_since is not None and (now - self._idle_since) >= self.stale_seconds:
            if self._slots:
                self._slots.clear()
                self.stats["expired"] += 1
                logger.debug("SlotTemporalTracker 空闲超时清理全部槽位锁定")
            self._idle_since = None
            return
        stale = [
            key
            for key, st in self._slots.items()
            if (now - float(st.get("last_ts", now))) >= self.stale_seconds
        ]
        for key in stale:
            self._slots.pop(key, None)
            self.stats["expired"] += 1

    # -- 观测 -------------------------------------------------------------
    def observe(
        self,
        key: Tuple[str, int, int],
        observed_name: Optional[str],
        *,
        similarity: float = 0.0,
        margin: float = 0.0,
        cos_gap: Optional[float] = None,
        prob: Optional[float] = None,
        backend: Optional[str] = None,
        empty: bool = False,
        ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        """记录一次槽位观测，返回迟滞决策。

        返回字段：
        - name: 最终采用的槽位身份（可能仍是旧锁定 A）；
        - raw_name: 本帧原始观测；
        - locked: 是否已有生效锁定；
        - switched: 本帧是否发生了身份切换；
        - temporal_stabilized: 本帧是否被迟滞逻辑否决（保留旧身份）；
        - reason: 决策原因。
        """
        now = float(ts) if ts is not None else time.time()
        name = "" if empty else str(observed_name or "").strip()
        considered_empty = bool(empty) or is_empty_identity(name)
        with self._lock:
            self._expire_locked(now)
            st = self._slots.get(key)
            if st is None:
                if considered_empty:
                    return {
                        "name": "",
                        "raw_name": name,
                        "locked": False,
                        "switched": False,
                        "temporal_stabilized": False,
                        "reason": "empty_unlocked",
                    }
                if len(self._slots) >= self.max_slots:
                    oldest = min(self._slots.items(), key=lambda kv: kv[1].get("last_ts", 0.0))
                    self._slots.pop(oldest[0], None)
                self._slots[key] = {
                    "name": name,
                    "votes": {name: 1},
                    "pending": None,
                    "pending_count": 0,
                    "absent": 0,
                    "last_ts": now,
                    "locked_at": now,
                    "sim": float(similarity),
                    "margin": float(margin),
                    "switches": 0,
                }
                self._idle_since = None
                return {
                    "name": name,
                    "raw_name": name,
                    "locked": False,
                    "switched": False,
                    "temporal_stabilized": False,
                    "reason": "first_lock",
                }

            st["last_ts"] = now
            self._idle_since = None
            locked_name = str(st.get("name") or "")
            votes = st.get("votes")
            if not isinstance(votes, dict):
                votes = {}
                st["votes"] = votes

            if considered_empty:
                st["absent"] = int(st.get("absent", 0)) + 1
                st["pending"] = None
                st["pending_count"] = 0
                if st["absent"] >= self.empty_clear_frames:
                    votes.clear()
                    self._slots.pop(key, None)
                    return {
                        "name": "",
                        "raw_name": "",
                        "locked": False,
                        "switched": False,
                        "temporal_stabilized": False,
                        "reason": "empty_clear",
                    }
                return {
                    "name": locked_name,
                    "raw_name": "",
                    "locked": bool(locked_name),
                    "switched": False,
                    "temporal_stabilized": bool(locked_name),
                    "reason": "empty_pending",
                }

            st["absent"] = 0
            votes[name] = int(votes.get(name, 0)) + 1
            while len(votes) > 12:
                votes.pop(min(votes, key=lambda k: votes[k]))

            if not locked_name:
                st["name"] = name
                st["pending"] = None
                st["pending_count"] = 0
                st["sim"] = float(similarity)
                st["margin"] = float(margin)
                return {
                    "name": name,
                    "raw_name": name,
                    "locked": False,
                    "switched": False,
                    "temporal_stabilized": False,
                    "reason": "relock",
                }

            if name == locked_name:
                st["pending"] = None
                st["pending_count"] = 0
                st["sim"] = float(similarity)
                st["margin"] = float(margin)
                return {
                    "name": locked_name,
                    "raw_name": name,
                    "locked": True,
                    "switched": False,
                    "temporal_stabilized": False,
                    "reason": "hold_same",
                }

            use_cos_gap_lock = cos_gap is not None or str(backend or "").strip().lower() == "arcface_onnx"
            if use_cos_gap_lock:
                eff_gap = float(cos_gap if cos_gap is not None else 0.0)
                eff_prob = float(prob if prob is not None else similarity)
                strong = eff_gap >= self.switch_cos_gap and eff_prob >= self.switch_prob
            else:
                strong = float(similarity) >= self.switch_sim and float(margin) >= self.switch_margin
            if st.get("pending") == name:
                st["pending_count"] = int(st.get("pending_count", 0)) + 1
            else:
                st["pending"] = name
                st["pending_count"] = 1
            if strong or int(st.get("pending_count", 0)) >= self.confirm_frames:
                st["name"] = name
                st["pending"] = None
                st["pending_count"] = 0
                st["switches"] = int(st.get("switches", 0)) + 1
                st["sim"] = float(similarity)
                st["margin"] = float(margin)
                self.stats["switch"] += 1
                return {
                    "name": name,
                    "raw_name": name,
                    "locked": True,
                    "switched": True,
                    "temporal_stabilized": False,
                    "reason": "switch_strong" if strong else "switch_confirmed",
                }

            self.stats["stabilized"] += 1
            return {
                "name": locked_name,
                "raw_name": name,
                "locked": True,
                "switched": False,
                "temporal_stabilized": True,
                "reason": "hold_locked",
            }

    # -- 帧结束 -----------------------------------------------------------
    def end_frame(
        self,
        observed_keys: Optional[Iterable[Tuple[str, int, int]]] = None,
        *,
        ts: Optional[float] = None,
    ) -> None:
        """帧结束时调用：未被观测到的槽位累计缺席，用于「槽位变空 / 离开备战界面」自动清理。"""
        now = float(ts) if ts is not None else time.time()
        seen: Set[Tuple[str, int, int]] = set(observed_keys or ())
        with self._lock:
            if not seen:
                if self._idle_since is None:
                    self._idle_since = now
                else:
                    self._expire_locked(now)
                return
            self._idle_since = None
            for key in list(self._slots.keys()):
                if key in seen:
                    continue
                st = self._slots[key]
                st["absent"] = int(st.get("absent", 0)) + 1
                if st["absent"] >= max(self.empty_clear_frames * 2, 4):
                    self._slots.pop(key, None)
            self._expire_locked(now)

    # -- 查询 -------------------------------------------------------------
    def locked_name(self, key: Tuple[str, int, int]) -> Optional[str]:
        with self._lock:
            st = self._slots.get(key)
            return str(st.get("name") or "") if st else None

    def snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            out: List[Dict[str, Any]] = []
            for key, st in self._slots.items():
                out.append(
                    {
                        "key": key,
                        "name": st.get("name"),
                        "pending": st.get("pending"),
                        "pending_count": st.get("pending_count"),
                        "switches": st.get("switches"),
                        "last_ts": st.get("last_ts"),
                    }
                )
            return out

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def __len__(self) -> int:
        with self._lock:
            return len(self._slots)


__all__ = [
    "SlotTemporalTracker",
    "normalize_bucket_key",
    "is_empty_identity",
    "DEFAULT_SWITCH_SIM",
    "DEFAULT_SWITCH_MARGIN",
    "DEFAULT_CONFIRM_FRAMES",
    "DEFAULT_BUCKET",
]
