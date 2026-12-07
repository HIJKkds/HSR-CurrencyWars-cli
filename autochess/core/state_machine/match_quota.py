# -*- coding: utf-8 -*-
"""match_quota.py - Quantitative match-count tracker shared by auto-runner and Agent Bridge.

Semantics:
- `target_matches <= 0` means unlimited matches.
- Starting a run counts the current/upcoming match as `matches_started = 1`.
- Smart first-lobby exemption: if the program starts at the lobby screen (before any
  in-match state has been observed), the very first rising edge of a lobby start
  button (`btn_battle` matching `ui_keywords.yaml:lobby.start_game_keywords`) is
  exempted from incrementing `matches_started` so match #1 is not double-counted.
  If the program starts mid-match (an in-match state is observed first), the exemption
  is consumed immediately so returning to the lobby after match #1 counts as match #2.
- Edge-triggered debounce: consecutive frames showing the same lobby start button
  count as a single event until the screen leaves the lobby (`leave_frames` consecutive
  non-lobby frames or entering an in-match state).
- When `target_matches > 0` and a new lobby start event would begin match `n + 1`
  (`matches_started >= target_matches`), `quota_reached` latches to `True` and callers
  must block clicking the start button (auto-runner pauses; Agent mode treats it as
  a session stop signal).
"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from core.infra.config import get_data_dir
from core.season.repository import get_data_repository

DEFAULT_QUOTA_TTL_S = 4 * 3600.0


def default_match_quota_path() -> Path:
    return Path(get_data_dir()) / "runtime_match_quota.json"

_CLEAN_RE = re.compile(r"[\s「」『』“”\"'《》【】\[\]()（）:：·•・,，。!！\?？]+")

_IN_MATCH_STATE_IDS = frozenset({
    "shop_decision",
    "combat",
    "boss_preview",
    "env_select",
    "strategy_select",
    "protagonist_select",
    "special_multi_select",
    "supply",
    "encounter",
    "tea_break",
    "settlement",
})


def _load_lobby_keywords() -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    repo = get_data_repository()
    lobby_kw = repo.get_ui_keywords("lobby") or {}
    combat_kw = repo.get_ui_keywords("combat") or {}
    settle_kw = repo.get_ui_keywords("settlement") or {}
    start_kws = tuple(k for k in (lobby_kw.get("start_game_keywords") or ()) if k)
    exclude_kws = tuple(
        k
        for k in (
            tuple(settle_kw.get("advance_keywords") or ())
            + tuple(combat_kw.get("battle_start_keywords") or ())
            + tuple(combat_kw.get("battle_in_action_keywords") or ())
        )
        if k
    )
    return start_kws, exclude_kws


def find_lobby_start_button(
    ctx: Any,
    *,
    start_kws: Optional[Sequence[str]] = None,
    exclude_kws: Optional[Sequence[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Return the matched `btn_battle` detection if the current frame shows a lobby start button."""
    dets = getattr(ctx, "detections", None) or []
    battle_btns = [d for d in dets if isinstance(d, dict) and d.get("class_name") == "btn_battle"]
    if not battle_btns:
        return None
    if start_kws is None or exclude_kws is None:
        loaded_start, loaded_excl = _load_lobby_keywords()
        start_kws = loaded_start if start_kws is None else start_kws
        exclude_kws = loaded_excl if exclude_kws is None else exclude_kws
    if not start_kws:
        return None
    try:
        from core.state_machine.subtasks import extract_detection_ocr_text
    except Exception:
        extract_detection_ocr_text = None  # type: ignore[assignment]

    for btn in battle_btns:
        raw_txt = ""
        if extract_detection_ocr_text is not None:
            try:
                raw_txt = str(extract_detection_ocr_text(btn, ctx) or "")
            except Exception:
                raw_txt = ""
        if not raw_txt:
            raw_txt = str(btn.get("ocr_text") or btn.get("text") or "")
        cleaned = _CLEAN_RE.sub("", raw_txt)
        if not cleaned:
            continue
        if any(ex in cleaned for ex in exclude_kws if ex):
            continue
        if any(kw in cleaned for kw in start_kws if kw):
            return btn
    return None


def _normalize_state_id(state_id: Any) -> str:
    if state_id is None:
        return ""
    val = getattr(state_id, "value", state_id)
    return str(val or "").strip().lower()


class MatchQuotaTracker:
    """Thread-safe quantitative match counter using rising-edge lobby start detection."""

    def __init__(
        self,
        target_matches: int = 0,
        *,
        leave_frames: int = 2,
        persist_path: Optional[Path | str] = None,
        ttl_s: float = DEFAULT_QUOTA_TTL_S,
    ) -> None:
        self._lock = threading.RLock()
        self._leave_frames = max(1, int(leave_frames))
        self._persist_path: Optional[Path] = Path(persist_path) if persist_path is not None else None
        self._ttl_s: float = float(ttl_s)
        self.target_matches: int = max(0, int(target_matches or 0))
        self.matches_started: int = 1
        self.lobby_start_seen_count: int = 0
        self.quota_reached: bool = False
        self.stop_reason: str = ""
        self._first_lobby_exempt_available: bool = True
        self._in_lobby_edge: bool = False
        self._non_lobby_streak: int = 0
        if self._persist_path is not None and self.target_matches == 0:
            self._load_persisted()

    def _load_persisted(self) -> None:
        if self._persist_path is None or not self._persist_path.exists():
            return
        try:
            data = json.loads(self._persist_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return
            saved_ts = float(data.get("updated_at") or 0.0)
            if self._ttl_s > 0.0 and (time.time() - saved_ts) > self._ttl_s:
                return
            self.target_matches = max(0, int(data.get("target_matches") or 0))
            self.matches_started = max(1, int(data.get("matches_started") or 1))
            self.lobby_start_seen_count = max(0, int(data.get("lobby_start_seen_count") or 0))
            self.quota_reached = bool(data.get("quota_reached", False))
            self.stop_reason = str(data.get("stop_reason") or "")
            self._first_lobby_exempt_available = bool(data.get("first_lobby_exempt_available", True))
        except Exception:
            return

    def _save_persisted(self) -> None:
        if self._persist_path is None:
            return
        try:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "updated_at": round(time.time(), 3),
                "target_matches": int(self.target_matches),
                "matches_started": int(self.matches_started),
                "lobby_start_seen_count": int(self.lobby_start_seen_count),
                "quota_reached": bool(self.quota_reached),
                "stop_reason": str(self.stop_reason or ""),
                "first_lobby_exempt_available": bool(self._first_lobby_exempt_available),
            }
            tmp = self._persist_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._persist_path)
        except Exception:
            return

    def reset(self, target_matches: Optional[int] = None) -> Dict[str, Any]:
        """Reset counters for a fresh run (counts initial match as 1)."""
        with self._lock:
            if target_matches is not None:
                self.target_matches = max(0, int(target_matches or 0))
            self.matches_started = 1
            self.lobby_start_seen_count = 0
            self.quota_reached = False
            self.stop_reason = ""
            self._first_lobby_exempt_available = True
            self._in_lobby_edge = False
            self._non_lobby_streak = 0
            self._save_persisted()
            return self.snapshot()

    def set_target(self, target_matches: int, *, reset_counters: bool = True) -> Dict[str, Any]:
        """Configure target match quota (`0` disables limit)."""
        with self._lock:
            new_target = max(0, int(target_matches or 0))
            if reset_counters:
                return self.reset(new_target)
            self.target_matches = new_target
            if self.target_matches <= 0:
                self.quota_reached = False
                self.stop_reason = ""
            self._save_persisted()
            return self.snapshot()

    def note_state(self, state_id: Any) -> Dict[str, Any]:
        """Record a resolved state_id without fabricating a non-lobby frame.

        Only in-match states consume the initial lobby exemption and clear lobby edge/debounce state.
        """
        norm_state = _normalize_state_id(state_id)
        with self._lock:
            changed = False
            if norm_state in _IN_MATCH_STATE_IDS:
                if self._first_lobby_exempt_available:
                    changed = True
                self._first_lobby_exempt_available = False
                self._in_lobby_edge = False
                self._non_lobby_streak = 0
            if changed:
                self._save_persisted()
            return self.snapshot()

    def observe(
        self,
        ctx: Any,
        *,
        state_id: Any = None,
        lobby_btn_override: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Update tracker from one perceived frame and return current quota snapshot."""
        norm_state = _normalize_state_id(state_id)
        if lobby_btn_override is not None:
            has_lobby_btn = bool(lobby_btn_override)
        else:
            has_lobby_btn = find_lobby_start_button(ctx) is not None

        with self._lock:
            changed = False
            if not has_lobby_btn:
                if norm_state in _IN_MATCH_STATE_IDS:
                    if self._first_lobby_exempt_available:
                        changed = True
                    self._first_lobby_exempt_available = False
                    self._in_lobby_edge = False
                    self._non_lobby_streak = 0
                elif self._in_lobby_edge:
                    self._non_lobby_streak += 1
                    if self._non_lobby_streak >= self._leave_frames:
                        self._in_lobby_edge = False
                        self._non_lobby_streak = 0
                if changed:
                    self._save_persisted()
                return self.snapshot(lobby_start_visible=False)

            # Lobby start button is visible on this frame
            self._non_lobby_streak = 0
            if not self._in_lobby_edge:
                self._in_lobby_edge = True
                self.lobby_start_seen_count += 1
                changed = True
                if self._first_lobby_exempt_available:
                    self._first_lobby_exempt_available = False
                else:
                    if self.target_matches > 0 and self.matches_started >= self.target_matches:
                        self.quota_reached = True
                        self.stop_reason = "target_matches_reached"
                    else:
                        self.matches_started += 1
            if changed:
                self._save_persisted()

            return self.snapshot(lobby_start_visible=True)

    def snapshot(self, *, lobby_start_visible: Optional[bool] = None) -> Dict[str, Any]:
        with self._lock:
            out: Dict[str, Any] = {
                "target_matches": int(self.target_matches),
                "matches_started": int(self.matches_started),
                "lobby_start_seen_count": int(self.lobby_start_seen_count),
                "quota_reached": bool(self.quota_reached),
                "stop_reason": str(self.stop_reason or ""),
            }
            if lobby_start_visible is not None:
                out["lobby_start_visible"] = bool(lobby_start_visible)
            return out
