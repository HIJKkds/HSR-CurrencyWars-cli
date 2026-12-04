# -*- coding: utf-8 -*-
"""overlay_feed.py - Agent 思维链/输出悬浮窗实时数据总线（Tauri HUD 唯一数据源）。

零 GUI 依赖：守护进程内存环形队列 + HTTP 轮询，同时落盘 logs/cw_overlay_feed.json 供离线兜底；
线程安全，最多保留 100 条，避免 I/O 抖动。
"""
from __future__ import annotations

import json, threading, time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, Optional

from core.infra.atomic_io import atomic_write_json
from core.infra.config import get_project_root

MAX_FEED_ENTRIES = 100
_HUD_KEYS = ("stage", "gold", "hp", "current_pop", "max_pop", "in_action", "modal_title")


def get_overlay_feed_path() -> Path:
    return Path(get_project_root()) / "logs" / "cw_overlay_feed.json"


def get_overlay_state_path() -> Path:
    return Path(get_project_root()) / "logs" / "cw_agent_overlay.json"


def _clip_text(val: Any, max_len: int = 1200) -> str:
    s = "" if val is None else str(val).strip()
    return (s[: max_len - 1].rstrip() + "…") if len(s) > max_len else s


def _entry_view(entry: Dict[str, Any]) -> Dict[str, Any]:
    """对外只读视图：剔除内部折叠字段（_base_action）。"""
    return {k: v for k, v in entry.items() if not str(k).startswith("_")}


def _clock(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S")


def _feed_payload(data: Dict[str, Any], since: int = 0) -> Dict[str, Any]:
    """把内存/磁盘快照统一整形为悬浮窗消费的 payload（同一份 JSON 契约）。"""
    entries = [e for e in (data.get("entries") or []) if isinstance(e, dict)]
    return { "ok": True,
        "seq": int(data.get("seq") or 0), "updated_at": round(float(data.get("updated_at") or 0.0), 3),
        "latest_thinking": str(data.get("latest_thinking") or ""), "latest_next_plan": str(data.get("latest_next_plan") or ""),
        "latest_output": str(data.get("latest_output") or ""), "hud": dict(data.get("hud") or {}) if isinstance(data.get("hud"), dict) else {},
        "entries": [e for e in entries if int(e.get("seq", 0)) > int(since)], }


class OverlayFeedStore:
    """线程安全的 Agent 思考链、下一步计划、输出与 HUD 同步存储。"""

    def __init__(self, *, persist_path: Optional[Path] = None, max_entries: int = MAX_FEED_ENTRIES) -> None:
        self._lock = threading.RLock()
        self._seq: int = 0
        self._entries: Deque[Dict[str, Any]] = deque(maxlen=max(10, int(max_entries)))
        self._latest_thinking = self._latest_next_plan = self._latest_output = ""
        self._hud: Dict[str, Any] = {}
        self._updated_at: float = time.time()
        self._persist_path: Optional[Path] = persist_path

    def _persist_locked(self) -> None:
        if self._persist_path is None:
            return
        try:
            atomic_write_json(self._persist_path, self._build_snapshot_locked(since=0), indent=None, fsync=False)
        except Exception:
            pass

    def _build_snapshot_locked(self, since: int = 0) -> Dict[str, Any]:
        return _feed_payload({ "seq": self._seq, "updated_at": self._updated_at, "hud": self._hud,
            "latest_thinking": self._latest_thinking, "latest_next_plan": self._latest_next_plan,
            "latest_output": self._latest_output, "entries": [_entry_view(e) for e in self._entries], }, since=since)

    def _collapse_wait_locked(self, a_txt: str, now: float) -> Optional[Dict[str, Any]]:
        """折叠连续重复的纯等待心跳（如 60 次「等待 2.00s」），防止真实思考被挤出悬浮窗。"""
        prev = self._entries[-1] if self._entries else None
        if prev is None or not a_txt.startswith("等待 "):
            return None
        if prev.get("kind") != "action" or any(prev.get(k) for k in ("thinking", "next_plan", "output")):
            return None
        if not str(prev.get("action") or "").startswith("等待 "):
            return None
        cnt = int(prev.get("repeat_count") or 1) + 1
        base_act = str(prev.get("_base_action") or prev.get("action") or a_txt)
        self._seq += 1
        self._updated_at = now
        prev.update(seq=self._seq, ts=round(now, 3), time_str=_clock(now), repeat_count=cnt, _base_action=base_act, action=f"{base_act} ×{cnt}")
        self._persist_locked()
        return {"ok": True, "seq": self._seq, "collapsed": True, "entry": dict(prev)}

    def push(self, *, thinking: str = "", next_plan: str = "", output: str = "", action: str = "",
             kind: str = "", ok: Optional[bool] = None, dry_run: Optional[bool] = None) -> Dict[str, Any]:
        t_txt, p_txt = _clip_text(thinking, 1200), _clip_text(next_plan, 500)
        o_txt, a_txt = _clip_text(output, 1200), _clip_text(action, 240)
        if not (t_txt or p_txt or o_txt or a_txt):
            with self._lock:
                return {"ok": True, "seq": self._seq, "skipped": True}
        resolved_kind = str(kind or "").strip().lower()
        if not resolved_kind:
            if a_txt and not (t_txt or p_txt or o_txt):
                resolved_kind = "action"
            elif o_txt and not (t_txt or p_txt):
                resolved_kind = "output"
            else:
                resolved_kind = "thought"
        now = time.time()
        with self._lock:
            if resolved_kind == "action" and not (t_txt or p_txt or o_txt):
                collapsed = self._collapse_wait_locked(a_txt, now)
                if collapsed is not None:
                    return collapsed
            self._seq += 1
            self._updated_at = now
            entry: Dict[str, Any] = {"seq": self._seq, "ts": round(now, 3), "time_str": _clock(now), "kind": resolved_kind}
            if t_txt:
                entry["thinking"] = self._latest_thinking = t_txt
            if p_txt:
                entry["next_plan"] = self._latest_next_plan = p_txt
            if o_txt:
                entry["output"] = self._latest_output = o_txt
            if a_txt:
                entry["action"] = a_txt
            if ok is not None:
                entry["ok"] = bool(ok)
            if dry_run is not None:
                entry["dry_run"] = bool(dry_run)
            self._entries.append(entry)
            self._persist_locked()
            return {"ok": True, "seq": self._seq, "entry": _entry_view(entry)}

    def update_hud(self, obs_or_status: Dict[str, Any]) -> None:
        if not isinstance(obs_or_status, dict):
            return
        with self._lock:
            hud_src = obs_or_status.get("hud") if isinstance(obs_or_status.get("hud"), dict) else {}
            state_src = obs_or_status.get("state") if isinstance(obs_or_status.get("state"), dict) else {}
            incoming = {k: hud_src[k] for k in _HUD_KEYS if hud_src.get(k) is not None}
            if state_src.get("id"):
                incoming["state_id"] = state_src["id"]
            for key in ("admin", "dry_run"):
                if obs_or_status.get(key) is not None:
                    incoming[key] = bool(obs_or_status[key])
            changed = {k: v for k, v in incoming.items() if self._hud.get(k) != v}
            if changed:
                self._hud.update(changed)
                self._updated_at = time.time()
                self._persist_locked()

    def clear(self) -> Dict[str, Any]:
        with self._lock:
            self._entries.clear()
            self._latest_thinking = self._latest_next_plan = self._latest_output = ""
            self._updated_at = time.time()
            self._persist_locked()
            return {"ok": True, "seq": self._seq, "cleared": True}

    def snapshot(self, *, since: int = 0) -> Dict[str, Any]:
        with self._lock:
            return self._build_snapshot_locked(since=since)


def push_file_feed_fallback(*, thinking: str = "", next_plan: str = "", output: str = "",
                            action: str = "", kind: str = "", persist_path: Optional[Path] = None) -> Dict[str, Any]:
    """当常驻守护进程未运行时，直接原子更新本地 feed 文件供悬浮窗读取。"""
    path = persist_path or get_overlay_feed_path()
    store = OverlayFeedStore(persist_path=path)
    old = read_file_feed_snapshot(since=0, persist_path=path) or {}
    store._seq = int(old.get("seq") or 0)
    store._latest_thinking = str(old.get("latest_thinking") or "")
    store._latest_next_plan = str(old.get("latest_next_plan") or "")
    store._latest_output = str(old.get("latest_output") or "")
    store._hud = dict(old.get("hud") or {})
    for item in old.get("entries") or []:
        if isinstance(item, dict):
            store._entries.append(item)
    return store.push(thinking=thinking, next_plan=next_plan, output=output, action=action, kind=kind)


def read_file_feed_snapshot(*, since: int = 0, persist_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    path = persist_path or get_overlay_feed_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return _feed_payload(data, since=since) if isinstance(data, dict) else None


__all__ = [ "MAX_FEED_ENTRIES", "OverlayFeedStore", "get_overlay_feed_path", "get_overlay_state_path",
    "push_file_feed_fallback", "read_file_feed_snapshot", ]
