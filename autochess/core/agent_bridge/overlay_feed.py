# -*- coding: utf-8 -*-
"""
core/agent_bridge/overlay_feed.py - Agent 思维链/输出悬浮窗实时数据总线

设计目标：
- 零 GUI 依赖，供守护进程（内存极速环形队列）与独立悬浮窗（HTTP 轮询 + 文件兜底）共享；
- 即使尚未启动 daemon（或使用 --direct），写入 `logs/cw_overlay_feed.json` 也可被悬浮窗实时读取；
- 线程安全，严格控制文件体积（最多保留 100 条），避免 I/O 抖动。
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from core.infra.atomic_io import atomic_write_json
from core.infra.config import get_project_root

MAX_FEED_ENTRIES = 100


def get_overlay_feed_path() -> Path:
    return Path(get_project_root()) / "logs" / "cw_overlay_feed.json"


def get_overlay_state_path() -> Path:
    return Path(get_project_root()) / "logs" / "cw_agent_overlay.json"


def _clip_text(val: Any, max_len: int = 1200) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    if len(s) > max_len:
        return s[: max_len - 1].rstrip() + "…"
    return s


class OverlayFeedStore:
    """线程安全的 Agent 思考链、下一步计划、输出与 HUD 同步存储。"""

    def __init__(self, *, persist_path: Optional[Path] = None, max_entries: int = MAX_FEED_ENTRIES) -> None:
        self._lock = threading.RLock()
        self._seq: int = 0
        self._entries: Deque[Dict[str, Any]] = deque(maxlen=max(10, int(max_entries)))
        self._latest_thinking: str = ""
        self._latest_next_plan: str = ""
        self._latest_output: str = ""
        self._hud: Dict[str, Any] = {}
        self._updated_at: float = time.time()
        self._persist_path: Optional[Path] = persist_path

    def _persist_locked(self) -> None:
        if self._persist_path is None:
            return
        try:
            payload = self._build_snapshot_locked(since=0)
            atomic_write_json(self._persist_path, payload, indent=None, fsync=False)
        except Exception:
            pass

    def _build_snapshot_locked(self, since: int = 0) -> Dict[str, Any]:
        entries = [e for e in self._entries if int(e.get("seq", 0)) > int(since)]
        return {
            "ok": True,
            "seq": self._seq,
            "updated_at": round(self._updated_at, 3),
            "latest_thinking": self._latest_thinking,
            "latest_next_plan": self._latest_next_plan,
            "latest_output": self._latest_output,
            "hud": dict(self._hud),
            "entries": entries,
        }

    def push(
        self,
        *,
        thinking: str = "",
        next_plan: str = "",
        output: str = "",
        action: str = "",
        kind: str = "",
        ok: Optional[bool] = None,
        dry_run: Optional[bool] = None,
    ) -> Dict[str, Any]:
        t_txt = _clip_text(thinking, 1200)
        p_txt = _clip_text(next_plan, 500)
        o_txt = _clip_text(output, 1200)
        a_txt = _clip_text(action, 240)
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
            # 折叠连续重复的纯等待心跳（如 60 次「等待 2.00s」），防止把 Agent 真实思考与输出挤出悬浮窗
            is_pure_wait = (
                resolved_kind == "action"
                and not (t_txt or p_txt or o_txt)
                and a_txt.startswith("等待 ")
            )
            if is_pure_wait and self._entries:
                prev = self._entries[-1]
                if (
                    prev.get("kind") == "action"
                    and not (prev.get("thinking") or prev.get("next_plan") or prev.get("output"))
                    and str(prev.get("action") or "").startswith("等待 ")
                ):
                    cnt = int(prev.get("repeat_count") or 1) + 1
                    base_act = str(prev.get("_base_action") or prev.get("action") or a_txt)
                    self._seq += 1
                    self._updated_at = now
                    prev["seq"] = self._seq
                    prev["ts"] = round(now, 3)
                    prev["time_str"] = datetime.fromtimestamp(now).strftime("%H:%M:%S")
                    prev["repeat_count"] = cnt
                    prev["_base_action"] = base_act
                    prev["action"] = f"{base_act} ×{cnt}"
                    self._persist_locked()
                    return {"ok": True, "seq": self._seq, "collapsed": True, "entry": dict(prev)}

            self._seq += 1
            self._updated_at = now
            entry: Dict[str, Any] = {
                "seq": self._seq,
                "ts": round(now, 3),
                "time_str": datetime.fromtimestamp(now).strftime("%H:%M:%S"),
                "kind": resolved_kind,
            }
            if t_txt:
                entry["thinking"] = t_txt
                self._latest_thinking = t_txt
            if p_txt:
                entry["next_plan"] = p_txt
                self._latest_next_plan = p_txt
            if o_txt:
                entry["output"] = o_txt
                self._latest_output = o_txt
            if a_txt:
                entry["action"] = a_txt
            if ok is not None:
                entry["ok"] = bool(ok)
            if dry_run is not None:
                entry["dry_run"] = bool(dry_run)

            self._entries.append(entry)
            self._persist_locked()
            return {"ok": True, "seq": self._seq, "entry": dict(entry)}

    def update_hud(self, obs_or_status: Dict[str, Any]) -> None:
        if not isinstance(obs_or_status, dict):
            return
        now = time.time()
        with self._lock:
            hud_src = obs_or_status.get("hud") if isinstance(obs_or_status.get("hud"), dict) else {}
            state_src = obs_or_status.get("state") if isinstance(obs_or_status.get("state"), dict) else {}
            changed = False

            for k in ("stage", "gold", "hp", "current_pop", "max_pop", "in_action", "modal_title"):
                if k in hud_src and hud_src[k] is not None:
                    if self._hud.get(k) != hud_src[k]:
                        self._hud[k] = hud_src[k]
                        changed = True
            if "id" in state_src and state_src["id"]:
                if self._hud.get("state_id") != state_src["id"]:
                    self._hud["state_id"] = state_src["id"]
                    changed = True
            for top_k in ("admin", "dry_run"):
                if top_k in obs_or_status and obs_or_status[top_k] is not None:
                    if self._hud.get(top_k) != obs_or_status[top_k]:
                        self._hud[top_k] = bool(obs_or_status[top_k])
                        changed = True

            if changed:
                self._updated_at = now
                self._persist_locked()

    def clear(self) -> Dict[str, Any]:
        with self._lock:
            self._entries.clear()
            self._latest_thinking = ""
            self._latest_next_plan = ""
            self._latest_output = ""
            self._updated_at = time.time()
            self._persist_locked()
            return {"ok": True, "seq": self._seq, "cleared": True}

    def snapshot(self, *, since: int = 0) -> Dict[str, Any]:
        with self._lock:
            return self._build_snapshot_locked(since=since)


def push_file_feed_fallback(
    *,
    thinking: str = "",
    next_plan: str = "",
    output: str = "",
    action: str = "",
    kind: str = "",
    persist_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """当常驻守护进程未运行时，直接原子更新本地 feed 文件供悬浮窗读取。"""
    path = persist_path or get_overlay_feed_path()
    store = OverlayFeedStore(persist_path=path)
    if path.is_file():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(old, dict):
                store._seq = int(old.get("seq") or 0)
                store._latest_thinking = str(old.get("latest_thinking") or "")
                store._latest_next_plan = str(old.get("latest_next_plan") or "")
                store._latest_output = str(old.get("latest_output") or "")
                if isinstance(old.get("hud"), dict):
                    store._hud = dict(old["hud"])
                for item in old.get("entries") or []:
                    if isinstance(item, dict):
                        store._entries.append(item)
        except Exception:
            pass
    return store.push(
        thinking=thinking,
        next_plan=next_plan,
        output=output,
        action=action,
        kind=kind,
    )


def read_file_feed_snapshot(
    *,
    since: int = 0,
    persist_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    path = persist_path or get_overlay_feed_path()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        entries = [
            e for e in (data.get("entries") or [])
            if isinstance(e, dict) and int(e.get("seq", 0)) > int(since)
        ]
        return {
            "ok": True,
            "seq": int(data.get("seq") or 0),
            "updated_at": float(data.get("updated_at") or 0.0),
            "latest_thinking": str(data.get("latest_thinking") or ""),
            "latest_next_plan": str(data.get("latest_next_plan") or ""),
            "latest_output": str(data.get("latest_output") or ""),
            "hud": dict(data.get("hud") or {}) if isinstance(data.get("hud"), dict) else {},
            "entries": entries,
        }
    except Exception:
        return None


__all__ = [
    "MAX_FEED_ENTRIES",
    "OverlayFeedStore",
    "get_overlay_feed_path",
    "get_overlay_state_path",
    "push_file_feed_fallback",
    "read_file_feed_snapshot",
]
