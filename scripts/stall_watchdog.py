#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Zero-token local stall watchdog for CurrencyWarDesktop (127.0.0.1:18765).

Runs silently with ZERO LLM token usage during normal gameplay.
Exits with code 0 and prints a compact JSON stall snapshot ONLY when the
running engine is persistently stuck (non-combat) for >= `--stall-seconds`,
so a minimal unstuck subagent is woken up reactively to record + click + release.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_BASE_URL = "http://127.0.0.1:18765"
DEFAULT_ALERT_PATH = Path(__file__).resolve().parents[1] / "autochess" / "data" / "sessions" / "stall_alert_latest.json"

_STUCK_LOG_MARKERS: Tuple[str, ...] = (
    "ProgressWatchdog",
    "动作熔断",
    "熔断",
    "未匹配到高置信度对局状态",
    "最上方窗口不是",
    "失焦",
    "聚焦游戏窗口失败",
    "click_failed",
    "drag_failed",
)

_COMBAT_LOG_MARKERS: Tuple[str, ...] = (
    "combat_running",
    "combat_in_progress",
    "combat_started",
    "等待战斗结束",
    "行动中",
    "自动战斗",
)


def _http_json(url: str, *, method: str = "GET", body: Optional[Dict[str, Any]] = None, timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def _is_combat_or_transition(state_doc: Dict[str, Any], recent_logs: List[str]) -> bool:
    sid = str(state_doc.get("current_state") or state_doc.get("state_id") or "").strip().lower()
    if bool(state_doc.get("in_action")) or bool(state_doc.get("auto_combat")) or bool(state_doc.get("screen_fluctuating")):
        return True
    last_act = str(state_doc.get("last_action_type") or "").strip().lower()
    if last_act in ("combat_started", "combat_wait", "combat_running", "auto_battle_toggled"):
        return True
    if sid == "combat":
        tail = " ".join(recent_logs[-4:])
        if any(m in tail for m in _COMBAT_LOG_MARKERS):
            return True
    return False


def _progress_fingerprint(state_doc: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        str(state_doc.get("stage") or ""),
        int(state_doc.get("round_num", 0) or 0),
        int(state_doc.get("gold", -1) if state_doc.get("gold") is not None else -1),
        int(state_doc.get("hp", -1) if state_doc.get("hp") is not None else -1),
        int(state_doc.get("current_pop", -1) if state_doc.get("current_pop") is not None else -1),
        int(state_doc.get("max_pop", -1) if state_doc.get("max_pop") is not None else -1),
        str(state_doc.get("current_state") or state_doc.get("state_id") or ""),
    )


def _capture_stuck_snapshot(
    base_url: str,
    *,
    reason: str,
    stuck_seconds: float,
    status_doc: Dict[str, Any],
    state_doc: Dict[str, Any],
    recent_logs: List[str],
    alert_path: Path,
) -> Dict[str, Any]:
    obs = _http_json(
        f"{base_url}/api/v1/agent/observe",
        method="POST",
        body={"compact": True, "run_ocr": True, "save_image": True, "with_hints": False},
        timeout=12.0,
    ) or {}
    hud = obs.get("hud") if isinstance(obs.get("hud"), dict) else {}
    # Final safety double-check: if observe reveals active combat/fluctuating frame, abort alert
    if bool(hud.get("auto_combat")) or bool(hud.get("in_action")) or bool(hud.get("auto_battle_visible")) or bool(hud.get("screen_fluctuating")):
        return {"false_alarm_combat": True}

    snapshot = {
        "detected_at": datetime.now().isoformat(timespec="seconds"),
        "reason": reason,
        "stuck_seconds": round(float(stuck_seconds), 1),
        "engine_status": {
            "state": status_doc.get("state"),
            "dry_run": status_doc.get("dry_run"),
            "uptime_s": status_doc.get("uptime_s"),
        },
        "match_state": {
            "stage": state_doc.get("stage"),
            "round_num": state_doc.get("round_num"),
            "gold": state_doc.get("gold"),
            "hp": state_doc.get("hp"),
            "current_pop": state_doc.get("current_pop"),
            "max_pop": state_doc.get("max_pop"),
            "current_state": state_doc.get("current_state") or state_doc.get("state_id"),
            "last_action_type": state_doc.get("last_action_type"),
        },
        "window": obs.get("window"),
        "observed_state": obs.get("state"),
        "hud": hud,
        "modal": obs.get("modal"),
        "buttons": obs.get("buttons"),
        "unknown_fallback": obs.get("unknown_fallback"),
        "image_path": (obs.get("unknown_fallback") or {}).get("image_path") or obs.get("image_path") or (obs.get("capture") or {}).get("image_path"),
        "recent_logs": recent_logs[-12:],
    }
    alert_path.parent.mkdir(parents=True, exist_ok=True)
    alert_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return snapshot


def watch_until_stall(
    *,
    base_url: str = DEFAULT_BASE_URL,
    poll_interval: float = 4.0,
    stall_seconds: float = 45.0,
    unknown_stall_seconds: float = 40.0,
    alert_path: Path = DEFAULT_ALERT_PATH,
) -> Dict[str, Any]:
    since_offset = 0
    last_fp: Optional[Tuple[Any, ...]] = None
    last_progress_ts = time.monotonic()
    last_good_log_ts = time.monotonic()
    unknown_since: Optional[float] = None
    stuck_loop_hits = 0
    recent_logs: List[str] = []

    # Prime log cursor so pre-existing old logs never trigger a false alarm
    prime = _http_json(f"{base_url}/api/v1/agent/coach", method="POST", body={"command": "poll", "limit": 20}, timeout=4.0)
    if isinstance(prime, dict):
        slogs = prime.get("strategic_logs")
        if isinstance(slogs, dict) and slogs.get("next_offset") is not None:
            since_offset = int(slogs["next_offset"])

    while True:
        now = time.monotonic()
        status_doc = _http_json(f"{base_url}/api/v1/engine/status", timeout=3.0)
        if not status_doc or str(status_doc.get("state") or "").lower() != "running":
            last_fp = None
            last_progress_ts = now
            last_good_log_ts = now
            unknown_since = None
            stuck_loop_hits = 0
            time.sleep(poll_interval)
            continue

        state_doc = _http_json(f"{base_url}/api/v1/engine/state", timeout=3.0) or {}
        coach_doc = _http_json(
            f"{base_url}/api/v1/agent/coach",
            method="POST",
            body={"command": "poll", "since_offset": since_offset, "limit": 40},
            timeout=4.0,
        ) or {}

        new_lines: List[str] = []
        slogs = coach_doc.get("strategic_logs")
        if isinstance(slogs, dict):
            if bool(slogs.get("rotated")) or bool(coach_doc.get("strategic_logs_truncated")):
                since_offset = 0
            if slogs.get("next_offset") is not None:
                since_offset = int(slogs["next_offset"])
            raw_lines = slogs.get("lines") or []
            new_lines = [str(x) for x in raw_lines if str(x).strip()]
            if new_lines:
                recent_logs = (recent_logs + new_lines)[-30:]

        # Never flag combat or active combat animations as stuck
        if _is_combat_or_transition(state_doc, recent_logs):
            last_progress_ts = now
            last_good_log_ts = now
            unknown_since = None
            stuck_loop_hits = 0
            time.sleep(poll_interval)
            continue

        fp = _progress_fingerprint(state_doc)
        if last_fp is None or fp != last_fp:
            last_fp = fp
            last_progress_ts = now
            stuck_loop_hits = 0

        # Distinguish healthy progress logs from stall/fuse/unfocused logs
        for ln in new_lines:
            if any(m in ln for m in _STUCK_LOG_MARKERS):
                stuck_loop_hits += 1
            else:
                last_good_log_ts = now
                stuck_loop_hits = max(0, stuck_loop_hits - 1)

        sid = str(state_doc.get("current_state") or state_doc.get("state_id") or "").strip().lower()
        if sid in ("unknown", ""):
            if unknown_since is None:
                unknown_since = now
        else:
            unknown_since = None

        no_prog_s = now - max(last_progress_ts, last_good_log_ts)
        unknown_s = (now - unknown_since) if unknown_since is not None else 0.0

        stall_reason = ""
        if unknown_s >= unknown_stall_seconds:
            stall_reason = f"persistent_unknown_screen({unknown_s:.0f}s)"
        elif stuck_loop_hits >= 3 and (now - last_progress_ts) >= max(20.0, stall_seconds * 0.6):
            stall_reason = f"repeated_stall_or_fuse_loop(hits={stuck_loop_hits}, no_progress={now - last_progress_ts:.0f}s)"
        elif no_prog_s >= stall_seconds:
            stall_reason = f"no_progress_freeze({no_prog_s:.0f}s, state={sid or 'unknown'})"

        if stall_reason:
            snap = _capture_stuck_snapshot(
                base_url,
                reason=stall_reason,
                stuck_seconds=max(no_prog_s, unknown_s, now - last_progress_ts),
                status_doc=status_doc,
                state_doc=state_doc,
                recent_logs=recent_logs,
                alert_path=alert_path,
            )
            if snap.get("false_alarm_combat"):
                last_progress_ts = time.monotonic()
                last_good_log_ts = last_progress_ts
                unknown_since = None
                stuck_loop_hits = 0
                time.sleep(poll_interval)
                continue
            return snap

        time.sleep(poll_interval)


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-token stall watchdog for HSR Currency Wars")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--interval", type=float, default=4.0)
    ap.add_argument("--stall-seconds", type=float, default=45.0)
    ap.add_argument("--unknown-seconds", type=float, default=40.0)
    ap.add_argument("--alert-out", type=Path, default=DEFAULT_ALERT_PATH)
    args = ap.parse_args()

    snap = watch_until_stall(
        base_url=args.base_url.rstrip("/"),
        poll_interval=max(1.0, args.interval),
        stall_seconds=max(15.0, args.stall_seconds),
        unknown_stall_seconds=max(15.0, args.unknown_seconds),
        alert_path=args.alert_out,
    )
    print(json.dumps({
        "alert": "STALL_DETECTED",
        "reason": snap.get("reason"),
        "stuck_seconds": snap.get("stuck_seconds"),
        "stage": (snap.get("match_state") or {}).get("stage"),
        "state": (snap.get("observed_state") or {}).get("id") or (snap.get("match_state") or {}).get("current_state"),
        "window_foreground": (snap.get("window") or {}).get("foreground"),
        "image_path": snap.get("image_path"),
        "alert_file": str(args.alert_out),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
