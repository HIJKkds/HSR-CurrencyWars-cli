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
DEFAULT_API_STATE_PATH = Path(__file__).resolve().parents[1] / "autochess" / "logs" / "cw_api_server.json"
DEFAULT_API_LOG_PATH = Path(__file__).resolve().parents[1] / "autochess" / "logs" / "api_server.log"
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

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


def _load_api_token() -> Optional[str]:
    try:
        if DEFAULT_API_STATE_PATH.is_file():
            raw = json.loads(DEFAULT_API_STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                tok = str(raw.get("token") or "").strip()
                if tok:
                    return tok
    except Exception:
        pass
    import os
    tok = str(os.environ.get("CW_API_TOKEN") or "").strip()
    return tok or None


def _http_json(url: str, *, method: str = "GET", body: Optional[Dict[str, Any]] = None, timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers: Dict[str, str] = {"Content-Type": "application/json"} if data is not None else {}
    token = _load_api_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
        headers["X-CW-Token"] = token
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with _LOOPBACK_OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def _is_combat_or_transition(state_doc: Dict[str, Any], recent_logs: List[str]) -> bool:
    sid = str(state_doc.get("phase") or state_doc.get("current_state") or state_doc.get("state_id") or "").strip().lower()
    hint = str(state_doc.get("action_hint") or "")
    # User switched away from game window: engine is intentionally waiting for foreground
    if sid == "waiting_foreground" or "未置顶" in hint or "等待切回" in hint:
        return True
    if bool(state_doc.get("in_action")) or bool(state_doc.get("auto_combat")) or bool(state_doc.get("screen_fluctuating")):
        return True
    last_act = str(state_doc.get("last_action_type") or "").strip().lower()
    if last_act in ("combat_started", "combat_wait", "combat_running", "combat_in_progress", "auto_battle_toggled"):
        return True
    if sid in ("in_combat", "fighting", "battle", "loading"):
        return True
    if any(m in hint for m in _COMBAT_LOG_MARKERS):
        return True
    # Note: phase=="combat" covers BOTH board prep AND active battle in CurrencyWarDesktop!
    # Only treat it as active combat when the latest log confirms battle-in-progress AND no fuse/stall occurred.
    if sid == "combat" and recent_logs:
        tail = " ".join(recent_logs[-3:])
        if any(m in tail for m in _STUCK_LOG_MARKERS):
            return False
        if any(m in tail for m in _COMBAT_LOG_MARKERS):
            return True
    return False


def _progress_fingerprint(state_doc: Dict[str, Any]) -> Tuple[Any, ...]:
    # Strictly track real game progression (NEVER include action_hint latency jitter!)
    return (
        str(state_doc.get("stage") or ""),
        int(state_doc.get("round") or state_doc.get("round_num") or 0),
        int(state_doc.get("gold", -1) if state_doc.get("gold") is not None else -1),
        int(state_doc.get("hp", -1) if state_doc.get("hp") is not None else -1),
        int(state_doc.get("level", -1) if state_doc.get("level") is not None else -1),
        int(state_doc.get("board_count", state_doc.get("current_pop", -1)) if state_doc.get("board_count", state_doc.get("current_pop")) is not None else -1),
        int(state_doc.get("board_cap", state_doc.get("max_pop", -1)) if state_doc.get("board_cap", state_doc.get("max_pop")) is not None else -1),
        int(state_doc.get("bench_count", -1) if state_doc.get("bench_count") is not None else -1),
        str(state_doc.get("phase") or state_doc.get("current_state") or state_doc.get("state_id") or ""),
    )


def _tail_api_log_new_lines(log_path: Path, offset: int) -> Tuple[int, List[str]]:
    try:
        if not log_path.is_file():
            return 0, []
        size = log_path.stat().st_size
        if offset > size:
            offset = 0
        if offset == size:
            return offset, []
        with log_path.open("rb") as f:
            f.seek(offset)
            chunk = f.read(65536)
            new_off = f.tell()
        lines = [ln.strip() for ln in chunk.decode("utf-8", errors="replace").splitlines() if ln.strip()]
        return new_off, lines
    except OSError:
        return offset, []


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
            "target_matches": int(status_doc.get("target_matches") or 0),
            "matches_started": int(status_doc.get("matches_started") or 0),
            "remaining_matches": (
                max(0, int(status_doc.get("target_matches") or 0) - int(status_doc.get("matches_started") or 0))
                if int(status_doc.get("target_matches") or 0) > 0
                else 0
            ),
            "quota_reached": bool(status_doc.get("quota_reached")),
        },
        "match_state": {
            "stage": state_doc.get("stage"),
            "round": state_doc.get("round") or state_doc.get("round_num"),
            "phase": state_doc.get("phase") or state_doc.get("current_state") or state_doc.get("state_id"),
            "gold": state_doc.get("gold"),
            "hp": state_doc.get("hp"),
            "level": state_doc.get("level"),
            "board_count": state_doc.get("board_count", state_doc.get("current_pop")),
            "board_cap": state_doc.get("board_cap", state_doc.get("max_pop")),
            "bench_count": state_doc.get("bench_count"),
            "action_hint": state_doc.get("action_hint"),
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
    unfocused_seconds: float = 0.0,
    alert_path: Path = DEFAULT_ALERT_PATH,
) -> Dict[str, Any]:
    since_offset = 0
    last_fp: Optional[Tuple[Any, ...]] = None
    last_progress_ts = time.monotonic()
    last_good_log_ts = time.monotonic()
    unknown_since: Optional[float] = None
    unfocused_since: Optional[float] = None
    stuck_loop_hits = 0
    recent_logs: List[str] = []
    seen_running = False
    api_log_offset = DEFAULT_API_LOG_PATH.stat().st_size if DEFAULT_API_LOG_PATH.is_file() else 0

    # Prime log cursor so pre-existing old logs never trigger a false alarm
    prime = _http_json(f"{base_url}/api/v1/agent/coach", method="POST", body={"command": "poll", "limit": 20}, timeout=4.0)
    if isinstance(prime, dict):
        slogs = prime.get("strategic_logs")
        if isinstance(slogs, dict) and slogs.get("next_offset") is not None:
            since_offset = int(slogs["next_offset"])

    while True:
        now = time.monotonic()
        status_doc = _http_json(f"{base_url}/api/v1/engine/status", timeout=3.0)
        if status_doc and seen_running and bool(status_doc.get("quota_reached")):
            return {
                "alert": "QUOTA_REACHED",
                "reason": "match_quota_reached",
                "target_matches": int(status_doc.get("target_matches") or 0),
                "matches_started": int(status_doc.get("matches_started") or 0),
                "engine_status": status_doc,
            }
        if not status_doc or str(status_doc.get("state") or "").lower() != "running":
            last_fp = None
            last_progress_ts = now
            last_good_log_ts = now
            unknown_since = None
            stuck_loop_hits = 0
            api_log_offset = DEFAULT_API_LOG_PATH.stat().st_size if DEFAULT_API_LOG_PATH.is_file() else 0
            time.sleep(poll_interval)
            continue
        seen_running = True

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

        api_log_offset, api_lines = _tail_api_log_new_lines(DEFAULT_API_LOG_PATH, api_log_offset)
        combined_lines = new_lines + [ln for ln in api_lines if "ConnectionResetError" not in ln and "_Proactor" not in ln]
        if combined_lines:
            recent_logs = (recent_logs + combined_lines)[-30:]

        sid_raw = str(state_doc.get("phase") or state_doc.get("current_state") or state_doc.get("state_id") or "").strip().lower()
        hint_raw = str(state_doc.get("action_hint") or "")
        is_unfocused = (sid_raw == "waiting_foreground" or "未置顶" in hint_raw or "等待切回" in hint_raw)
        if is_unfocused:
            if unfocused_since is None:
                unfocused_since = now
            if unfocused_seconds > 0.0 and (now - unfocused_since) >= unfocused_seconds:
                snap = _capture_stuck_snapshot(
                    base_url,
                    reason=f"window_unfocused_pause({now - unfocused_since:.0f}s)",
                    stuck_seconds=(now - unfocused_since),
                    status_doc=status_doc,
                    state_doc=state_doc,
                    recent_logs=recent_logs,
                    alert_path=alert_path,
                )
                if not snap.get("false_alarm_combat"):
                    return snap
        else:
            unfocused_since = None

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
            last_good_log_ts = now
            stuck_loop_hits = 0

        # Count ProgressWatchdog / fuse / unfocused markers without letting repeated action spam erase them
        for ln in combined_lines:
            if any(m in ln for m in _STUCK_LOG_MARKERS):
                stuck_loop_hits += 1

        sid = str(state_doc.get("phase") or state_doc.get("current_state") or state_doc.get("state_id") or "").strip().lower()
        if sid in ("unknown", ""):
            if unknown_since is None:
                unknown_since = now
        else:
            unknown_since = None

        no_prog_s = now - last_progress_ts
        unknown_s = (now - unknown_since) if unknown_since is not None else 0.0

        stall_reason = ""
        if unknown_s >= unknown_stall_seconds:
            stall_reason = f"persistent_unknown_screen({unknown_s:.0f}s)"
        elif stuck_loop_hits >= 2 and no_prog_s >= max(20.0, stall_seconds * 0.5):
            stall_reason = f"repeated_stall_or_fuse_loop(hits={stuck_loop_hits}, no_progress={no_prog_s:.0f}s, phase={sid or 'unknown'})"
        elif no_prog_s >= stall_seconds:
            stall_reason = f"no_progress_freeze({no_prog_s:.0f}s, phase={sid or 'unknown'})"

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
    ap.add_argument("--unfocused-seconds", type=float, default=0.0, help="Alert if waiting_foreground persists >= N seconds (0=disabled)")
    ap.add_argument("--alert-out", type=Path, default=DEFAULT_ALERT_PATH)
    args = ap.parse_args()

    snap = watch_until_stall(
        base_url=args.base_url.rstrip("/"),
        poll_interval=max(1.0, args.interval),
        stall_seconds=max(15.0, args.stall_seconds),
        unknown_stall_seconds=max(15.0, args.unknown_seconds),
        unfocused_seconds=max(0.0, float(args.unfocused_seconds)),
        alert_path=args.alert_out,
    )
    if snap.get("alert") == "QUOTA_REACHED":
        print(json.dumps({
            "alert": "QUOTA_REACHED",
            "reason": "match_quota_reached",
            "target_matches": snap.get("target_matches"),
            "matches_started": snap.get("matches_started"),
        }, ensure_ascii=False))
        return 0

    print(json.dumps({
        "alert": "STALL_DETECTED",
        "reason": snap.get("reason"),
        "stuck_seconds": snap.get("stuck_seconds"),
        "stage": (snap.get("match_state") or {}).get("stage"),
        "state": (snap.get("observed_state") or {}).get("id") or (snap.get("match_state") or {}).get("phase"),
        "window_foreground": (snap.get("window") or {}).get("foreground"),
        "target_matches": (snap.get("engine_status") or {}).get("target_matches"),
        "matches_started": (snap.get("engine_status") or {}).get("matches_started"),
        "image_path": snap.get("image_path"),
        "alert_file": str(args.alert_out),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
