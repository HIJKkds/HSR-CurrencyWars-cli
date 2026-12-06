from __future__ import annotations
import logging
import time
from pathlib import Path
from typing import Any, Callable, Optional
import numpy as np
from core.infra.action import ActionExecutor
from core.settings import GLOBAL_SETTINGS
from core.state_machine.base import ActionResult, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.subtasks import click_target
logger = logging.getLogger("CurrencyWarRunner.Guards")
UNKNOWN_TIMEOUT_S = 12.0
UNKNOWN_ESC_TIMEOUT_S = 10.0
UNKNOWN_ESC_COOLDOWN_S = 10.0
UNKNOWN_SNAPSHOT_INTERVAL_S = 30.0
COMBAT_UNKNOWN_GRACE_S = 240.0
BAD_CASE_MAX_FILES = 30
BAD_CASE_FILE_SUFFIXES = (".png", ".jpg", ".jpeg", ".json")
def _bad_case_dir() -> Path:
    from core.infra.config import get_project_root
    return Path(get_project_root()) / "captures" / "bad_cases"
def _save_bad_case_png(runner: Any, frame: Any, prefix: str) -> tuple[Path, str]:
    """Write one rolling bad-case PNG; returns the directory and its timestamp tag."""
    import datetime as _dt
    import cv2
    bad_dir = _bad_case_dir()
    bad_dir.mkdir(parents = True, exist_ok = True)
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    ok, buf = cv2.imencode(".png", frame)
    if ok: buf.tofile(str(bad_dir / f"{prefix}_{ts}.png"))
    return bad_dir, ts
def _roll_bad_cases(runner: Any, bad_dir: Path) -> None:
    prune_bad_case_captures(bad_dir, int(getattr(runner, "bad_case_max_files", BAD_CASE_MAX_FILES)))
def prune_bad_case_captures(bad_dir: Optional[Path] = None, max_files: int = BAD_CASE_MAX_FILES) -> int:
    try:
        target = Path(bad_dir) if bad_dir is not None else _bad_case_dir()
        if not target.is_dir(): return 0
        limit = max(1, int(max_files))
        files = [p for p in target.iterdir() if p.is_file() and p.suffix.lower() in BAD_CASE_FILE_SUFFIXES]
        if len(files) <= limit: return 0
        files.sort(key = lambda p: p.stat().st_mtime, reverse = True)
        removed = 0
        for stale in files[limit:]:
            try: stale.unlink()
            except OSError: continue
            removed += 1
        if removed: logger.info("bad_cases 滚动清理：保留最新 %d 个，删除 %d 个旧文件", limit, removed)
        return removed
    except Exception as exc:
        logger.debug("滚动清理 bad_cases 失败: %s", exc)
        return 0
def combat_window_active(runner: Any, now: Optional[float] = None) -> bool:
    ts_now = float(now if now is not None else time.monotonic())
    ledger = getattr(runner, "board_ledger", None)
    candidates = [float(getattr(runner, "_last_combat_activity_ts", 0.0) or 0.0)]
    if ledger is not None: candidates.append(float(getattr(ledger, "last_combat_started_ts", 0.0) or 0.0))
    latest = max(candidates)
    if latest <= 0.0: return False
    grace = float(getattr(runner, "combat_unknown_grace_s", COMBAT_UNKNOWN_GRACE_S) or COMBAT_UNKNOWN_GRACE_S)
    return grace > 0.0 and (ts_now - latest) <= grace
class RunnerGuardMonitor:
    _MULTI_TAP_SKILL_ROLES = frozenset({"火花"})
    _AUTO_V_DWELL_DEFAULT_S = 1.2
    _AUTO_V_DWELL_MULTI_TAP_S = 9.0
    _AUTO_V_COOLDOWN_DEFAULT_S = 3.0
    _AUTO_V_COOLDOWN_MULTI_TAP_S = 6.0

    @staticmethod
    def _has_multi_tap_skill_role(runner: Any) -> bool:
        ledger = getattr(runner, "board_ledger", None)
        if ledger is None:
            return False
        for slot in (getattr(ledger, "field_slots", None) or ()):
            name = str(getattr(slot, "role_name", None) or getattr(slot, "name", None) or "").strip()
            if name in RunnerGuardMonitor._MULTI_TAP_SKILL_ROLES:
                return True
        return False

    @staticmethod
    def combat_in_progress_guard(runner: Any, ctx: PerceptionContext) -> ActionResult:
        dets = getattr(ctx, "detections", []) or []
        now = time.monotonic()
        if any(d.get("class_name") == "btn_auto_battle" for d in dets):
            runner._last_combat_activity_ts = now
            seen_since = getattr(runner, "_auto_battle_ui_since_ts", None)
            if seen_since is None:
                runner._auto_battle_ui_since_ts = now
                seen_since = now
            has_multi_tap = RunnerGuardMonitor._has_multi_tap_skill_role(runner)
            dwell_s = RunnerGuardMonitor._AUTO_V_DWELL_MULTI_TAP_S if has_multi_tap else RunnerGuardMonitor._AUTO_V_DWELL_DEFAULT_S
            cooldown_s = RunnerGuardMonitor._AUTO_V_COOLDOWN_MULTI_TAP_S if has_multi_tap else RunnerGuardMonitor._AUTO_V_COOLDOWN_DEFAULT_S
            elapsed_seen = now - float(seen_since)
            if elapsed_seen < dwell_s:
                return ActionResult(
                    success = True,
                    action_type = "combat_running",
                    message = f"检测到技能栏闪现 ({elapsed_seen:.1f}s/{dwell_s:.1f}s)，防抖观察中（避免误关自动战斗）...",
                )
            last_v = float(getattr(runner, "_last_auto_v_ts", 0.0) or 0.0)
            if now - last_v >= cooldown_s:
                runner._last_auto_v_ts = now
                runner._auto_battle_ui_since_ts = None
                if hasattr(runner.executor, "press_v"): runner.executor.press_v()
                return ActionResult(success = True, action_type = "auto_battle_toggled_v", message = f"技能栏持续滞留 {elapsed_seen:.1f}s，判定未开启自动战斗，已按 V 开启")
        else:
            runner._auto_battle_ui_since_ts = None
        return ActionResult(success = True, action_type = "combat_running", message = "自动战斗进行中...")
    @staticmethod
    def check_unknown_timeout_snapshot(
        runner: Any,
        frame: Any,
        current_state_val: str,
        *,
        has_detections: Optional[bool] = None,
    ) -> None:
        now = time.monotonic()
        if current_state_val != "unknown":
            runner._unknown_since_ts = None
            return
        if combat_window_active(runner, now):
            runner._unknown_since_ts = now
            last_combat_log = float(getattr(runner, "_last_combat_unknown_log_ts", 0.0) or 0.0)
            if (now - last_combat_log) >= 60.0:
                runner._last_combat_unknown_log_ts = now
                logger.info("自动战斗进行中：画面暂无交互 UI 属正常，已暂停 UNKNOWN 超时截图落盘")
            return
        if getattr(runner, "_unknown_since_ts", None) is None:
            runner._unknown_since_ts = now
            return
        elapsed = now - float(runner._unknown_since_ts)
        if has_detections and elapsed >= UNKNOWN_ESC_TIMEOUT_S:
            last_esc = float(getattr(runner, "_last_unknown_esc_ts", 0.0) or 0.0)
            if (now - last_esc) >= UNKNOWN_ESC_COOLDOWN_S:
                executor = getattr(runner, "executor", None)
                if executor is not None and not getattr(executor, "is_fused", False) and hasattr(executor, "press_esc"):
                    runner._last_unknown_esc_ts = now
                    runner.log(f"[unstuck] UNKNOWN state persisted for {elapsed:.1f}s with detections present; pressing ESC")
                    try:
                        executor.press_esc()
                    except Exception as exc:
                        logger.debug("UNKNOWN timeout ESC press failed: %s", exc)
        last_snap = float(getattr(runner, "_last_unknown_snap_ts", 0.0) or 0.0)
        if elapsed >= UNKNOWN_TIMEOUT_S and (now - last_snap) >= UNKNOWN_SNAPSHOT_INTERVAL_S:
            runner._last_unknown_snap_ts = now
            runner.log(f"[告警] 已连续 {elapsed:.1f}s 处于 UNKNOWN（不执行盲点），正在保存现场排查截图...")
            if frame is not None and getattr(frame, "size", 0) > 0:
                try:
                    bad_dir, _ts = _save_bad_case_png(runner, frame, "unknown_timeout")
                    _roll_bad_cases(runner, bad_dir)
                except Exception as exc: logger.debug("保存 UNKNOWN 超时截图失败: %s", exc)
    @staticmethod
    def _count_detections(runner: Any, frame: Any) -> Optional[int]:
        recognizer = runner.recognizer
        if not recognizer: return None
        if hasattr(recognizer, "count_detections"): return recognizer.count_detections(frame)
        if hasattr(recognizer, "recognize"): return len(recognizer.recognize(frame).get("detections", []))
        return None
    @staticmethod
    def wait_for_visual_transition(runner: Any, prev_dets_count: int = 0, timeout: Optional[float] = None, baseline_det_count: Optional[int] = None) -> bool:
        eff_timeout = float(timeout) if timeout is not None else float(GLOBAL_SETTINGS.timing.visual_transition_timeout_s)
        baseline = prev_dets_count if baseline_det_count is None else baseline_det_count
        start_t = time.time()
        prev_thumb = None
        changed_once = False
        executor = getattr(runner, "executor", None)
        while time.time() - start_t < eff_timeout:
            if getattr(executor, "is_fused", False):
                return False
            ActionExecutor.check_kill_switch()
            time.sleep(GLOBAL_SETTINGS.timing.visual_transition_poll_interval_s)
            if runner._stop_event.is_set() or runner._paused: return True
            frame, _, _ = runner._grab_frame(allow_desktop_fallback = False, fallback_timeout = 0.4)
            if frame is None: continue
            curr_thumb = frame[:: 16,:: 16, 1].astype(np.int16) if frame.ndim == 3 and frame.shape[2] > 1 else frame[:: 16,:: 16].astype(np.int16)
            if prev_thumb is not None:
                mad = float(np.mean(np.abs(curr_thumb - prev_thumb)))
                if mad > 2.5:
                    changed_once = True
                    prev_thumb = curr_thumb
                    continue
                if changed_once and mad < 0.8 and (RunnerGuardMonitor._count_detections(runner, frame) or 0) > 0: return True
            prev_thumb = curr_thumb
            if not changed_once and (time.time() - start_t) >= 0.20:
                cur_count = RunnerGuardMonitor._count_detections(runner, frame)
                if cur_count is not None and cur_count != baseline and cur_count > 0: return True
        return False
    @staticmethod
    def _ctx_resolution(ctx: PerceptionContext) -> tuple[int, int]:
        res = getattr(ctx, "resolution", None)
        if isinstance(res, (tuple, list)) and len(res) >= 2:
            try:
                w, h = int(res[0]), int(res[1])
                if w > 0 and h > 0: return w, h
            except (TypeError, ValueError): pass
        return 1920, 1080
    @staticmethod
    def _click_ratio_point(runner: Any, ctx: PerceptionContext, ratio: Any) -> bool:
        try: rx, ry = float(ratio[0]), float(ratio[1])
        except (TypeError, ValueError, IndexError): return False
        from core.infra.geometry import get_anchor_pos
        cap_w, cap_h = RunnerGuardMonitor._ctx_resolution(ctx)
        x, y = get_anchor_pos((min(1.0, max(0.0, rx)), min(1.0, max(0.0, ry))), cap_w, cap_h)
        executor = runner.executor
        try: res = executor.click(x, y, is_capture_coords = True, cap_w = cap_w, cap_h = cap_h)
        except TypeError: res = executor.click(x, y)
        if isinstance(res, dict):
            if res.get("skipped"): return False
            return "success" not in res or bool(res.get("success"))
        return True if res is None else bool(res)
    @staticmethod
    def save_unstuck_diagnostic(runner: Any, ctx: PerceptionContext, plan: Any, *, throttle_s: float = 20.0) -> None:
        now = time.monotonic()
        if now - float(getattr(runner, "_last_unstuck_diag_ts", 0.0) or 0.0) < float(throttle_s): return
        frame = getattr(ctx, "frame", None)
        if frame is None or getattr(frame, "size", 0) <= 0: return
        try:
            import json
            bad_dir, ts = _save_bad_case_png(runner, frame, "unstuck_l4")
            meta = {"timestamp": ts, "state": str(getattr(getattr(runner, "state_machine", None), "current_state", "unknown")), "plan": plan.to_dict() if hasattr(plan, "to_dict") else str(plan), "all_ocr": str(getattr(ctx, "all_ocr_text", "") or "")[: 600], "detections": len(getattr(ctx, "detections", ()) or ())}
            (bad_dir / f"unstuck_l4_{ts}.json").write_text(json.dumps(meta, ensure_ascii = False, indent = 2), encoding = "utf-8")
            runner._last_unstuck_diag_ts = now
            _roll_bad_cases(runner, bad_dir)
        except Exception as exc: logger.debug("保存 L4 脱困诊断快照失败: %s", exc)
    @staticmethod
    def execute_unstuck_plan(runner: Any, plan: Any, ctx: PerceptionContext) -> Optional[ActionResult]:
        level = int(getattr(plan, "level", 0) or 0)
        action = str(getattr(plan, "action", "") or "")
        reason = str(getattr(plan, "reason", "") or "")
        target = getattr(plan, "target", {}) or {}
        executor, sm = runner.executor, getattr(runner, "state_machine", None)
        if level == 1 and action == "scan_safe_button":
            safe_target = target.get("target") if isinstance(target, dict) else None
            clicked = bool(safe_target) and click_target(executor, safe_target, ctx = ctx)
            text = str((target or {}).get("text") or "")
            if not clicked: return ActionResult(success = False, action_type = "unstuck_L1", message = f"{reason}，但安全推进按钮【{text}】点击失败，保持观察")
            center = (safe_target or {}).get("center") or (0, 0)
            return ActionResult(success = True, action_type = "unstuck_L1", message = f"{reason} -> 已点击安全推进按钮【{text}】{center}")
        if level == 2 and action == "soft_state_fallback":
            state_value = str((target or {}).get("state") or "")
            node = None
            try:
                sid = StateID(state_value)
                if sm is not None and hasattr(sm, "get_state"): node = sm.get_state(sid)
            except (ValueError, TypeError): node = None
            if node is None: return ActionResult(success = False, action_type = "unstuck_L2", message = f"{reason}，但软阈值状态[{state_value}]无可用节点，放弃本次放行")
            try: node_res = node.step(ctx, executor)
            except Exception as exc:
                logger.debug("软阈值状态节点执行异常: %s", exc)
                return ActionResult(success = False, action_type = "unstuck_L2", message = f"{reason}，但软阈值状态[{state_value}]执行异常: {exc}")
            ok = bool(getattr(node_res, "success", False))
            detail = str(getattr(node_res, "message", "") or "")
            return ActionResult(success = ok, action_type = "unstuck_L2", message = f"{reason} -> 软放行状态[{state_value}]执行结果: {detail}")
        if level == 3 and action == "click_safe_blank":
            primary = (target or {}).get("ratio") or (0.08, 0.88)
            fallback = (target or {}).get("fallback_ratio") or (0.04, 0.50)
            if RunnerGuardMonitor._click_ratio_point(runner, ctx, primary) or RunnerGuardMonitor._click_ratio_point(runner, ctx, fallback):
                return ActionResult(success = True, action_type = "unstuck_L3", message = f"{reason} -> 已点击安全空白点")
            return ActionResult(success = False, action_type = "unstuck_L3", message = f"{reason}，但安全空白点点击失败")
        if level == 4 and action == "save_diagnostic_and_cooldown":
            RunnerGuardMonitor.save_unstuck_diagnostic(runner, ctx, plan)
            clicked = bool((target or {}).get("allow_blank_click")) and RunnerGuardMonitor._click_ratio_point(runner, ctx, (target or {}).get("ratio") or (0.50, 0.86))
            tail = "并补发一次安全空白点" if clicked else "进入冷却观察"
            return ActionResult(success = True, action_type = "unstuck_L4", message = f"{reason} -> 已记录诊断快照，{tail}")
        return None
    @staticmethod
    def maybe_execute_unstuck(runner: Any, ctx: PerceptionContext, current_state_val: str = "unknown", *, productive: bool = False) -> Optional[ActionResult]:
        watchdog = getattr(runner, "progress_watchdog", None)
        if watchdog is None or productive: return None
        observation = getattr(watchdog, "last_observation", None)
        if observation is not None and getattr(observation, "is_active_battle", False): return None
        signature = getattr(watchdog, "last_signature", None)
        if signature is not None and getattr(signature, "active_battle_hud", False): return None
        sm = getattr(runner, "state_machine", None)
        state_id = getattr(sm, "current_state", StateID.UNKNOWN) if sm is not None else StateID.UNKNOWN
        try:
            plan = watchdog.plan_unstuck(state_id = state_id, detections = getattr(ctx, "detections", None), ocr_tokens = getattr(ctx, "ocr_tokens", None), resolution = getattr(ctx, "resolution", None), breakdowns = getattr(sm, "last_breakdowns", None) if sm is not None else None, available_states = set(getattr(sm, "nodes", {}) or {}) if sm is not None else None)
        except Exception as exc:
            logger.debug("脱困规划异常: %s", exc)
            return None
        if plan is None: return None
        result = RunnerGuardMonitor.execute_unstuck_plan(runner, plan, ctx)
        if result is not None:
            try: watchdog.record_action(state_id, f"unstuck_L{getattr(plan, 'level', 0)}", target_sig = str(getattr(plan, "action", "")))
            except Exception: pass
        return result
    @staticmethod
    def bind_hotkey_manager(runner: Any, hotkey_mgr: Any, on_snapshot: Optional[Callable[[], None]] = None) -> None:
        if hotkey_mgr is None: return
        hk_cfg = getattr(GLOBAL_SETTINGS, "hotkey", None)
        fg_only = bool(getattr(hk_cfg, "require_foreground_for_keys", True))
        def _on_emergency() -> None:
            if hasattr(runner.executor, "abort_all"): runner.executor.abort_all()
            runner.stop()
        pause_id = getattr(hotkey_mgr, "HOTKEY_ID_PAUSE", 101)
        emerg_id = getattr(hotkey_mgr, "HOTKEY_ID_EMERGENCY", 102)
        snap_id = getattr(hotkey_mgr, "HOTKEY_ID_SNAPSHOT", 103)
        hotkey_mgr.register_callback(pause_id, runner.toggle_pause, foreground_only = fg_only)
        hotkey_mgr.register_callback(emerg_id, _on_emergency, foreground_only = False)
        if on_snapshot is not None: hotkey_mgr.register_callback(snap_id, on_snapshot, foreground_only = fg_only)
__all__ = ["RunnerGuardMonitor", "prune_bad_case_captures", "combat_window_active", "BAD_CASE_MAX_FILES", "COMBAT_UNKNOWN_GRACE_S"]