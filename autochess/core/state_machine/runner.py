from __future__ import annotations
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.infra.action import ActionExecutor, ClickMode, EmergencyAbortException
from core.infra.capture import get_shared_capture
from core.settings import GLOBAL_SETTINGS
from core.state_machine._runner import (ActionProgressWatchdog, MatchLifecycleCoordinator, RunnerGuardMonitor, RunnerTelemetryHook,)
from core.state_machine.arbiter import StarStateMachine, build_currency_war_state_machine
from core.state_machine.base import ActionResult, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.match_quota import MatchQuotaTracker
from core.state_machine.session_store import MatchSessionStore
from core.telemetry.combat_analytics import CombatTelemetryCollector
logger = logging.getLogger("CurrencyWarRunner")
_INTERACTIVE_UI_CLASSES = frozenset({"btn_battle", "slot_shop", "slot_bench", "btn_refresh", "slot_front", "slot_item", "drop_mineral", "slot_special_shop", "btn_auto_battle", "slot_partner", "btn_confirm", "btn_buy_exp",})
_NON_AUTO_INTERACTIVE_CLASSES = _INTERACTIVE_UI_CLASSES - {"btn_auto_battle"}
_IDLE_ACTION_TYPES = frozenset({"idle", "none", "combat_running", "combat_idle", "combat_in_progress", "auto_battle_toggled_v", "strategy_confirm_cooldown", "env_confirm_cooldown",})
_MISSING = object()
def _node_attr(nodes: Any, attr: str, default: Any = _MISSING) -> Any:
    """First truthy node exposing `attr`; returns `default` when none does (duck-typed node lookup)."""
    for node in nodes:
        if node and hasattr(node, attr): return getattr(node, attr)
    return None if default is _MISSING else default
def _first_attr(pairs: Any, default: Any = None) -> Any:
    """First non-None attribute among (source, attr) pairs, skipping None sources."""
    for source, attr in pairs:
        if source is None: continue
        value = getattr(source, attr, None)
        if value is not None: return value
    return default
def _clean_names(values: Any) -> List[str]:
    return [str(value).strip() for value in (values or ()) if str(value or "").strip()]
class CurrencyWarGameRunner:
    def __init__(self, recognizer: Optional[Any] = None, state_machine: Optional[StarStateMachine] = None, executor: Optional[ActionExecutor] = None, dry_run: bool = False, click_mode: ClickMode = ClickMode.PHYSICAL, on_log: Optional[Callable[[str], None]] = None, on_preview: Optional[Callable[[str, Dict[str, Any]], None]] = None, on_status_change: Optional[Callable[[Dict[str, Any]], None]] = None, on_state_change: Optional[Callable[[str], None]] = None, * args: Any, ** kwargs: Any) -> None:
        self.dry_run, self.click_mode = dry_run, click_mode
        self._has_preview_listener: bool = on_preview is not None
        self._has_preview_subscribers = kwargs.get("has_preview_subscribers")
        self._preview_min_interval_s: float = float(kwargs.get("preview_min_interval_s", 0.5) or 0.5)
        self._last_preview_render_ts: float = 0.0
        self.on_log = on_log or (lambda msg: None)
        self.on_preview = on_preview or (lambda p, rep: None)
        self.on_status_change = on_status_change or (lambda s: None)
        self.on_state_change = on_state_change or (lambda st: None)
        self._recognizer, self._owns_recognizer = recognizer, False
        self.state_machine: StarStateMachine = state_machine if state_machine is not None else build_currency_war_state_machine(dry_run = self.dry_run)
        self.executor: ActionExecutor = executor if executor is not None else ActionExecutor(dry_run = self.dry_run, default_mode = self.click_mode)
        self.capture_device = get_shared_capture()
        self.progress_watchdog: ActionProgressWatchdog = kwargs.get("progress_watchdog") or ActionProgressWatchdog()
        self._running = self._paused = False
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._thread, self._kill_switch_thread = None, None
        self._lifecycle_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._pending_cleanup_on_exit = False
        self.match_quota = MatchQuotaTracker(target_matches=int(kwargs.get("target_matches", 0) or 0))
        self.on_quota_paused = kwargs.get("on_quota_paused")
        self.on_failsafe_paused = kwargs.get("on_failsafe_paused")
        self._failsafe_latched: bool = False
        self._failsafe_reason: str = ""
        self._last_state_name = ""
        self._last_combat_activity_ts: float = 0.0
        self._steady_combat_streak: int = 0
        self._no_ui_noncombat_streak: int = 0
        self._last_full_ocr_ts: float = 0.0
        self.hotkey_settings = getattr(GLOBAL_SETTINGS, "hotkey", None)
        self._hotkey_manager = None
        combat_node = self.state_machine.get_state(StateID.COMBAT)
        shop_node = self.state_machine.get_state(StateID.SHOP_DECISION)
        self.policy_engine = _node_attr((combat_node, shop_node), "policy_engine", None) or CurrencyWarPolicyEngine()
        if hasattr(self.policy_engine, "enable_lineup_model"):
            try: self.policy_engine.enable_lineup_model()
            except Exception: pass
        self._board_ledger = _node_attr((combat_node, shop_node), "board_ledger", None)
        self.telemetry: CombatTelemetryCollector = getattr(self.state_machine, "telemetry_collector", None) or CombatTelemetryCollector()
        self.session_store: MatchSessionStore = kwargs.get("session_store") or getattr(self.state_machine, "session_store", None) or MatchSessionStore()
        self.auto_restore_session: bool = bool(kwargs.get("auto_restore_session", False))
        self._last_recorded_round: int = -1
        self._last_match_id: str = str(getattr(GLOBAL_MATCH_STATE, "match_id", "") or "")
        self._coach_guidance_mtime: float = -1.0
        self._milestone_recorder = None
        p_init = getattr(GLOBAL_MATCH_STATE, "partner", None)
        self._last_partner_key: Optional[str] = (getattr(p_init, "variant_id", None) or getattr(p_init, "display_label", None) or getattr(p_init, "name", None)) if p_init is not None else None
    @property
    def board_ledger(self) -> Optional[Any]:
        if self._board_ledger is None and self.state_machine:
            self._board_ledger = _node_attr((self.state_machine.get_state(StateID.COMBAT),), "board_ledger", None)
        return self._board_ledger
    @property
    def is_running(self) -> bool: return self._running
    @property
    def is_paused(self) -> bool: return self._paused
    @property
    def recognizer(self) -> Any:
        if self._recognizer is None:
            if self._stop_event.is_set(): return None
            try:
                from core.perception.recognizer import LiveGameRecognizer
                self._recognizer = LiveGameRecognizer()
                self._owns_recognizer = True
            except Exception as e: logger.warning("LiveGameRecognizer 初始化延迟: %s", e)
        return self._recognizer
    def log(self, msg: str) -> None:
        logger.info(msg)
        self.on_log(msg)
    def bind_hotkey_manager(self, hotkey_mgr: Any, on_snapshot: Optional[Callable[[], None]] = None) -> None:
        self._hotkey_manager = hotkey_mgr
        RunnerGuardMonitor.bind_hotkey_manager(self, hotkey_mgr, on_snapshot = on_snapshot)
    def start(self) -> None:
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                self.log("上一次调度循环尚未退出，忽略本次启动。")
                return
            if self._running: return
            if hasattr(self.executor, "reset_abort"): self.executor.reset_abort()
            restored_session = bool(self._restore_session_if_available()) if self.auto_restore_session else False
            if getattr(GLOBAL_MATCH_STATE, "is_match_ended", False) and not restored_session:
                GLOBAL_MATCH_STATE.reset_for_new_match("runner_start")
                self._reset_runtime_for_new_match()
                self._last_match_id = str(getattr(GLOBAL_MATCH_STATE, "match_id", "") or "")
            self._stop_event.clear()
            self._pending_cleanup_on_exit = False
            self._running, self._paused = True, False
            if getattr(self, "match_quota", None) is not None:
                self.match_quota.reset()
            self._pause_event.set()
            if getattr(getattr(self, "session_store", None), "_closed", False):
                from core.state_machine._session.store import MatchSessionStore
                old_store = self.session_store
                new_store = MatchSessionStore(session_dir = getattr(old_store, "session_dir", None))
                self.session_store = new_store
                self._sync_session_store_refs(new_store, old_store = old_store)
            try:
                self._thread = threading.Thread(target = self._run_loop, daemon = True, name = "CurrencyWarRunnerThread")
                try:
                    if not self.capture_device.start(): logger.warning("常驻捕获启动失败，回退单帧捕获。")
                except Exception as e: logger.warning("常驻捕获启动失败，回退单帧捕获: %s", e)
                self._thread.start()
                self._start_kill_switch_sentinel()
            except BaseException:
                # 启动失败回滚：复位 _running/_thread，并确保已创建线程不会继续空转
                self._rollback_start_locked()
                raise
        self.log("🚀【货币战争全自动对局】主控调度中枢已启动！")
    def _rollback_start_locked(self) -> None:
        """start() 异常回滚：复位运行标记、置停事件并摘除线程/急停监视引用（锁内调用）。"""
        self._running, self._paused = False, False
        self._stop_event.set()
        self._pause_event.set()
        thread, self._thread = self._thread, None
        self._kill_switch_thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            # 已创建线程见 stop_event 会立即退出；短超时 join 兜底，绝不把启动失败变成后台泄漏
            try: thread.join(timeout = 1.0)
            except Exception: pass
            with self._lifecycle_lock:
                # 仍未退出则保留引用，阻止 start() 在旧线程存活期间重入
                if thread.is_alive(): self._thread = thread
    def _probe_kill_switch(self) -> None:
        guard = getattr(self.executor, "guard_kill_switch", None)
        if callable(guard): return guard()
        ActionExecutor.check_kill_switch()
    def _latch_executor_fuse(self, reason: str) -> None:
        executor = self.executor
        latch = getattr(executor, "_latch_fuse", None)
        if callable(latch):
            try:
                latch(str(reason or "emergency_abort"))
                return
            except Exception as exc: logger.debug("执行器熔断锁存失败: %s", exc)
        abort = getattr(executor, "abort_all", None)
        if callable(abort):
            try: abort()
            except Exception as exc: logger.debug("执行器 abort_all 失败: %s", exc)
    def _start_kill_switch_sentinel(self) -> None:
        executor = self.executor
        if executor is None: return
        if self.dry_run and bool(getattr(executor, "dry_run", True)): return
        existing = self._kill_switch_thread
        if existing is not None and existing.is_alive(): return
        self._kill_switch_thread = threading.Thread(target = self._kill_switch_sentinel_loop, daemon = True, name = "CurrencyWarKillSwitchSentinel")
        self._kill_switch_thread.start()
    @staticmethod
    def _is_cursor_failsafe_reason(reason: str) -> bool:
        s = str(reason or "")
        return "Fail-Safe" in s or "(0, 0)" in s

    def _enter_failsafe_pause(self, reason: str) -> None:
        self._latch_executor_fuse(reason)
        notify = False
        with self._lifecycle_lock:
            if not self._failsafe_latched:
                notify = True
            self._failsafe_latched = True
            self._failsafe_reason = str(reason or "Fail-Safe")
            self._paused = True
            self._pause_event.clear()
        if notify:
            self.log(f"[Fail-Safe Paused] {reason} (in-match memory preserved; move cursor away from (0,0) and Resume)")
            cb = getattr(self, "on_failsafe_paused", None)
            if callable(cb):
                try:
                    cb(self._failsafe_reason)
                except Exception as exc:
                    logger.debug("on_failsafe_paused callback error: %s", exc)

    def _kill_switch_sentinel_loop(self) -> None:
        executor, stop_event = self.executor, self._stop_event
        probe = getattr(executor, "guard_kill_switch", None)
        if not callable(probe): probe = getattr(executor, "check_kill_switch", None)
        while not stop_event.is_set():
            if self._failsafe_latched:
                try:
                    if hasattr(ActionExecutor, "is_cursor_in_failsafe_corner") and not ActionExecutor.is_cursor_in_failsafe_corner():
                        ActionExecutor.check_kill_switch()
                except EmergencyAbortException as exc:
                    if not self._is_cursor_failsafe_reason(str(exc)):
                        logger.critical("Kill-switch hard abort while failsafe-paused: %s", exc)
                        self._latch_executor_fuse(str(exc))
                        break
                except Exception:
                    pass
                stop_event.wait(0.15)
                continue
            try:
                if callable(probe): probe()
                if getattr(executor, "is_fused", False):
                    fused_reason = str(getattr(executor, "fused_reason", "") or "")
                    if self._is_cursor_failsafe_reason(fused_reason):
                        self._enter_failsafe_pause(fused_reason)
                        continue
                    logger.critical("Executor fused (%s); stopping runner.", fused_reason)
                    break
            except EmergencyAbortException as exc:
                if self._is_cursor_failsafe_reason(str(exc)):
                    logger.critical("Cursor Fail-Safe latched; pausing runner with memory preserved: %s", exc)
                    self._enter_failsafe_pause(str(exc))
                    continue
                logger.critical("Kill-switch hard abort latched; stopping runner: %s", exc)
                self._latch_executor_fuse(str(exc))
                break
            except Exception as exc: logger.debug("Kill-switch sentinel probe error: %s", exc)
            stop_event.wait(0.05)
        if stop_event.is_set(): return
        try: self.log("🛑【物理急停】独立监视线程已触发硬停机。")
        except Exception as exc: logger.debug("急停监视日志输出失败: %s", exc)
        try: self.stop()
        except Exception as exc: logger.error("急停监视线程停机失败: %s", exc)
    def _reap_kill_switch_sentinel(self) -> None:
        thread, self._kill_switch_thread = self._kill_switch_thread, None
        if thread is None or thread is threading.current_thread(): return
        if thread.is_alive(): thread.join(timeout = 0.5)
    def stop(self) -> None:
        with self._lifecycle_lock:
            self._running = False
            self._stop_event.set()
            self._pause_event.set()
            # 锁内只记录待停线程，绝不提前摘引用：join 未确认退出前 start() 必须被 _thread.is_alive() 拒绝
            thread_to_join = getattr(self, "_thread", None)
        thread_still_alive = False
        if thread_to_join is not None and thread_to_join is not threading.current_thread():
            if thread_to_join.is_alive(): thread_to_join.join(timeout = 2.0)
            with self._lifecycle_lock:
                # 仅在确认退出后摘链；线程仍存活时保留引用并原子置位延迟清理标志，阻断 start() 重入与退出竞态
                if not thread_to_join.is_alive():
                    self._thread = None
                    self._pending_cleanup_on_exit = False
                else:
                    thread_still_alive = True
                    self._pending_cleanup_on_exit = True
            if thread_still_alive:
                self.log("工作线程 2s 内未退出，将在当前迭代结束后自行退出（不会重复启动）。")
        self._reap_kill_switch_sentinel()
        if thread_still_alive:
            self.log("Runner stop deferred resource cleanup until worker thread exits.")
            return
        self._cleanup_resources()
        self.log("⏹【货币战争全自动对局】主控已安全停止。")
    def _sync_session_store_refs(self, new_store: Any, old_store: Optional[Any] = None) -> None:
        sm = getattr(self, "state_machine", None)
        if sm is not None:
            if hasattr(sm, "session_store"):
                sm.session_store = new_store
            for node in (getattr(sm, "nodes", None) or {}).values():
                if hasattr(node, "session_store"):
                    node.session_store = new_store
        bl = getattr(self, "_board_ledger", None) or (getattr(sm, "board_ledger", None) if sm is not None else None)
        if bl is not None and old_store is not None:
            for listener in list(getattr(bl, "_listeners", ()) or ()):
                for cell in (getattr(listener, "__closure__", None) or ()):
                    try:
                        if cell.cell_contents is old_store:
                            cell.cell_contents = new_store
                    except ValueError:
                        pass
    def _cleanup_resources(self) -> None:
        try:
            if self.capture_device is not None:
                self.capture_device.stop()
        except Exception:
            pass
        if self._owns_recognizer and self._recognizer is not None:
            try:
                if hasattr(self._recognizer, "release"): self._recognizer.release()
            except Exception: pass
            self._recognizer, self._owns_recognizer = None, False
        store = getattr(self, "session_store", None)
        if store is not None and hasattr(store, "close"):
            try:
                store.close()
            except Exception:
                pass
    def pause(self) -> None:
        with self._lifecycle_lock:
            self._paused = True
            self._pause_event.clear()
        self.log("⏸【货币战争全自动对局】已暂停！")
    def resume(self) -> None:
        reset_quota = False
        recovered_failsafe = False
        with self._lifecycle_lock:
            exec_obj = getattr(self, "executor", None)
            if bool(getattr(self, "_failsafe_latched", False)) or bool(getattr(exec_obj, "is_fused", False)):
                if hasattr(ActionExecutor, "is_cursor_in_failsafe_corner") and ActionExecutor.is_cursor_in_failsafe_corner():
                    raise RuntimeError("Cursor is still in Fail-Safe corner (0, 0); move mouse away before resuming.")
                if exec_obj is not None and hasattr(exec_obj, "reset_abort"):
                    exec_obj.reset_abort()
                self._failsafe_latched = False
                self._failsafe_reason = ""
                recovered_failsafe = True
            if getattr(self, "match_quota", None) is not None and self.match_quota.quota_reached:
                self.match_quota.reset()
                reset_quota = True
            self._paused = False
            self._pause_event.set()
        if recovered_failsafe:
            self._start_kill_switch_sentinel()
            self.log("[Fail-Safe Resumed] Executor fuse cleared; resumed match with full in-match memory preserved.")
            return
        if reset_quota:
            self.log(f"Match quota reset for a new batch (target_matches={self.match_quota.target_matches}).")
        self.log("▶️【货币战争全自动对局】已恢复运行！")
    def toggle_pause(self) -> bool:
        with self._lifecycle_lock:
            if not self._running: return False
            if self._paused: self.resume()
            else: self.pause()
            return self._paused
    @staticmethod
    def _resolve_current_hp(ctx: Optional[PerceptionContext], ledger: Optional[Any]) -> Optional[int]:
        return MatchLifecycleCoordinator.resolve_current_hp(ctx, ledger)
    def _reset_runtime_for_new_match(self) -> None:
        MatchLifecycleCoordinator.reset_runtime_for_new_match(self)
        watchdog = getattr(self, "progress_watchdog", None)
        if watchdog is not None:
            try: watchdog.reset()
            except Exception as exc: logger.debug("重置进度看门狗失败: %s", exc)
        self._last_combat_activity_ts = 0.0
        self._steady_combat_streak = 0
        self._no_ui_noncombat_streak = 0
        self._last_full_ocr_ts = 0.0
        self._last_combat_unknown_log_ts = 0.0
        self._coach_guidance_mtime = -1.0
        # 跨局残留清理：技能栏闪现计时起点与按 V 冷却戳若不重置，新局首次战斗会继承上一局的时间戳
        # （表现为刚进战斗就误判"已连续滞留"或长时间不按 V），必须与新局一起归零。
        self._auto_battle_ui_since_ts = None
        self._last_auto_v_ts = 0.0
        self._unknown_since_ts = None
        rec = getattr(self, "_recognizer", None)
        if rec is not None:
            try:
                from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher
                SlotMetricMatcher.reset_temporal_tracker(rec)
            except Exception as exc:
                logger.debug("reset_temporal_tracker failed on new match: %s", exc)
    def _restore_session_if_available(self) -> bool:
        store = self.session_store
        if store is None or not hasattr(store, "load_recoverable_session"): return False
        try: snapshot = store.load_recoverable_session(max_age_sec = 86400.0)
        except Exception as exc:
            logger.warning("load recoverable session failed: %s", exc)
            return False
        if not isinstance(snapshot, dict) or not snapshot: return False
        try:
            combat_node = self.state_machine.get_state(StateID.COMBAT) if self.state_machine is not None else None
            eq_mgr = getattr(combat_node, "equipment_mgr", None) if combat_node is not None else None
            restored = bool(store.restore_to_runtime(board_ledger = self.board_ledger, policy_engine = self.policy_engine, production_ledger = getattr(self.state_machine, "production_ledger", None), equipment_mgr = eq_mgr, snapshot = snapshot))
        except Exception as exc:
            logger.warning("restore_to_runtime failed: %s", exc)
            return False
        if not restored: return False
        restored_mid = str(getattr(GLOBAL_MATCH_STATE, "match_id", "") or "").strip()
        if restored_mid: self._last_match_id = restored_mid
        try: round_num = int(snapshot.get("round_num") or 1)
        except (TypeError, ValueError): round_num = 1
        self._last_recorded_round = max(0, round_num - 1)
        telemetry = getattr(self, "telemetry", None)
        if telemetry is not None and hasattr(telemetry, "reset_for_new_match"):
            try: telemetry.reset_for_new_match(restored_mid or None)
            except Exception as exc: logger.debug("reset telemetry after session restore failed: %s", exc)
        self.log(f"[SessionRestore] restored recoverable match {restored_mid or '-'} at round {round_num}")
        return True
    def _sync_coach_guidance_if_changed(self) -> None:
        try:
            from core.agent_bridge.coach_monitor import apply_coach_guidance_to_policy, get_coach_guidance_path, read_coach_guidance
            gpath = get_coach_guidance_path()
            if not gpath.is_file(): return
            mtime = float(gpath.stat().st_mtime)
            if mtime == self._coach_guidance_mtime: return
            self._coach_guidance_mtime = mtime
            guidance = read_coach_guidance(guidance_path = gpath)
            g_mid = str(guidance.get("match_id") or "").strip()
            cur_mid = str(getattr(GLOBAL_MATCH_STATE, "match_id", "") or self._last_match_id or "").strip()
            if guidance.get("active") and g_mid and cur_mid and g_mid != cur_mid: return
            res = apply_coach_guidance_to_policy(self.policy_engine, guidance)
            if res.get("applied"): self.log(f"[CoachGuidance] 已热加载 LLM 教练指令: {', '.join(res.get('fields') or [])}")
            elif res.get("cleared"): self.log("[CoachGuidance] 已清除 LLM 教练指令，恢复默认策略")
        except Exception as exc: logger.debug("热加载 LLM 教练指导失败: %s", exc)
    _COACH_MODAL_STATES = frozenset({"env_select", "strategy_select", "protagonist_select", "special_multi_select", "supply", "encounter", "tea_break",})
    _COACH_MILESTONE_FAIL_LOG = "Coach 里程碑记录失败: %s"
    @staticmethod
    def _coach_card_role_name(det: Any) -> str:
        if isinstance(det, dict) and det.get("is_empty", False): return ""
        try:
            from core.settings import extract_slot_role_name
            return str(extract_slot_role_name(det) or "").strip()
        except Exception: return ""
    @staticmethod
    def _coach_battle_ui(detections: Any) -> Any:
        auto_battle_visible, btn_battle = False, None
        for det in list(detections or ()):
            if not isinstance(det, dict): continue
            cls_name = str(det.get("class_name") or "")
            if cls_name == "btn_auto_battle": auto_battle_visible = True
            elif cls_name == "btn_battle" and btn_battle is None: btn_battle = det
        return auto_battle_visible, btn_battle
    def _coach_shop_texts(self, ctx: Any, state_key: str, modal_title: str, shop_names: List[str]) -> List[str]:
        modal_texts: List[str] = []
        try:
            from core.agent_bridge.coach_monitor import read_detection_text_no_ocr
            shop_cards: List[Any] = []
            for cls_name in ("slot_shop", "slot_special_shop"):
                try: shop_cards.extend(ctx.get_unique_cards(cls_name) or [])
                except Exception: continue
            for det in shop_cards:
                name = self._coach_card_role_name(det)
                if name and name not in shop_names: shop_names.append(name)
                if state_key in self._COACH_MODAL_STATES or modal_title:
                    txt = read_detection_text_no_ocr(det, ctx)
                    if txt: modal_texts.append(txt)
        except Exception as exc: logger.debug(self._COACH_MILESTONE_FAIL_LOG, exc)
        return modal_texts
    def _coach_board_labels(self, ledger: Any, summary: Dict[str, Any]) -> None:
        try:
            from core.agent_bridge.coach_monitor import format_bench_unit_labels, split_field_unit_labels
            field_labels = split_field_unit_labels(getattr(ledger, "field_slots", None))
            if field_labels["front"]: summary["board_front"] = field_labels["front"]
            if field_labels["back"]: summary["board_back"] = field_labels["back"]
            bench_labels = format_bench_unit_labels(getattr(ledger, "bench_slots", None))
            if bench_labels: summary["bench"] = bench_labels
        except Exception as exc: logger.debug(self._COACH_MILESTONE_FAIL_LOG, exc)
    def _build_coach_structured_summary(self, *, current_state_val: str, ctx: Optional[PerceptionContext], cur_hp: Optional[int], stage_str: str, round_num: int) -> Dict[str, Any]:
        state, ledger = GLOBAL_MATCH_STATE, self.board_ledger
        st = str(current_state_val or "").strip().lower()
        summary: Dict[str, Any] = {"state_id": str(current_state_val or "").strip(), "stage": str(stage_str or "").strip(), "round_num": int(round_num or 1), "hp": cur_hp}
        gold = _first_attr(((ctx, "gold"), (ledger, "current_gold"), (state, "gold")))
        if gold is not None:
            try: summary["gold"] = int(gold)
            except (TypeError, ValueError): pass
        cur_pop = _first_attr(((ctx, "current_pop"), (ledger, "current_pop")))
        max_pop = _first_attr(((ctx, "max_pop"), (ledger, "max_capacity")))
        if cur_pop is not None:
            try: summary["current_pop"] = int(cur_pop)
            except (TypeError, ValueError): summary["current_pop"] = None
        if max_pop is not None:
            try: summary["max_pop"] = int(max_pop)
            except (TypeError, ValueError): summary["max_pop"] = None
        if summary.get("current_pop") is not None or summary.get("max_pop") is not None:
            summary["pop"] = "%s/%s" % (summary.get("current_pop"), summary.get("max_pop"))
        auto_battle_visible, btn_battle = self._coach_battle_ui(getattr(ctx, "detections", None) if ctx is not None else None)
        in_action = False
        if ctx is not None:
            try:
                from core.state_machine.subtasks import is_btn_battle_in_action
                in_action = bool(is_btn_battle_in_action(btn_battle, ctx))
            except Exception as exc: logger.debug(self._COACH_MILESTONE_FAIL_LOG, exc)
        summary["auto_battle_visible"] = auto_battle_visible
        summary["in_action"] = in_action
        summary["auto_combat"] = bool(st == "combat" or in_action or auto_battle_visible)
        summary["screen_fluctuating"] = bool(not bool(getattr(ctx, "is_stable", True)))
        partner = getattr(state, "partner", None)
        if partner is not None:
            label = str(getattr(partner, "display_label", None) or getattr(partner, "name", None) or getattr(partner, "variant_id", None) or "").strip()
            if label: summary["partner"] = label
        bosses = _clean_names(getattr(state, "match_bosses", ()))
        affixes = _clean_names(getattr(state, "enemy_affixes", ()))
        if st == "boss_preview" and ctx is not None and (not bosses or not affixes):
            try:
                from core.state_machine.nodes.boss_preview_node import extract_enemy_affixes_from_ctx, extract_match_bosses_from_ctx
                if not bosses: bosses = _clean_names(extract_match_bosses_from_ctx(ctx))
                if not affixes: affixes = _clean_names(extract_enemy_affixes_from_ctx(ctx))
            except Exception as exc: logger.debug(self._COACH_MILESTONE_FAIL_LOG, exc)
        if bosses: summary["bosses"] = bosses
        if affixes: summary["affixes"] = affixes
        extra_info = getattr(ctx, "extra_info", None) if ctx is not None else None
        modal_title = ""
        if isinstance(extra_info, dict): modal_title = str(extra_info.get("modal_title_text") or extra_info.get("_special_header_ocr") or "").strip()
        if modal_title: summary["modal_title"] = modal_title
        shop_names: List[str] = []
        modal_texts = self._coach_shop_texts(ctx, st, modal_title, shop_names) if ctx is not None else []
        if modal_texts: summary["modal_cards"] = (" / ".join(modal_texts))[:500]
        if shop_names: summary["shop"] = shop_names
        if ledger is not None: self._coach_board_labels(ledger, summary)
        bag: List[str] = []
        if ledger is not None:
            for item in list(getattr(ledger, "item_slots", []) or []):
                name = str(getattr(item, "item_name", "") or "").strip()
                if name and name not in bag: bag.append(name)
        if not bag: bag = _clean_names(getattr(state, "bag_items", ()))
        if bag: summary["bag"] = bag
        return summary
    def _maybe_capture_coach_milestone(self, frame: Any, *, current_state_val: str, ctx: Optional[PerceptionContext], cur_hp: Optional[int]) -> None:
        if not current_state_val: return
        try:
            if self._milestone_recorder is None:
                from core.agent_bridge.coach_monitor import get_milestone_recorder
                self._milestone_recorder = get_milestone_recorder()
            ledger = self.board_ledger
            stage_str = str(getattr(ctx, "stage", None) or getattr(GLOBAL_MATCH_STATE, "stage", None) or (getattr(ledger, "stage", None) if ledger is not None else "") or "").strip()
            round_num = int((getattr(ledger, "round_num", 1) if ledger is not None else 1) or 1)
            structured_summary = self._build_coach_structured_summary(current_state_val = current_state_val, ctx = ctx, cur_hp = cur_hp, stage_str = stage_str, round_num = round_num)
            mid = str(getattr(GLOBAL_MATCH_STATE, "match_id", "") or self._last_match_id or "").strip()
            entry = self._milestone_recorder.maybe_capture_milestone(frame, state_id = current_state_val, stage = stage_str, hp = cur_hp, round_num = round_num, match_id = mid, structured_summary = structured_summary)
            if entry:
                review_tag = "；" + str(entry.get("image_review_reason") or "") if entry.get("needs_image_review") else ""
                self.log(f"[CoachMilestone] 已记录关键节点 {entry.get('key')} " f"(state={current_state_val}, stage={stage_str or '-'}, hp={cur_hp}, " f"text_first={not entry.get('needs_image_review')}){review_tag}")
        except Exception as exc: logger.debug(self._COACH_MILESTONE_FAIL_LOG, exc)
    def _sync_match_lifecycle_and_partner(self, ctx: PerceptionContext, *, skip_perception_update: bool = False) -> None:
        MatchLifecycleCoordinator.sync_match_lifecycle_and_partner(self, ctx, skip_perception_update = skip_perception_update)
    def _combat_in_progress_guard(self, ctx: PerceptionContext) -> ActionResult:
        return RunnerGuardMonitor.combat_in_progress_guard(self, ctx)
    def _check_unknown_timeout_snapshot(self, frame: Any, current_state_val: str, *, has_detections: Optional[bool] = None) -> None:
        RunnerGuardMonitor.check_unknown_timeout_snapshot(self, frame, current_state_val, has_detections = has_detections)
    def _observe_progress_watchdog(self, ctx: PerceptionContext) -> Any:
        watchdog = getattr(self, "progress_watchdog", None)
        if watchdog is None: return None
        try:
            sm, ledger = self.state_machine, self.board_ledger
            extra_info = getattr(ctx, "extra_info", None)
            res_state: Dict[str, Any] = {}
            if isinstance(extra_info, dict):
                for rk in ("gold", "current_gold", "max_pop", "population", "trailblaze_power"):
                    if extra_info.get(rk) is not None: res_state[rk] = extra_info.get(rk)
            if ledger is not None:
                if "gold" not in res_state and getattr(ledger, "current_gold", None) is not None: res_state["ledger_gold"] = getattr(ledger, "current_gold")
                if "max_pop" not in res_state and getattr(ledger, "max_capacity", None) is not None: res_state["ledger_max_pop"] = getattr(ledger, "max_capacity")
                if getattr(ledger, "current_pop", None) is not None: res_state["ledger_current_pop"] = getattr(ledger, "current_pop")
            observation = watchdog.record_frame(getattr(ctx, "frame", None), getattr(ctx, "detections", None) or [], state_id = getattr(sm, "current_state", StateID.UNKNOWN), round_num = getattr(ledger, "round_num", None), ocr_tokens = getattr(ctx, "ocr_tokens", None), resolution = getattr(ctx, "resolution", None), arbiter_breakdowns = getattr(sm, "last_breakdowns", None), available_states = set(getattr(sm, "nodes", {}) or {}), ocr_text = str(getattr(ctx, "all_ocr_text", "") or ""), resource_state = res_state or None)
        except Exception as exc:
            logger.debug("进度看门狗帧观测失败: %s", exc)
            return None
        try:
            blocked = watchdog.get_blocked_actions() if hasattr(watchdog, "get_blocked_actions") else watchdog.get_suppressed_actions()
            if isinstance(getattr(ctx, "extra_info", None), dict):
                ctx.extra_info["suppressed_actions"] = sorted(blocked)
                quarantined = watchdog.get_quarantined_actions() if hasattr(watchdog, "get_quarantined_actions") else set()
                ctx.extra_info["progress_watchdog"] = {"suppressed_actions": sorted(blocked), "quarantined_actions": sorted(quarantined)}
        except Exception: pass
        return observation
    def _record_progress_action(self, ctx: PerceptionContext, act_res: Optional[ActionResult]) -> None:
        watchdog = getattr(self, "progress_watchdog", None)
        if watchdog is None or act_res is None: return
        action_type = str(getattr(act_res, "action_type", "") or "")
        if not action_type or action_type in ("idle", "none"): return
        if action_type == "combat_started": self._last_combat_activity_ts = time.monotonic()
        target_sig = str(getattr(act_res, "message", "") or action_type)
        try: watchdog.record_action(getattr(self.state_machine, "current_state", StateID.UNKNOWN), action_type, target_sig = target_sig)
        except Exception as exc: logger.debug("进度看门狗动作记录失败: %s", exc)
    def _maybe_run_unstuck(self, ctx: PerceptionContext, current_state_val: str = "unknown", *, productive: bool = False) -> Optional[ActionResult]:
        result = RunnerGuardMonitor.maybe_execute_unstuck(self, ctx, current_state_val, productive = productive)
        if result is not None and getattr(result, "message", ""): self.log(result.message)
        return result
    def _grab_frame(self, allow_desktop_fallback: bool = True, fallback_timeout: float = 0.5):
        if self._stop_event.is_set(): return None, "stopped", 0.0
        if self.capture_device is not None and getattr(self.capture_device, "is_running", False):
            mat = self.capture_device.get_latest_frame(timeout = 0.2)
            if mat is not None: return mat, "shared_capture", 0.0
        if self._recognizer is not None and hasattr(self._recognizer, "capture_frame"):
            return self._recognizer.capture_frame(prefer_game = True, allow_desktop_fallback = allow_desktop_fallback)
        if self.capture_device is not None: return self.capture_device.capture_single_frame(timeout = fallback_timeout), "game_capture", 0.0
        return None, "capture_unavailable", 0.0
    def _wait_for_visual_transition(self, prev_dets_count: int = 0, timeout: Optional[float] = None, baseline_det_count: Optional[int] = None) -> bool:
        # 默认值必须实时读取 GLOBAL_SETTINGS（不得在 def 时求值），否则 timing_calibrator 校准结果永远不生效
        eff_timeout = float(timeout) if timeout is not None else float(GLOBAL_SETTINGS.timing.visual_transition_timeout_s)
        return RunnerGuardMonitor.wait_for_visual_transition(self, prev_dets_count = prev_dets_count, timeout = eff_timeout, baseline_det_count = baseline_det_count)
    def _emit_status(self, *, tick_count: int, current_state: str, last_action_desc: str, gold: Optional[int] = None, current_pop: Optional[int] = None, max_pop: Optional[int] = None, hp: Optional[int] = None, score: float = 0.0) -> None:
        cur_partner = getattr(GLOBAL_MATCH_STATE, "partner", None)
        self.on_status_change({
            "tick": tick_count, "current_state": current_state,
            "main_bond": getattr(self.policy_engine, "main_bond", "") or "动态推算中",
            "secondary_bonds": list(getattr(self.policy_engine, "secondary_bonds", [])),
            "last_action_desc": last_action_desc,
            "is_paused": self._paused, "gold": gold, "current_pop": current_pop, "max_pop": max_pop,
            "hp": hp, "stage": getattr(GLOBAL_MATCH_STATE, "stage", "") or None,
            "partner": getattr(cur_partner, "display_label", None) if cur_partner else None,
            "match_bosses": list(getattr(GLOBAL_MATCH_STATE, "match_bosses", (None, None, None))),
            "current_boss": getattr(GLOBAL_MATCH_STATE, "current_boss", None), "score": score})
    def _emit_tick_status(self, tick_count: int, current_state: str, last_action_desc: str, ctx: Optional[PerceptionContext], hp: Optional[int], score: float) -> None:
        self._emit_status(tick_count = tick_count, current_state = current_state, last_action_desc = last_action_desc, gold = getattr(ctx, "gold", None), current_pop = getattr(ctx, "current_pop", None), max_pop = getattr(ctx, "max_pop", None), hp = hp, score = score)
    def _foreground_blocked(self) -> bool:
        executor = self.executor
        if self.dry_run or not hasattr(executor, "is_game_foreground"): return False
        if not getattr(executor, "require_foreground", True): return False
        return not executor.is_game_foreground()
    def _should_render_preview(self) -> bool:
        if not self._has_preview_listener: return False
        checker = self._has_preview_subscribers
        if callable(checker):
            try:
                if not checker(): return False
            except Exception:
                return False
        now = time.monotonic()
        if (now - self._last_preview_render_ts) < self._preview_min_interval_s:
            return False
        self._last_preview_render_ts = now
        return True
    def _recognize_frame(self, rec: Any, frame: Any, source_name: str, cap_ms: float) -> Dict[str, Any]:
        if hasattr(rec, "process_and_identify"):
            return rec.process_and_identify(frame, source_name, capture_ms = cap_ms, save_session = False, write_preview_file = False, render_annotations = self._should_render_preview()) or {}
        if hasattr(rec, "recognize"): return rec.recognize(frame) or {}
        return {}
    def _maybe_enrich_unknown_full_ocr(self, ctx: PerceptionContext, frame: Any, *, min_interval_s: float = 1.5) -> bool:
        """On-demand full-frame OCR fallback for stable non-combat UNKNOWN frames."""
        if frame is None or getattr(frame, "size", 0) == 0 or ctx is None:
            return False
        extra = getattr(ctx, "extra_info", None)
        if not isinstance(extra, dict):
            extra = {}
            ctx.extra_info = extra
        if extra.get("_full_frame_ocr_done"):
            return False
        dets = getattr(ctx, "detections", None) or ()
        if any(d.get("class_name") == "btn_auto_battle" for d in dets if isinstance(d, dict)):
            return False
        from core.state_machine._runner.guards import combat_window_active
        if combat_window_active(self):
            return False
        now = time.monotonic()
        if (now - float(getattr(self, "_last_full_ocr_ts", 0.0) or 0.0)) < float(min_interval_s):
            return False
        ocr_eng = extra.get("ocr_engine")
        if ocr_eng is None:
            rec = getattr(self, "_recognizer", None)
            ocr_eng = getattr(rec, "ocr_engine", None) if rec is not None else None
        if ocr_eng is None:
            try:
                from core.perception.ocr_engine import get_shared_ocr_engine
                ocr_eng = get_shared_ocr_engine()
            except Exception:
                ocr_eng = None
        if ocr_eng is None or not callable(getattr(ocr_eng, "recognize_full_frame", None)):
            return False
        self._last_full_ocr_ts = now
        try:
            tokens = ocr_eng.recognize_full_frame(frame, max_width = 1280, use_cache = True) or []
        except Exception as exc:
            logger.debug("UNKNOWN full-frame OCR fallback error: %s", exc)
            return False
        extra["_full_frame_ocr_done"] = True
        if not tokens:
            return False
        existing = list(getattr(ctx, "ocr_tokens", None) or ())
        seen = {
            (str(t.get("text") or "").strip(), int(round(float((t.get("center") or (0, 0))[0]) / 24.0)), int(round(float((t.get("center") or (0, 0))[1]) / 24.0)))
            for t in existing if isinstance(t, dict) and t.get("text")
        }
        added = 0
        for tok in tokens:
            if not isinstance(tok, dict):
                continue
            txt = str(tok.get("text") or "").strip()
            if not txt:
                continue
            cx, cy = tok.get("center") or (0, 0)
            sig = (txt, int(round(float(cx) / 24.0)), int(round(float(cy) / 24.0)))
            if sig in seen:
                continue
            seen.add(sig)
            existing.append(tok)
            added += 1
        ctx.ocr_tokens = existing
        merged_all = " ".join(str(t.get("text") or "").strip() for t in existing if isinstance(t, dict) and t.get("text"))
        if merged_all:
            ctx.all_ocr_text = merged_all
        extra.pop("_cached_all_texts", None)
        extra.pop("_cached_has_any_ocr", None)
        extra["_full_frame_ocr_added"] = added
        logger.info("UNKNOWN full-frame OCR fallback added %d tokens (total=%d)", added, len(existing))
        return added > 0 or bool(existing)
    def _invalidate_caches_for_action(self, rec: Any, act_res: Optional[ActionResult], act_type: str) -> None:
        if act_res is None or not getattr(act_res, "success", False) or not act_type: return
        try:
            from core.decision.mechanics.equip_consensus import DirtyMask, dirty_mask_for_action
            from core.perception._recognizer.yolo_runtime import YoloRuntime
            dirty = dirty_mask_for_action(act_type)
            if dirty == DirtyMask.NONE: return
            if dirty & DirtyMask.EQUIP:
                equipment_mgr = getattr(self, "equipment_mgr", None)
                if equipment_mgr is None: equipment_mgr = getattr(self.state_machine, "equipment_mgr", None)
                if equipment_mgr is None: equipment_mgr = getattr(self.board_ledger, "equipment_mgr", None)
                tracker = getattr(equipment_mgr, "_tracker", None)
                if tracker is not None and hasattr(tracker, "equip_consensus"): tracker.equip_consensus.invalidate_all()
            YoloRuntime.invalidate_static_frame_cache(rec)
            try:
                from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher
                SlotMetricMatcher.reset_temporal_tracker(rec)
            except Exception:
                pass
            GLOBAL_MATCH_STATE._last_action_dirty_mask = int(dirty)
        except Exception as exc: logger.warning("输入动作后标脏/失效装备一致性缓存失败 (action=%s): %s", act_type, exc)
    def _run_loop(self) -> None:
        from core.infra.elevation import ensure_system_context
        ensure_system_context()
        self.log("主控调度循环已进入就绪工作流")
        try:
            from core.infra.timing_calibrator import calibrate_and_apply_timing
            calibrate_and_apply_timing(self.recognizer, logger_cb = self.log, stop_event = self._stop_event)
        except Exception as exc:
            logger.debug("截屏间隔自动校准跳过: %s", exc)
        tick_count = 0
        try:
            while not self._stop_event.is_set():
                if not self._pause_event.is_set():
                    self._stop_event.wait(0.2)
                    if self._failsafe_latched:
                        continue
                    try: self._probe_kill_switch()
                    except EmergencyAbortException as exc:
                        if self._is_cursor_failsafe_reason(str(exc)):
                            self._enter_failsafe_pause(str(exc))
                            continue
                        logger.critical("【暂停态硬中断】暂停期间检测到物理急停: %s", exc)
                        self._latch_executor_fuse(str(exc))
                        self.log(f"🛑【暂停态硬中断】暂停期间收到物理急停，已熔断并停机: {exc}")
                        self._running = False
                        self._stop_event.set()
                        break
                    continue
                tick_count += 1
                t_start = time.time()
                try:
                    self._probe_kill_switch()
                    if self._stop_event.is_set(): break
                    if self._foreground_blocked():
                        if not getattr(self, "_fg_paused_logged", False):
                            self._fg_paused_logged = True
                            self.log("⏸ 当前最上方窗口不是《崩坏：星穹铁道》，已暂停操作等待切回游戏窗口。")
                            self._emit_status(tick_count = tick_count, current_state = "waiting_foreground", last_action_desc = "游戏窗口未置顶，暂停操作等待切回...", hp = self._resolve_current_hp(None, self.board_ledger), score = 0.0)
                        self._stop_event.wait(0.25)
                        continue
                    elif getattr(self, "_fg_paused_logged", False):
                        self._fg_paused_logged = False
                        self.log("▶️ 已切回《崩坏：星穹铁道》前台窗口，恢复自动操作。")
                    frame, source_name, cap_ms = self._grab_frame()
                    if self._stop_event.is_set(): break
                    if frame is None:
                        self._stop_event.wait(0.1)
                        continue
                    report: Dict[str, Any] = {}
                    rec = self.recognizer
                    if self._stop_event.is_set(): break
                    if rec:
                        # 稳态自动战斗快路径：仅当处于活跃战斗窗口且连续 ≥2 帧无任何交互 UI（含 btn_auto_battle 技能栏）时，
                        # 仅跑 YOLO 探测状态变化，跳过耗时的 ArcFace 与全屏 OCR；
                        # 一旦出现 btn_auto_battle（需按 V）或任何商店/弹窗/结算 UI，立刻对同一帧补跑全量识别，绝不漏切状态。
                        use_combat_fast_probe = (
                            self._steady_combat_streak >= 2
                            and (self._steady_combat_streak % 8) != 0
                            and hasattr(rec, "recognize")
                        )
                        if use_combat_fast_probe:
                            fast_rep = rec.recognize(frame, run_ocr = False, run_metric = False, skip_if_static = True, diff_thresh = 0.6) or {}
                            fast_dets = fast_rep.get("detections") or []
                            still_auto_combat = not any(d.get("class_name") in _INTERACTIVE_UI_CLASSES for d in fast_dets)
                            if still_auto_combat:
                                report = fast_rep
                            else:
                                self._steady_combat_streak = 0
                                report = self._recognize_frame(rec, frame, source_name, cap_ms)
                        else:
                            report = self._recognize_frame(rec, frame, source_name, cap_ms)
                    if self._stop_event.is_set(): break
                    annotated_path = report.get("annotated_path", "")
                    self.on_preview(annotated_path, report)
                    ctx = PerceptionContext.from_recognizer_report(frame, report)
                    ctx.timestamp = time.time()
                    dets = ctx.detections
                    self._sync_match_lifecycle_and_partner(ctx)
                    self._observe_progress_watchdog(ctx)
                    has_interactive_ui = any(d.get("class_name") in _INTERACTIVE_UI_CLASSES for d in dets)
                    ocr_recovered_no_ui = False
                    if not has_interactive_ui:
                        from core.state_machine._runner.guards import combat_window_active
                        if combat_window_active(self):
                            self._steady_combat_streak += 1
                            self._no_ui_noncombat_streak = 0
                        else:
                            self._steady_combat_streak = 0
                            self._no_ui_noncombat_streak = int(getattr(self, "_no_ui_noncombat_streak", 0) or 0) + 1
                            if self._no_ui_noncombat_streak >= 2 and self._maybe_enrich_unknown_full_ocr(ctx, frame):
                                ocr_recovered_no_ui = True
                        if not ocr_recovered_no_ui:
                            guard_res = self._combat_in_progress_guard(ctx)
                            self.state_machine.current_state = StateID.UNKNOWN
                            self._check_unknown_timeout_snapshot(frame, "unknown", has_detections = bool(dets))
                            unstuck_res = self._maybe_run_unstuck(ctx, "unknown")
                            last_desc = unstuck_res.message if unstuck_res is not None and getattr(unstuck_res, "message", "") else guard_res.message
                            self._emit_tick_status(tick_count, "unknown", last_desc, ctx, self._resolve_current_hp(ctx, self.board_ledger), 0.0)
                            self._stop_event.wait(float(getattr(GLOBAL_SETTINGS.timing, "combat_poll_sleep_s", 0.22) or 0.22))
                            continue
                    else:
                        self._no_ui_noncombat_streak = 0
                    if any(d.get("class_name") == "btn_auto_battle" for d in dets) and not any(d.get("class_name") in _NON_AUTO_INTERACTIVE_CLASSES for d in dets):
                        self._steady_combat_streak = 0
                        self.state_machine.current_state = StateID.COMBAT
                        self.match_quota.note_state(StateID.COMBAT)
                        guard_res = self._combat_in_progress_guard(ctx)
                        self._check_unknown_timeout_snapshot(frame, "combat")
                        if guard_res.message: self.log(f"[combat] {guard_res.action_type}: {guard_res.message}")
                        self._emit_tick_status(tick_count, "combat", guard_res.message, ctx, self._resolve_current_hp(ctx, self.board_ledger), 1.0)
                        self._stop_event.wait(float(getattr(GLOBAL_SETTINGS.timing, "combat_poll_sleep_s", 0.22) or 0.22))
                        continue
                    self._sync_coach_guidance_if_changed()
                    self._steady_combat_streak = 0
                    quota_snap = self.match_quota.observe(ctx, state_id=getattr(self.state_machine, "current_state", None))
                    if quota_snap.get("quota_reached") and quota_snap.get("lobby_start_visible"):
                        msg = f"Target match quota reached ({quota_snap['matches_started']}/{quota_snap['target_matches']}); auto-pausing before starting next match."
                        self.log(msg)
                        self.pause()
                        cb = getattr(self, "on_quota_paused", None)
                        if callable(cb):
                            try: cb(quota_snap)
                            except Exception: pass
                        self._emit_tick_status(tick_count, "lobby", msg, ctx, self._resolve_current_hp(ctx, self.board_ledger), 1.0)
                        continue
                    step_report = self.state_machine.step(ctx, executor = self.executor)
                    if (
                        getattr(self.state_machine, "current_state", StateID.UNKNOWN) == StateID.UNKNOWN
                        and getattr(ctx, "is_stable", False)
                        and self._maybe_enrich_unknown_full_ocr(ctx, frame)
                    ):
                        step_report = self.state_machine.step(ctx, executor = self.executor)
                    self.match_quota.note_state(getattr(self.state_machine, "current_state", None))
                    self._sync_match_lifecycle_and_partner(ctx, skip_perception_update = True)
                    current_state_val = self.state_machine.current_state.value if getattr(self.state_machine, "current_state", None) else ""
                    self._check_unknown_timeout_snapshot(frame, current_state_val or "unknown", has_detections = bool(dets))
                    if current_state_val and current_state_val != self._last_state_name:
                        self._last_state_name = current_state_val
                        self.on_state_change(current_state_val)
                    act_res: Optional[ActionResult] = step_report.get("action_result") if isinstance(step_report, dict) else (step_report if isinstance(step_report, ActionResult) else None)
                    has_non_auto_interactive = any(d.get("class_name") in _NON_AUTO_INTERACTIVE_CLASSES for d in dets)
                    has_auto_battle = any(d.get("class_name") == "btn_auto_battle" for d in dets)
                    if has_auto_battle and not has_non_auto_interactive and getattr(self.state_machine, "current_state", StateID.UNKNOWN) == StateID.UNKNOWN and (act_res is None or (not act_res.success and not act_res.action_type)):
                        act_res = self._combat_in_progress_guard(ctx)
                        act_type, act_msg = act_res.action_type, act_res.message
                    else:
                        act_type = getattr(act_res, "action_type", "") if act_res else ""
                        act_msg = getattr(act_res, "message", "") if act_res else ""
                        if act_msg: self.log(f"[{current_state_val}] {act_type}: {act_msg}")
                    self._record_progress_action(ctx, act_res)
                    productive = bool(act_res is not None and getattr(act_res, "success", False) and act_type and act_type not in _IDLE_ACTION_TYPES)
                    unstuck_res = self._maybe_run_unstuck(ctx, current_state_val or "unknown", productive = productive)
                    if unstuck_res is not None:
                        act_type = getattr(unstuck_res, "action_type", "") or act_type
                        act_msg = getattr(unstuck_res, "message", "") or act_msg
                    RunnerTelemetryHook.persist_action_if_needed(self, current_state_val, act_type, act_msg)
                    self._invalidate_caches_for_action(rec, act_res, act_type)
                    ledger = self.board_ledger
                    cur_gold = _first_attr(((ctx, "gold"), (ledger, "current_gold")))
                    cur_pop = _first_attr(((ctx, "current_pop"), (ledger, "current_pop")))
                    max_pop = _first_attr(((ctx, "max_pop"), (ledger, "max_capacity")))
                    cur_hp = self._resolve_current_hp(ctx, ledger)
                    self._maybe_capture_coach_milestone(frame, current_state_val = current_state_val, ctx = ctx, cur_hp = cur_hp)
                    last_score = float(getattr(self.state_machine, "last_best_score", 0.0) or 0.0)
                    RunnerTelemetryHook.record_combat_round_if_needed(self, ledger, act_type, cur_gold, cur_pop, cur_hp)
                    self._emit_status(tick_count = tick_count, current_state = current_state_val or "unknown", last_action_desc = act_msg or "观察等待中", gold = cur_gold, current_pop = cur_pop, max_pop = max_pop, hp = cur_hp, score = last_score)
                    if act_type and act_type not in ("idle", "none", "combat_running", "combat_idle"):
                        self._wait_for_visual_transition(prev_dets_count = len(dets))
                    else:
                        elapsed = time.time() - t_start
                        self._stop_event.wait(max(0.05, GLOBAL_SETTINGS.timing.runner_loop_tick_target_s - elapsed))
                except EmergencyAbortException as e:
                    if self._is_cursor_failsafe_reason(str(e)):
                        logger.critical("Cursor Fail-Safe received in loop; pausing with memory preserved: %s", e)
                        self._enter_failsafe_pause(str(e))
                        continue
                    logger.critical("【硬中断停机】收到系统级安全熔断信号: %s", e)
                    self._latch_executor_fuse(str(e))
                    self.log(f"🛑【硬中断停机】自动化流程已强制终止: {e}")
                    self._running = False
                    self._stop_event.set()
                    break
                except Exception as e:
                    logger.error("[全自动对局异常栈]: %s", e)
                    self.log(f"[异常告警] 对局循环发生异常: {e}")
                    self._stop_event.wait(0.5)
        finally:
            self._running = False
            try: self.capture_device.stop()
            except Exception: pass
            RunnerTelemetryHook.complete_match_on_exit(self)
            try:
                store = getattr(self, "session_store", None)
                if store is not None and not getattr(GLOBAL_MATCH_STATE, "is_match_ended", False):
                    combat_node = self.state_machine.get_state(StateID.COMBAT) if self.state_machine is not None else None
                    eq_mgr = getattr(combat_node, "equipment_mgr", None) if combat_node is not None else None
                    store.sync_from_runtime(
                        board_ledger = self.board_ledger,
                        policy_engine = self.policy_engine,
                        production_ledger = getattr(self.state_machine, "production_ledger", None),
                        synergy_engine = getattr(self.state_machine, "synergy_engine", None),
                        equipment_mgr = eq_mgr,
                        current_state = self._last_state_name or "",
                    )
                    store.flush()
            except Exception as exc:
                logger.debug("flush session snapshot on exit failed: %s", exc)
            self._reap_kill_switch_sentinel()
            need_deferred_cleanup = False
            with self._lifecycle_lock:
                if getattr(self, "_pending_cleanup_on_exit", False):
                    self._pending_cleanup_on_exit = False
                    need_deferred_cleanup = True
                if self._thread is threading.current_thread():
                    self._thread = None
            if need_deferred_cleanup:
                self._cleanup_resources()
        self.log("🏁【货币战争全自动对局】主控调度循环已安全退出并处于空闲状态。")
__all__ = ["CurrencyWarGameRunner"]