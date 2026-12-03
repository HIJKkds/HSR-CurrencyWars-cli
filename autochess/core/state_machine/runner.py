# -*- coding: utf-8 -*-
"""
core/state_machine/runner.py - 货币战争星型状态机全自动化对局运行器 (CurrencyWarGameRunner)

内部协作者已拆分为 `core/state_machine/_runner/`（`lifecycle.py`, `guards.py`, `telemetry_hook.py`），
本文件保留 `CurrencyWarGameRunner` 门面与全部公开/生命周期接口 100% 向后兼容。
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.infra.action import ActionExecutor, ClickMode, EmergencyAbortException
from core.infra.capture import get_shared_capture
from core.settings import GLOBAL_SETTINGS
from core.state_machine._runner import (
    ActionProgressWatchdog,
    MatchLifecycleCoordinator,
    RunnerGuardMonitor,
    RunnerTelemetryHook,
)
from core.state_machine.arbiter import StarStateMachine, build_currency_war_state_machine
from core.state_machine.base import ActionResult, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.session_store import MatchSessionStore
from core.telemetry.combat_analytics import CombatTelemetryCollector

logger = logging.getLogger("CurrencyWarRunner")

_INTERACTIVE_UI_CLASSES = frozenset({
    "btn_battle",
    "slot_shop",
    "slot_bench",
    "btn_refresh",
    "slot_front",
    "slot_item",
    "drop_mineral",
    "slot_special_shop",
    "btn_auto_battle",
})
_NON_AUTO_INTERACTIVE_CLASSES = _INTERACTIVE_UI_CLASSES - {"btn_auto_battle"}
_IDLE_ACTION_TYPES = frozenset({
    "idle",
    "none",
    "combat_running",
    "combat_idle",
    "combat_in_progress",
    "auto_battle_toggled_v",
    "strategy_confirm_cooldown",
    "env_confirm_cooldown",
})


class CurrencyWarGameRunner:
    """全自动对局主循环运行器门面"""

    def __init__(
        self,
        recognizer: Optional[Any] = None,
        state_machine: Optional[StarStateMachine] = None,
        executor: Optional[ActionExecutor] = None,
        dry_run: bool = False,
        click_mode: ClickMode = ClickMode.PHYSICAL,
        on_log: Optional[Callable[[str], None]] = None,
        on_preview: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        on_status_change: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_state_change: Optional[Callable[[str], None]] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self.dry_run = dry_run
        self.click_mode = click_mode
        self._has_preview_listener: bool = on_preview is not None
        self.on_log = on_log or (lambda msg: None)
        self.on_preview = on_preview or (lambda p, rep: None)
        self.on_status_change = on_status_change or (lambda s: None)
        self.on_state_change = on_state_change or (lambda st: None)

        self._recognizer = recognizer
        self._owns_recognizer: bool = False
        self.state_machine: StarStateMachine = (
            state_machine if state_machine is not None else build_currency_war_state_machine(dry_run=self.dry_run)
        )
        self.executor: ActionExecutor = (
            executor if executor is not None else ActionExecutor(dry_run=self.dry_run, default_mode=self.click_mode)
        )
        self.capture_device = get_shared_capture()
        # 折中弹性调度：动作熔断跳过 + 进度看门狗 + 渐进式安全脱困
        self.progress_watchdog: ActionProgressWatchdog = (
            kwargs.get("progress_watchdog") or ActionProgressWatchdog()
        )

        self._running: bool = False
        self._paused: bool = False
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._thread: Optional[threading.Thread] = None
        self._lifecycle_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._last_state_name: str = ""
        # 最近一次自动战斗证据时间戳（monotonic）：UNKNOWN 超时守卫据此区分正常战斗期与真正卡死
        self._last_combat_activity_ts: float = 0.0
        self.hotkey_settings = getattr(GLOBAL_SETTINGS, "hotkey", None)
        self._hotkey_manager: Optional[Any] = None

        combat_node = self.state_machine.get_state(StateID.COMBAT)
        shop_node = self.state_machine.get_state(StateID.SHOP_DECISION)
        if combat_node and hasattr(combat_node, "policy_engine"):
            self.policy_engine = combat_node.policy_engine
        elif shop_node and hasattr(shop_node, "policy_engine"):
            self.policy_engine = shop_node.policy_engine
        else:
            self.policy_engine = CurrencyWarPolicyEngine()

        # 若本地存在已导出的轻量 ONNX 阵容推理模型，实机运行器自动挂载（缺失时 100% 静默回退规则）
        if hasattr(self.policy_engine, "enable_lineup_model"):
            try:
                self.policy_engine.enable_lineup_model()
            except Exception:
                pass

        if combat_node and hasattr(combat_node, "board_ledger"):
            self._board_ledger = combat_node.board_ledger
        elif shop_node and hasattr(shop_node, "board_ledger"):
            self._board_ledger = shop_node.board_ledger
        else:
            self._board_ledger = None

        self.telemetry: CombatTelemetryCollector = (
            getattr(self.state_machine, "telemetry_collector", None) or CombatTelemetryCollector()
        )
        self.session_store: MatchSessionStore = (
            kwargs.get("session_store")
            or getattr(self.state_machine, "session_store", None)
            or MatchSessionStore()
        )
        self.auto_restore_session: bool = bool(kwargs.get("auto_restore_session", False))
        self._last_recorded_round: int = -1
        self._last_match_id: str = str(getattr(GLOBAL_MATCH_STATE, "match_id", "") or "")
        self._coach_guidance_mtime: float = -1.0
        self._milestone_recorder: Optional[Any] = None
        p_init = getattr(GLOBAL_MATCH_STATE, "partner", None)
        self._last_partner_key: Optional[str] = (
            getattr(p_init, "variant_id", None) or getattr(p_init, "display_label", None) or getattr(p_init, "name", None)
            if p_init is not None
            else None
        )

    @property
    def board_ledger(self) -> Optional[Any]:
        if self._board_ledger is None and self.state_machine:
            cnode = self.state_machine.get_state(StateID.COMBAT)
            if cnode and hasattr(cnode, "board_ledger"):
                self._board_ledger = cnode.board_ledger
        return self._board_ledger

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def recognizer(self) -> Any:
        if self._recognizer is None:
            if self._stop_event.is_set():
                return None
            try:
                from core.perception.recognizer import LiveGameRecognizer

                self._recognizer = LiveGameRecognizer()
                self._owns_recognizer = True
            except Exception as e:
                logger.warning("LiveGameRecognizer 初始化延迟: %s", e)
        return self._recognizer

    def log(self, msg: str) -> None:
        logger.info(msg)
        self.on_log(msg)

    def bind_hotkey_manager(
        self,
        hotkey_mgr: Any,
        on_snapshot: Optional[Callable[[], None]] = None,
    ) -> None:
        """绑定全局热键管理器（F8 暂停 / F9 抓拍 / Shift+Esc 熔断，读取 HotkeySettings）。"""
        self._hotkey_manager = hotkey_mgr
        RunnerGuardMonitor.bind_hotkey_manager(self, hotkey_mgr, on_snapshot=on_snapshot)

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                self.log("上一次调度循环尚未退出，忽略本次启动。")
                return
            if self._running:
                return
            if hasattr(self.executor, "reset_abort"):
                self.executor.reset_abort()
            if getattr(GLOBAL_MATCH_STATE, "is_match_ended", False) and not self.auto_restore_session:
                GLOBAL_MATCH_STATE.reset_for_new_match("runner_start")
                self._reset_runtime_for_new_match()
                self._last_match_id = str(getattr(GLOBAL_MATCH_STATE, "match_id", "") or "")
            self._stop_event.clear()
            self._running = True
            self._paused = False
            self._pause_event.set()
            self._thread = threading.Thread(
                target=self._run_loop,
                daemon=True,
                name="CurrencyWarRunnerThread",
            )
            try:
                if not self.capture_device.start():
                    logger.warning("常驻捕获启动失败，回退单帧捕获。")
            except Exception as e:
                logger.warning("常驻捕获启动失败，回退单帧捕获: %s", e)
            self._thread.start()
        self.log("🚀【货币战争全自动对局】主控调度中枢已启动！")

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._running = False
            self._stop_event.set()
            self._pause_event.set()
            thread_to_join = self._thread
            self._thread = None
        if thread_to_join and thread_to_join.is_alive() and thread_to_join is not threading.current_thread():
            thread_to_join.join(timeout=2.0)
            if thread_to_join.is_alive():
                with self._lifecycle_lock:
                    if self._thread is None:
                        self._thread = thread_to_join
                self.log("工作线程 2s 内未退出，将在当前迭代结束后自行退出（不会重复启动）。")
        try:
            self.capture_device.stop()
        except Exception:
            pass
        if self._owns_recognizer and self._recognizer is not None:
            try:
                if hasattr(self._recognizer, "release"):
                    self._recognizer.release()
            except Exception:
                pass
            self._recognizer = None
            self._owns_recognizer = False
        self.log("⏹【货币战争全自动对局】主控已安全停止。")

    def pause(self) -> None:
        with self._lifecycle_lock:
            self._paused = True
            self._pause_event.clear()
        self.log("⏸【货币战争全自动对局】已暂停！")

    def resume(self) -> None:
        with self._lifecycle_lock:
            self._paused = False
            self._pause_event.set()
        self.log("▶️【货币战争全自动对局】已恢复运行！")

    def toggle_pause(self) -> bool:
        with self._lifecycle_lock:
            if not self._running:
                return False
            if self._paused:
                self.resume()
            else:
                self.pause()
            return self._paused

    @staticmethod
    def _resolve_current_hp(ctx: Optional[PerceptionContext], ledger: Optional[Any]) -> Optional[int]:
        return MatchLifecycleCoordinator.resolve_current_hp(ctx, ledger)

    def _reset_runtime_for_new_match(self) -> None:
        MatchLifecycleCoordinator.reset_runtime_for_new_match(self)
        watchdog = getattr(self, "progress_watchdog", None)
        if watchdog is not None:
            try:
                watchdog.reset()
            except Exception as exc:
                logger.debug("重置进度看门狗失败: %s", exc)
        self._last_combat_activity_ts = 0.0
        self._last_combat_unknown_log_ts = 0.0
        self._coach_guidance_mtime = -1.0

    def _sync_coach_guidance_if_changed(self) -> None:
        """热加载 LLM 教练写入的 `coach_guidance.json`（按 mtime 节流，无变化几乎零开销）。"""
        try:
            from core.agent_bridge.coach_monitor import (
                apply_coach_guidance_to_policy,
                get_coach_guidance_path,
                read_coach_guidance,
            )

            gpath = get_coach_guidance_path()
            if not gpath.is_file():
                return
            mtime = float(gpath.stat().st_mtime)
            if mtime == self._coach_guidance_mtime:
                return
            self._coach_guidance_mtime = mtime
            guidance = read_coach_guidance(guidance_path=gpath)
            g_mid = str(guidance.get("match_id") or "").strip()
            cur_mid = str(getattr(GLOBAL_MATCH_STATE, "match_id", "") or self._last_match_id or "").strip()
            if guidance.get("active") and g_mid and cur_mid and g_mid != cur_mid:
                return
            res = apply_coach_guidance_to_policy(self.policy_engine, guidance)
            if res.get("applied"):
                self.log(f"[CoachGuidance] 已热加载 LLM 教练指令: {', '.join(res.get('fields') or [])}")
            elif res.get("cleared"):
                self.log("[CoachGuidance] 已清除 LLM 教练指令，恢复默认策略")
        except Exception as exc:
            logger.debug("热加载 LLM 教练指导失败: %s", exc)

    def _maybe_capture_coach_milestone(
        self,
        frame: Any,
        *,
        current_state_val: str,
        ctx: Optional[PerceptionContext],
        cur_hp: Optional[int],
    ) -> None:
        """在关键战略节点自动抓拍清晰 JPEG（供多模态 LLM 读取词缀/首领/选卡/结算，不改动 YOLO）。"""
        if frame is None or not current_state_val:
            return
        try:
            if self._milestone_recorder is None:
                from core.agent_bridge.coach_monitor import get_milestone_recorder

                self._milestone_recorder = get_milestone_recorder()
            ledger = self.board_ledger
            stage_str = str(
                getattr(ctx, "stage", None)
                or getattr(GLOBAL_MATCH_STATE, "stage", None)
                or (getattr(ledger, "stage", None) if ledger is not None else "")
                or ""
            ).strip()
            round_num = int(
                (getattr(ledger, "round_num", 1) if ledger is not None else 1) or 1
            )
            mid = str(getattr(GLOBAL_MATCH_STATE, "match_id", "") or self._last_match_id or "").strip()
            entry = self._milestone_recorder.maybe_capture_milestone(
                frame,
                state_id=current_state_val,
                stage=stage_str,
                hp=cur_hp,
                round_num=round_num,
                match_id=mid,
            )
            if entry:
                self.log(
                    f"[CoachMilestone] 已抓拍关键节点 {entry.get('key')} "
                    f"(state={current_state_val}, stage={stage_str or '-'}, hp={cur_hp}): {entry.get('path')}"
                )
        except Exception as exc:
            logger.debug("抓拍 Coach 里程碑截图失败: %s", exc)

    def _sync_match_lifecycle_and_partner(
        self,
        ctx: PerceptionContext,
        *,
        skip_perception_update: bool = False,
    ) -> None:
        MatchLifecycleCoordinator.sync_match_lifecycle_and_partner(
            self,
            ctx,
            skip_perception_update=skip_perception_update,
        )

    def _combat_in_progress_guard(self, ctx: PerceptionContext) -> ActionResult:
        return RunnerGuardMonitor.combat_in_progress_guard(self, ctx)

    def _check_unknown_timeout_snapshot(self, frame: Any, current_state_val: str) -> None:
        RunnerGuardMonitor.check_unknown_timeout_snapshot(self, frame, current_state_val)

    def _observe_progress_watchdog(self, ctx: PerceptionContext) -> Any:
        """每 tick 将本帧与上一步执行结果喂给看门狗，并把熔断动作集合写入 ctx.extra_info。"""
        watchdog = getattr(self, "progress_watchdog", None)
        if watchdog is None:
            return None
        try:
            sm = self.state_machine
            ledger = self.board_ledger
            observation = watchdog.record_frame(
                getattr(ctx, "frame", None),
                getattr(ctx, "detections", None) or [],
                state_id=getattr(sm, "current_state", StateID.UNKNOWN),
                round_num=getattr(ledger, "round_num", None),
                ocr_tokens=getattr(ctx, "ocr_tokens", None),
                resolution=getattr(ctx, "resolution", None),
                arbiter_breakdowns=getattr(sm, "last_breakdowns", None),
                available_states=set(getattr(sm, "nodes", {}) or {}),
                ocr_text=str(getattr(ctx, "all_ocr_text", "") or ""),
            )
        except Exception as exc:
            logger.debug("进度看门狗帧观测失败: %s", exc)
            return None
        try:
            # 统一出口：短时抑制 + 动作隔离 + 执行器/计划动作名别名展开
            blocked = (
                watchdog.get_blocked_actions()
                if hasattr(watchdog, "get_blocked_actions")
                else watchdog.get_suppressed_actions()
            )
            if isinstance(getattr(ctx, "extra_info", None), dict):
                ctx.extra_info["suppressed_actions"] = sorted(blocked)
                quarantined = (
                    watchdog.get_quarantined_actions()
                    if hasattr(watchdog, "get_quarantined_actions")
                    else set()
                )
                ctx.extra_info["progress_watchdog"] = {
                    "suppressed_actions": sorted(blocked),
                    "quarantined_actions": sorted(quarantined),
                }
        except Exception:
            pass
        return observation

    def _record_progress_action(self, ctx: PerceptionContext, act_res: Optional[ActionResult]) -> None:
        """记录刚刚执行的原子动作，供下一次帧观测比较执行前后画面指纹。"""
        watchdog = getattr(self, "progress_watchdog", None)
        if watchdog is None or act_res is None:
            return
        action_type = str(getattr(act_res, "action_type", "") or "")
        if not action_type or action_type in ("idle", "none"):
            return
        if action_type == "combat_started":
            # 出战即进入自动战斗窗口：UNKNOWN 超时守卫不得在此期间落盘截图
            self._last_combat_activity_ts = time.monotonic()
        target_sig = str(getattr(act_res, "message", "") or action_type)
        try:
            watchdog.record_action(
                getattr(self.state_machine, "current_state", StateID.UNKNOWN),
                action_type,
                target_sig=target_sig,
            )
        except Exception as exc:
            logger.debug("进度看门狗动作记录失败: %s", exc)

    def _maybe_run_unstuck(
        self,
        ctx: PerceptionContext,
        current_state_val: str = "unknown",
        *,
        productive: bool = False,
    ) -> Optional[ActionResult]:
        """在非活跃战斗、真静止且无进展时执行一级渐进式安全脱困并打印清晰日志。"""
        result = RunnerGuardMonitor.maybe_execute_unstuck(
            self,
            ctx,
            current_state_val,
            productive=productive,
        )
        if result is not None and getattr(result, "message", ""):
            self.log(result.message)
        return result

    def _grab_frame(self, allow_desktop_fallback: bool = True, fallback_timeout: float = 0.5):
        """优先取常驻捕获最新帧；未注入自定义识别器时不因空桌面提前加载重模型。"""
        if self._stop_event.is_set():
            return None, "stopped", 0.0
        if self.capture_device is not None and getattr(self.capture_device, "is_running", False):
            mat = self.capture_device.get_latest_frame(timeout=0.2)
            if mat is not None:
                return mat, "shared_capture", 0.0
        if self._recognizer is not None and hasattr(self._recognizer, "capture_frame"):
            return self._recognizer.capture_frame(
                prefer_game=True, allow_desktop_fallback=allow_desktop_fallback
            )
        if self.capture_device is not None:
            return self.capture_device.capture_single_frame(timeout=fallback_timeout), "game_capture", 0.0
        return None, "capture_unavailable", 0.0

    def _wait_for_visual_transition(
        self,
        prev_dets_count: int = 0,
        timeout: float = GLOBAL_SETTINGS.timing.visual_transition_timeout_s,
        baseline_det_count: Optional[int] = None,
    ) -> bool:
        return RunnerGuardMonitor.wait_for_visual_transition(
            self,
            prev_dets_count=prev_dets_count,
            timeout=timeout,
            baseline_det_count=baseline_det_count,
        )

    def _emit_status(
        self,
        *,
        tick_count: int,
        current_state: str,
        last_action_desc: str,
        gold: Optional[int] = None,
        current_pop: Optional[int] = None,
        max_pop: Optional[int] = None,
        hp: Optional[int] = None,
        score: float = 0.0,
    ) -> None:
        cur_partner = getattr(GLOBAL_MATCH_STATE, "partner", None)
        self.on_status_change({
            "tick": tick_count,
            "current_state": current_state,
            "main_bond": getattr(self.policy_engine, "main_bond", "") or "动态推算中",
            "secondary_bonds": list(getattr(self.policy_engine, "secondary_bonds", [])),
            "last_action_desc": last_action_desc,
            "is_paused": self._paused,
            "gold": gold,
            "current_pop": current_pop,
            "max_pop": max_pop,
            "hp": hp,
            "stage": getattr(GLOBAL_MATCH_STATE, "stage", "") or None,
            "partner": getattr(cur_partner, "display_label", None) if cur_partner else None,
            "match_bosses": list(getattr(GLOBAL_MATCH_STATE, "match_bosses", (None, None, None))),
            "current_boss": getattr(GLOBAL_MATCH_STATE, "current_boss", None),
            "score": score,
        })

    def _run_loop(self) -> None:
        """全自动反应式调度主循环"""
        from core.infra.elevation import ensure_system_context

        ensure_system_context()
        self.log("主控调度循环已进入就绪工作流")
        tick_count = 0

        try:
            while not self._stop_event.is_set():
                if not self._pause_event.is_set():
                    time.sleep(0.2)
                    continue

                tick_count += 1
                t_start = time.time()

                try:
                    ActionExecutor.check_kill_switch()

                    if self._stop_event.is_set():
                        break

                    # 前台安全守护：最上方窗口不是《崩坏：星穹铁道》时绝不执行任何识别操作与键鼠输入
                    if (
                        not self.dry_run
                        and hasattr(self.executor, "is_game_foreground")
                        and getattr(self.executor, "require_foreground", True)
                        and not self.executor.is_game_foreground()
                    ):
                        if not getattr(self, "_fg_paused_logged", False):
                            self._fg_paused_logged = True
                            self.log("⏸ 当前最上方窗口不是《崩坏：星穹铁道》，已暂停操作等待切回游戏窗口。")
                            self._emit_status(
                                tick_count=tick_count,
                                current_state="waiting_foreground",
                                last_action_desc="游戏窗口未置顶，暂停操作等待切回...",
                                hp=self._resolve_current_hp(None, self.board_ledger),
                                score=0.0,
                            )
                        self._stop_event.wait(0.25)
                        continue
                    elif getattr(self, "_fg_paused_logged", False):
                        self._fg_paused_logged = False
                        self.log("▶️ 已切回《崩坏：星穹铁道》前台窗口，恢复自动操作。")

                    frame, source_name, cap_ms = self._grab_frame()

                    if self._stop_event.is_set():
                        break

                    if frame is None:
                        self._stop_event.wait(0.1)
                        continue

                    report: Dict[str, Any] = {}
                    rec = self.recognizer
                    if self._stop_event.is_set():
                        break
                    if rec and hasattr(rec, "process_and_identify"):
                        report = rec.process_and_identify(
                            frame,
                            source_name,
                            capture_ms=cap_ms,
                            save_session=False,
                            write_preview_file=False,
                            render_annotations=self._has_preview_listener,
                        ) or {}
                    elif rec and hasattr(rec, "recognize"):
                        report = rec.recognize(frame) or {}

                    if self._stop_event.is_set():
                        break

                    annotated_path = report.get("annotated_path", "")
                    self.on_preview(annotated_path, report)

                    ctx = PerceptionContext.from_recognizer_report(frame, report)
                    ctx.timestamp = time.time()
                    dets = ctx.detections
                    # 帧入口集中更新 1 次 GLOBAL_MATCH_STATE（arbiter.step 检测到已标记帧将跳过重复扫描）
                    self._sync_match_lifecycle_and_partner(ctx)
                    # 进度看门狗：帧指纹 + 动作熔断集合（写入 ctx.extra_info 供竞价调度跳过卡死动作）
                    self._observe_progress_watchdog(ctx)

                    has_interactive_ui = any(
                        d.get("class_name") in _INTERACTIVE_UI_CLASSES for d in dets
                    )
                    if not has_interactive_ui:
                        guard_res = self._combat_in_progress_guard(ctx)
                        self.state_machine.current_state = StateID.UNKNOWN
                        self._check_unknown_timeout_snapshot(frame, "unknown")
                        unstuck_res = self._maybe_run_unstuck(ctx, "unknown")
                        last_desc = (
                            unstuck_res.message
                            if unstuck_res is not None and getattr(unstuck_res, "message", "")
                            else guard_res.message
                        )
                        cur_hp = self._resolve_current_hp(ctx, self.board_ledger)
                        self._emit_status(
                            tick_count=tick_count,
                            current_state="unknown",
                            last_action_desc=last_desc,
                            gold=getattr(ctx, "gold", None),
                            current_pop=getattr(ctx, "current_pop", None),
                            max_pop=getattr(ctx, "max_pop", None),
                            hp=cur_hp,
                            score=0.0,
                        )
                        self._stop_event.wait(0.22)
                        continue

                    if any(d.get("class_name") == "btn_auto_battle" for d in dets):
                        guard_res = self._combat_in_progress_guard(ctx)
                        self._check_unknown_timeout_snapshot(frame, "combat")
                        if guard_res.message:
                            self.log(f"[combat] {guard_res.action_type}: {guard_res.message}")
                        cur_hp = self._resolve_current_hp(ctx, self.board_ledger)
                        self._emit_status(
                            tick_count=tick_count,
                            current_state="combat",
                            last_action_desc=guard_res.message,
                            gold=getattr(ctx, "gold", None),
                            current_pop=getattr(ctx, "current_pop", None),
                            max_pop=getattr(ctx, "max_pop", None),
                            hp=cur_hp,
                            score=1.0,
                        )
                        self._stop_event.wait(0.22)
                        continue

                    self._sync_coach_guidance_if_changed()
                    step_report = self.state_machine.step(ctx, executor=self.executor)
                    # 步后仅同步节点可能触发的 match_id/partner 变更，不再重复扫描 dets
                    self._sync_match_lifecycle_and_partner(ctx, skip_perception_update=True)
                    current_state_val = (
                        self.state_machine.current_state.value
                        if getattr(self.state_machine, "current_state", None)
                        else ""
                    )
                    self._check_unknown_timeout_snapshot(frame, current_state_val or "unknown")

                    if current_state_val and current_state_val != self._last_state_name:
                        self._last_state_name = current_state_val
                        self.on_state_change(current_state_val)

                    act_res: Optional[ActionResult] = (
                        step_report.get("action_result")
                        if isinstance(step_report, dict)
                        else (step_report if isinstance(step_report, ActionResult) else None)
                    )

                    has_non_auto_interactive = any(
                        d.get("class_name") in _NON_AUTO_INTERACTIVE_CLASSES for d in dets
                    )
                    has_auto_battle = any(d.get("class_name") == "btn_auto_battle" for d in dets)
                    if (
                        has_auto_battle
                        and not has_non_auto_interactive
                        and getattr(self.state_machine, "current_state", StateID.UNKNOWN) == StateID.UNKNOWN
                        and (act_res is None or (not act_res.success and not act_res.action_type))
                    ):
                        act_res = self._combat_in_progress_guard(ctx)
                        act_type = act_res.action_type
                        act_msg = act_res.message
                    else:
                        act_type = getattr(act_res, "action_type", "") if act_res else ""
                        act_msg = getattr(act_res, "message", "") if act_res else ""
                        if act_msg:
                            self.log(f"[{current_state_val}] {act_type}: {act_msg}")

                    # 记录动作执行前画面指纹，供下一帧判定是否空转熔断
                    self._record_progress_action(ctx, act_res)
                    productive = bool(
                        act_res is not None
                        and getattr(act_res, "success", False)
                        and act_type
                        and act_type not in _IDLE_ACTION_TYPES
                    )
                    unstuck_res = self._maybe_run_unstuck(
                        ctx,
                        current_state_val or "unknown",
                        productive=productive,
                    )
                    if unstuck_res is not None:
                        act_type = getattr(unstuck_res, "action_type", "") or act_type
                        act_msg = getattr(unstuck_res, "message", "") or act_msg

                    RunnerTelemetryHook.persist_action_if_needed(
                        self, current_state_val, act_type, act_msg
                    )

                    # 每次执行真实模拟输入操作后：标脏对应区域 (DirtyMask) 并强制失效静止帧缓存，确保下一帧立刻刷新局内临时表
                    if act_res is not None and getattr(act_res, "success", False) and act_type:
                        try:
                            from core.decision.mechanics.equip_consensus import DirtyMask, dirty_mask_for_action
                            from core.perception._recognizer.yolo_runtime import YoloRuntime

                            dirty = dirty_mask_for_action(act_type)
                            if dirty != DirtyMask.NONE:
                                self._pending_dirty_mask = int(dirty)
                                YoloRuntime.invalidate_static_frame_cache(rec)
                                setattr(GLOBAL_MATCH_STATE, "_last_action_dirty_mask", int(dirty))
                                if (dirty & DirtyMask.EQUIP) and hasattr(self, "equipment_mgr") and self.equipment_mgr is not None:
                                    tracker = getattr(self.equipment_mgr, "_tracker", None)
                                    if tracker is not None and hasattr(tracker, "equip_consensus"):
                                        tracker.equip_consensus.invalidate_all()
                        except Exception:
                            pass

                    ledger = self.board_ledger
                    cur_gold = getattr(ctx, "gold", None)
                    if cur_gold is None and ledger:
                        cur_gold = getattr(ledger, "current_gold", None)
                    cur_pop = getattr(ctx, "current_pop", None)
                    if cur_pop is None and ledger:
                        cur_pop = getattr(ledger, "current_pop", None)
                    max_pop = getattr(ctx, "max_pop", None)
                    if max_pop is None and ledger:
                        max_pop = getattr(ledger, "max_capacity", None)
                    cur_hp = self._resolve_current_hp(ctx, ledger)
                    self._maybe_capture_coach_milestone(
                        frame,
                        current_state_val=current_state_val,
                        ctx=ctx,
                        cur_hp=cur_hp,
                    )
                    last_score = float(getattr(self.state_machine, "last_best_score", 0.0) or 0.0)

                    RunnerTelemetryHook.record_combat_round_if_needed(
                        self, ledger, act_type, cur_gold, cur_pop, cur_hp
                    )

                    self._emit_status(
                        tick_count=tick_count,
                        current_state=current_state_val or "unknown",
                        last_action_desc=act_msg or "观察等待中",
                        gold=cur_gold,
                        current_pop=cur_pop,
                        max_pop=max_pop,
                        hp=cur_hp,
                        score=last_score,
                    )

                    if act_type and act_type not in ("idle", "none", "combat_running", "combat_idle"):
                        self._wait_for_visual_transition(prev_dets_count=len(dets))
                    else:
                        elapsed = time.time() - t_start
                        self._stop_event.wait(max(0.05, GLOBAL_SETTINGS.timing.runner_loop_tick_target_s - elapsed))

                except EmergencyAbortException as e:
                    logger.critical("【硬中断停机】收到系统级安全熔断信号: %s", e)
                    self.log(f"🛑【硬中断停机】自动化流程已强制终止: {e}")
                    self._running = False
                    break
                except Exception as e:
                    logger.error("[全自动对局异常栈]: %s", e)
                    self.log(f"[异常告警] 对局循环发生异常: {e}")
                    self._stop_event.wait(0.5)
        finally:
            self._running = False
            try:
                self.capture_device.stop()
            except Exception:
                pass
            RunnerTelemetryHook.complete_match_on_exit(self)

        self.log("🏁【货币战争全自动对局】主控调度循环已安全退出并处于空闲状态。")


__all__ = ["CurrencyWarGameRunner"]
