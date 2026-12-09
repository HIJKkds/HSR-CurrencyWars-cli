# -*- coding: utf-8 -*-
"""Minimal v4 game runner shell: capture -> perceive -> serialize v4 obs -> dispatch v4 action."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

from core.decision.board_ledger import BoardLedger
from core.infra.action import ActionExecutor, ClickMode
from core.state_machine.base import ActionResult, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.match_quota import MatchQuotaTracker
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.scorer import MultiModalScorer
from core.state_machine.unified_v3_bridge import UnifiedPolicyV3LiveBridge
from core.state_machine.v4_interface import (
    V4Action,
    V4Observation,
    V4PolicyFn,
    dispatch_v4_action,
    serialize_v4_observation,
)

logger = logging.getLogger("CurrencyWarRunner.V4")


class CurrencyWarGameRunner:
    """Thin v4 execution loop with zero hardcoded decision trees or legacy state nodes."""

    def __init__(
        self,
        *,
        dry_run: bool = False,
        click_mode: Optional[ClickMode] = None,
        recognizer: Any = None,
        executor: Optional[ActionExecutor] = None,
        policy_fn: Optional[V4PolicyFn] = None,
        bridge: Optional[UnifiedPolicyV3LiveBridge] = None,
        on_log: Optional[Callable[[str], None]] = None,
        on_preview: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        on_status_change: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_state_change: Optional[Callable[[str], None]] = None,
        target_matches: int = 0,
        on_quota_paused: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_failsafe_paused: Optional[Callable[[str], None]] = None,
        poll_interval_s: float = 0.6,
        **_: Any,
    ) -> None:
        self.dry_run = bool(dry_run)
        self.click_mode = click_mode
        self.recognizer = recognizer
        self.executor = executor or ActionExecutor(dry_run=self.dry_run)
        self.board_ledger = BoardLedger()
        self.scorer = MultiModalScorer()
        self.bridge = bridge or UnifiedPolicyV3LiveBridge()
        self.policy_fn: Optional[V4PolicyFn] = policy_fn
        self.policy_engine: Any = None
        self.telemetry: Any = None
        self.match_quota = MatchQuotaTracker(target_matches=int(target_matches or 0))
        self.on_log = on_log
        self.on_preview = on_preview
        self.on_status_change = on_status_change
        self.on_state_change = on_state_change
        self.on_quota_paused = on_quota_paused
        self.on_failsafe_paused = on_failsafe_paused
        self.poll_interval_s = max(0.1, float(poll_interval_s or 0.6))

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.is_running = False
        self.last_state: StateID = StateID.UNKNOWN
        self.last_observation: Optional[V4Observation] = None

    def set_policy_fn(self, fn: Optional[V4PolicyFn]) -> None:
        self.policy_fn = fn

    def _emit_log(self, msg: str) -> None:
        logger.info(msg)
        if self.on_log is not None:
            try:
                self.on_log(msg)
            except Exception:
                pass

    def _emit_state(self, state_id: StateID) -> None:
        if state_id != self.last_state:
            self.last_state = state_id
            if self.on_state_change is not None:
                try:
                    self.on_state_change(state_id.name)
                except Exception:
                    pass

    def _infer_state(self, ctx: PerceptionContext) -> StateID:
        best_state = StateID.UNKNOWN
        best_score = 0.35
        for sid in StateID:
            if sid == StateID.UNKNOWN:
                continue
            try:
                res = self.scorer.evaluate_state(sid, ctx)
                val = float(res[0] if isinstance(res, (tuple, list)) else getattr(res, "score", 0.0))
            except Exception:
                continue
            if val > best_score:
                best_score = val
                best_state = sid
        return best_state

    def step_once(self, ctx: PerceptionContext) -> ActionResult:
        """Run one pure v4 cycle: perceive -> serialize -> infer -> dispatch."""
        state_id = self._infer_state(ctx)
        self._emit_state(state_id)
        try:
            GLOBAL_MATCH_STATE.update_from_perception(ctx)
        except Exception:
            pass
        obs = serialize_v4_observation(
            ctx,
            state_id,
            board_ledger=self.board_ledger,
            match_state=GLOBAL_MATCH_STATE,
        )
        self.last_observation = obs
        if self.policy_fn is not None:
            act: Optional[V4Action] = self.policy_fn(obs)
            return dispatch_v4_action(
                act,
                ctx=ctx,
                state_id=state_id,
                executor=self.executor,
                bridge=self.bridge,
                board_ledger=self.board_ledger,
            )
        live_res = self.bridge.try_execute_live(
            ctx,
            state_id,
            self.executor,
            board_ledger=self.board_ledger,
        )
        if live_res is not None:
            return live_res
        return ActionResult(success=False, action_type="v4_idle", message="awaiting_v4_policy")

    def _loop(self) -> None:
        self._emit_log("v4_runner_started")
        try:
            while not self._stop_event.is_set():
                if not self._pause_event.is_set():
                    time.sleep(0.2)
                    continue
                if self.recognizer is None:
                    time.sleep(self.poll_interval_s)
                    continue
                try:
                    report = self.recognizer.capture_and_recognize()
                    if isinstance(report, dict):
                        ctx = PerceptionContext.from_recognizer_report(None, report)
                        self.step_once(ctx)
                except Exception as exc:
                    self._emit_log(f"v4_runner_step_error: {exc}")
                time.sleep(self.poll_interval_s)
        finally:
            self.is_running = False
            self._emit_log("v4_runner_stopped")

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._pause_event.set()
        self.is_running = True
        self._thread = threading.Thread(target=self._loop, name="CurrencyWarV4Runner", daemon=True)
        self._thread.start()

    def pause(self) -> None:
        self._pause_event.clear()

    def resume(self) -> None:
        quota = getattr(self, "match_quota", None)
        if quota is not None and getattr(quota, "quota_reached", False):
            reset_fn = getattr(quota, "reset", None)
            if callable(reset_fn):
                reset_fn()
        self._pause_event.set()

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.set()
        self.is_running = False
        store = getattr(self, "session_store", None)
        if store is not None and callable(getattr(store, "close", None)):
            try:
                store.close()
            except Exception:
                pass

    def join(self, timeout: float = 5.0) -> None:
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=timeout)


__all__ = ["CurrencyWarGameRunner"]
