# -*- coding: utf-8 -*-
"""core/decision/reroll_policy_plugin.py - 开局速刷与三选一 CLI/插件入口（评分/决策委托状态机与规则层）。"""
from __future__ import annotations

import logging
import time
from enum import Enum
from typing import Any, List, Optional

logger = logging.getLogger("RerollPolicyPlugin")

class RerollStage(Enum):
    INIT = "init"
    ENV_SELECTION = "env_selection"
    STRAT_SELECTION = "strat_selection"
    COMPLETED = "completed"
    FAILED = "failed"

def _release(rec: Any) -> None:
    if hasattr(rec, "release"):
        try:
            rec.release()
        except Exception as exc: logger.warning("释放视觉识别器异常: %s", exc)

class StrategyRerollController:
    def __init__(self, target_environments: Optional[List[str]] = None, target_strategies: Optional[List[str]] = None, max_rounds: int = 100, dry_run: bool = True, *args: Any, **kwargs: Any) -> None:
        self.target_environments, self.target_strategies = target_environments or [], target_strategies or []
        self.max_rounds, self.dry_run, self.is_running = max_rounds, dry_run, False

    def run_loop(self) -> bool:
        from core.infra.action import ActionExecutor
        from core.perception.recognizer import LiveGameRecognizer
        from core.state_machine.arbiter import build_currency_war_state_machine
        from core.state_machine.context import PerceptionContext

        self.is_running = True
        rec = LiveGameRecognizer(save_session=False)
        try:
            sm = build_currency_war_state_machine(dry_run=self.dry_run)
            policy = getattr(sm, "policy_engine", None)
            for attr, wanted in (("target_environments", self.target_environments), ("target_strategies", self.target_strategies)):
                if wanted and policy is not None and hasattr(policy, attr): setattr(policy, attr, list(wanted))
            executor = ActionExecutor(dry_run=self.dry_run)
            for _ in range(self.max_rounds):
                if not self.is_running: break
                ActionExecutor.check_kill_switch()
                frame, _, _ = rec.capture_frame(prefer_game=True)
                if frame is None: time.sleep(0.2); continue
                ctx = PerceptionContext.from_recognizer_report(frame, rec.recognize(frame))
                sm.step(ctx, executor)
                time.sleep(0.3)
        finally:
            self.is_running = False
            _release(rec)
        return True

    def stop(self) -> None:
        self.is_running = False

class StrategyDecisionController:
    def __init__(self, dry_run: bool = True, *args: Any, **kwargs: Any) -> None:
        self.dry_run = dry_run
        self.controller = StrategyRerollController(dry_run=dry_run)

    def execute_decision_pipeline(self, prefer_game: bool = True, custom_image: Optional[str] = None) -> Optional[str]:
        from core.infra.action import ActionExecutor
        from core.perception.recognizer import LiveGameRecognizer
        from core.state_machine.arbiter import build_currency_war_state_machine
        from core.state_machine.context import PerceptionContext

        rec = LiveGameRecognizer(save_session=False)
        try:
            frame, _, _ = rec.capture_frame(prefer_game=prefer_game, custom_image=custom_image)
            if frame is None: return None
            ctx = PerceptionContext.from_recognizer_report(frame, rec.recognize(frame))
            sm = build_currency_war_state_machine(dry_run=self.dry_run)
            sm.reset_history()
            act_res = sm.step(ctx, ActionExecutor(dry_run=self.dry_run))
            return getattr(act_res, "message", None)
        finally:
            _release(rec)

__all__ = ["StrategyRerollController", "StrategyDecisionController", "RerollStage"]
