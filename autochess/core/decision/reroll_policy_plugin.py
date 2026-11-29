# -*- coding: utf-8 -*-
"""
core/decision/reroll_policy_plugin.py - 轻量级开局速刷与三选一 CLI/插件入口

已移除重复的 `evaluate_environment_options`、`evaluate_strategy_options`、
`score_strategy_card` 实现，所有评分/决策流水线委托给规范的状态机与 `core.decision.rules`。
"""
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


class StrategyRerollController:
    """开局速刷与三选一轻量级 CLI/插件入口控制器"""

    def __init__(
        self,
        target_environments: Optional[List[str]] = None,
        target_strategies: Optional[List[str]] = None,
        max_rounds: int = 100,
        dry_run: bool = True,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self.target_environments = target_environments or []
        self.target_strategies = target_strategies or []
        self.max_rounds = max_rounds
        self.dry_run = dry_run
        self.is_running = False

    def run_loop(self) -> bool:
        """委托状态机执行策略/环境速刷循环"""
        from core.infra.action import ActionExecutor
        from core.perception.recognizer import LiveGameRecognizer
        from core.state_machine.arbiter import build_currency_war_state_machine
        from core.state_machine.context import PerceptionContext

        self.is_running = True
        rec = LiveGameRecognizer(save_session=False)
        try:
            sm = build_currency_war_state_machine(dry_run=self.dry_run)
            if self.target_environments and hasattr(sm, "policy_engine"):
                if hasattr(sm.policy_engine, "target_environments"):
                    sm.policy_engine.target_environments = list(self.target_environments)
            if self.target_strategies and hasattr(sm, "policy_engine"):
                if hasattr(sm.policy_engine, "target_strategies"):
                    sm.policy_engine.target_strategies = list(self.target_strategies)
            executor = ActionExecutor(dry_run=self.dry_run)

            for _ in range(self.max_rounds):
                if not self.is_running:
                    break
                ActionExecutor.check_kill_switch()
                frame, _, _ = rec.capture_frame(prefer_game=True)
                if frame is None:
                    time.sleep(0.2)
                    continue
                res = rec.recognize(frame)
                ctx = PerceptionContext.from_recognizer_report(frame, res)
                sm.step(ctx, executor)
                time.sleep(0.3)
        finally:
            self.is_running = False
            if hasattr(rec, "release"):
                try:
                    rec.release()
                except Exception as exc:
                    logger.warning("释放视觉识别器异常: %s", exc)
        return True

    def stop(self) -> None:
        self.is_running = False


class StrategyDecisionController:
    """策略三选一单次决策流水线门面"""

    def __init__(self, dry_run: bool = True, *args: Any, **kwargs: Any) -> None:
        self.dry_run = dry_run
        self.controller = StrategyRerollController(dry_run=dry_run)

    def execute_decision_pipeline(
        self,
        prefer_game: bool = True,
        custom_image: Optional[str] = None,
    ) -> Optional[str]:
        from core.infra.action import ActionExecutor
        from core.perception.recognizer import LiveGameRecognizer
        from core.state_machine.arbiter import build_currency_war_state_machine
        from core.state_machine.context import PerceptionContext

        rec = LiveGameRecognizer(save_session=False)
        try:
            frame, _, _ = rec.capture_frame(prefer_game=prefer_game, custom_image=custom_image)
            if frame is None:
                return None
            res = rec.recognize(frame)
            ctx = PerceptionContext.from_recognizer_report(frame, res)
            sm = build_currency_war_state_machine(dry_run=self.dry_run)
            sm.reset_history()
            act_res = sm.step(ctx, ActionExecutor(dry_run=self.dry_run))
            return getattr(act_res, "message", None)
        finally:
            if hasattr(rec, "release"):
                try:
                    rec.release()
                except Exception as exc:
                    logger.warning("释放视觉识别器异常: %s", exc)


__all__ = [
    "StrategyRerollController",
    "StrategyDecisionController",
    "RerollStage",
]
