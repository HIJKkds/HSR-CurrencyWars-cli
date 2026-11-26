# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/env_select_node.py - 投资环境三选一状态节点
"""
from __future__ import annotations

from typing import Any, Optional

from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.infra.action import ActionExecutor
from core.season.environment_matcher import EnvironmentMatcher
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.three_card_selector import (
    _execute_three_card_select,
    _get_dual_matchers,
)


class EnvSelectStateNode(BaseStateNode):
    """状态 2：投资环境三选一状态节点 (基于 RefreshQuotaThenPickFlow + PickTopKAndConfirmFlow)"""

    state_id = StateID.ENV_SELECT

    def __init__(
        self,
        policy_engine: Optional[CurrencyWarPolicyEngine] = None,
        board_ledger: Optional[BoardLedger] = None,
        matcher: Optional[EnvironmentMatcher] = None,
        refresh_tracker: Optional[Any] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.policy_engine = policy_engine
        self.board_ledger = board_ledger
        self.refresh_tracker = refresh_tracker
        if matcher is not None:
            self.matcher = matcher
        else:
            env_m, _ = _get_dual_matchers()
            self.matcher = env_m

    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        return _execute_three_card_select(self, ctx, executor, prefer_mode="env")


__all__ = ["EnvSelectStateNode"]
