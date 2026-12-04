from __future__ import annotations
from typing import Any, Optional
from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.infra.action import ActionExecutor
from core.season.environment_matcher import EnvironmentMatcher
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.three_card_selector import (_execute_three_card_select, _get_dual_matchers,)
class EnvSelectStateNode(BaseStateNode):
    state_id = StateID.ENV_SELECT
    def __init__(self, policy_engine: Optional[CurrencyWarPolicyEngine] = None, board_ledger: Optional[BoardLedger] = None, matcher: Optional[EnvironmentMatcher] = None, refresh_tracker: Optional[Any] = None, * args: Any, ** kwargs: Any,) -> None:
        super().__init__(* args, ** kwargs); self.policy_engine = policy_engine
        self.board_ledger = board_ledger; self.refresh_tracker = refresh_tracker
        self.matcher = matcher if matcher is not None else _get_dual_matchers()[0]
    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult: return _execute_three_card_select(self, ctx, executor, prefer_mode = "env")
__all__ = ["EnvSelectStateNode"]
