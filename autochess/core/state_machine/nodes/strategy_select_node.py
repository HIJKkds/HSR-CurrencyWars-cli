from __future__ import annotations
from typing import Any, Optional
from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.infra.action import ActionExecutor
from core.season.strategy_matcher import StrategyMatcher
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.three_card_selector import (_execute_three_card_select, _get_dual_matchers, _get_refresh_state,)
class StrategySelectStateNode(BaseStateNode):
    state_id = StateID.STRATEGY_SELECT
    def __init__(self, policy_engine: Optional[CurrencyWarPolicyEngine] = None, board_ledger: Optional[BoardLedger] = None, matcher: Optional[StrategyMatcher] = None, refresh_tracker: Optional[Any] = None, * args: Any, ** kwargs: Any,) -> None:
        super().__init__(* args, ** kwargs); self.policy_engine = policy_engine
        self.board_ledger = board_ledger; self.refresh_tracker = refresh_tracker
        self.matcher = matcher if matcher is not None else _get_dual_matchers()[1]
    def evaluate_confidence(self, ctx: Any) -> Any:
        extra = getattr(ctx, "extra_info", None)
        if not isinstance(extra, dict): return super().evaluate_confidence(ctx)
        prev = extra.get("_node_in_strat_flow"); extra["_node_in_strat_flow"] = bool(_get_refresh_state(self).get("in_strat_flow"))
        try: return super().evaluate_confidence(ctx)
        finally:
            if prev is None: extra.pop("_node_in_strat_flow", None)
            else: extra["_node_in_strat_flow"] = prev
    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult: return _execute_three_card_select(self, ctx, executor, prefer_mode = "strategy")
__all__ = ["StrategySelectStateNode"]
