from __future__ import annotations
from dataclasses import dataclass, field
import logging
import threading
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable
from core.infra.action import ActionExecutor, EmergencyAbortException
from core.state_machine.base import ActionResult
from core.state_machine.context import PerceptionContext
from core.state_machine.subtasks.interaction import (_click_card_and_confirm, card_left_axis, click_target, drag_safe, get_ctx_resolution, is_same_button,)
logger = logging.getLogger("StateMachine.Flows"); CandidateItem = Dict[str, Any]
CandidateScanner = Callable[[PerceptionContext], Sequence[CandidateItem]]; CandidateScorer = Callable[[CandidateItem, PerceptionContext], float]
ButtonLocator = Callable[[PerceptionContext], Optional[Dict[str, Any]]]; OcrEnricher = Callable[[Sequence[CandidateItem], PerceptionContext], None]
CompletionCallback = Callable[[Sequence[CandidateItem], PerceptionContext, ActionExecutor], None]; QuotaResolver = Callable[[PerceptionContext], int]
RefreshTargetLocator = Callable[[PerceptionContext, Sequence[CandidateItem]], Optional[Dict[str, Any]]]; RescanProvider = Callable[[], Optional[PerceptionContext]]
UnionScorer = Any; _ABORT_EXC = (EmergencyAbortException, KeyboardInterrupt, SystemExit)
@runtime_checkable
class CandidateScoringStrategy(Protocol):
    def score(self, candidate: CandidateItem, ctx: PerceptionContext) -> float: ...
@dataclass(frozen = True)
class BudgetSnapshot:
    gold: int = 0; used_slots: int = 0
    max_slots: int = 0; min_reserve_gold: int = 0
    metadata: Dict[str, Any] = field(default_factory = dict)
    @property
    def available_gold(self) -> int: return max(0, int(self.gold) - int(self.min_reserve_gold))
    @property
    def free_slots(self) -> int: return 0 if self.max_slots <= 0 else max(0, int(self.max_slots) - int(self.used_slots))
BudgetReader = Callable[[PerceptionContext], BudgetSnapshot]; BudgetActionPlanner = Callable[[BudgetSnapshot, Sequence[CandidateItem], PerceptionContext], Optional[Dict[str, Any]]]
BudgetActionRunner = Callable[[Dict[str, Any], PerceptionContext, ActionExecutor], bool]
@dataclass
class FlowExecutionResult:
    success: bool; action_type: str
    message: str = ""; selected_candidates: List[CandidateItem] = field(default_factory = list)
    scores: List[float] = field(default_factory = list); refreshed: bool = False
    purchases_count: int = 0; metadata: Dict[str, Any] = field(default_factory = dict)
    def to_action_result(self) -> ActionResult: return ActionResult(success = self.success, action_type = self.action_type, message = self.message)
def _res(success: bool, action_type: str, message: str = "", ** kw: Any) -> FlowExecutionResult: return FlowExecutionResult(success = success, action_type = action_type, message = message, ** kw)
def _guarded(scope: str, action_type: str, body: Callable[[], FlowExecutionResult], extras: Optional[Callable[[], Dict[str, Any]]] = None,) -> FlowExecutionResult:
    try: return body()
    except _ABORT_EXC: raise
    except Exception as exc:
        logger.warning("%s error: %s", scope, exc, exc_info = True)
        return _res(False, action_type, f"flow error: {exc}", **(extras() if extras is not None else {}))
def _invoke_scorer(scorer: UnionScorer, candidate: CandidateItem, ctx: PerceptionContext) -> float:
    if isinstance(scorer, CandidateScoringStrategy): return float(scorer.score(candidate, ctx))
    return float(scorer(candidate, ctx))
def _default_budget_action_runner(plan: Dict[str, Any], ctx: PerceptionContext, executor: ActionExecutor) -> bool:
    if not plan or executor is None: return False
    from_pos, to_pos = plan.get("from_pos"), plan.get("to_pos")
    if from_pos is not None and to_pos is not None: cap_w, cap_h = get_ctx_resolution(ctx); return drag_safe(executor, from_pos, to_pos, cap_w = cap_w, cap_h = cap_h)
    target = plan.get("target"); return click_target(executor, target, ctx = ctx) if target is not None else False
class PickTopKAndConfirmFlow:
    def __init__(self, *, scanner: CandidateScanner, scorer: CandidateScorer | CandidateScoringStrategy, top_k: int = 1, confirm_locator: Optional[ButtonLocator] = None, ocr_enricher: Optional[OcrEnricher] = None, on_complete: Optional[CompletionCallback] = None, click_delay_s: Optional[float] = None, dedup_same_button: bool = True, refresh_state: Optional[Dict[str, Any]] = None, idle_action_type: str = "pick_idle", picked_action_type: str = "pick_confirmed", failed_action_type: str = "pick_failed",) -> None:
        self.scanner = scanner; self.scorer = scorer
        self.top_k = max(1, int(top_k)); self.confirm_locator = confirm_locator
        self.ocr_enricher = ocr_enricher; self.on_complete = on_complete
        self.click_delay_s = click_delay_s; self.dedup_same_button = bool(dedup_same_button)
        self.refresh_state = refresh_state; self.idle_action_type = idle_action_type
        self.picked_action_type = picked_action_type; self.failed_action_type = failed_action_type
        self._lock = threading.RLock()
    def run_detailed(self, ctx: PerceptionContext, executor: ActionExecutor) -> FlowExecutionResult:
        with self._lock: return _guarded("PickTopKAndConfirmFlow", self.failed_action_type, lambda: self._run(ctx, executor))
    def _run(self, ctx: PerceptionContext, executor: ActionExecutor) -> FlowExecutionResult:
        raw_candidates = list(self.scanner(ctx) or [])
        if raw_candidates and self.ocr_enricher is not None: self.ocr_enricher(raw_candidates, ctx)
        confirm_btn = self.confirm_locator(ctx) if self.confirm_locator is not None else None
        if not raw_candidates:
            if confirm_btn is None: return _res(True, self.idle_action_type, "no candidates available")
            if not click_target(executor, confirm_btn, ctx = ctx): return _res(False, self.failed_action_type, "confirm button click failed")
            if self.on_complete is not None: self.on_complete([], ctx, executor)
            return _res(True, self.picked_action_type, "confirmed without candidates")
        scored_pairs: List[Tuple[float, float, int, CandidateItem]] = [(_invoke_scorer(self.scorer, item, ctx), - card_left_axis(item), - idx, item) for idx, item in enumerate(raw_candidates)]; scored_pairs.sort(key = lambda entry: (entry[0], entry[1], entry[2]), reverse = True)
        chosen = scored_pairs[: self.top_k]; selected = [entry[3] for entry in chosen]
        scores = [entry[0] for entry in chosen]
        if len(selected) == 1: card = None if (self.dedup_same_button and is_same_button(selected[0], confirm_btn)) else selected[0]; ok = _click_card_and_confirm(executor, card, confirm_btn, ctx = ctx, delay_s = self.click_delay_s, refresh_state = self.refresh_state,)
        else:
            ok = True
            for item in selected:
                if self.dedup_same_button and is_same_button(item, confirm_btn): continue
                if not click_target(executor, item, ctx = ctx): ok = False; break
            if ok and confirm_btn is not None: ok = bool(click_target(executor, confirm_btn, ctx = ctx))
        if not ok: return _res(False, self.failed_action_type, "candidate or confirm click failed", selected_candidates = selected, scores = scores)
        if self.on_complete is not None: self.on_complete(selected, ctx, executor)
        return _res(True, self.picked_action_type, f"picked top-{len(selected)} candidate(s)", selected_candidates = selected, scores = scores)
    def execute(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult: return self.run_detailed(ctx, executor).to_action_result()
class RefreshQuotaThenPickFlow:
    def __init__(
        self,
        *,
        scanner: CandidateScanner,
        scorer: CandidateScorer | CandidateScoringStrategy,
        quota_resolver: QuotaResolver,
        refresh_locator: RefreshTargetLocator,
        pick_flow: Optional[PickTopKAndConfirmFlow] = None,
        confirm_locator: Optional[ButtonLocator] = None,
        ocr_enricher: Optional[OcrEnricher] = None,
        min_accept_score: Optional[float] = None,
        force_exhaust_quota: bool = False,
        max_rescan_rounds: int = 1,
        rescan_provider: Optional[RescanProvider] = None,
        on_refreshed: Optional[Callable[[Dict[str, Any], PerceptionContext], None]] = None,
        on_complete: Optional[CompletionCallback] = None,
        idle_action_type: str = "refresh_pick_idle",
        refreshed_action_type: str = "refresh_triggered",
        refresh_failed_action_type: str = "refresh_failed",
        picked_action_type: str = "pick_confirmed",
    ) -> None:
        self.scanner, self.scorer = scanner, scorer
        self.quota_resolver, self.refresh_locator = quota_resolver, refresh_locator
        self.ocr_enricher, self.min_accept_score = ocr_enricher, min_accept_score
        self.force_exhaust_quota, self.max_rescan_rounds = bool(force_exhaust_quota), max(1, int(max_rescan_rounds))
        self.rescan_provider, self.on_refreshed = rescan_provider, on_refreshed
        self.idle_action_type, self.refreshed_action_type = idle_action_type, refreshed_action_type
        self.refresh_failed_action_type, self.picked_action_type = refresh_failed_action_type, picked_action_type
        self.pick_flow = pick_flow or PickTopKAndConfirmFlow(scanner = scanner, scorer = scorer, confirm_locator = confirm_locator, ocr_enricher = ocr_enricher, on_complete = on_complete, idle_action_type = idle_action_type, picked_action_type = picked_action_type, failed_action_type = refresh_failed_action_type,); self._lock = threading.RLock()
        self._refreshes_executed: int = 0
    @property
    def refreshes_executed(self) -> int:
        with self._lock: return self._refreshes_executed
    def reset(self) -> None:
        with self._lock: self._refreshes_executed = 0
    def _should_refresh(self, remaining_quota: int, candidates: Sequence[CandidateItem], ctx: PerceptionContext) -> Tuple[bool, Optional[float]]:
        if not candidates: return remaining_quota > 0, None
        best_score = max(_invoke_scorer(self.scorer, c, ctx) for c in candidates)
        if remaining_quota <= 0: return False, best_score
        if self.force_exhaust_quota: return True, best_score
        if self.min_accept_score is not None and best_score < float(self.min_accept_score): return True, best_score
        return False, best_score
    def run_detailed(self, ctx: PerceptionContext, executor: ActionExecutor) -> FlowExecutionResult:
        with self._lock: return _guarded("RefreshQuotaThenPickFlow", self.refresh_failed_action_type, lambda: self._run(ctx, executor))
    def _run(self, ctx: PerceptionContext, executor: ActionExecutor) -> FlowExecutionResult:
        cur_ctx = ctx; did_refresh = False
        for _ in range(self.max_rescan_rounds if self.rescan_provider is not None else 1):
            candidates = list(self.scanner(cur_ctx) or [])
            if candidates and self.ocr_enricher is not None: self.ocr_enricher(candidates, cur_ctx)
            remaining_quota = max(0, int(self.quota_resolver(cur_ctx))); want_refresh, best_score = self._should_refresh(remaining_quota, candidates, cur_ctx)
            if not want_refresh: break
            refresh_btn = self.refresh_locator(cur_ctx, candidates)
            if refresh_btn is None: break
            if not click_target(executor, refresh_btn, ctx = cur_ctx): return _res(False, self.refresh_failed_action_type, "refresh target click failed", refreshed = did_refresh)
            self._refreshes_executed += 1; did_refresh = True
            if self.on_refreshed is not None: self.on_refreshed(refresh_btn, cur_ctx)
            if self.rescan_provider is None: return _res(True, self.refreshed_action_type, "refreshed candidates; awaiting next frame", refreshed = True, metadata = {"best_score_before_refresh": best_score})
            next_ctx = self.rescan_provider()
            if next_ctx is None: return _res(True, self.refreshed_action_type, "refreshed candidates; rescan returned None", refreshed = True)
            cur_ctx = next_ctx
        pick_res = self.pick_flow.run_detailed(cur_ctx, executor); pick_res.refreshed = did_refresh
        return pick_res
    def execute(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult: return self.run_detailed(ctx, executor).to_action_result()
class BudgetPurchaseLoopFlow:
    def __init__(self, *, budget_reader: BudgetReader, scanner: CandidateScanner, planner: BudgetActionPlanner, action_runner: Optional[BudgetActionRunner] = None, rescan_provider: Optional[RescanProvider] = None, max_iterations: int = 8, stop_on_insufficient_budget: bool = True, on_purchase: Optional[Callable[[Dict[str, Any], BudgetSnapshot, PerceptionContext], None]] = None, on_stop: Optional[Callable[[str, BudgetSnapshot, int], None]] = None, idle_action_type: str = "budget_loop_idle", done_action_type: str = "budget_loop_done", failed_action_type: str = "budget_loop_failed",) -> None:
        self.budget_reader = budget_reader; self.scanner = scanner
        self.planner = planner; self.action_runner = action_runner or _default_budget_action_runner
        self.rescan_provider = rescan_provider; self.max_iterations = max(1, int(max_iterations))
        self.stop_on_insufficient_budget = bool(stop_on_insufficient_budget); self.on_purchase = on_purchase
        self.on_stop = on_stop; self.idle_action_type = idle_action_type
        self.done_action_type = done_action_type; self.failed_action_type = failed_action_type
        self._lock = threading.RLock()
    def run_detailed(self, ctx: PerceptionContext, executor: ActionExecutor) -> FlowExecutionResult:
        with self._lock:
            progress: Dict[str, Any] = {"plans": [], "purchases": 0}
            return _guarded("BudgetPurchaseLoopFlow", self.failed_action_type, lambda: self._run(ctx, executor, progress), lambda: {"selected_candidates": progress["plans"], "purchases_count": progress["purchases"]},)
    def _run(self, ctx: PerceptionContext, executor: ActionExecutor, progress: Dict[str, Any]) -> FlowExecutionResult:
        purchases = 0; executed_plans: List[Dict[str, Any]] = progress["plans"]
        stop_reason = "max_iterations_reached"; last_budget = BudgetSnapshot(); cur_ctx = ctx
        for _ in range(self.max_iterations):
            last_budget = self.budget_reader(cur_ctx); candidates = list(self.scanner(cur_ctx) or [])
            plan = self.planner(last_budget, candidates, cur_ctx)
            if not plan or plan.get("stop") or plan.get("action_type") in (None, "", "none", "stop", "idle"): stop_reason = str((plan or {}).get("reason") or "planner_stopped"); break
            cost = int(plan.get("cost", 0) or 0)
            if self.stop_on_insufficient_budget and cost > 0 and cost > last_budget.available_gold: stop_reason = "budget_exhausted"; break
            if not bool(self.action_runner(plan, cur_ctx, executor)):
                stop_reason = "action_execution_failed"
                if self.on_stop is not None: self.on_stop(stop_reason, last_budget, purchases)
                return _res(False, self.failed_action_type, stop_reason, selected_candidates = executed_plans, purchases_count = purchases, metadata = {"stop_reason": stop_reason, "budget": last_budget})
            purchases += 1; progress["purchases"] = purchases; executed_plans.append(plan)
            if self.on_purchase is not None: self.on_purchase(plan, last_budget, cur_ctx)
            if plan.get("continue_loop") is False: stop_reason = str(plan.get("reason") or "single_step_completed"); break
            if self.rescan_provider is not None:
                next_ctx = self.rescan_provider()
                if next_ctx is None: stop_reason = "rescan_ended"; break
                cur_ctx = next_ctx
        if self.on_stop is not None: self.on_stop(stop_reason, last_budget, purchases)
        meta = {"stop_reason": stop_reason, "budget": last_budget}
        if purchases == 0: return _res(True, self.idle_action_type, stop_reason, purchases_count = 0, metadata = meta)
        return _res(True, self.done_action_type, f"completed {purchases} action(s) ({stop_reason})", selected_candidates = executed_plans, purchases_count = purchases, metadata = meta)
    def execute(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult: return self.run_detailed(ctx, executor).to_action_result()
__all__ = ["CandidateItem", "CandidateScanner", "CandidateScorer", "CandidateScoringStrategy", "ButtonLocator", "OcrEnricher", "CompletionCallback", "QuotaResolver", "RefreshTargetLocator", "RescanProvider", "BudgetSnapshot", "BudgetReader", "BudgetActionPlanner", "BudgetActionRunner", "FlowExecutionResult", "PickTopKAndConfirmFlow", "RefreshQuotaThenPickFlow", "BudgetPurchaseLoopFlow",]
