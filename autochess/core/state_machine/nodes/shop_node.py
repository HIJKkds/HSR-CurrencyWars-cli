# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/shop_node.py - 商店展开决策态节点 (绑定 StateID.SHOP_DECISION)
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import EquipmentManager
from core.infra.action import ActionExecutor
from core.season.repository import get_data_repository
from core.settings import GLOBAL_SETTINGS
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.flows import BudgetPurchaseLoopFlow, BudgetSnapshot
from core.state_machine.nodes.modal_guard import (
    handle_low_similarity_modal_cards,
    try_dispatch_known_special_modal,
)
from core.state_machine.nodes.shared_helpers import (
    _drag_safe,
    _reset_three_card_refresh_state,
)
from core.state_machine.subtasks import (
    click_target,
    find_confirm_button_by_ocr,
    get_ctx_resolution,
)

logger = logging.getLogger("StateNodes.Shop")

# 买经验扣费 SSOT 常量：默认 4 金（与既有台账语义兼容），可被策略引擎 get_effective_buy_exp_cost 覆盖
_BUY_EXP_COST_DEFAULT = 4


def _resolve_buy_exp_cost(policy_engine: Optional[CurrencyWarPolicyEngine] = None) -> int:
    """读取买经验扣费（优先策略引擎 SSOT，缺失回退默认 4 金）。"""
    getter = getattr(policy_engine, "get_effective_buy_exp_cost", None) if policy_engine is not None else None
    if callable(getter):
        try:
            val = getter()
            if val is not None:
                return max(0, int(val))
        except (TypeError, ValueError):
            pass
    return _BUY_EXP_COST_DEFAULT


class DecisionMakeNode(BaseStateNode):
    """状态 4：多选决策 / 商店展开决策态节点 (绑定 StateID.SHOP_DECISION)"""

    state_id = StateID.SHOP_DECISION

    def __init__(
        self,
        policy_engine: Optional[CurrencyWarPolicyEngine] = None,
        board_ledger: Optional[BoardLedger] = None,
        equipment_mgr: Optional[EquipmentManager] = None,
        refresh_tracker: Optional[Any] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.policy_engine = policy_engine or CurrencyWarPolicyEngine()
        self.board_ledger = board_ledger or BoardLedger()
        self.equipment_mgr = equipment_mgr or EquipmentManager()
        self.refresh_tracker = refresh_tracker
        self._last_shop_click_key: Optional[Tuple[Any, ...]] = None
        self._last_shop_click_ts: float = 0.0
        self._shop_slot_fail_counts: Dict[Tuple[int, str], int] = {}
        self._last_shop_round: int = -1
        self._shop_close_wait_count: int = 0

    def _run_shop_budget_flow(
        self,
        ctx: PerceptionContext,
        executor: ActionExecutor,
        shop_cards: List[Dict[str, Any]],
        exp_btn: Optional[Dict[str, Any]],
        refresh_btn: Optional[Dict[str, Any]],
    ) -> Optional[ActionResult]:
        """通过 Layer ② BudgetPurchaseLoopFlow 调度商店购卡/清位/刷新/升人口动作。"""
        live_hp = None
        live_stage = None
        ctx_extra = getattr(ctx, "extra_info", None)
        if isinstance(ctx_extra, dict) and ctx_extra.get("hp") is not None:
            live_hp = ctx_extra.get("hp")
        else:
            try:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE

                live_hp = getattr(GLOBAL_MATCH_STATE, "hp", None)
            except Exception:
                live_hp = None
        if live_hp is None:
            live_hp = getattr(self.board_ledger, "current_hp", getattr(self.board_ledger, "player_hp", None))

        if isinstance(ctx_extra, dict):
            live_stage = ctx_extra.get("stage_code") or ctx_extra.get("stage") or ctx_extra.get("_cached_stage_code")
        if not live_stage:
            try:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE

                live_stage = getattr(GLOBAL_MATCH_STATE, "stage", None)
            except Exception:
                live_stage = None

        has_real_frame = (
            getattr(ctx, "frame", None) is not None
            and getattr(ctx.frame, "size", 0) > 0
            and bool(np.any(ctx.frame))
        )
        outcome_holder: Dict[str, ActionResult] = {}

        def _budget_reader(_c: PerceptionContext) -> BudgetSnapshot:
            return BudgetSnapshot(
                gold=int(getattr(self.board_ledger, "current_gold", 0) or 0),
                used_slots=int(getattr(self.board_ledger, "current_pop", 0) or 0),
                max_slots=int(getattr(self.board_ledger, "max_capacity", 0) or 0),
            )

        def _planner(
            _budget: BudgetSnapshot,
            candidates: Sequence[Dict[str, Any]],
            cur_ctx: PerceptionContext,
        ) -> Optional[Dict[str, Any]]:
            plan = self.policy_engine.plan_shop_decision(
                bench_units=self.board_ledger.bench_slots,
                shop_cards=list(candidates),
                field_units=self.board_ledger.field_slots,
                current_gold=self.board_ledger.current_gold,
                current_pop=self.board_ledger.current_pop,
                max_pop=self.board_ledger.max_capacity,
                ctx=cur_ctx,
                round_num=getattr(self.board_ledger, "round_num", 1),
                board_ledger=self.board_ledger,
                player_hp=live_hp,
                stage=live_stage,
            )
            actions_list = plan.get("actions")
            if actions_list is None and (plan.get("action") or plan.get("action_type")):
                actions_list = [plan]

            now = time.time()
            for act in actions_list or ():
                act_type = act.get("action_type") or act.get("action")
                if act_type == "buy":
                    idx = int(act.get("shop_index", 0))
                    rname = act.get("role_name", "")
                    fail_key = (idx, rname)
                    cnt = self._shop_slot_fail_counts.get(fail_key, 0)
                    if has_real_frame and (
                        cnt >= 2
                        or (
                            self._last_shop_click_key == fail_key
                            and (now - self._last_shop_click_ts) < 0.45
                        )
                    ):
                        continue
                    return {
                        "action_type": "buy",
                        "raw_act": act,
                        "cost": int(act.get("cost", 1)),
                        "continue_loop": False,
                    }
                if act_type in ("bench_cleanup_sell", "unit_sell", "click_item"):
                    return {
                        "action_type": act_type,
                        "raw_act": act,
                        "cost": 0,
                        "continue_loop": False,
                    }
                if act_type == "refresh_shop" and refresh_btn:
                    return {
                        "action_type": "refresh_shop",
                        "raw_act": act,
                        "cost": 0,
                        "continue_loop": False,
                    }
                if act_type == "buy_exp" and exp_btn:
                    return {
                        "action_type": "buy_exp",
                        "raw_act": act,
                        "cost": 0,
                        "continue_loop": False,
                    }
                if act_type == "shop_close":
                    return {"stop": True, "reason": "shop_close"}
            return {"stop": True, "reason": "no_shop_action"}

        def _action_runner(
            plan: Dict[str, Any],
            cur_ctx: PerceptionContext,
            exe: ActionExecutor,
        ) -> bool:
            act_type = plan.get("action_type")
            act = plan.get("raw_act") or {}

            if act_type == "buy":
                idx = int(act.get("shop_index", 0))
                rname = act.get("role_name", "")
                fail_key = (idx, rname)
                cnt = self._shop_slot_fail_counts.get(fail_key, 0)
                target_card = shop_cards[idx] if (0 <= idx < len(shop_cards)) else shop_cards[0]
                if not click_target(exe, target_card, ctx=cur_ctx):
                    outcome_holder["result"] = ActionResult(
                        success=False,
                        action_type="shop_buy_failed",
                        message=f"购买【{rname}】目标坐标无效或点击失败，跳过记账",
                    )
                    return False
                self._shop_slot_fail_counts[fail_key] = cnt + 1
                self._last_shop_click_key = fail_key
                self._last_shop_click_ts = time.time()
                if self.board_ledger:
                    self.board_ledger.record_shop_buy(rname, cost=int(act.get("cost", 1)))
                msg = f"购买角色【{rname}】" + (f" ({act.get('reason')})" if act.get("reason") else "")
                outcome_holder["result"] = ActionResult(success=True, action_type="shop_buy", message=msg)
                return True

            if act_type in ("bench_cleanup_sell", "unit_sell"):
                self._shop_slot_fail_counts.clear()
                from_pt = act.get("from_pos", (0, 0))
                to_pt = act.get("to_pos", (0, 0))
                cap_w, cap_h = get_ctx_resolution(cur_ctx)
                if not _drag_safe(exe, from_pt, to_pt, cap_w, cap_h):
                    outcome_holder["result"] = ActionResult(
                        success=False,
                        action_type="drag_failed",
                        message="拖拽坐标非法，跳过记账",
                    )
                    return False
                self.board_ledger.record_shop_sell(
                    act.get("role_name", ""),
                    from_pt,
                    refund=GLOBAL_SETTINGS.economy.shop_sell_refund,
                )
                outcome_holder["result"] = ActionResult(
                    success=True,
                    action_type="bench_cleanup_sell",
                    message=act.get("reason", "备战席满，出售角色腾位"),
                )
                return True

            if act_type == "click_item":
                target = act.get("target") or act.get("slot")
                if not target:
                    center = act.get("center") or act.get("from_pos")
                    if center and center != (0, 0):
                        d = GLOBAL_SETTINGS.equipment.click_box_half_size
                        target = {
                            "center": center,
                            "box": act.get("box", [center[0] - d, center[1] - d, center[0] + d, center[1] + d]),
                        }
                if not target or not click_target(exe, target, ctx=cur_ctx):
                    outcome_holder["result"] = ActionResult(
                        success=False,
                        action_type="click_item_failed",
                        message="备战席特殊物品坐标无效或点击失败",
                    )
                    return False
                outcome_holder["result"] = ActionResult(
                    success=True,
                    action_type="click_item",
                    message=act.get("reason", "点击使用备战席特殊物品"),
                )
                return True

            if act_type == "refresh_shop" and refresh_btn:
                if not click_target(exe, refresh_btn, ctx=cur_ctx):
                    outcome_holder["result"] = ActionResult(
                        success=False,
                        action_type="shop_refresh_failed",
                        message="刷新商店按钮坐标无效或点击失败，跳过扣费",
                    )
                    return False
                self._shop_slot_fail_counts.clear()
                reroll_cost = act.get("reroll_cost")
                if reroll_cost is None:
                    if self.policy_engine and hasattr(self.policy_engine, "get_effective_reroll_cost"):
                        reroll_cost = self.policy_engine.get_effective_reroll_cost()
                    else:
                        reroll_cost = 2
                reroll_cost = max(0, int(reroll_cost))
                if self.board_ledger:
                    self.board_ledger.current_gold = max(0, self.board_ledger.current_gold - reroll_cost)
                outcome_holder["result"] = ActionResult(
                    success=True,
                    action_type="shop_refreshed",
                    message=act.get("reason", "金币意向判定通过：刷新商店寻找角色"),
                )
                return True

            if act_type == "buy_exp" and exp_btn:
                if not click_target(exe, exp_btn, ctx=cur_ctx):
                    outcome_holder["result"] = ActionResult(
                        success=False,
                        action_type="buy_exp_failed",
                        message="购买经验按钮坐标无效或点击失败，跳过扣费",
                    )
                    return False
                if self.board_ledger:
                    buy_exp_cost = _resolve_buy_exp_cost(self.policy_engine)
                    self.board_ledger.current_gold = max(0, self.board_ledger.current_gold - buy_exp_cost)
                outcome_holder["result"] = ActionResult(
                    success=True,
                    action_type="buy_exp",
                    message=act.get("reason", "金币意向判定通过：购买经验升级人口"),
                )
                return True

            return False

        flow = BudgetPurchaseLoopFlow(
            budget_reader=_budget_reader,
            scanner=lambda _c: shop_cards,
            planner=_planner,
            action_runner=_action_runner,
            max_iterations=1,
            stop_on_insufficient_budget=False,
            idle_action_type="shop_close",
            done_action_type="shop_action_done",
            failed_action_type="shop_action_failed",
        )
        flow.run_detailed(ctx, executor)
        return outcome_holder.get("result")

    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        _reset_three_card_refresh_state(self)
        cur_rnd = getattr(ctx, "round_num", None)
        if cur_rnd is None and self.board_ledger:
            cur_rnd = getattr(self.board_ledger, "round_num", -1)
        if cur_rnd != self._last_shop_round:
            self._last_shop_round = cur_rnd if cur_rnd is not None else -1
            self._shop_slot_fail_counts.clear()
            self._last_shop_click_key = None
            self._last_shop_click_ts = 0.0
            self._shop_close_wait_count = 0

        dets = getattr(ctx, "detections", []) or []
        if any(isinstance(d, dict) and d.get("class_name") == "slot_special_shop" for d in dets):
            known_res = try_dispatch_known_special_modal(self, ctx, executor)
            if known_res is not None:
                return known_res

        live_stage_now = ""
        try:
            extra_s = getattr(ctx, "extra_info", None) or {}
            live_stage_now = str(extra_s.get("stage_code") or extra_s.get("stage") or "").strip()
            if not live_stage_now:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE
                live_stage_now = str(getattr(GLOBAL_MATCH_STATE, "stage", "") or "").strip()
        except Exception:
            live_stage_now = ""

        if self.board_ledger:
            if hasattr(self.board_ledger, "mark_shop_visited"):
                self.board_ledger.mark_shop_visited(live_stage_now)
            else:
                self.board_ledger.round_shop_opened = True
                self.board_ledger.shop_open_attempts = 0
            self.board_ledger.needs_recheck_before_battle = True
            self.board_ledger.sync_from_perception(ctx)

        shop_cards = [d for d in dets if d.get("class_name") == "slot_shop"]
        exp_btn = next((d for d in dets if d.get("class_name") == "btn_buy_exp"), None)
        refresh_btn = next((d for d in dets if d.get("class_name") == "btn_refresh"), None)
        gold_btn = next((d for d in dets if d.get("class_name") == "num_gold"), None)

        modal_act = handle_low_similarity_modal_cards(
            self,
            ctx,
            executor,
            is_shop_mode=True,
            shop_cards=shop_cards,
            exp_btn=exp_btn,
            refresh_btn=refresh_btn,
        )
        if modal_act is not None:
            return modal_act

        three_kw = get_data_repository().get_ui_keywords("three_card_and_modal")
        req_kws = three_kw.get("modal_confirm_keywords") or list(GLOBAL_SETTINGS.ocr.confirm_required_keywords)
        forb_kws = three_kw.get("modal_forbidden_keywords") or list(GLOBAL_SETTINGS.ocr.confirm_forbidden_keywords)
        confirm_btn = find_confirm_button_by_ocr(ctx, required_keywords=req_kws, forbidden_keywords=forb_kws)
        metric_unavailable = bool((getattr(ctx, "extra_info", None) or {}).get("metric_unavailable", False))
        if confirm_btn is not None and not (metric_unavailable and shop_cards):
            btn_txt = confirm_btn.get("ocr_text") or "确认选择"
            if not click_target(executor, confirm_btn, ctx=ctx):
                return ActionResult(
                    success=False,
                    action_type="modal_confirm_failed",
                    message=f"弹窗确认按钮【{btn_txt}】坐标无效或点击失败",
                )
            return ActionResult(
                success=True,
                action_type="modal_confirmed",
                message=f"点击弹窗确认按钮【{btn_txt}】",
            )

        if (shop_cards or refresh_btn is not None or exp_btn is not None) and self.policy_engine:
            flow_res = self._run_shop_budget_flow(ctx, executor, shop_cards, exp_btn, refresh_btn)
            if flow_res is not None:
                return flow_res

        if gold_btn:
            if not click_target(executor, gold_btn, ctx=ctx):
                return ActionResult(
                    success=False,
                    action_type="shop_close_failed",
                    message="金币按钮坐标无效或点击失败，无法收起商店",
                )
            self._shop_close_wait_count = 0
            if self.board_ledger:
                if hasattr(self.board_ledger, "mark_shop_visited"):
                    self.board_ledger.mark_shop_visited(live_stage_now)
                else:
                    self.board_ledger.round_shop_opened = True
            return ActionResult(success=True, action_type="shop_close", message="点击金币折叠收起商店")

        self._shop_close_wait_count += 1
        if self._shop_close_wait_count >= 4:
            logger.info("连续 %d 次未检出金币按钮，执行安全回退（ESC/强制收起）", self._shop_close_wait_count)
            self._shop_close_wait_count = 0
            if hasattr(executor, "press_esc"):
                executor.press_esc()
            elif hasattr(executor, "press_key"):
                executor.press_key(0x1B)
            return ActionResult(
                success=True,
                action_type="shop_close",
                message="连续未检出金币按钮，执行安全回退（ESC/折叠商店）避免死循环",
            )

        return ActionResult(success=False, action_type="shop_close_wait", message="等待金币按钮检出以收起商店")


__all__ = ["DecisionMakeNode"]
