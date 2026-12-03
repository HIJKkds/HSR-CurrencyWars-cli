# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/shop_node.py - 商店展开决策态节点 (绑定 StateID.SHOP_DECISION)
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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
from core.state_machine.nodes.modals.train_shop import (
    SHOP_SURFACE_TRAIN,
    SHOP_SURFACE_UNKNOWN,
    classify_shop_surface,
    close_train_shop_popup,
)
from core.state_machine._runner.progress_watchdog import (
    extract_suppressed_actions,
    is_action_suppressed,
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
        self._suppressed_log_ts: Dict[str, float] = {}

    def _log_suppression_skip(self, action_name: str, suppressed: Set[str]) -> None:
        """动作熔断跳过日志（按动作+抑制集合 10s 去重，避免刷屏）。"""
        key = f"{action_name}|{','.join(sorted(suppressed))}"
        now = time.time()
        if now - float(self._suppressed_log_ts.get(key, 0.0) or 0.0) < 10.0:
            return
        self._suppressed_log_ts[key] = now
        logger.info(
            "动作熔断：商店计划动作[%s] 处于看门狗抑制期 %s，跳过并顺延下一顺位（无剩余可执行动作时优雅收起商店）",
            action_name,
            sorted(suppressed),
        )

    @staticmethod
    def _pick_shop_dock_buttons(
        dets: Sequence[Dict[str, Any]],
        ctx: PerceptionContext,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """稳健选取商店功能按钮 `(exp_btn, refresh_btn, gold_btn)`，避免右下角 `num_gold` 误标为 `btn_refresh` 导致错点或找不到收起键。"""
        cap_w, cap_h = get_ctx_resolution(ctx)
        sw = float(cap_w if cap_w > 0 else 1920)
        sh = float(cap_h if cap_h > 0 else 1080)

        def _det_conf(d: Dict[str, Any]) -> float:
            try:
                return float(d.get("conf", d.get("confidence", 0.0)) or 0.0)
            except (TypeError, ValueError):
                return 0.0

        def _det_box(d: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
            b = d.get("box")
            if isinstance(b, (list, tuple)) and len(b) >= 4:
                try:
                    x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                    if x2 > x1 and y2 > y1:
                        return (x1, y1, x2, y2)
                except (TypeError, ValueError):
                    return None
            return None

        def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
            ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
            ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            if iw <= 0.0 or ih <= 0.0:
                return 0.0
            inter = iw * ih
            union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            return inter / union if union > 0.0 else 0.0

        exp_cands = [d for d in dets if isinstance(d, dict) and d.get("class_name") == "btn_buy_exp"]
        ref_cands = [d for d in dets if isinstance(d, dict) and d.get("class_name") == "btn_refresh"]
        gold_cands = [d for d in dets if isinstance(d, dict) and d.get("class_name") == "num_gold"]
        battle_cands = [d for d in dets if isinstance(d, dict) and d.get("class_name") == "btn_battle"]

        exp_btn = max(exp_cands, key=_det_conf, default=None)
        gold_btn = max(gold_cands, key=_det_conf, default=None)

        gold_boxes = [b for b in (_det_box(g) for g in gold_cands) if b is not None]
        battle_y2s = [b[3] for b in (_det_box(bt) for bt in battle_cands) if b is not None]
        exp_box = _det_box(exp_btn) if exp_btn is not None else None
        exp_cy = ((exp_box[1] + exp_box[3]) * 0.5) if exp_box is not None else None

        has_upper_refresh = any(
            (b is not None and ((b[1] + b[3]) * 0.5) < 0.72 * sh)
            for b in (_det_box(r) for r in ref_cands)
        )

        real_refs: List[Dict[str, Any]] = []
        dock_shadow_refs: List[Dict[str, Any]] = []
        for r in ref_cands:
            rb = _det_box(r)
            if rb is None:
                real_refs.append(r)
                continue
            cx = (rb[0] + rb[2]) * 0.5
            cy = (rb[1] + rb[3]) * 0.5
            overlaps_gold = any(
                _iou(rb, gb) >= 0.35 or (gb[0] <= cx <= gb[2] and gb[1] <= cy <= gb[3])
                for gb in gold_boxes
            )
            if overlaps_gold:
                dock_shadow_refs.append(r)
                continue
            is_dock_shadow = (
                has_upper_refresh
                and cx >= 0.74 * sw
                and cy >= 0.75 * sh
                and rb[1] >= 0.70 * sh
                and (exp_cy is None or abs(cy - exp_cy) <= 0.10 * sh)
                and (not battle_y2s or any(cy > by2 for by2 in battle_y2s))
            )
            if is_dock_shadow:
                dock_shadow_refs.append(r)
                continue
            real_refs.append(r)

        refresh_btn = max(real_refs, key=_det_conf, default=None)
        if gold_btn is None and dock_shadow_refs:
            gold_btn = max(dock_shadow_refs, key=_det_conf, default=None)
        return exp_btn, refresh_btn, gold_btn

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
        # 看门狗动作熔断 SSOT：规则层计划名(refresh_shop/buy/buy_exp/bench_cleanup_sell)
        # 与执行器动作名(shop_refreshed/shop_buy/...)统一映射后过滤，绝不绕过抑制连点
        suppressed_actions: Set[str] = extract_suppressed_actions(ctx)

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
                if act_type and is_action_suppressed(suppressed_actions, act_type):
                    self._log_suppression_skip(str(act_type), suppressed_actions)
                    continue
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
                    # 余位感知：备战席已满时仅放行可直接三合一升星的买牌，其余拦截避免满席硬点
                    if (
                        not bool(act.get("immediate_merge", False))
                        and self.policy_engine is not None
                        and self.board_ledger is not None
                    ):
                        try:
                            if self.policy_engine.is_bench_full(self.board_ledger):
                                continue
                        except Exception:
                            pass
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
            if suppressed_actions:
                return {"stop": True, "reason": "suppressed_no_action"}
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
                placed = False
                is_immediate_merge = bool(act.get("immediate_merge", False))
                if self.board_ledger:
                    try:
                        placed = self.board_ledger.record_shop_buy(
                            rname,
                            cost=int(act.get("cost", 1)),
                            allow_merge=is_immediate_merge,
                        )
                    except TypeError:
                        placed = self.board_ledger.record_shop_buy(rname, cost=int(act.get("cost", 1)))
                if not placed:
                    # 买牌无效果（备战席已满无空位落子）：立即记为满额失败，1 次即止损，不再反复满席硬点
                    self._shop_slot_fail_counts[fail_key] = max(2, cnt + 1)
                    outcome_holder["result"] = ActionResult(
                        success=False,
                        action_type="shop_buy_ineffective",
                        message=f"购买【{rname}】无效（备战席无空位落子），本帧止损避免满席硬点",
                    )
                    return False
                msg = f"购买角色【{rname}】" + (f" ({act.get('reason')})" if act.get("reason") else "")
                outcome_holder["result"] = ActionResult(success=True, action_type="shop_buy", message=msg)
                return True

            if act_type in ("bench_cleanup_sell", "unit_sell"):
                self._shop_slot_fail_counts.clear()
                from_pt = act.get("from_pos", (0, 0))
                to_pt = act.get("to_pos", (0, 0))
                role_sell = str(act.get("role_name", "") or "")

                def _record_sell_drag_attempt() -> None:
                    pe = self.policy_engine
                    if pe is None:
                        return
                    try:
                        std_r = pe.resolve_role_name(role_sell) if hasattr(pe, "resolve_role_name") else role_sell
                        std_r = std_r or role_sell
                        if hasattr(pe, "_drag_attempt_counts") and hasattr(pe, "_cell_grid"):
                            dkey = ("bench_cleanup_sell", std_r, pe._cell_grid(from_pt), pe._cell_grid(to_pt))
                            pe._drag_attempt_counts[dkey] = pe._drag_attempt_counts.get(dkey, 0) + 1
                    except Exception:
                        pass

                cap_w, cap_h = get_ctx_resolution(cur_ctx)
                if not _drag_safe(exe, from_pt, to_pt, cap_w, cap_h):
                    _record_sell_drag_attempt()
                    if self.board_ledger and hasattr(self.board_ledger, "mark_sell_attempt"):
                        try:
                            self.board_ledger.mark_sell_attempt(role_sell, from_pt)
                        except Exception:
                            pass
                    outcome_holder["result"] = ActionResult(
                        success=False,
                        action_type="drag_failed",
                        message="拖拽坐标非法，跳过记账并记录失败以防满席循环",
                    )
                    return False
                sold_ok = self.board_ledger.record_shop_sell(
                    role_sell,
                    from_pt,
                    refund=GLOBAL_SETTINGS.economy.shop_sell_refund,
                )
                if not sold_ok:
                    _record_sell_drag_attempt()
                    if self.board_ledger and hasattr(self.board_ledger, "mark_sell_attempt"):
                        try:
                            self.board_ledger.mark_sell_attempt(role_sell, from_pt)
                        except Exception:
                            pass
                    outcome_holder["result"] = ActionResult(
                        success=False,
                        action_type="bench_cleanup_sell_blocked",
                        message=f"备战席出售【{role_sell or '未知角色'}】未生效或受保护，记录防抖避免满席死循环",
                    )
                    return False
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
        has_special_shop_slot = any(
            isinstance(d, dict) and d.get("class_name") == "slot_special_shop" for d in dets
        )
        if has_special_shop_slot:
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
        exp_btn, refresh_btn, gold_btn = self._pick_shop_dock_buttons(dets, ctx)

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

        # 列车商店 / 常规商店严格分流（Bug 2）：列车商店弹窗（含背景漏检 btn_refresh 的情形）
        # 一律走弹窗专用关闭路径，绝不沿用真实商店的右下角 num_gold「收起」，
        # 也不再执行常规商店的买卡/刷新/买经验预算流（避免点穿弹窗背后的按钮）。
        shop_surface = SHOP_SURFACE_UNKNOWN
        try:
            shop_surface = classify_shop_surface(
                ctx,
                extra=getattr(ctx, "extra_info", None),
                shop_cards=shop_cards,
                board_ledger=self.board_ledger,
                policy_engine=self.policy_engine,
            )
        except Exception:
            shop_surface = SHOP_SURFACE_UNKNOWN

        if shop_surface == SHOP_SURFACE_TRAIN:
            if not has_special_shop_slot:
                # 弹窗遮挡了左上角开拓力徽章时，用标题/卡面特征补一次已知弹窗插件调度
                known_res = try_dispatch_known_special_modal(self, ctx, executor)
                if known_res is not None:
                    return known_res
            ok_close, strategy = close_train_shop_popup(
                executor,
                ctx,
                node=self,
                board_ledger=self.board_ledger,
                reason="列车商店无法继续购买/买完退出",
            )
            self._shop_close_wait_count = 0
            if self.board_ledger and hasattr(self.board_ledger, "mark_shop_visited"):
                self.board_ledger.mark_shop_visited(live_stage_now)
            return ActionResult(
                success=ok_close,
                action_type="shop_close",
                message=f"列车商店专用关闭[{strategy}]退出（绝不误点 num_gold 收起）",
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
