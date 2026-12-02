# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/settlement_node.py - 对局结算状态节点
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from core.decision.board_ledger import BoardLedger
from core.infra.action import ActionExecutor
from core.season.repository import get_data_repository
from core.state_machine._runner.progress_watchdog import (
    extract_suppressed_actions,
    is_action_suppressed,
)
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.shared_helpers import _reset_three_card_refresh_state
from core.state_machine.subtasks import (
    click_target,
    find_confirm_target,
    is_btn_battle_in_action,
)

logger = logging.getLogger("StateNodes.Settlement")


class SettlementStateNode(BaseStateNode):
    """状态 1：对局结算节点 (纯确认层，仅检出 btn_battle/btn_confirm 时点击放行)"""

    state_id = StateID.SETTLEMENT

    def __init__(
        self,
        board_ledger: Optional[BoardLedger] = None,
        refresh_tracker: Optional[Any] = None,
        telemetry_collector: Optional[Any] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.board_ledger = board_ledger
        self.refresh_tracker = refresh_tracker
        self.telemetry_collector = telemetry_collector

    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        _reset_three_card_refresh_state(self)
        confirm = find_confirm_target(ctx)
        if confirm:
            # 看门狗动作熔断：结算确认连点无效时（画面无实质变化）绝不继续连点
            suppressed_actions = extract_suppressed_actions(ctx)
            if is_action_suppressed(suppressed_actions, "settlement_confirm"):
                logger.info(
                    "动作熔断：结算确认[settlement_confirmed] 处于抑制期 %s，本轮节流跳过连点等待画面变化",
                    sorted(suppressed_actions),
                )
                return ActionResult(
                    success=True,
                    action_type="settlement_suppressed",
                    message="结算确认动作处于看门狗熔断抑制期，节流跳过本轮连点",
                )
            repo = get_data_repository()
            combat_kw = repo.get_ui_keywords("combat")
            settle_kw = repo.get_ui_keywords("settlement")
            battle_start_kws = combat_kw.get("battle_start_keywords") or ("出战", "战斗")
            telemetry_kws = settle_kw.get("telemetry_keywords") or ("胜利", "战败", "通关", "结算")
            defeat_kws = settle_kw.get("defeat_keywords") or ("战败",)
            full_end_kws = settle_kw.get("full_match_end_keywords") or (
                "结束对局",
                "返回大厅",
                "重新开始",
                "退出",
            )
            tea_break_kws = settle_kw.get("tea_break_reserved_keywords") or ("幕间茶歇", "幕后茶歇")

            raw_txt = str(confirm.get("ocr_text") or (confirm.get("ocr") or {}).get("raw_text") or "")
            clean_txt = "".join(raw_txt.split())
            if any(kw in clean_txt for kw in battle_start_kws if kw) or is_btn_battle_in_action(confirm, ctx):
                return ActionResult(
                    success=True,
                    action_type="settlement_idle",
                    message="检测到出战/行动中按钮，跳过结算点击",
                )
            if not click_target(executor, confirm, ctx=ctx):
                return ActionResult(
                    success=False,
                    action_type="settlement_click_failed",
                    message="结算确认按钮坐标无效或点击失败",
                )

            try:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE
            except Exception:
                GLOBAL_MATCH_STATE = None

            if GLOBAL_MATCH_STATE is not None:
                extra = getattr(ctx, "extra_info", None)
                already_updated = isinstance(extra, dict) and extra.get("_ms_updated_frame_id") == id(ctx)
                if not already_updated:
                    try:
                        GLOBAL_MATCH_STATE.update_from_perception(ctx)
                        if isinstance(extra, dict):
                            extra["_ms_updated_frame_id"] = id(ctx)
                    except Exception:
                        pass

            all_txt = "".join(str(getattr(ctx, "all_ocr_text", "")).split()) + clean_txt
            if self.telemetry_collector is not None and self.board_ledger is not None:
                if any(kw in all_txt for kw in telemetry_kws if kw):
                    won = not any(kw in all_txt for kw in defeat_kws if kw)
                    ms_hp_val = getattr(GLOBAL_MATCH_STATE, "hp", None) if GLOBAL_MATCH_STATE is not None else None
                    if ms_hp_val is None:
                        ms_hp_val = getattr(self.board_ledger, "current_hp", None)
                    if ms_hp_val is None:
                        ms_hp_val = getattr(self.board_ledger, "player_hp", None)
                    real_hp = int(ms_hp_val) if ms_hp_val is not None else 100
                    try:
                        self.telemetry_collector.record_round_snapshot(
                            round_num=int(getattr(self.board_ledger, "round_num", 1) or 1),
                            gold=int(getattr(self.board_ledger, "current_gold", 0) or 0),
                            pop=int(getattr(self.board_ledger, "current_pop", 0) or 0),
                            player_hp=real_hp,
                            won=won,
                        )
                    except Exception as exc:
                        logger.debug("记录结算战报快照失败: %s", exc)

            dets = getattr(ctx, "detections", []) or []
            has_board = any(
                d.get("class_name") in ("slot_bench", "slot_front", "slot_shop", "num_pop", "num_gold")
                for d in dets
            )
            ms_hp_end = getattr(GLOBAL_MATCH_STATE, "hp", None) if GLOBAL_MATCH_STATE is not None else None
            ms_stage_end = (
                str(getattr(GLOBAL_MATCH_STATE, "stage", "") or "").strip()
                if GLOBAL_MATCH_STATE is not None
                else ""
            )
            is_hp_zero = ms_hp_end is not None and int(ms_hp_end) <= 0
            is_final_stage = ms_stage_end == "3-7"
            is_btn_leave_no_board = (not has_board) and ("离开" in clean_txt)
            is_tea_break = any(kw in all_txt for kw in tea_break_kws if kw)
            is_explicit_end_kw = any(kw in all_txt for kw in full_end_kws if kw) or is_btn_leave_no_board
            is_full_match_end = (not is_tea_break) and (is_explicit_end_kw or is_hp_zero or is_final_stage)
            if is_full_match_end and GLOBAL_MATCH_STATE is not None:
                try:
                    GLOBAL_MATCH_STATE.mark_match_ended("settlement_full_match_end")
                except Exception as exc:
                    logger.debug("整局结束标记 GLOBAL_MATCH_STATE 失败: %s", exc)

            if self.board_ledger:
                if is_full_match_end and hasattr(self.board_ledger, "reset_for_new_match"):
                    self.board_ledger.reset_for_new_match()
                elif hasattr(self.board_ledger, "on_settlement_confirmed"):
                    self.board_ledger.on_settlement_confirmed()
                else:
                    self.board_ledger.start_new_round()
            if is_full_match_end:
                eq_mgr = getattr(self, "equipment_mgr", None)
                if eq_mgr is not None and hasattr(eq_mgr, "reset_for_new_match"):
                    try:
                        eq_mgr.reset_for_new_match()
                    except Exception as exc:
                        logger.debug("整局结束重置 equipment_mgr 失败: %s", exc)
            return ActionResult(
                success=True,
                action_type="settlement_confirmed",
                message="整局结算确认完成并已彻底清表" if is_full_match_end else "结算层点击确认完成",
            )
        return ActionResult(success=True, action_type="settlement_idle", message="等待结算确认按钮")


__all__ = ["SettlementStateNode"]
