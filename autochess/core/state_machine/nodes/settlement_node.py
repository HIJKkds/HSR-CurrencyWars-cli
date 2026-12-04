from __future__ import annotations
import logging
from typing import Any, Optional
from core.decision.board_ledger import BoardLedger
from core.infra.action import ActionExecutor
from core.season.repository import get_data_repository
from core.state_machine._runner.progress_watchdog import (extract_suppressed_actions, is_action_suppressed,)
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.shared_helpers import _reset_three_card_refresh_state
from core.state_machine.subtasks import (click_target, extract_detection_ocr_text, find_confirm_button_by_ocr, find_confirm_target, find_keyword_target, is_btn_battle_in_action,)
logger = logging.getLogger("StateNodes.Settlement"); _SETTLEMENT_CONFIRM_KEYWORDS: tuple = ("确认选择", "确认", "确定", "认选择", "前往结算", "继续", "下一页", "下一步", "返回货币战争", "开始对局", "开始标准博弈", "返回大厅", "结束对局", "重新开始", "重新挑战", "离开",)
def _resolve_final_stage_code() -> str:
    try:
        from core.settings import GLOBAL_SETTINGS
        policy = getattr(getattr(GLOBAL_SETTINGS, "economy", None), "economy_policy", None)
        if isinstance(policy, dict):
            code = str(policy.get("final_stage_code") or "").strip()
            if code: return code
    except Exception: pass
    try:
        kw = get_data_repository().get_ui_keywords("settlement"); code = str((kw or {}).get("final_stage_code") or "").strip()
        if code: return code
    except Exception: pass
    return ""
def _btn_text(btn: Optional[dict]) -> str: btn = btn or {}; return str(btn.get("ocr_text") or (btn.get("ocr") or {}).get("raw_text") or "")
def _keyword_sets() -> dict:
    repo = get_data_repository(); combat_kw = repo.get_ui_keywords("combat")
    settle_kw = repo.get_ui_keywords("settlement"); return {"battle_start": combat_kw.get("battle_start_keywords") or ("出战", "战斗"), "telemetry": settle_kw.get("telemetry_keywords") or ("胜利", "战败", "通关", "结算"), "defeat": settle_kw.get("defeat_keywords") or ("战败",), "full_end": settle_kw.get("full_match_end_keywords") or ("结束对局", "返回大厅", "重新开始", "退出"), "tea_break": settle_kw.get("tea_break_reserved_keywords") or ("幕间茶歇", "幕后茶歇"),}
def _global_match_state() -> Any:
    try:
        from core.state_machine.match_state import GLOBAL_MATCH_STATE
        return GLOBAL_MATCH_STATE
    except Exception: return None
def _sync_match_state(ctx: PerceptionContext) -> None:
    match_state = _global_match_state()
    if match_state is None: return
    extra = getattr(ctx, "extra_info", None)
    if isinstance(extra, dict) and extra.get("_ms_updated_frame_id") == id(ctx): return
    try:
        match_state.update_from_perception(ctx)
        if isinstance(extra, dict): extra["_ms_updated_frame_id"] = id(ctx)
    except Exception: pass
def _record_telemetry(node: Any, all_txt: str, kws: dict) -> None:
    if node.telemetry_collector is None or node.board_ledger is None: return
    if not any(kw in all_txt for kw in kws["telemetry"] if kw): return
    won = not any(kw in all_txt for kw in kws["defeat"] if kw); match_state = _global_match_state()
    hp_val = getattr(match_state, "hp", None) if match_state is not None else None
    if hp_val is None: hp_val = getattr(node.board_ledger, "current_hp", None)
    if hp_val is None: hp_val = getattr(node.board_ledger, "player_hp", None)
    real_hp = int(hp_val) if hp_val is not None else 100
    try: node.telemetry_collector.record_round_snapshot(round_num = int(getattr(node.board_ledger, "round_num", 1) or 1), gold = int(getattr(node.board_ledger, "current_gold", 0) or 0), pop = int(getattr(node.board_ledger, "current_pop", 0) or 0), player_hp = real_hp, won = won,)
    except Exception as exc: logger.debug("记录结算战报快照失败: %s", exc)
def _resolve_confirm_candidate(ctx: PerceptionContext) -> tuple[Optional[dict], Optional[ActionResult]]:
    confirm = find_confirm_button_by_ocr(ctx, required_keywords = list(_SETTLEMENT_CONFIRM_KEYWORDS))
    if confirm is not None: return confirm, None
    cand = find_confirm_target(ctx)
    if cand is not None:
        raw_txt = _btn_text(cand) or extract_detection_ocr_text(cand, ctx)
        if raw_txt and not cand.get("ocr_text"): cand["ocr_text"] = raw_txt
        clean_txt = "".join(str(raw_txt or "").split())
        if not clean_txt:
            logger.info("结算候选按钮 OCR 缺失，拒绝盲点以防误触出战，等待下一帧")
            return None, ActionResult(success = True, action_type = "settlement_ocr_hold", message = "结算确认按钮缺少可验证 OCR 文案，拒绝盲点等待下一帧",)
        battle_start_kws = _keyword_sets()["battle_start"]
        if any(k in clean_txt for k in battle_start_kws if k) or is_btn_battle_in_action(cand, ctx):
            return None, ActionResult(success = True, action_type = "settlement_idle", message = "检测到出战/行动中按钮，跳过结算点击",)
        return cand, None
    return find_keyword_target(ctx, list(_SETTLEMENT_CONFIRM_KEYWORDS)), None
class SettlementStateNode(BaseStateNode):
    state_id = StateID.SETTLEMENT
    def __init__(self, board_ledger: Optional[BoardLedger] = None, refresh_tracker: Optional[Any] = None, telemetry_collector: Optional[Any] = None, equipment_mgr: Optional[Any] = None, * args: Any, ** kwargs: Any,) -> None:
        super().__init__(* args, ** kwargs); self.board_ledger = board_ledger
        self.refresh_tracker = refresh_tracker; self.telemetry_collector = telemetry_collector
        self.equipment_mgr = equipment_mgr; self._ended_match_ids: set = set()
    def _is_match_already_finalized(self, match_id: str) -> bool:
        if not self._ended_match_ids: return False
        return str(match_id or "") in self._ended_match_ids
    def _mark_match_finalized(self, match_id: str) -> None:
        key = str(match_id or ""); self._ended_match_ids.add(key)
        if len(self._ended_match_ids) > 8:
            for old in list(self._ended_match_ids):
                if len(self._ended_match_ids) <= 8: break
                if old != key: self._ended_match_ids.discard(old)
    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        _reset_three_card_refresh_state(self, preserve_confirm_cooldown = False); confirm, hold_result = _resolve_confirm_candidate(ctx)
        if hold_result is not None: return hold_result
        if not confirm: return ActionResult(success = True, action_type = "settlement_idle", message = "等待结算确认按钮")
        suppressed_actions = extract_suppressed_actions(ctx)
        if is_action_suppressed(suppressed_actions, "settlement_confirm"): logger.info("动作熔断：结算确认[settlement_confirmed] 处于抑制期 %s，本轮节流跳过连点等待画面变化", sorted(suppressed_actions),); return ActionResult(success = True, action_type = "settlement_suppressed", message = "结算确认动作处于看门狗熔断抑制期，节流跳过本轮连点",)
        kws = _keyword_sets(); clean_txt = "".join(_btn_text(confirm).split())
        if any(kw in clean_txt for kw in kws["battle_start"] if kw) or is_btn_battle_in_action(confirm, ctx): return ActionResult(success = True, action_type = "settlement_idle", message = "检测到出战/行动中按钮，跳过结算点击",)
        if not click_target(executor, confirm, ctx = ctx): return ActionResult(success = False, action_type = "settlement_click_failed", message = "结算确认按钮坐标无效或点击失败",)
        _sync_match_state(ctx); match_state = _global_match_state()
        all_txt = "".join(str(getattr(ctx, "all_ocr_text", "")).split()) + clean_txt; _record_telemetry(self, all_txt, kws)
        dets = getattr(ctx, "detections", []) or []; has_board = any(d.get("class_name") in ("slot_bench", "slot_front", "slot_shop", "num_pop", "num_gold") for d in dets)
        ms_hp_end = getattr(match_state, "hp", None) if match_state is not None else None; ms_stage_end = str(getattr(match_state, "stage", "") or "").strip() if match_state is not None else ""
        is_hp_zero = ms_hp_end is not None and int(ms_hp_end) <= 0; is_btn_leave_no_board = (not has_board) and ("离开" in clean_txt)
        is_tea_break = any(kw in all_txt for kw in kws["tea_break"] if kw); is_explicit_end_kw = any(kw in all_txt for kw in kws["full_end"] if kw) or is_btn_leave_no_board
        final_stage_code = _resolve_final_stage_code(); is_final_stage = bool(final_stage_code) and ms_stage_end == final_stage_code and is_explicit_end_kw
        is_full_match_end = (not is_tea_break) and (is_explicit_end_kw or is_hp_zero or is_final_stage); match_key = str(getattr(match_state, "match_id", "") or "") if match_state is not None else ""
        already_finalized = bool(is_full_match_end and self._is_match_already_finalized(match_key))
        if is_full_match_end and not already_finalized and match_state is not None:
            try: match_state.mark_match_ended("settlement_full_match_end")
            except Exception as exc: logger.debug("整局结束标记 GLOBAL_MATCH_STATE 失败: %s", exc)
            self._mark_match_finalized(match_key)
        elif already_finalized: logger.debug("终局幂等门控：match_id=%s 已清表完毕，结算页停留帧不再重复 mark/reset", match_key or "-",)
        if self.board_ledger:
            if is_full_match_end:
                if not already_finalized and hasattr(self.board_ledger, "reset_for_new_match"): self.board_ledger.reset_for_new_match()
            elif hasattr(self.board_ledger, "on_settlement_confirmed"): self.board_ledger.on_settlement_confirmed()
            else: self.board_ledger.start_new_round()
        if is_full_match_end and not already_finalized:
            eq_mgr = getattr(self, "equipment_mgr", None)
            if eq_mgr is not None and hasattr(eq_mgr, "reset_for_new_match"):
                try: eq_mgr.reset_for_new_match()
                except Exception as exc: logger.debug("整局结束重置 equipment_mgr 失败: %s", exc)
        return ActionResult(success = True, action_type = "settlement_confirmed", message = ("整局结算确认完成并已彻底清表" if is_full_match_end and not already_finalized else ("整局结算已清表（幂等跳过重复清表）" if already_finalized else "结算层点击确认完成")),)
__all__ = ["SettlementStateNode"]
