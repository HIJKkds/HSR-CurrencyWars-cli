import re
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import EquipmentManager
from core.season.repository import get_data_repository
from core.state_machine.context import PerceptionContext
from core.settings import GLOBAL_SETTINGS
from core.infra.action import ActionExecutor
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.subtasks import (click_target, find_confirm_target, get_ctx_resolution, is_btn_battle_in_action,)
from core.state_machine.nodes.modal_guard import try_dispatch_known_special_modal
from.shared_helpers import (_drag_safe, _reset_three_card_refresh_state, handle_low_similarity_modal_cards,)
def reset_match_pipeline(reason: str = "lobby_start", *, board_ledger: Optional[Any] = None, policy_engine: Optional[Any] = None, equipment_mgr: Optional[Any] = None, supply_node: Optional[Any] = None, refresh_tracker: Optional[Any] = None, synergy_engine: Optional[Any] = None, session_store: Optional[Any] = None, state_machine: Optional[Any] = None,) -> None:
    try:
        from core.state_machine.match_state import GLOBAL_MATCH_STATE
        GLOBAL_MATCH_STATE.reset_for_new_match(reason)
    except Exception: pass
    if state_machine is not None:
        board_ledger = board_ledger or getattr(state_machine, "board_ledger", None); policy_engine = policy_engine or getattr(state_machine, "policy_engine", None)
        equipment_mgr = equipment_mgr or getattr(state_machine, "equipment_mgr", None); synergy_engine = synergy_engine or getattr(state_machine, "synergy_engine", None)
        refresh_tracker = refresh_tracker or getattr(state_machine, "refresh_tracker", None); session_store = session_store or getattr(state_machine, "session_store", None)
        nodes_map = getattr(state_machine, "nodes", None) or {}; supply_node = supply_node or nodes_map.get(StateID.SUPPLY)
        shop_node = nodes_map.get(StateID.SHOP_DECISION)
        if shop_node is not None:
            try:
                shop_node._last_shop_round = - 1
                if hasattr(shop_node, "_shop_slot_fail_counts"): shop_node._shop_slot_fail_counts.clear()
                shop_node._last_shop_click_key = None; shop_node._last_shop_click_ts = 0.0
                shop_node._shop_close_wait_count = 0
            except Exception: pass
        tea_break_node = nodes_map.get(StateID.TEA_BREAK)
        if tea_break_node is not None and hasattr(tea_break_node, "reset_runtime_state"):
            try: tea_break_node.reset_runtime_state()
            except Exception: pass
        protagonist_node = nodes_map.get(StateID.PROTAGONIST_SELECT)
        if protagonist_node is not None and hasattr(protagonist_node, "reset_runtime_state"):
            try: protagonist_node.reset_runtime_state()
            except Exception: pass
        lobby_node = nodes_map.get(StateID.LOBBY)
        if lobby_node is not None and hasattr(lobby_node, "_lobby_reset_done"):
            lobby_node._lobby_reset_done = False
            if hasattr(lobby_node, "_last_reset_match_id"): lobby_node._last_reset_match_id = None
        boss_node = nodes_map.get(StateID.BOSS_PREVIEW)
        if boss_node is not None and hasattr(boss_node, "_entry_reset_done"):
            boss_node._entry_reset_done = False
            if hasattr(boss_node, "_last_reset_match_id"): boss_node._last_reset_match_id = None
        if hasattr(state_machine, "reset_history"):
            try: state_machine.reset_history()
            except Exception: pass
    if board_ledger is not None:
        try:
            if hasattr(board_ledger, "reset_for_new_match"): board_ledger.reset_for_new_match()
            else:
                if hasattr(board_ledger, "clear"): board_ledger.clear()
                board_ledger.round_num = 1
                if hasattr(board_ledger, "blocked_deploy_roles"): board_ledger.blocked_deploy_roles.clear()
                if hasattr(board_ledger, "empowered_synergy_roles"): board_ledger.empowered_synergy_roles.clear()
        except Exception: pass
    if policy_engine is not None:
        try:
            if hasattr(policy_engine, "reset_for_new_match"): policy_engine.reset_for_new_match()
            else:
                policy_engine.main_bond = ""; policy_engine.secondary_bonds = []
                if hasattr(policy_engine, "_empowered_synergy_roles") and isinstance(policy_engine._empowered_synergy_roles, dict): policy_engine._empowered_synergy_roles.clear()
                if hasattr(policy_engine, "_active_synergies") and isinstance(policy_engine._active_synergies, dict): policy_engine._active_synergies.clear()
        except Exception: pass
    if synergy_engine is not None and hasattr(synergy_engine, "set_empowered_synergy_roles"):
        try: synergy_engine.set_empowered_synergy_roles({})
        except Exception: pass
    if equipment_mgr is not None:
        try:
            if hasattr(equipment_mgr, "reset_for_new_match"): equipment_mgr.reset_for_new_match()
            elif hasattr(equipment_mgr, "_tracker") and hasattr(equipment_mgr._tracker, "reset_for_new_match"): equipment_mgr._tracker.reset_for_new_match()
        except Exception: pass
    if supply_node is not None and hasattr(supply_node, "reset_for_new_match"):
        try: supply_node.reset_for_new_match()
        except Exception: pass
    if refresh_tracker is not None:
        try:
            if hasattr(refresh_tracker, "reset"): refresh_tracker.reset()
            else: _reset_three_card_refresh_state(refresh_tracker)
        except Exception: pass
    else: _reset_three_card_refresh_state(None)
    if session_store is not None:
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE
            if hasattr(session_store, "start_new_match"):
                try: session_store.start_new_match(match_id = GLOBAL_MATCH_STATE.match_id)
                except TypeError: session_store.start_new_match()
            if hasattr(session_store, "sync_from_match_state"): session_store.sync_from_match_state(GLOBAL_MATCH_STATE)
        except Exception: pass
class CombatStateNode(BaseStateNode):
    state_id = StateID.COMBAT
    def __init__(self, policy_engine: Optional[CurrencyWarPolicyEngine] = None, board_ledger: Optional[BoardLedger] = None, equipment_mgr: Optional[EquipmentManager] = None, refresh_tracker: Optional[Any] = None, * args: Any, ** kwargs: Any,) -> None:
        super().__init__(* args, ** kwargs); self.policy_engine = policy_engine or CurrencyWarPolicyEngine()
        self.board_ledger = board_ledger or BoardLedger(); self.equipment_mgr = equipment_mgr or EquipmentManager(policy_engine = self.policy_engine)
        self.refresh_tracker = refresh_tracker; self._last_modal_click_key: Optional[Tuple[int, int]] = None
        self._last_modal_click_ts: float = 0.0; self._last_auto_v_ts: float = 0.0
    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        _reset_three_card_refresh_state(self); dets = getattr(ctx, "detections", []) or []
        # 自动战斗按 V 已统一收拢到 RunnerGuardMonitor.combat_in_progress_guard（带火花 9.0s 多段战技防抖），此处不再重复无防抖抢跑
        if self.board_ledger:
            self.board_ledger.sync_from_perception(ctx)
            if self.equipment_mgr and hasattr(self.equipment_mgr, "reconcile_visual_slots"): all_visual_slots = list(getattr(self.board_ledger, "field_slots", ()) or ()) + list(getattr(self.board_ledger, "bench_slots", ()) or ()); self.equipment_mgr.reconcile_visual_slots(all_visual_slots, policy = self.policy_engine)
        cap_w, cap_h = get_ctx_resolution(ctx); dets = getattr(ctx, "detections", []) or []
        if any(isinstance(d, dict) and d.get("class_name") in ("slot_special_shop", "slot_shop") for d in dets):
            known_modal_res = try_dispatch_known_special_modal(self, ctx, executor)
            if known_modal_res is not None: return known_modal_res
        modal_res = handle_low_similarity_modal_cards(self, ctx, executor, is_shop_mode = False)
        if modal_res is not None: return modal_res
        if self.policy_engine and self.board_ledger:
            bidding = self.policy_engine.evaluate_combat_action_bidding(self.board_ledger, ctx, self.equipment_mgr); act_type = bidding.get("action_type")
            reason = bidding.get("reason") or bidding.get("message", "")
            if act_type == "mineral_pickup":
                targets = [t for t in (bidding.get("targets") or []) if t]
                if not targets and bidding.get("target"):
                    targets = [bidding.get("target")]
                if not targets:
                    return ActionResult(success = False, action_type = "mineral_click_failed", message = "mineral_pickup target invalid",)
                picked_cnt = 0
                for idx_m, target in enumerate(targets[:12]):
                    if hasattr(executor, "guard_kill_switch"):
                        executor.guard_kill_switch()
                    if click_target(executor, target, ctx = ctx):
                        picked_cnt += 1
                        if idx_m + 1 < len(targets):
                            time.sleep(0.11)
                if picked_cnt <= 0:
                    return ActionResult(success = False, action_type = "mineral_click_failed", message = "mineral_pickup click failed",)
                self.board_ledger.needs_recheck_before_battle = True
                msg_pick = f"batch mineral_picked x{picked_cnt}" if picked_cnt > 1 else (reason or "mineral_picked")
                return ActionResult(success = True, action_type = "mineral_picked", message = msg_pick)
            elif act_type in ("field_low_score_sell", "bench_cleanup_sell", "role_replacement_sell"):
                from_pt = bidding.get("from_pos", (0, 0)); to_pt = bidding.get("to_pos", (0, 0))
                if _drag_safe(executor, from_pt, to_pt, cap_w, cap_h): self.board_ledger.record_shop_sell(bidding.get("role_name", ""), from_pt, refund = GLOBAL_SETTINGS.economy.shop_sell_refund,); self.board_ledger.needs_recheck_before_battle = True
                else: return ActionResult(success = False, action_type = "drag_failed", message = "拖拽坐标非法，跳过记账",)
                return ActionResult(success = True, action_type = act_type, message = reason)
            elif act_type == "shop_open":
                target = bidding.get("target")
                if target:
                    if not click_target(executor, target, ctx = ctx): return ActionResult(success = False, action_type = "shop_open_failed", message = "金币按钮坐标无效或点击失败，跳过记录开店状态",)
                    cur_stage = ""
                    try:
                        extra_c = getattr(ctx, "extra_info", None) or {}; cur_stage = str(extra_c.get("stage_code") or extra_c.get("stage") or "").strip()
                        if not cur_stage:
                            from core.state_machine.match_state import GLOBAL_MATCH_STATE
                            cur_stage = str(getattr(GLOBAL_MATCH_STATE, "stage", "") or "").strip()
                    except Exception: cur_stage = ""
                    if hasattr(self.board_ledger, "record_shop_open_click"): self.board_ledger.record_shop_open_click()
                    has_frame = (getattr(ctx, "frame", None) is not None and getattr(ctx.frame, "size", 0) > 0 and bool(np.any(ctx.frame)))
                    if has_frame:
                        self.board_ledger.shop_open_attempts += 1
                        if self.board_ledger.shop_open_attempts >= 2:
                            if hasattr(self.board_ledger, "mark_shop_visited"): self.board_ledger.mark_shop_visited(cur_stage)
                            else: self.board_ledger.round_shop_opened = True
                    else:
                        if hasattr(self.board_ledger, "mark_shop_visited"): self.board_ledger.mark_shop_visited(cur_stage)
                        else: self.board_ledger.round_shop_opened = True
                    if bidding.get("is_underpop_reopen"): self.board_ledger.underpop_shop_reopens = int(getattr(self.board_ledger, "underpop_shop_reopens", 0) or 0) + 1
                    if bidding.get("is_model_reopen"): self.board_ledger.model_shop_reopens = int(getattr(self.board_ledger, "model_shop_reopens", 0) or 0) + 1
                    self.board_ledger.needs_recheck_before_battle = True; return ActionResult(success = True, action_type = "shop_open", message = reason)
            elif act_type == "open_train_shop":
                target = bidding.get("target")
                if not target or not click_target(executor, target, ctx = ctx): return ActionResult(success = False, action_type = "train_shop_open_failed", message = "列车商店入口坐标无效或点击失败，跳过记录开店状态",)
                try:
                    from core.state_machine.nodes.modals.train_shop import (mark_train_shop_open_attempt, read_trailblaze_power,)
                    cur_power = read_trailblaze_power(ctx, fallback_global = True); mark_train_shop_open_attempt(self.board_ledger, int(getattr(self.board_ledger, "round_num", 1) or 1), cur_power,)
                except Exception: pass
                self.board_ledger.needs_recheck_before_battle = True; return ActionResult(success = True, action_type = "train_shop_opened", message = reason or "主动点击开拓力徽章打开列车商店",)
            elif act_type == "unit_deployment":
                from_pt = bidding.get("from_pos", (0, 0)); to_pt = bidding.get("to_pos", (0, 0))
                if _drag_safe(executor, from_pt, to_pt, cap_w, cap_h): self.board_ledger.record_deploy(bidding.get("role_name", ""), from_pt, to_pt, is_replacement = False); self.board_ledger.needs_recheck_before_battle = True
                else: return ActionResult(success = False, action_type = "drag_failed", message = "拖拽坐标非法，跳过记账",)
                return ActionResult(success = True, action_type = "deploy_drag", message = reason)
            elif act_type in ("unit_replacement", "unit_row_swap", "unit_row_adjust"):
                from_pt = bidding.get("from_pos", (0, 0)); to_pt = bidding.get("to_pos", (0, 0))
                if not _drag_safe(executor, from_pt, to_pt, cap_w, cap_h): return ActionResult(success = False, action_type = "drag_failed", message = "拖拽坐标非法，跳过记账",)
                if act_type in ("unit_row_swap", "unit_row_adjust"): self.board_ledger.record_field_swap(from_pt, to_pt, role_name = bidding.get("role_name", ""))
                else: self.board_ledger.record_deploy(bidding.get("role_name", ""), from_pt, to_pt, is_replacement = True)
                self.board_ledger.needs_recheck_before_battle = True; return ActionResult(success = True, action_type = act_type, message = reason)
            elif act_type == "click_item":
                target = bidding.get("target") or bidding.get("act", {}).get("target")
                if not target:
                    center = bidding.get("center") or bidding.get("from_pos")
                    if center and center != (0, 0): d = GLOBAL_SETTINGS.equipment.click_box_half_size; target = {"center": center, "box": bidding.get("box", [center[0] - d, center[1] - d, center[0] + d, center[1] + d]),}
                if not target or not click_target(executor, target, ctx = ctx): return ActionResult(success = False, action_type = "click_item_failed", message = "特殊物品坐标无效或点击失败",)
                self.board_ledger.needs_recheck_before_battle = True; return ActionResult(success = True, action_type = "click_item", message = reason or "点击使用特殊物品")
            elif act_type == "equip_item":
                act_info = bidding.get("act") or bidding; from_pt = act_info.get("from_pos") or act_info.get("drag_from") or bidding.get("from_pos")
                to_pt = act_info.get("to_pos") or act_info.get("drag_to") or bidding.get("to_pos")
                if not _drag_safe(executor, from_pt, to_pt, cap_w, cap_h): return ActionResult(success = False, action_type = "drag_failed", message = "装备拖拽坐标非法，跳过记账",)
                if (str(act_info.get("reforge_action_type") or bidding.get("reforge_action_type") or "") == "use_wrench_detach" and getattr(self, "equipment_mgr", None) is not None and hasattr(self.equipment_mgr, "clear_role_equipment_memory")): detached_role = str(act_info.get("target_role") or bidding.get("target_role") or "").strip(); self.equipment_mgr.clear_role_equipment_memory(detached_role, center = to_pt, policy = getattr(self, "policy_engine", None),)
                self.board_ledger.needs_recheck_before_battle = True; return ActionResult(success = True, action_type = "equip_item", message = reason)
            elif act_type == "combat_started":
                if getattr(self.board_ledger, "needs_recheck_before_battle", False): self.board_ledger.needs_recheck_before_battle = False; return ActionResult(success = True, action_type = "combat_recheck_wait", message = "高优先级整备操作刚完成，复核全盘无待办高优动作后再点击出战",)
                target = bidding.get("target") or find_confirm_target(ctx)
                if target and is_btn_battle_in_action(target, ctx): return ActionResult(success = True, action_type = "combat_in_progress", message = "检测到【敌方行动中/我方行动中】状态，保持等待，跳过点击出战",)
                btn_ocr_txt = ""
                if target:
                    try:
                        from core.state_machine.subtasks import extract_detection_ocr_text
                        btn_ocr_txt = "".join(str(extract_detection_ocr_text(target, ctx) or "").split())
                    except Exception: btn_ocr_txt = ""
                if not target or not click_target(executor, target, ctx = ctx): return ActionResult(success = False, action_type = "combat_click_failed", message = "未检测到出战确认按钮或点击失败，暂不推进回合",)
                combat_kw = get_data_repository().get_ui_keywords("combat"); protag_kws = combat_kw.get("protagonist_entry_keywords") or ("主角选择", "选择主角")
                if any(kw and kw in btn_ocr_txt for kw in protag_kws): return ActionResult(success = True, next_state = StateID.PROTAGONIST_SELECT, action_type = "enter_protagonist_select", message = "检测到【主角选择】入口按钮，点击进入主角光环选择（保持当前回合不推进）",)
                cur_stage_battle = ""
                try:
                    from core.state_machine.match_state import GLOBAL_MATCH_STATE
                    GLOBAL_MATCH_STATE.update_from_perception(ctx); cur_stage_battle = str(getattr(GLOBAL_MATCH_STATE, "stage", "") or "").strip()
                except Exception: cur_stage_battle = ""
                if hasattr(self.board_ledger, "record_combat_started"): self.board_ledger.record_combat_started(cur_stage_battle)
                if hasattr(self.board_ledger, "advance_round_on_combat"): self.board_ledger.advance_round_on_combat()
                else: self.board_ledger.start_new_round()
                try:
                    from core.state_machine.match_state import GLOBAL_MATCH_STATE
                    if GLOBAL_MATCH_STATE.stage == "3-7": GLOBAL_MATCH_STATE.mark_match_ended("stage_3_7_final_battle")
                except Exception: pass
                return ActionResult(success = True, action_type = "combat_started", message = reason or "整备就绪，点击出战")
            elif act_type == "combat_in_progress": return ActionResult(success = True, action_type = "combat_in_progress", message = reason or "检测到【敌方行动中/我方行动中】状态，保持等待，跳过点击出战",)
        return ActionResult(success = True, action_type = "combat_idle", message = "整备就绪，等待对局流转")
class LobbyStateNode(BaseStateNode):
    state_id = StateID.LOBBY
    def __init__(self, policy_engine: Optional[CurrencyWarPolicyEngine] = None, board_ledger: Optional[BoardLedger] = None, equipment_mgr: Optional[EquipmentManager] = None, refresh_tracker: Optional[Any] = None, supply_node: Optional[Any] = None, state_machine: Optional[Any] = None, session_store: Optional[Any] = None, * args: Any, ** kwargs: Any,) -> None:
        super().__init__(* args, ** kwargs); self.policy_engine = policy_engine or CurrencyWarPolicyEngine()
        self.board_ledger = board_ledger or BoardLedger(); self.equipment_mgr = equipment_mgr or EquipmentManager(policy_engine = self.policy_engine)
        self.refresh_tracker = refresh_tracker; self.supply_node = supply_node
        self.state_machine = state_machine; self.session_store = session_store
        self._lobby_reset_done: bool = False; self._last_reset_match_id: Optional[str] = None
    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        dets = getattr(ctx, "detections", []) or []; extra = getattr(ctx, "extra_info", None) or {}
        repo = get_data_repository(); lobby_kw = repo.get_ui_keywords("lobby")
        start_kws = lobby_kw.get("start_game_keywords") or ("开始货币战争", "开始博弈", "进入货币战争", "标准博弈", "超频博弈", "开始游戏", "开启对局", "进入对局",); combat_kw = repo.get_ui_keywords("combat")
        settle_kw = repo.get_ui_keywords("settlement"); exclude_kws = (tuple(settle_kw.get("advance_keywords") or ()) + tuple(combat_kw.get("battle_start_keywords") or ("出战", "战斗")) + tuple(combat_kw.get("battle_in_action_keywords") or ("敌方行动中", "我方行动中", "行动中")) + ("确认选择",))
        battle_btns = [d for d in dets if d.get("class_name") == "btn_battle"]; matched_btn: Optional[Dict[str, Any]] = None
        try: from core.state_machine.subtasks import extract_detection_ocr_text
        except Exception: extract_detection_ocr_text = None
        for btn in battle_btns:
            btn_txt = ""
            if extract_detection_ocr_text is not None:
                try: raw_bt = str(extract_detection_ocr_text(btn, ctx) or ""); btn_txt = re.sub(r"[\s「」『』“”\"'《》【】\[\]()（）:：·•・,，。!！\?？]+", "", raw_bt)
                except Exception: btn_txt = ""
            if btn_txt and any(ex in btn_txt for ex in exclude_kws if ex): continue
            if btn_txt and any(k in btn_txt for k in start_kws if k): matched_btn = btn; break
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE
            cur_match_id = getattr(GLOBAL_MATCH_STATE, "match_id", None)
            if getattr(GLOBAL_MATCH_STATE, "is_match_ended", False) or (self._last_reset_match_id is not None and cur_match_id != self._last_reset_match_id):
                self._lobby_reset_done = False
        except Exception: pass
        is_lobby_start = bool(matched_btn is not None or extra.get("is_lobby_screen") or extra.get("is_match_start_screen"))
        if is_lobby_start:
            if not self._lobby_reset_done:
                reset_match_pipeline("lobby_start", board_ledger = self.board_ledger, policy_engine = self.policy_engine, equipment_mgr = self.equipment_mgr, supply_node = self.supply_node, refresh_tracker = self.refresh_tracker, session_store = self.session_store, state_machine = self.state_machine,)
                self._lobby_reset_done = True
                try:
                    from core.state_machine.match_state import GLOBAL_MATCH_STATE
                    self._last_reset_match_id = getattr(GLOBAL_MATCH_STATE, "match_id", None)
                except Exception: self._last_reset_match_id = None
            target_btn = matched_btn or (battle_btns[0] if battle_btns else None)
            if target_btn is not None and not click_target(executor, target_btn, ctx = ctx): return ActionResult(success = False, action_type = "lobby_click_failed", message = "大厅开始按钮坐标无效或点击失败",)
            return ActionResult(success = True, action_type = "lobby_ready", message = "大厅就绪：已全链路清表开启新对局并点击开始入口",)
        self._lobby_reset_done = False; self._last_reset_match_id = None; return ActionResult(success = True, action_type = "lobby_idle", message = "非大厅开局界面，等待状态切换")
__all__ = ["reset_match_pipeline", "CombatStateNode", "LobbyStateNode",]
