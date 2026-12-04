from __future__ import annotations
import logging
from typing import Any, Optional, Sequence, Set
from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import EquipmentManager
from core.infra.action import ActionExecutor
from core.season.fuzzy_matcher import extract_stage_code
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.flows import PickTopKAndConfirmFlow, RefreshQuotaThenPickFlow
from core.state_machine.subtasks import (click_target, extract_detection_ocr_text, find_confirm_target,)
logger = logging.getLogger("StateNodes.Supply")
def _crop_det(frame: Any, det: dict, fw: int, fh: int) -> Any:
    box = det.get("box")
    if not isinstance(box, (list, tuple)) or len(box) < 4: return None
    try:
        x1 = max(0, min(fw, int(round(float(box[0]))))); y1 = max(0, min(fh, int(round(float(box[1])))))
        x2 = max(0, min(fw, int(round(float(box[2]))))); y2 = max(0, min(fh, int(round(float(box[3])))))
    except (TypeError, ValueError): return None
    if x2 - x1 < 16 or y2 - y1 < 16: return None
    crop = frame[y1: y2, x1: x2]; return crop if crop.size else None
def _plan_with_live_bag(node: Any, ctx: PerceptionContext, already_refreshed: bool) -> dict:
    extra = getattr(ctx, "extra_info", None); injected_bag = False
    prev_bag = None
    if isinstance(extra, dict) and node.board_ledger is not None:
        unassigned = getattr(node.board_ledger, "unassigned_items", None)
        if unassigned:
            prev_bag = extra.get("_ledger_bag_items"); extra["_ledger_bag_items"] = list(unassigned)
            injected_bag = True
    try: return node.policy_engine.plan_supply_decision(ctx = ctx, field_units = node.board_ledger.field_slots if node.board_ledger else [], bench_units = node.board_ledger.bench_slots if node.board_ledger else [], has_refreshed = already_refreshed, equipment_mgr = node.equipment_mgr, role_refresh_threshold = node.role_refresh_threshold, item_score_weight = node.item_score_weight,)
    finally:
        if injected_bag and isinstance(extra, dict):
            if prev_bag is None: extra.pop("_ledger_bag_items", None)
            else: extra["_ledger_bag_items"] = prev_bag
def _run_supply_flow(node: Any, ctx: PerceptionContext, executor: ActionExecutor, plan: dict, act_type: str, confirm_btn: Optional[dict], stage_key: str,) -> ActionResult:
    target = plan.get("target"); cbtn = plan.get("confirm_btn") or confirm_btn
    dets_cur = getattr(ctx, "detections", []) or []
    if (act_type == "supply_picked" and cbtn is None and float(plan.get("total_score", 0.0) or 0.0) <= 0.0 and not plan.get("role_name") and not plan.get("item_names") and not any(d.get("class_name") == "slot_shop" for d in dets_cur)): return ActionResult(success = False, action_type = "supply_idle", message = "未检出有效补给角色/装备且无确认按钮，拒绝盲点未知列以防误触",)
    def _on_refreshed(_btn: dict, _c: PerceptionContext) -> None: node.has_refreshed = True; node._refreshed_stage_keys.add(stage_key)
    def _on_picked(_sel: Sequence[dict], _c: PerceptionContext, _exe: ActionExecutor) -> None: node.has_refreshed = False
    pick_flow = PickTopKAndConfirmFlow(scanner = lambda _c: [target] if (act_type == "supply_picked" and target is not None) else [], scorer = lambda _item, _c: 1.0, top_k = 1, confirm_locator = lambda _c: cbtn, on_complete = _on_picked, dedup_same_button = True, idle_action_type = "supply_idle", picked_action_type = "supply_picked", failed_action_type = "supply_click_failed",); flow = RefreshQuotaThenPickFlow(scanner = lambda _c: [target] if target is not None else [], scorer = lambda _item, _c: 1.0, quota_resolver = lambda _c: 1 if act_type == "supply_refreshed" else 0, refresh_locator = lambda _c, _cands: target if act_type == "supply_refreshed" else None, pick_flow = pick_flow, force_exhaust_quota = (act_type == "supply_refreshed"), on_refreshed = _on_refreshed, idle_action_type = "supply_idle", refreshed_action_type = "supply_refreshed", refresh_failed_action_type = "supply_refresh_failed", picked_action_type = "supply_picked",)
    res = flow.run_detailed(ctx, executor)
    if act_type == "supply_refreshed":
        if not res.refreshed: return ActionResult(success = False, action_type = "supply_refresh_failed", message = "补给刷新按钮无效或点击失败",)
        return ActionResult(success = True, action_type = "supply_refreshed", message = plan.get("reason", ""))
    if not res.success: return ActionResult(success = False, action_type = "supply_click_failed", message = "未检测到有效补给卡片/确认按钮或坐标非法，跳过状态重置",)
    return ActionResult(success = True, action_type = "supply_picked", message = plan.get("reason", ""))
class SupplyStateNode(BaseStateNode):
    state_id = StateID.SUPPLY
    def __init__(self, policy_engine: Optional[CurrencyWarPolicyEngine] = None, board_ledger: Optional[BoardLedger] = None, equipment_mgr: Optional[EquipmentManager] = None, role_refresh_threshold: float = 110.0, item_score_weight: float = 1.0, * args: Any, ** kwargs: Any,) -> None:
        super().__init__(* args, ** kwargs); self.policy_engine = policy_engine or CurrencyWarPolicyEngine()
        self.board_ledger = board_ledger or BoardLedger(); self.equipment_mgr = equipment_mgr or EquipmentManager()
        self.role_refresh_threshold = float(role_refresh_threshold); self.item_score_weight = float(item_score_weight)
        self.has_refreshed: bool = False; self._refreshed_stage_keys: Set[str] = set()
        self._armament_delegate: Optional[Any] = None
    def reset_for_new_match(self) -> None: self.has_refreshed = False; self._refreshed_stage_keys.clear()
    def _get_armament_delegate(self) -> Any:
        delegate = self._armament_delegate
        if delegate is None:
            from core.state_machine.nodes.armament_node import ArmamentBoxStateNode
            delegate = ArmamentBoxStateNode(equipment_mgr = self.equipment_mgr, board_ledger = self.board_ledger, policy_engine = self.policy_engine,); self._armament_delegate = delegate
        return delegate
    def _resolve_supply_stage_key(self, ctx: PerceptionContext) -> str:
        extra = getattr(ctx, "extra_info", None) or {}; stage_code = extra.get("_cached_stage_code") or extra.get("stage_code") or ""
        if not stage_code:
            for d in getattr(ctx, "detections", []) or []:
                if d.get("class_name") == "num_stage":
                    parsed = extract_stage_code(extract_detection_ocr_text(d, ctx))
                    if parsed: stage_code = parsed; break
        if stage_code: return f"stage:{stage_code}"
        rnd = getattr(ctx, "round_num", None)
        if rnd is None and self.board_ledger is not None: rnd = getattr(self.board_ledger, "round_num", 1)
        return f"round:{rnd if rnd is not None else 1}"
    @staticmethod
    def _has_visible_item_slots(ctx: PerceptionContext) -> bool:
        dets = getattr(ctx, "detections", []) or []; item_dets = [d for d in dets if d.get("class_name") == "slot_item"]
        if not item_dets: return False
        frame = getattr(ctx, "frame", None)
        if frame is None or getattr(frame, "size", 0) == 0: return False
        fh, fw = frame.shape[: 2]
        try: from core.perception._recognizer.card_structural_priors import is_visually_empty_item_crop
        except Exception: return False
        for det in item_dets:
            crop = _crop_det(frame, det, fw, fh)
            if crop is None: continue
            try:
                if not is_visually_empty_item_crop(crop): return True
            except Exception: continue
        return False
    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        confirm_btn = find_confirm_target(ctx); stage_key = self._resolve_supply_stage_key(ctx)
        already_refreshed = self.has_refreshed or (stage_key in self._refreshed_stage_keys); plan = _plan_with_live_bag(self, ctx, already_refreshed)
        act_type = plan.get("action_type")
        if act_type in ("supply_refreshed", "supply_picked"): return _run_supply_flow(self, ctx, executor, plan, act_type, confirm_btn, stage_key)
        dets = getattr(ctx, "detections", []) or []; has_shop = any(d.get("class_name") == "slot_shop" for d in dets)
        has_items = any(d.get("class_name") == "slot_item" and not d.get("is_empty", False) for d in dets)
        if not has_items: has_items = self._has_visible_item_slots(ctx)
        if not has_shop and has_items:
            try: arm_res = self._get_armament_delegate().step(ctx, executor)
            except Exception as exc: logger.warning("ArmamentBoxStateNode delegation failed: %s", exc); return ActionResult(success = False, action_type = "supply_armament_delegate_failed", message = f"Armament box delegation failed: {exc}",)
            if not arm_res.success: return arm_res
            if arm_res.action_type not in ("armament_box_idle", ""): self.has_refreshed = False; return arm_res
        if confirm_btn:
            if not click_target(executor, confirm_btn, ctx = ctx): return ActionResult(success = False, action_type = "supply_confirm_failed", message = "补给确认按钮无效或点击失败",)
            self.has_refreshed = False; return ActionResult(success = True, action_type = "supply_confirmed", message = "补给直接确认")
        return ActionResult(success = True, action_type = "supply_idle", message = "等待补给")
__all__ = ["SupplyStateNode"]
