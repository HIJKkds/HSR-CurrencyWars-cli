# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/supply_node.py - 补给休整阶段节点 (StateID.SUPPLY)

核心特性：
1. 兼容 0~5 个 slot_shop 与 1~10 个 slot_item（含奇遇伙伴 0 角色纯装备补给）；
2. 复用 Layer ② `RefreshQuotaThenPickFlow` + `PickTopKAndConfirmFlow` 编排刷新与选卡确认；
3. 严格按当前补给节点键 (num_stage 优先，缺失回退 round_num) 限制每个补给节点最多刷新 1 次。
"""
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
from core.state_machine.subtasks import (
    click_target,
    extract_detection_ocr_text,
    find_confirm_target,
)

logger = logging.getLogger("StateNodes.Supply")


class SupplyStateNode(BaseStateNode):
    """状态 5A：补给休整阶段节点"""

    state_id = StateID.SUPPLY

    def __init__(
        self,
        policy_engine: Optional[CurrencyWarPolicyEngine] = None,
        board_ledger: Optional[BoardLedger] = None,
        equipment_mgr: Optional[EquipmentManager] = None,
        role_refresh_threshold: float = 110.0,
        item_score_weight: float = 1.0,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.policy_engine = policy_engine or CurrencyWarPolicyEngine()
        self.board_ledger = board_ledger or BoardLedger()
        self.equipment_mgr = equipment_mgr or EquipmentManager()
        self.role_refresh_threshold = float(role_refresh_threshold)
        self.item_score_weight = float(item_score_weight)
        self.has_refreshed: bool = False
        self._refreshed_stage_keys: Set[str] = set()

    def reset_for_new_match(self) -> None:
        """新对局彻底重置补给单次刷新锁。"""
        self.has_refreshed = False
        self._refreshed_stage_keys.clear()

    def _resolve_supply_stage_key(self, ctx: PerceptionContext) -> str:
        """提取当前补给节点的唯一标识键（优先 num_stage 的 'X-Y'，缺失时回退 round_num）。"""
        extra = getattr(ctx, "extra_info", None) or {}
        stage_code = extra.get("_cached_stage_code") or extra.get("stage_code") or ""
        if not stage_code:
            for d in getattr(ctx, "detections", []) or []:
                if d.get("class_name") == "num_stage":
                    raw_txt = extract_detection_ocr_text(d, ctx)
                    parsed = extract_stage_code(raw_txt)
                    if parsed:
                        stage_code = parsed
                        break
        if stage_code:
            return f"stage:{stage_code}"
        rnd = getattr(ctx, "round_num", None)
        if rnd is None and self.board_ledger is not None:
            rnd = getattr(self.board_ledger, "round_num", 1)
        return f"round:{rnd if rnd is not None else 1}"

    @staticmethod
    def _has_visible_item_slots(ctx: PerceptionContext) -> bool:
        """按裁切像素结构复核是否真的存在装备槽位（不依赖特征相似度）。"""
        dets = getattr(ctx, "detections", []) or []
        item_dets = [d for d in dets if d.get("class_name") == "slot_item"]
        if not item_dets:
            return False
        frame = getattr(ctx, "frame", None)
        if frame is None or getattr(frame, "size", 0) == 0:
            return False
        fh, fw = frame.shape[:2]
        try:
            from core.perception._recognizer.card_structural_priors import is_visually_empty_item_crop
        except Exception:
            return False
        for det in item_dets:
            box = det.get("box")
            if not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            try:
                x1 = max(0, min(fw, int(round(float(box[0])))))
                y1 = max(0, min(fh, int(round(float(box[1])))))
                x2 = max(0, min(fw, int(round(float(box[2])))))
                y2 = max(0, min(fh, int(round(float(box[3])))))
            except (TypeError, ValueError):
                continue
            if x2 - x1 < 16 or y2 - y1 < 16:
                continue
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            try:
                if not is_visually_empty_item_crop(crop):
                    return True
            except Exception:
                continue
        return False

    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        confirm_btn = find_confirm_target(ctx)
        f_units = self.board_ledger.field_slots if self.board_ledger else []
        b_units = self.board_ledger.bench_slots if self.board_ledger else []
        stage_key = self._resolve_supply_stage_key(ctx)
        already_refreshed = self.has_refreshed or (stage_key in self._refreshed_stage_keys)

        extra = getattr(ctx, "extra_info", None)
        injected_bag = False
        prev_bag = None
        if isinstance(extra, dict) and self.board_ledger is not None:
            unassigned = getattr(self.board_ledger, "unassigned_items", None)
            if unassigned:
                prev_bag = extra.get("_ledger_bag_items")
                extra["_ledger_bag_items"] = list(unassigned)
                injected_bag = True
        try:
            plan = self.policy_engine.plan_supply_decision(
                ctx=ctx,
                field_units=f_units,
                bench_units=b_units,
                has_refreshed=already_refreshed,
                equipment_mgr=self.equipment_mgr,
                role_refresh_threshold=self.role_refresh_threshold,
                item_score_weight=self.item_score_weight,
            )
        finally:
            if injected_bag and isinstance(extra, dict):
                if prev_bag is None:
                    extra.pop("_ledger_bag_items", None)
                else:
                    extra["_ledger_bag_items"] = prev_bag

        act_type = plan.get("action_type")
        if act_type in ("supply_refreshed", "supply_picked"):
            target = plan.get("target")
            cbtn = plan.get("confirm_btn") or confirm_btn
            dets_cur = getattr(ctx, "detections", []) or []
            if (
                act_type == "supply_picked"
                and cbtn is None
                and float(plan.get("total_score", 0.0) or 0.0) <= 0.0
                and not plan.get("role_name")
                and not plan.get("item_names")
                and not any(d.get("class_name") == "slot_shop" for d in dets_cur)
            ):
                return ActionResult(
                    success=False,
                    action_type="supply_idle",
                    message="未检出有效补给角色/装备且无确认按钮，拒绝盲点未知列以防误触",
                )

            def _on_refreshed(_btn: dict, _c: PerceptionContext) -> None:
                self.has_refreshed = True
                self._refreshed_stage_keys.add(stage_key)

            def _on_picked(_sel: Sequence[dict], _c: PerceptionContext, _exe: ActionExecutor) -> None:
                self.has_refreshed = False

            pick_flow = PickTopKAndConfirmFlow(
                scanner=lambda _c: [target] if (act_type == "supply_picked" and target is not None) else [],
                scorer=lambda _item, _c: 1.0,
                top_k=1,
                confirm_locator=lambda _c: cbtn,
                on_complete=_on_picked,
                dedup_same_button=True,
                idle_action_type="supply_idle",
                picked_action_type="supply_picked",
                failed_action_type="supply_click_failed",
            )
            flow = RefreshQuotaThenPickFlow(
                scanner=lambda _c: [target] if target is not None else [],
                scorer=lambda _item, _c: 1.0,
                quota_resolver=lambda _c: 1 if act_type == "supply_refreshed" else 0,
                refresh_locator=lambda _c, _cands: target if act_type == "supply_refreshed" else None,
                pick_flow=pick_flow,
                force_exhaust_quota=(act_type == "supply_refreshed"),
                on_refreshed=_on_refreshed,
                idle_action_type="supply_idle",
                refreshed_action_type="supply_refreshed",
                refresh_failed_action_type="supply_refresh_failed",
                picked_action_type="supply_picked",
            )
            res = flow.run_detailed(ctx, executor)
            if act_type == "supply_refreshed":
                if not res.refreshed:
                    return ActionResult(
                        success=False,
                        action_type="supply_refresh_failed",
                        message="补给刷新按钮无效或点击失败",
                    )
                return ActionResult(success=True, action_type="supply_refreshed", message=plan.get("reason", ""))

            if not res.success:
                return ActionResult(
                    success=False,
                    action_type="supply_click_failed",
                    message="未检测到有效补给卡片/确认按钮或坐标非法，跳过状态重置",
                )
            return ActionResult(success=True, action_type="supply_picked", message=plan.get("reason", ""))

        dets = getattr(ctx, "detections", []) or []
        has_shop = any(d.get("class_name") == "slot_shop" for d in dets)
        has_items = any(d.get("class_name") == "slot_item" and not d.get("is_empty", False) for d in dets)
        if not has_items:
            # 感知兜底：真装备可能因长宽比失配被特征检索判成 empty，
            # 此时直接用结构先验复核裁切像素，避免补给阶段空转确认退出。
            has_items = self._has_visible_item_slots(ctx)
        if not has_shop and has_items:
            try:
                from core.state_machine.nodes.armament_node import ArmamentBoxStateNode

                arm_delegate = ArmamentBoxStateNode(
                    equipment_mgr=self.equipment_mgr,
                    board_ledger=self.board_ledger,
                    policy_engine=self.policy_engine,
                )
                arm_res = arm_delegate.step(ctx, executor)
                if arm_res.success and arm_res.action_type not in ("armament_box_idle", ""):
                    self.has_refreshed = False
                    return arm_res
            except Exception as exc:
                logger.debug("纯装备补给委托 ArmamentBoxStateNode 失败: %s", exc)

        if confirm_btn:
            if not click_target(executor, confirm_btn, ctx=ctx):
                return ActionResult(
                    success=False,
                    action_type="supply_confirm_failed",
                    message="补给确认按钮无效或点击失败",
                )
            self.has_refreshed = False
            return ActionResult(success=True, action_type="supply_confirmed", message="补给直接确认")

        return ActionResult(success=True, action_type="supply_idle", message="等待补给")


__all__ = ["SupplyStateNode"]
