# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/modals/equipment_choice.py - 装备箱/特权赋予卡/好运令牌多选弹窗插件
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.infra.action import ActionExecutor
from core.state_machine.base import ActionResult
from core.state_machine.context import PerceptionContext
from core.state_machine.flows import PickTopKAndConfirmFlow
from core.state_machine.nodes.modals.base import (
    SpecialModalContext,
    det_center,
    extract_equipment_from_ocr,
    score_equipment_option,
)


class EquipmentChoiceHandler:
    """装备多选插件：通过 PickTopKAndConfirmFlow(top_k=1) 选综合权重最高装备并确认。"""

    name = "equipment_choice"
    priority = 80

    def match(self, modal_ctx: SpecialModalContext) -> Optional[List[Dict[str, Any]]]:
        eq_overrides = dict((modal_ctx.special_cfg.get("equipment_overrides") or {}).get("by_title") or {})
        ov_eq_weights = modal_ctx.special_prefs.get("equipment_weights")
        if isinstance(ov_eq_weights, dict):
            for k, v in ov_eq_weights.items():
                ek = str(k or "").strip()
                if ek:
                    eq_overrides[ek] = v

        eq_matched: List[Dict[str, Any]] = []
        for card, txt in modal_ctx.cards_with_ocr:
            eq_name = extract_equipment_from_ocr(
                txt, eq_overrides, equipment_mgr=modal_ctx.equipment_mgr
            )
            if eq_name:
                eq_matched.append({
                    "card": card,
                    "name": eq_name,
                    "score": score_equipment_option(
                        eq_name,
                        eq_overrides,
                        policy_engine=modal_ctx.policy_engine,
                        board_ledger=modal_ctx.board_ledger,
                        equipment_mgr=modal_ctx.equipment_mgr,
                    ),
                    "x": det_center(card)[0],
                })
        return eq_matched if len(eq_matched) >= 2 else None

    def execute(
        self,
        modal_ctx: SpecialModalContext,
        matched: List[Dict[str, Any]],
        executor: ActionExecutor,
    ) -> ActionResult:
        ctx = modal_ctx.ctx
        meta_by_id = {id(entry["card"]): entry for entry in matched}

        flow = PickTopKAndConfirmFlow(
            scanner=lambda _c: [entry["card"] for entry in matched],
            scorer=lambda card, _c: float((meta_by_id.get(id(card)) or {}).get("score", 0.0)),
            top_k=1,
            confirm_locator=lambda _c: modal_ctx.modal_confirm_btn,
            click_delay_s=0.15,
            dedup_same_button=False,
            picked_action_type="special_equip_picked",
            failed_action_type="special_equip_click_failed",
        )
        res = flow.run_detailed(ctx, executor)
        if not res.success or not res.selected_candidates:
            ranked = sorted(matched, key=lambda x: (x["score"], -x["x"]), reverse=True)
            best_eq = ranked[0] if ranked else {"name": "装备"}
            return ActionResult(
                success=False,
                action_type="special_equip_click_failed",
                message=f"装备选择点击【{best_eq['name']}】失败",
            )

        best_eq = meta_by_id.get(id(res.selected_candidates[0])) or matched[0]
        return ActionResult(
            success=True,
            action_type="special_equip_picked",
            message=f"特殊多选装备分支已选定【{best_eq['name']}】(权重={best_eq['score']:.1f})",
        )


__all__ = ["EquipmentChoiceHandler"]
