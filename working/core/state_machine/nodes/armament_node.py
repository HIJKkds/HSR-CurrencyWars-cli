# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/armament_node.py - 战备箱/装备自选节点 (StateID.ARMAMENT_BOX)
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import EquipmentManager, is_functional_item
from core.infra.action import ActionExecutor
from core.season.manager import get_season_manager
from core.settings import GLOBAL_SETTINGS
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.subtasks import _click_card_and_confirm, click_target, find_confirm_button_by_ocr

logger = logging.getLogger("StateNodes.Armament")


class ArmamentBoxStateNode(BaseStateNode):
    """状态 5B：战备箱/装备自选节点"""

    state_id = StateID.ARMAMENT_BOX

    def __init__(
        self,
        equipment_mgr: Optional[EquipmentManager] = None,
        board_ledger: Optional[BoardLedger] = None,
        policy_engine: Optional[CurrencyWarPolicyEngine] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.equipment_mgr = equipment_mgr or EquipmentManager()
        self.board_ledger = board_ledger or BoardLedger()
        self.policy_engine = policy_engine or CurrencyWarPolicyEngine()

    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        dets = getattr(ctx, "detections", []) or []
        items = [d for d in dets if d.get("class_name") in ("slot_item", "slot_shop") and not d.get("is_empty", False)]
        confirm_btn = find_confirm_button_by_ocr(ctx)

        if not items:
            if confirm_btn:
                if not click_target(executor, confirm_btn, ctx=ctx):
                    return ActionResult(
                        success=False,
                        action_type="armament_box_click_failed",
                        message="战备箱确认按钮坐标无效或点击失败",
                    )
                return ActionResult(success=True, action_type="armament_box_confirmed", message="直接确认战备箱")
            return ActionResult(success=True, action_type="armament_box_idle", message="等待战备箱选项")

        season_mgr = get_season_manager()
        resolve_eq = (
            self.equipment_mgr.resolve_equipment_name
            if (self.equipment_mgr and hasattr(self.equipment_mgr, "resolve_equipment_name"))
            else (lambda x: str(x or "").strip())
        )
        backpack_items = [
            resolve_eq(it.item_name) or it.item_name
            for it in (self.board_ledger.unassigned_items if self.board_ledger else [])
            if getattr(it, "item_name", "")
        ]

        # 提取场上主力角色及其 Top 6 最优进阶装备心愿表
        field_optimal_advs: list[tuple[str, list[str]]] = []
        if self.board_ledger and self.equipment_mgr:
            occupied_fields = [
                f for f in getattr(self.board_ledger, "field_slots", [])
                if getattr(f, "is_occupied", False) and getattr(f, "role_name", "") and not getattr(f, "is_placeholder", False)
            ]
            if self.policy_engine and hasattr(self.policy_engine, "calculate_role_score"):
                occupied_fields.sort(
                    key=lambda f: float(self.policy_engine.calculate_role_score(f.role_name)),
                    reverse=True,
                )
            for f in occupied_fields:
                opts = self.equipment_mgr.get_character_optimal_equipments(f.role_name)
                if opts:
                    field_optimal_advs.append((f.role_name, opts))

        main_bond = getattr(self.policy_engine, "main_bond", "") if self.policy_engine else ""
        active_support_bonds = (
            set(self.policy_engine.get_active_support_bonds())
            if (self.policy_engine and hasattr(self.policy_engine, "get_active_support_bonds"))
            else set()
        )
        # 接入阵容推理模型攻略装备优先级（与补给包同源）
        guide_equip_prio = None
        lm_scorer = getattr(self.policy_engine, "lineup_model_scorer", None) if self.policy_engine else None
        if lm_scorer is not None and getattr(lm_scorer, "has_guides", False) and hasattr(lm_scorer, "get_guide_equipment_priorities"):
            try:
                from core.decision.lineup_model_scorer import collect_live_match_context

                mctx = collect_live_match_context(self.policy_engine)
                owned_r = [f.role_name for f in getattr(self.board_ledger, "field_slots", []) if getattr(f, "is_occupied", False) and getattr(f, "role_name", "")]
                guide_equip_prio = lm_scorer.get_guide_equipment_priorities(
                    owned_roles=owned_r,
                    stage_plane=mctx["stage_plane"],
                    environment=mctx["environment"],
                    strategies=mctx["strategies"],
                    items=mctx["items"],
                    main_bond=mctx["main_bond"],
                    top_k=3,
                )
            except Exception:
                guide_equip_prio = None

        scored = []
        for idx, it in enumerate(items):
            m = it.get("match")
            raw_name = (
                (m.get("friendly_name") or m.get("canonical_name", ""))
                if isinstance(m, dict)
                else ""
            ) or it.get("name", "")
            std_name = resolve_eq(raw_name) or raw_name
            score = self.equipment_mgr.calculate_item_score(std_name)
            reason = "常规装备"

            if std_name and not is_functional_item(std_name):
                matched_top6 = False
                # 1. 直接命中主攻/辅助羁绊转职星徽或主力 Top 6 进阶神装
                if main_bond and f"{main_bond}星徽" == std_name:
                    score += 65.0
                    reason = f"主羁绊【{main_bond}】核心转职星徽"
                    matched_top6 = True
                elif active_support_bonds and any(f"{sb}星徽" == std_name for sb in active_support_bonds):
                    score += 48.0
                    reason = f"辅助羁绊星徽【{std_name}】"
                    matched_top6 = True
                else:
                    for carry_idx, (r_name, opts) in enumerate(field_optimal_advs):
                        if std_name in opts:
                            rank = opts.index(std_name)
                            carry_decay = max(0.4, 1.0 - carry_idx * 0.2)
                            score += (50.0 + (6 - rank) * 5.0) * carry_decay
                            reason = f"命中主力【{r_name}】第{rank + 1}顺位神装"
                            matched_top6 = True
                            break

                # 2. 若为基础散件，优先评估能否与背包现有散件立即合成主力 Top 6 神装
                if not matched_top6:
                    best_syn_bonus = 0.0
                    best_syn_reason = ""
                    for bp in backpack_items:
                        product = (
                            self.equipment_mgr.synthesize_items(bp, std_name)
                            if hasattr(self.equipment_mgr, "synthesize_items")
                            else None
                        ) or (season_mgr.get_synthesis_product(bp, std_name) if season_mgr else None)
                        if not product:
                            continue
                        prod_std = resolve_eq(product) or product
                        hit_carry = False
                        for carry_idx, (r_name, opts) in enumerate(field_optimal_advs):
                            if prod_std in opts:
                                rank = opts.index(prod_std)
                                carry_decay = max(0.4, 1.0 - carry_idx * 0.2)
                                bonus = (
                                    (35.0 + (6 - rank) * 3.0) * carry_decay
                                    + self.equipment_mgr.calculate_item_score(prod_std)
                                )
                                if bonus > best_syn_bonus:
                                    best_syn_bonus = bonus
                                    best_syn_reason = f"与【{bp}】合成【{r_name}】第{rank + 1}神装【{prod_std}】"
                                hit_carry = True
                                break
                        if not hit_carry and best_syn_bonus <= 0.0:
                            best_syn_bonus = float(GLOBAL_SETTINGS.equipment.synthesis_bonus_score)
                            best_syn_reason = f"与【{bp}】合成【{prod_std}】"

                    if best_syn_bonus > 0.0:
                        score += best_syn_bonus
                        reason = best_syn_reason
                    else:
                        # 3. 检查是否属于场上主力 Top 6 神装的半件配方原料
                        for carry_idx, (r_name, opts) in enumerate(field_optimal_advs):
                            found_comp = False
                            for rank, adv_name in enumerate(opts):
                                comps = self.equipment_mgr.get_advanced_item_components(adv_name)
                                if comps and (std_name == comps[0] or std_name == comps[1]):
                                    carry_decay = max(0.4, 1.0 - carry_idx * 0.2)
                                    score += (15.0 + (6 - rank) * 1.5) * carry_decay
                                    reason = f"储备主力【{r_name}】神装【{adv_name}】配方原料"
                                    found_comp = True
                                    break
                            if found_comp:
                                break

                if isinstance(guide_equip_prio, dict):
                    adv_p = list(guide_equip_prio.get("advanced_priority") or ())
                    basic_p = list(guide_equip_prio.get("basic_priority") or ())
                    if std_name in adv_p:
                        score += max(12.0, 26.0 - adv_p.index(std_name) * 2.5)
                        reason = f"{reason}+攻略核心成装"
                    elif std_name in basic_p:
                        score += max(6.0, 15.0 - basic_p.index(std_name) * 2.0)
                        reason = f"{reason}+攻略优先散件"

            scored.append({
                "item": it,
                "name": std_name or raw_name or "战备物品",
                "score": round(score, 4),
                "idx": idx,
                "reason": reason,
            })

        scored.sort(key=lambda x: (x["score"], -x["idx"]), reverse=True)
        winner = scored[0]

        if not _click_card_and_confirm(executor, winner["item"], confirm_btn, ctx=ctx):
            return ActionResult(
                success=False,
                action_type="armament_box_click_failed",
                message=f"战备【{winner['name']}】坐标无效或点击失败",
            )

        return ActionResult(
            success=True,
            action_type="armament_box_picked",
            message=f"已选取战备【{winner['name']}】({winner['reason']})并确认",
        )


__all__ = ["ArmamentBoxStateNode"]
