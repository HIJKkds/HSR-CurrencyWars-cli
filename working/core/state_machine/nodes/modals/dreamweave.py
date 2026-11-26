# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/modals/dreamweave.py - 梦境交织多选弹窗插件
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from core.decision.mechanics.traits import get_trait_registry
from core.infra.action import ActionExecutor
from core.state_machine.base import ActionResult
from core.state_machine.context import PerceptionContext
from core.state_machine.flows import PickTopKAndConfirmFlow
from core.state_machine.nodes.modals.base import (
    SpecialModalContext,
    click_safe_exit,
    det_center,
    extract_role_from_ocr,
    resolve_role_name,
)

_FALLBACK_DREAMWEAVE_ROLES: Tuple[str, ...] = ("黑天鹅", "长夜月", "花火", "大丽花", "黄泉")
_FALLBACK_EMBLEM_KEYWORDS: Tuple[str, ...] = ("梦境交织星徽", "梦境交织")


def collect_dreamweave_roles_and_weights(
    dw_cfg: Dict[str, Any],
    *,
    ui_keywords: Optional[Dict[str, Any]] = None,
    special_prefs: Optional[Dict[str, Any]] = None,
    policy_engine: Any = None,
    board_ledger: Any = None,
    equipment_mgr: Any = None,
) -> Tuple[Set[str], Dict[str, float], float]:
    """收集梦境交织动态角色集合（配置 + 佩戴星徽角色 + 特殊覆盖）与单角色权重表。"""
    dw_kw = (ui_keywords or {}).get("dreamweave") or {}
    by_role = dw_cfg.get("by_role") or {}
    default_w = float(dw_cfg.get("default_unlisted_weight", 50.0) or 50.0)
    emblem_kws = list(
        dw_cfg.get("emblem_keywords")
        or dw_kw.get("emblem_keywords")
        or _FALLBACK_EMBLEM_KEYWORDS
    )

    try:
        trait_defaults = get_trait_registry().get_dreamweave_default_roles()
    except Exception:
        trait_defaults = ()
    base_defaults = trait_defaults or tuple(dw_kw.get("default_roles") or _FALLBACK_DREAMWEAVE_ROLES)

    weights: Dict[str, float] = {}
    allowed_roles: Set[str] = set(str(r).strip() for r in base_defaults if str(r).strip())

    for r_name, meta in by_role.items():
        rn = resolve_role_name(policy_engine, r_name)
        if not rn:
            continue
        allowed_roles.add(rn)
        if isinstance(meta, dict):
            weights[rn] = float(meta.get("weight", default_w) or default_w)
        elif isinstance(meta, (int, float)):
            weights[rn] = float(meta)

    if board_ledger is not None and hasattr(board_ledger, "get_roles_with_item_keyword"):
        for rn in board_ledger.get_roles_with_item_keyword(emblem_kws):
            res = resolve_role_name(policy_engine, rn)
            if res:
                allowed_roles.add(res)

    if equipment_mgr is not None:
        by_role_mem = getattr(equipment_mgr, "_hero_equipped_items_by_role", None) or {}
        for rn, items in by_role_mem.items():
            if any(any(kw in str(it or "") for kw in emblem_kws) for it in (items or [])):
                res = resolve_role_name(policy_engine, rn)
                if res:
                    allowed_roles.add(res)

    prefs = special_prefs if isinstance(special_prefs, dict) else {}
    for r_name in prefs.get("dreamweave_bonus_roles") or ():
        res = resolve_role_name(policy_engine, str(r_name))
        if res:
            allowed_roles.add(res)
    ov_dw_weights = prefs.get("dreamweave_role_weights")
    if isinstance(ov_dw_weights, dict):
        for r_name, w_val in ov_dw_weights.items():
            res = resolve_role_name(policy_engine, str(r_name))
            if res:
                try:
                    weights[res] = float(w_val)
                except (TypeError, ValueError):
                    pass

    return allowed_roles, weights, default_w


class DreamweaveHandler:
    """梦境交织弹窗插件：通过 PickTopKAndConfirmFlow(top_k=2) 连续选最高 2 位不同角色并确认。"""

    name = "dreamweave"
    priority = 60

    def match(self, modal_ctx: SpecialModalContext) -> Optional[Dict[str, Any]]:
        dw_roles, dw_weights, dw_default_w = collect_dreamweave_roles_and_weights(
            modal_ctx.dreamweave_cfg,
            ui_keywords=modal_ctx.ui_keywords,
            special_prefs=modal_ctx.special_prefs,
            policy_engine=modal_ctx.policy_engine,
            board_ledger=modal_ctx.board_ledger,
            equipment_mgr=modal_ctx.equipment_mgr,
        )
        dw_matched: List[Tuple[Dict[str, Any], str]] = []
        all_cards_are_dreamweave = True
        non_empty_ocr_cards = 0
        for card, txt in modal_ctx.cards_with_ocr:
            if not "".join(txt.split()):
                continue
            non_empty_ocr_cards += 1
            hit_role = extract_role_from_ocr(txt, list(dw_roles))
            if hit_role:
                dw_matched.append((card, hit_role))
            else:
                all_cards_are_dreamweave = False
                break
        if non_empty_ocr_cards >= 2 and all_cards_are_dreamweave and len(dw_matched) == non_empty_ocr_cards:
            return {
                "matched": dw_matched,
                "weights": dw_weights,
                "default_w": dw_default_w,
            }
        return None

    def execute(
        self,
        modal_ctx: SpecialModalContext,
        matched: Dict[str, Any],
        executor: ActionExecutor,
    ) -> ActionResult:
        ctx = modal_ctx.ctx
        dw_matched: List[Tuple[Dict[str, Any], str]] = list(matched.get("matched") or ())
        weights_map: Dict[str, float] = dict(matched.get("weights") or {})
        default_w: float = float(matched.get("default_w", 50.0))

        # 去重同一角色：同角色仅保留最左侧那张卡进入 Top-2 选择
        dedup_cards: List[Tuple[Dict[str, Any], str]] = []
        seen_roles: Set[str] = set()
        for card, role in sorted(dw_matched, key=lambda p: det_center(p[0])[0]):
            if role in seen_roles:
                continue
            seen_roles.add(role)
            dedup_cards.append((card, role))

        if not dedup_cards:
            click_safe_exit(executor, ctx)
            return ActionResult(success=True, action_type="special_exit_empty", message="梦境交织无可点击角色，安全退出")

        role_by_id = {id(card): role for card, role in dedup_cards}

        flow = PickTopKAndConfirmFlow(
            scanner=lambda _c: [card for card, _ in dedup_cards],
            scorer=lambda card, _c: float(weights_map.get(role_by_id.get(id(card), ""), default_w)),
            top_k=2,
            confirm_locator=lambda _c: modal_ctx.modal_confirm_btn,
            click_delay_s=0.15,
            dedup_same_button=False,
            idle_action_type="special_exit_empty",
            picked_action_type="special_dreamweave_picked",
            failed_action_type="special_dreamweave_click_failed",
        )
        res = flow.run_detailed(ctx, executor)
        if not res.success:
            return ActionResult(
                success=False,
                action_type="special_dreamweave_click_failed",
                message="梦境交织点击角色或弹窗确认键失败",
            )
        chosen_roles = [role_by_id.get(id(c), "") for c in res.selected_candidates if role_by_id.get(id(c), "")]
        names_str = " + ".join(chosen_roles)
        return ActionResult(
            success=True,
            action_type="special_dreamweave_picked",
            message=f"梦境交织已选定【{names_str}】并确认",
        )


__all__ = [
    "DreamweaveHandler",
    "collect_dreamweave_roles_and_weights",
]
