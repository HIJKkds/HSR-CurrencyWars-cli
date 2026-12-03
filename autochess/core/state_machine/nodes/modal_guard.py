# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/modal_guard.py - 低相似度弹窗多选统一拦截与最左侧选取处理器
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from core.infra.action import ActionExecutor
from core.season.repository import get_data_repository
from core.settings import GLOBAL_SETTINGS
from core.state_machine.base import ActionResult
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.three_card_selector import (
    _get_card_ocr_text,
    _get_refresh_state,
)
from core.state_machine.subtasks import (
    _click_card_and_confirm,
    card_left_axis,
    find_confirm_button_by_ocr,
    get_card_similarity,
    is_low_similarity_card,
)


def _get_modal_confirm_keywords() -> List[str]:
    try:
        kw = get_data_repository().get_ui_keywords("three_card_and_modal")
        vals = kw.get("modal_confirm_keywords") if isinstance(kw, dict) else None
        if isinstance(vals, (list, tuple)) and vals:
            return [str(v) for v in vals if str(v).strip()]
    except Exception:
        pass
    return list(GLOBAL_SETTINGS.ocr.confirm_required_keywords)


def _get_modal_forbidden_keywords() -> List[str]:
    try:
        kw = get_data_repository().get_ui_keywords("three_card_and_modal")
        vals = kw.get("modal_forbidden_keywords") if isinstance(kw, dict) else None
        if isinstance(vals, (list, tuple)) and vals:
            return [str(v) for v in vals if str(v).strip()]
    except Exception:
        pass
    return list(GLOBAL_SETTINGS.ocr.confirm_forbidden_keywords)


_KNOWN_MODAL_REGISTRY = None


def _get_known_modal_registry():
    global _KNOWN_MODAL_REGISTRY
    if _KNOWN_MODAL_REGISTRY is None:
        from core.state_machine.nodes.modals import (
            ChimeraGardenHandler,
            DanhengBondSelectHandler,
            DreamweaveHandler,
            GalaxyRangerHandler,
            SpecialModalRegistry,
            TrainShopHandler,
        )

        reg = SpecialModalRegistry()
        reg.register(TrainShopHandler())
        reg.register(DanhengBondSelectHandler())
        reg.register(ChimeraGardenHandler())
        reg.register(DreamweaveHandler())
        reg.register(GalaxyRangerHandler())
        _KNOWN_MODAL_REGISTRY = reg
    return _KNOWN_MODAL_REGISTRY


def try_dispatch_known_special_modal(
    node: Any,
    ctx: PerceptionContext,
    executor: ActionExecutor,
) -> Optional[ActionResult]:
    """尝试通过 SpecialMultiSelectStateNode 的已知羁绊弹窗插件（列车商店/丹恒4选1/奇美拉/梦境交织/巡海游侠）精准处理，防止回退盲点最左。"""
    dets = getattr(ctx, "detections", ()) or ()
    has_shop_cards = any(isinstance(d, dict) and d.get("class_name") == "slot_shop" for d in dets)
    # 仅有常驻左上角 slot_special_shop（开拓力 HUD 徽章）而无任何 slot_shop 选项卡时，当前并非弹窗态，禁止误触发退出
    if not has_shop_cards:
        return None
    # 若当前为带常驻开拓力 HUD 的常规金币角色商店（无 btn_confirm / 确认选择，且卡面为常规高置信英雄），严禁弹窗插件误劫持
    try:
        from core.state_machine.nodes.modals.train_shop import is_regular_hero_shop_with_hud

        if is_regular_hero_shop_with_hud(ctx, extra=getattr(ctx, "extra_info", None)):
            return None
    except Exception:
        pass

    try:
        from core.state_machine.nodes.special_multi_select_node import SpecialMultiSelectStateNode

        special_node = SpecialMultiSelectStateNode(
            policy_engine=getattr(node, "policy_engine", None),
            board_ledger=getattr(node, "board_ledger", None),
            equipment_mgr=getattr(node, "equipment_mgr", None),
            modal_registry=_get_known_modal_registry(),
        )
        modal_ctx = special_node._build_modal_context(ctx)
        return special_node.modal_registry.dispatch(modal_ctx, executor)
    except Exception:
        return None


def handle_low_similarity_modal_cards(
    node: Any,
    ctx: PerceptionContext,
    executor: ActionExecutor,
    is_shop_mode: bool = False,
    shop_cards: Optional[List[Dict[str, Any]]] = None,
    exp_btn: Optional[Dict[str, Any]] = None,
    refresh_btn: Optional[Dict[str, Any]] = None,
) -> Optional[ActionResult]:
    """统一的弹窗低相似度多选卡片拦截与最左侧选取处理器（已知羁绊弹窗优先按业务策略精准处理）。"""
    dets = getattr(ctx, "detections", []) or []
    has_special_shop = any(isinstance(d, dict) and d.get("class_name") == "slot_special_shop" for d in dets)
    has_shop_cards = bool(shop_cards) or any(isinstance(d, dict) and d.get("class_name") == "slot_shop" for d in dets)
    if has_special_shop and has_shop_cards:
        known_res = try_dispatch_known_special_modal(node, ctx, executor)
        if known_res is not None:
            return known_res

    metric_unavailable = bool((getattr(ctx, "extra_info", None) or {}).get("metric_unavailable", False))
    if metric_unavailable:
        return None

    # 列车/开拓商店弹窗优先交给专用插件（即使左上角开拓力徽章被弹窗遮挡、背景漏检 btn_refresh）：
    # 绝不能走「低相似度取最左卡」或真实商店路径，否则关闭逻辑会串台卡死（Bug 2）。
    try:
        from core.state_machine.nodes.modals.train_shop import (
            SHOP_SURFACE_TRAIN,
            classify_shop_surface,
        )

        if (
            classify_shop_surface(
                ctx,
                extra=getattr(ctx, "extra_info", None),
                shop_cards=shop_cards,
                board_ledger=getattr(node, "board_ledger", None),
                policy_engine=getattr(node, "policy_engine", None),
            )
            == SHOP_SURFACE_TRAIN
        ):
            known_res = try_dispatch_known_special_modal(node, ctx, executor)
            if known_res is not None:
                return known_res
    except Exception:
        pass

    confirm_btn = find_confirm_button_by_ocr(
        ctx,
        required_keywords=_get_modal_confirm_keywords(),
        forbidden_keywords=_get_modal_forbidden_keywords(),
    )

    if is_shop_mode:
        s_cards = shop_cards if shop_cards is not None else [d for d in dets if d.get("class_name") == "slot_shop"]
        if not s_cards:
            return None

        low_sim_cards = [
            c for c in s_cards
            if is_low_similarity_card(c, threshold=GLOBAL_SETTINGS.shop.low_similarity_threshold)
        ]

        def _is_unmatched_ultra_low(c: Dict[str, Any]) -> bool:
            if not isinstance(c, dict) or c.get("is_empty", False):
                return False
            if get_card_similarity(c) >= 40.0:
                return False
            raw_n = c.get("name") or c.get("raw_label") or ""
            pe = getattr(node, "policy_engine", None)
            if raw_n and pe is not None and hasattr(pe, "is_known_character"):
                try:
                    if pe.is_known_character(str(raw_n)):
                        return False
                except Exception:
                    pass
            return True

        ultra_low_cards = [c for c in s_cards if _is_unmatched_ultra_low(c)]
        non_empty_cards = [c for c in s_cards if not c.get("is_empty", False)]
        has_shop_buttons = exp_btn is not None or refresh_btn is not None
        is_unknown_modal = (
            not has_shop_buttons
            and (
                (bool(non_empty_cards) and len(low_sim_cards) == len(non_empty_cards))
                or bool(ultra_low_cards)
            )
        )
        should_modal = bool(s_cards) and (confirm_btn is not None or is_unknown_modal)
        if not should_modal:
            return None
        pool = low_sim_cards or ultra_low_cards or s_cards
    else:
        modal_cards = [
            d for d in dets
            if d.get("class_name") == "slot_shop" and not d.get("is_empty", False)
        ]
        if not modal_cards:
            return None
        low_sim_cards = [
            c for c in modal_cards
            if is_low_similarity_card(c, threshold=GLOBAL_SETTINGS.shop.low_similarity_threshold)
        ]
        should_modal = bool(modal_cards) and (confirm_btn is not None or bool(low_sim_cards))
        if not should_modal:
            return None
        pool = low_sim_cards or modal_cards

    known_res = try_dispatch_known_special_modal(node, ctx, executor)
    if known_res is not None:
        return known_res

    leftmost_card = sorted(pool, key=card_left_axis)[0]
    pe = getattr(node, "policy_engine", None)
    ov = getattr(pe, "special_overrides", None) if pe is not None else None
    prefs = getattr(ov, "special_multi_select_preferences", None) if ov is not None else None
    modal_kws = prefs.get("modal_priority_keywords") if isinstance(prefs, dict) else None
    if isinstance(modal_kws, (list, tuple)) and modal_kws:
        clean_kws = [str(k).strip() for k in modal_kws if str(k).strip()]
        if clean_kws:
            for cand in sorted(pool, key=card_left_axis):
                txt = _get_card_ocr_text(cand, ctx)
                if txt and any(kw in txt for kw in clean_kws):
                    leftmost_card = cand
                    break

    card_center = leftmost_card.get("center")
    card_key = (int(card_center[0]) // 20, int(card_center[1]) // 20) if card_center else None
    now = time.time()

    last_key = getattr(node, "_last_shop_click_key", None) if is_shop_mode else getattr(node, "_last_modal_click_key", None)
    last_ts = getattr(node, "_last_shop_click_ts", 0.0) if is_shop_mode else getattr(node, "_last_modal_click_ts", 0.0)

    if confirm_btn is None and card_key and last_key == card_key and (now - last_ts) < 1.0:
        return None

    card_sim = get_card_similarity(leftmost_card)
    card_name = leftmost_card.get("name") or leftmost_card.get("raw_label") or ("弹窗选项" if is_shop_mode else "未知选项")

    clicked_ok = _click_card_and_confirm(
        executor,
        leftmost_card,
        confirm_btn,
        ctx=ctx,
        delay_s=GLOBAL_SETTINGS.timing.modal_card_to_confirm_delay_s,
        refresh_state=_get_refresh_state(node),
    )
    if not clicked_ok:
        return ActionResult(
            success=False,
            action_type="modal_click_failed",
            message=f"弹窗卡片【{card_name}】坐标无效或点击失败",
        )
    if card_key:
        if is_shop_mode:
            node._last_shop_click_key = card_key
            node._last_shop_click_ts = now
        else:
            node._last_modal_click_key = card_key
            node._last_modal_click_ts = now

    prefix = "低相似度选项处理" if is_shop_mode else "弹窗优先"
    msg = f"{prefix}：选取最左侧【{card_name}】(相似度:{card_sim:.1f}%)"
    if confirm_btn:
        btn_txt = confirm_btn.get("ocr_text") or "确认选择"
        msg += f"，随后点击【{btn_txt}】" if is_shop_mode else f"并点击【{btn_txt}】"
    else:
        msg += "，无确认选择按钮无需点击"

    return ActionResult(success=True, action_type="modal_choice_picked", message=msg)


__all__ = ["handle_low_similarity_modal_cards", "try_dispatch_known_special_modal"]
