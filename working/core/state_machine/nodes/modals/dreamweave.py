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
_FALLBACK_TITLE_KEYWORDS: Tuple[str, ...] = ("梦境交织", "进行共舞", "共舞的角色", "共舞")
_FALLBACK_SELECTED_KEYWORDS: Tuple[str, ...] = ("已选择",)
_FALLBACK_UNAVAILABLE_KEYWORDS: Tuple[str, ...] = ("当前情况下不可调", "不可调", "前置流程未", "请稍后再试")
_NON_DREAMWEAVE_EXCLUDE_KWS: Tuple[str, ...] = ("巡海游侠", "任命", "奇美拉", "丹恒", "列车商店", "翡翠黑市", "开拓力")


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
    """梦境交织弹窗插件：支持标题/共舞识别、任意佩戴星徽角色动态纳入、以及已选择防反选确认。"""

    name = "dreamweave"
    priority = 60

    @staticmethod
    def _collect_all_known_roles(policy_engine: Any, dw_roles: Set[str]) -> List[str]:
        pool: Set[str] = set(dw_roles)
        if policy_engine is not None:
            char_costs = getattr(policy_engine, "_char_costs", None) or {}
            char_bonds = getattr(policy_engine, "_char_bonds", None) or {}
            for k in list(char_costs.keys()) + list(char_bonds.keys()):
                ks = str(k or "").strip()
                if ks:
                    pool.add(ks)
        return list(pool)

    def match(self, modal_ctx: SpecialModalContext) -> Optional[Dict[str, Any]]:
        dw_roles, dw_weights, dw_default_w = collect_dreamweave_roles_and_weights(
            modal_ctx.dreamweave_cfg,
            ui_keywords=modal_ctx.ui_keywords,
            special_prefs=modal_ctx.special_prefs,
            policy_engine=modal_ctx.policy_engine,
            board_ledger=modal_ctx.board_ledger,
            equipment_mgr=modal_ctx.equipment_mgr,
        )
        dw_kw = (modal_ctx.ui_keywords or {}).get("dreamweave") or {}
        title_kws = tuple(dw_kw.get("title_keywords") or _FALLBACK_TITLE_KEYWORDS)
        selected_kws = tuple(dw_kw.get("selected_keywords") or _FALLBACK_SELECTED_KEYWORDS)
        unavailable_kws = tuple(dw_kw.get("unavailable_keywords") or _FALLBACK_UNAVAILABLE_KEYWORDS)

        full_txt = str(modal_ctx.full_ocr_text or "")
        # 若明确命中其他弹窗专属关键词（如巡海游侠/奇美拉/列车商店），绝不误抢
        if any(ex in full_txt for ex in _NON_DREAMWEAVE_EXCLUDE_KWS):
            return None

        header_hit = any(kw and kw in full_txt for kw in title_kws)
        full_unavail_hit = any(uk and uk in full_txt for uk in unavailable_kws)
        if header_hit and full_unavail_hit:
            return {
                "matched": [],
                "weights": dw_weights,
                "default_w": dw_default_w,
                "header_hit": True,
                "unavailable_exit": True,
            }

        all_known_roles = self._collect_all_known_roles(modal_ctx.policy_engine, dw_roles)

        dw_matched: List[Tuple[Dict[str, Any], str, bool]] = []
        native_hits = 0
        unavail_hits = 0
        non_empty_ocr_cards = 0
        all_cards_are_known_roles = True
        for card, txt in modal_ctx.cards_with_ocr:
            clean_txt = "".join(str(txt or "").split())
            if not clean_txt:
                continue
            non_empty_ocr_cards += 1
            is_sel = any(sk and sk in clean_txt for sk in selected_kws)
            # 实机偶发弹出「当前情况下不可调 / 前置流程未结束，请稍后再试」遮挡或不可选卡：
            # 若该卡未选中且标为不可调，跳过不加入可点击候选，避免卡死反复点击
            is_unavail = (not is_sel) and any(uk and uk in clean_txt for uk in unavailable_kws)
            if is_unavail:
                unavail_hits += 1
            # 先匹配原生/星徽梦境角色，未命中再匹配全图鉴角色（兼容佩戴梦境交织星徽但台账尚未记录的角色如昔涟）
            hit_role = extract_role_from_ocr(txt, list(dw_roles))
            if hit_role:
                native_hits += 1
                if not is_unavail:
                    dw_matched.append((card, hit_role, is_sel))
            else:
                any_role = extract_role_from_ocr(txt, all_known_roles)
                if any_role:
                    if not is_unavail:
                        dw_matched.append((card, any_role, is_sel))
                else:
                    all_cards_are_known_roles = False
                    break

        is_dreamweave_cards = (
            non_empty_ocr_cards >= 2
            and all_cards_are_known_roles
            and (
                header_hit
                or native_hits == non_empty_ocr_cards
                or (native_hits >= 1 and native_hits * 2 >= non_empty_ocr_cards)
            )
        )
        if is_dreamweave_cards and (full_unavail_hit or (unavail_hits > 0 and not dw_matched)):
            return {
                "matched": [],
                "weights": dw_weights,
                "default_w": dw_default_w,
                "header_hit": header_hit,
                "unavailable_exit": True,
            }

        if non_empty_ocr_cards < 2 or not all_cards_are_known_roles or not dw_matched:
            return None

        # 无梦境标题词时，若符合巡海游侠前排选卡弹窗特征（3~4 张卡 + 确认键 + 命中 >=2 名非排除前排角色），
        # 让位给 GalaxyRangerHandler (priority=70)，避免因队伍中恰好有一名佩戴梦境星徽的前排角色而误抢。
        if not header_hit and 3 <= len(modal_ctx.shop_cards) <= 4 and modal_ctx.modal_confirm_btn is not None:
            bl = modal_ctx.board_ledger
            if bl is not None and hasattr(bl, "get_front_row_roles"):
                try:
                    excl_roles = list(get_trait_registry().get_ranger_excluded_roles())
                except Exception:
                    excl_roles = []
                front_roles = bl.get_front_row_roles(exclude_roles=excl_roles)
                if front_roles:
                    excl_set = set(excl_roles)
                    ranger_hits = sum(
                        1
                        for _, c_txt in modal_ctx.cards_with_ocr
                        for hr in (extract_role_from_ocr(c_txt, front_roles),)
                        if hr and hr not in excl_set
                    )
                    if ranger_hits >= 2:
                        return None

        # 命中条件：
        # 1. 弹窗标题/副标题命中「梦境交织 / 进行共舞 / 共舞的角色」（兼容任意佩戴星徽角色组合）；或
        # 2. 全部卡片均为梦境原生/已登记星徽角色；或
        # 3. 无标题兜底时至少半数卡片为梦境原生/星徽角色且其余均为已知角色（如「长夜月 + 昔涟」）。
        if header_hit or native_hits == non_empty_ocr_cards or (native_hits >= 1 and native_hits * 2 >= non_empty_ocr_cards):
            return {
                "matched": dw_matched,
                "weights": dw_weights,
                "default_w": dw_default_w,
                "header_hit": header_hit,
            }
        return None

    def execute(
        self,
        modal_ctx: SpecialModalContext,
        matched: Dict[str, Any],
        executor: ActionExecutor,
    ) -> ActionResult:
        ctx = modal_ctx.ctx
        if matched.get("unavailable_exit"):
            click_safe_exit(executor, ctx)
            return ActionResult(
                success=True,
                action_type="special_dreamweave_unavailable_exit",
                message="梦境交织当前不可调整或前置流程未完成，点击安全空位退出",
            )
        raw_matched = list(matched.get("matched") or ())
        weights_map: Dict[str, float] = dict(matched.get("weights") or {})
        default_w: float = float(matched.get("default_w", 50.0))

        # 兼容外部直接传入 2 元组 (card, role) 或内部 3 元组 (card, role, is_selected)
        normalized_items: List[Tuple[Dict[str, Any], str, bool]] = []
        for item in raw_matched:
            if len(item) >= 3:
                normalized_items.append((item[0], str(item[1]), bool(item[2])))
            elif len(item) == 2:
                normalized_items.append((item[0], str(item[1]), False))

        # 去重同一角色：同角色优先保留已选中或最左侧那张卡
        dedup_cards: List[Tuple[Dict[str, Any], str, bool]] = []
        seen_roles: Set[str] = set()
        for card, role, is_sel in sorted(normalized_items, key=lambda p: (0 if p[2] else 1, det_center(p[0])[0])):
            if role in seen_roles:
                continue
            seen_roles.add(role)
            dedup_cards.append((card, role, is_sel))

        if not dedup_cards:
            click_safe_exit(executor, ctx)
            return ActionResult(success=True, action_type="special_exit_empty", message="梦境交织无可点击角色，安全退出")

        already_selected = [(c, r) for c, r, sel in dedup_cards if sel]
        unselected = [(c, r) for c, r, sel in dedup_cards if not sel]
        target_total = min(2, len(dedup_cards))
        needed = max(0, target_total - len(already_selected))

        # 若已选满 2 名角色（如画面显示「已选择 长夜月 / 已选择 昔涟」），直接点「确认选择」，避免重复点击反选！
        if needed == 0:
            from core.state_machine.subtasks import click_target

            confirm_btn = modal_ctx.modal_confirm_btn
            if confirm_btn is not None and click_target(executor, confirm_btn, ctx=ctx):
                names_str = " + ".join(r for _, r in already_selected[:target_total])
                return ActionResult(
                    success=True,
                    action_type="special_dreamweave_picked",
                    message=f"梦境交织角色【{names_str}】均已选择，直接点击确认选择",
                )
            return ActionResult(
                success=False,
                action_type="special_dreamweave_click_failed",
                message="梦境交织已选满但弹窗确认键不可用或点击失败",
            )

        role_by_id = {id(card): role for card, role in unselected}
        pe = modal_ctx.policy_engine

        def _score_card(card: Dict[str, Any], _c: PerceptionContext) -> float:
            r = role_by_id.get(id(card), "")
            if r in weights_map:
                return float(weights_map[r])
            if pe is not None and hasattr(pe, "calculate_role_score"):
                try:
                    return float(default_w) + max(-20.0, min(30.0, (float(pe.calculate_role_score(r)) - 100.0) * 0.2))
                except Exception:
                    pass
            return float(default_w)

        flow = PickTopKAndConfirmFlow(
            scanner=lambda _c: [card for card, _ in unselected],
            scorer=_score_card,
            top_k=needed,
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
        chosen_roles = [r for _, r in already_selected] + [
            role_by_id.get(id(c), "") for c in res.selected_candidates if role_by_id.get(id(c), "")
        ]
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
