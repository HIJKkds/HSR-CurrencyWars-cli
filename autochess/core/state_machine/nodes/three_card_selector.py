# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/three_card_selector.py - 投资环境/投资策略三选一统一调度引擎

接入 Layer ① (`SeasonAssetManager` 共享 Matcher) 与 Layer ② (`RefreshQuotaThenPickFlow` + `PickTopKAndConfirmFlow`)，
彻底消除独立重算与重复刷新选卡逻辑。
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from core.infra.action import ActionExecutor
from core.season.environment_matcher import EnvironmentMatcher
from core.season.manager import get_season_manager
from core.settings import GLOBAL_SETTINGS
from core.state_machine._scorer.types import is_boss_preview_card
from core.state_machine.base import ActionResult, BaseStateNode
from core.state_machine.context import PerceptionContext
from core.state_machine.flows import PickTopKAndConfirmFlow, RefreshQuotaThenPickFlow
from core.state_machine.subtasks import (
    card_left_axis,
    extract_slots_ocr_if_needed,
    find_confirm_target,
    get_ctx_resolution,
)
from core.state_machine.subtasks.ocr_guards import extract_detection_ocr_text

logger = logging.getLogger("StateNodes.ThreeCardSelector")

# 确认后淡出冷却：策略/环境确认点击后 ~2s 内拦截同状态免费刷新/重入点击，
# 防止弹窗淡出动画帧被误判为「仍需刷新」而白嫖一次刷新。
DEFAULT_CONFIRM_COOLDOWN_S = 2.0


def _confirm_cooldown_s() -> float:
    value = getattr(GLOBAL_SETTINGS.strategy, "confirm_cooldown_s", DEFAULT_CONFIRM_COOLDOWN_S)
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return DEFAULT_CONFIRM_COOLDOWN_S


def _mark_three_card_confirm(refresh_state: Dict[str, Any], mode: str, ts: Optional[float] = None) -> None:
    """记录一次确认点击（策略/环境），启动淡出冷却窗口。"""
    if not isinstance(refresh_state, dict):
        return
    refresh_state["last_confirm_ts"] = float(ts if ts is not None else time.monotonic())
    refresh_state["last_confirm_mode"] = str(mode or "")


def _confirm_cooldown_remaining(refresh_state: Dict[str, Any], ts: Optional[float] = None) -> float:
    """返回确认后淡出冷却剩余秒数（<=0 表示冷却结束）。"""
    if not isinstance(refresh_state, dict):
        return 0.0
    last_ts = float(refresh_state.get("last_confirm_ts", 0.0) or 0.0)
    if last_ts <= 0.0:
        return 0.0
    now = float(ts if ts is not None else time.monotonic())
    return max(0.0, _confirm_cooldown_s() - (now - last_ts))


class ThreeCardRefreshTracker(dict):
    """三选一跨帧刷新状态封装器（支持实例级隔离并兼容字典接口）"""

    def __init__(self) -> None:
        super().__init__()
        self.reset()

    def reset(self) -> None:
        self.update({
            "env_refresh_count": 0,
            "strat_refresh_count": 0,
            "strat_refreshed_cols": set(),
            "strat_refreshed_centers": [],
            "in_strat_flow": False,
            "last_clicked_card_center": None,
            "last_clicked_card_ts": 0.0,
            "last_confirm_ts": 0.0,
            "last_confirm_mode": "",
        })


_three_card_refresh_state: ThreeCardRefreshTracker = ThreeCardRefreshTracker()


def _get_refresh_state(target: Any = None) -> Dict[str, Any]:
    """优先提取节点/状态机绑定的隔离刷新追踪器；独立节点未绑定时回退共享默认实例。"""
    tracker = getattr(target, "refresh_tracker", None) if target is not None else None
    if isinstance(tracker, dict):
        return tracker
    if isinstance(target, dict):
        return target
    return _three_card_refresh_state


def _reset_shared_matchers() -> None:
    """重置 SeasonAssetManager 持有的环境/策略匹配器缓存，保持与 Web 热重载同源。"""
    try:
        mgr = get_season_manager()
        if hasattr(mgr, "_env_matcher"):
            mgr._env_matcher = None
        if hasattr(mgr, "_strat_matcher"):
            mgr._strat_matcher = None
    except Exception:
        pass


def _reset_three_card_refresh_state(target: Any = None) -> None:
    """重置三选一跨帧刷新计数与流状态，杜绝跨节点残留。"""
    tracker = _get_refresh_state(target)
    if isinstance(tracker, ThreeCardRefreshTracker):
        tracker.reset()
    else:
        tracker["env_refresh_count"] = 0
        tracker["strat_refresh_count"] = 0
        tracker["strat_refreshed_cols"] = set()
        tracker["strat_refreshed_centers"] = []
        tracker["in_strat_flow"] = False
        tracker["last_clicked_card_center"] = None
        tracker["last_clicked_card_ts"] = 0.0
        tracker["last_confirm_ts"] = 0.0
        tracker["last_confirm_mode"] = ""


def _get_card_ocr_text(card: Dict[str, Any], ctx: PerceptionContext) -> str:
    """从候选卡片及其包围盒统一提取 OCR 文本。"""
    txt = ""
    for k in ("ocr_text", "text", "raw_text"):
        v = card.get(k)
        if v:
            txt = str(v).strip()
            break
    if not txt:
        ocr_val = card.get("ocr")
        if isinstance(ocr_val, dict):
            txt = str(ocr_val.get("raw_text") or ocr_val.get("text") or "").strip()
        elif ocr_val:
            txt = str(ocr_val).strip()
    box = card.get("box", [])
    if not txt and hasattr(ctx, "get_tokens_in_box"):
        tokens = ctx.get_tokens_in_box(box)
        if tokens:
            txt = " ".join(t.get("text", "") for t in tokens if t.get("text"))
    if not txt and hasattr(ctx, "get_text_in_box"):
        txt = ctx.get_text_in_box(box)
    return txt.strip()


def _calc_strat_synergy(
    raw_text: str, active_roles: set[str], main_bond: str, sec_bonds: List[str]
) -> Tuple[float, List[str]]:
    """计算投资策略与阵容/羁绊的协同加分与关联标签。"""
    synergy_score = 0.0
    synergy_tags: List[str] = []
    for r in active_roles:
        if r and r in raw_text:
            synergy_score += GLOBAL_SETTINGS.strategy.role_synergy_score
            synergy_tags.append(f"主力角色【{r}】联动")
            break
    if main_bond and main_bond in raw_text:
        synergy_score += GLOBAL_SETTINGS.strategy.main_bond_synergy_score
        synergy_tags.append(f"核心羁绊【{main_bond}】协同")
    for sb in sec_bonds:
        if sb and sb in raw_text:
            synergy_score += GLOBAL_SETTINGS.strategy.sec_bond_synergy_score
            synergy_tags.append(f"次羁绊【{sb}】协同")
            break
    return synergy_score, synergy_tags


def _get_dual_matchers(
    env_m: Optional[Any] = None,
    strat_m: Optional[Any] = None,
) -> Tuple[Any, Any]:
    """统一委托 SeasonAssetManager 的 environment_matcher / strategy_matcher，消除双份缓存分叉。"""
    mgr = get_season_manager()
    resolved_env = env_m if env_m is not None else mgr.environment_matcher
    resolved_strat = strat_m if strat_m is not None else mgr.strategy_matcher
    return resolved_env, resolved_strat


def _get_refresh_button_col(
    btn: Dict[str, Any], cards: List[Dict[str, Any]], cap_w: Optional[int]
) -> int:
    """计算刷新按钮归属的卡片列号 (0: 最左, 1: 中间, 2: 最右)。"""
    btn_box = btn.get("box") or [0, 0, 0, 0]
    btn_cx = (
        (btn_box[0] + btn_box[2]) / 2
        if len(btn_box) >= 4
        else float((btn.get("center") or (0, 0))[0])
    )

    if len(cards) >= 2:
        best_col = 0
        min_dist = float("inf")
        for idx, c in enumerate(cards):
            c_box = c.get("box") or [0, 0, 0, 0]
            c_cx = (
                (c_box[0] + c_box[2]) / 2
                if len(c_box) >= 4
                else float((c.get("center") or (0, 0))[0])
            )
            dist = abs(btn_cx - c_cx)
            if dist < min_dist:
                min_dist = dist
                best_col = idx
        return min(best_col, 2)

    eff_w = (
        cap_w
        if (cap_w is not None and cap_w > 0)
        else int(getattr(getattr(GLOBAL_SETTINGS, "capture", None), "target_width", 1920))
    )
    ratio = btn_cx / eff_w
    if ratio < 0.45:
        return 0
    if ratio < 0.70:
        return 1
    return 2


def _calc_strat_impact_penalty(
    s_id: str,
    s_title: str,
    main_bond: str,
    sec_bonds: Sequence[str],
) -> Tuple[float, List[str]]:
    """接入 InvestmentSpecialHandler 防踩坑扣分：羁绊偏置冲突 (-25) 与当前环境/策略冲突 (-40)。"""
    penalty = 0.0
    tags: List[str] = []
    try:
        from core.decision.investment_special_handler import get_investment_special_handler

        handler = get_investment_special_handler()
        rule = None
        for ident in (s_id, s_title):
            if ident:
                rule = handler.match_rule(ident, source_type="strategy")
                if rule is not None:
                    break
        if rule is None:
            for ident in (s_id, s_title):
                if ident:
                    rule = handler.match_rule(ident)
                    if rule is not None:
                        break
        if rule is None:
            return 0.0, []

        if rule.bond_biases and main_bond:
            my_bonds = {str(main_bond).strip()} | {
                str(b).strip() for b in (sec_bonds or ()) if str(b).strip()
            }
            if not any(b in my_bonds and float(v) > 0 for b, v in rule.bond_biases.items()):
                penalty -= 25.0
                tags.append("非本体系羁绊偏置(-25)")

        from core.state_machine.match_state import GLOBAL_MATCH_STATE

        cur_envs_raw = getattr(GLOBAL_MATCH_STATE, "investment_environments", None)
        cur_envs = [str(e).strip() for e in (cur_envs_raw or ()) if str(e).strip()]
        if not cur_envs:
            single_env = getattr(GLOBAL_MATCH_STATE, "investment_environment", None)
            if single_env:
                cur_envs = [str(single_env).strip()]
        cur_strats = [
            str(s).strip()
            for s in (getattr(GLOBAL_MATCH_STATE, "investment_strategies", ()) or ())
            if str(s).strip()
        ]
        if cur_envs or cur_strats:
            cur_assess = handler.assess(environments=cur_envs, strategies=cur_strats)
            conflict = False

            cur_no_interest = bool(cur_assess.behavior_flags.get("no_interest")) or (
                cur_assess.override_patch.interest_cap_override == 0
            )
            cand_raises_interest = (
                int((rule.override_patch or {}).get("interest_cap_override") or 0) > 0
                or bool((rule.behavior_flags or {}).get("interest_cap_boost"))
                or int((rule.behavior_flags or {}).get("interest_cap_gold") or 0) > 50
            )
            cur_raises_interest = (
                int(cur_assess.override_patch.interest_cap_override or 0) > 50
                or bool(cur_assess.behavior_flags.get("interest_cap_boost"))
                or int(cur_assess.behavior_flags.get("interest_cap_gold") or 0) > 50
            )
            cand_no_interest = bool((rule.behavior_flags or {}).get("no_interest")) or (
                (rule.override_patch or {}).get("interest_cap_override") == 0
            )
            if (cur_no_interest and cand_raises_interest) or (cur_raises_interest and cand_no_interest):
                conflict = True

            cur_shop_disabled = bool(
                cur_assess.override_patch.combat_bidding_overrides.get("disable_shop_open", False)
            )
            cand_reroll_strategy = (
                (rule.override_patch or {}).get("reroll_cost_override") is not None
                or bool((rule.behavior_flags or {}).get("prefer_active_reroll"))
                or bool((rule.behavior_flags or {}).get("free_refreshes_granted"))
            )
            if cur_shop_disabled and cand_reroll_strategy:
                conflict = True

            cur_lvl_cap = cur_assess.behavior_flags.get("max_level_cap")
            cand_tgt_lvl = (rule.override_patch or {}).get("target_level_override")
            if (
                isinstance(cur_lvl_cap, (int, float))
                and isinstance(cand_tgt_lvl, (int, float))
                and int(cand_tgt_lvl) > int(cur_lvl_cap)
            ):
                conflict = True

            if not conflict:
                cand_ident = rule.rule_id or rule.title
                comb = handler.assess(environments=cur_envs, strategies=cur_strats + [cand_ident])
                for ck in (
                    "bench_constraint_conflict",
                    "leftmost_bench_conflict",
                    "equipment_uniqueness_conflict",
                ):
                    if comb.behavior_flags.get(ck) and not cur_assess.behavior_flags.get(ck):
                        conflict = True
                        break

            if conflict:
                penalty -= 40.0
                tags.append("与已选环境/策略冲突(-40)")
    except Exception as exc:
        logger.debug("策略防踩坑评估异常: %s", exc)
    return penalty, tags


def _execute_three_card_select(
    node: BaseStateNode,
    ctx: PerceptionContext,
    executor: ActionExecutor,
    prefer_mode: str = "auto",
) -> ActionResult:
    """投资环境与投资策略统一双池 OCR 分流决策引擎（基于 RefreshQuotaThenPickFlow + PickTopKAndConfirmFlow）。"""
    refresh_state = _get_refresh_state(node)

    # 确认后淡出冷却：确认点击后的 ~2s 内绝不重复刷新/重入点击（防止动画帧误点免费刷新）
    cooldown_remaining = _confirm_cooldown_remaining(refresh_state)
    if cooldown_remaining > 0.0:
        mode = str(refresh_state.get("last_confirm_mode") or "").strip()
        if not mode:
            mode = "env" if prefer_mode == "env" else "strategy"
        logger.debug(
            "%s 确认后淡出冷却中（剩余 %.2fs），拦截免费刷新/重入点击", mode, cooldown_remaining
        )
        return ActionResult(
            success=True,
            action_type=f"{mode}_confirm_cooldown",
            message=f"{mode} 确认后淡出冷却中（剩余 {cooldown_remaining:.1f}s），拦截免费刷新与重入点击",
        )

    dets = getattr(ctx, "detections", []) or []
    cap_w, cap_h = get_ctx_resolution(ctx)
    eff_w = float(cap_w or 1920)
    eff_h = float(cap_h or 1080)
    raw_cards = (
        list(ctx.get_unique_cards("slot_shop"))
        if hasattr(ctx, "get_unique_cards")
        else [d for d in dets if d.get("class_name") == "slot_shop"]
    )
    cards = [c for c in raw_cards if not is_boss_preview_card(c, eff_w, eff_h)]
    cards.sort(key=card_left_axis)
    extract_slots_ocr_if_needed(cards, ctx)

    refresh_btns = [d for d in dets if d.get("class_name") == "btn_refresh"]
    refresh_btns.sort(key=card_left_axis)
    confirm_btn = find_confirm_target(ctx)

    node_matcher = getattr(node, "matcher", None)
    from core.season.strategy_matcher import StrategyMatcher

    env_matcher, strat_matcher = _get_dual_matchers(
        node_matcher if isinstance(node_matcher, EnvironmentMatcher) else None,
        node_matcher if isinstance(node_matcher, StrategyMatcher) else None,
    )

    policy_engine = getattr(node, "policy_engine", None)
    board_ledger = getattr(node, "board_ledger", None)
    main_bond = getattr(policy_engine, "main_bond", "") if policy_engine else ""
    sec_bonds = getattr(policy_engine, "secondary_bonds", []) if policy_engine else []
    active_roles = set(board_ledger.get_all_active_units()) if board_ledger else set()

    env_wishlist_targets: Set[str] = set()
    strat_wishlist_targets: Set[str] = set()
    if policy_engine is not None:
        from core.state_machine.session_store import (
            expand_environment_identifiers,
            expand_strategy_identifiers,
        )

        env_overrides = getattr(policy_engine, "client_override_environments", None) or []
        env_wishlist_targets = set(expand_environment_identifiers(env_overrides))
        strat_overrides = getattr(policy_engine, "client_override_strategies", None) or []
        strat_wishlist_targets = set(expand_strategy_identifiers(strat_overrides))

    env_scored: List[Dict[str, Any]] = []
    strat_scored: List[Dict[str, Any]] = []
    total_env_conf = 0.0
    total_strat_conf = 0.0

    # 准备阵容推理模型上下文（供投资环境 & 投资策略三选一联动加权）
    model_scorer = getattr(policy_engine, "lineup_model_scorer", None) if policy_engine is not None else None
    model_mctx: Dict[str, Any] = {}
    if model_scorer is not None and getattr(model_scorer, "has_guides", False):
        try:
            from core.decision.lineup_model_scorer import collect_live_match_context

            model_mctx = collect_live_match_context(policy_engine)
        except Exception:
            model_mctx = {}

    for c in cards:
        raw_text = _get_card_ocr_text(c, ctx)
        tokens = ctx.get_tokens_in_box(c.get("box", [])) if hasattr(ctx, "get_tokens_in_box") else None

        env_info, env_conf = env_matcher.match(raw_text, tokens=tokens)
        total_env_conf += float(env_conf)
        e_tier = env_info.get("tier", "T2") if env_info else "T2"
        e_weight = (
            float(env_info.get("weight", GLOBAL_SETTINGS.strategy.env_default_base_score_node))
            if env_info
            else GLOBAL_SETTINGS.strategy.env_default_base_score_node
        )
        e_title = env_info.get("title", raw_text or "环境卡") if env_info else (raw_text or "环境卡")
        e_tags: List[str] = []
        if model_scorer is not None and getattr(model_scorer, "has_guides", False) and hasattr(model_scorer, "score_investment_environment"):
            try:
                e_model_bonus, e_model_tags = model_scorer.score_investment_environment(
                    e_title,
                    raw_text,
                    owned_roles=list(active_roles),
                    stage_plane=model_mctx.get("stage_plane", 1),
                    strategies=model_mctx.get("strategies", ()),
                    items=model_mctx.get("items", ()),
                    main_bond=main_bond,
                )
                if abs(e_model_bonus) > 1e-6:
                    e_weight += float(e_model_bonus)
                    e_tags.extend(e_model_tags)
            except Exception:
                pass
        if env_wishlist_targets and (
            e_title in env_wishlist_targets
            or any(w in e_title or (raw_text and w in raw_text) for w in env_wishlist_targets)
        ):
            e_weight += GLOBAL_SETTINGS.strategy.target_strategy_bonus
            e_tags.append("心愿目标")
        e_id = str(env_info.get("content_id") or e_title) if env_info else e_title
        env_scored.append({
            "card": c,
            "title": e_title,
            "id": e_id,
            "tier": e_tier,
            "score": e_weight,
            "conf": env_conf,
            "tags": e_tags,
        })

        strat_info, strat_conf = strat_matcher.match(raw_text, tokens=tokens)
        total_strat_conf += float(strat_conf)
        s_tier = strat_info.get("tier", "T2") if strat_info else "T2"
        s_weight = (
            float(strat_info.get("weight", GLOBAL_SETTINGS.strategy.strat_default_base_score))
            if strat_info
            else GLOBAL_SETTINGS.strategy.strat_default_base_score
        )
        s_title = strat_info.get("title", raw_text or "策略卡") if strat_info else (raw_text or "策略卡")
        s_id = str(strat_info.get("content_id") or s_title) if strat_info else s_title

        synergy_score, synergy_tags = _calc_strat_synergy(raw_text, active_roles, main_bond, sec_bonds)
        impact_penalty, impact_tags = _calc_strat_impact_penalty(s_id, s_title, main_bond, sec_bonds)
        synergy_score += impact_penalty
        synergy_tags.extend(impact_tags)
        if model_scorer is not None and getattr(model_scorer, "has_guides", False) and hasattr(model_scorer, "score_investment_strategy"):
            try:
                s_model_bonus, s_model_tags = model_scorer.score_investment_strategy(
                    s_title,
                    raw_text,
                    owned_roles=list(active_roles),
                    stage_plane=model_mctx.get("stage_plane", 1),
                    environment=model_mctx.get("environment", ""),
                    strategies=model_mctx.get("strategies", ()),
                    items=model_mctx.get("items", ()),
                    main_bond=main_bond,
                )
                if abs(s_model_bonus) > 1e-6:
                    synergy_score += float(s_model_bonus)
                    synergy_tags.extend(s_model_tags)
            except Exception:
                pass
        if strat_wishlist_targets and (
            s_title in strat_wishlist_targets
            or any(w in s_title or (raw_text and w in raw_text) for w in strat_wishlist_targets)
        ):
            synergy_score += GLOBAL_SETTINGS.strategy.target_strategy_bonus
            synergy_tags.append("心愿目标")
        strat_scored.append({
            "card": c,
            "title": s_title,
            "id": s_id,
            "tier": s_tier,
            "score": s_weight + synergy_score,
            "synergy_tags": synergy_tags,
            "conf": strat_conf,
        })

    min_conf = GLOBAL_SETTINGS.strategy.dual_pool_min_conf
    if len(refresh_btns) >= 2 or refresh_state.get("in_strat_flow"):
        is_strategy_mode = True
    elif total_strat_conf > total_env_conf and total_strat_conf >= min_conf:
        is_strategy_mode = True
    elif total_env_conf > total_strat_conf and total_env_conf >= min_conf:
        is_strategy_mode = False
    else:
        is_strategy_mode = prefer_mode == "strategy"

    has_real_frame = (
        getattr(ctx, "frame", None) is not None
        and getattr(ctx.frame, "size", 0) > 0
        and bool(np.any(ctx.frame))
    )

    if is_strategy_mode:
        strat_res = _run_strategy_flow(
            ctx,
            executor,
            cards,
            refresh_btns,
            confirm_btn,
            strat_scored,
            refresh_state,
            has_real_frame,
        )
        if strat_res.action_type == "strategy_selected" and confirm_btn is not None:
            _mark_three_card_confirm(refresh_state, "strategy")
        return strat_res
    env_res = _run_env_flow(
        ctx,
        executor,
        cards,
        refresh_btns,
        confirm_btn,
        env_scored,
        refresh_state,
        has_real_frame,
    )
    if env_res.action_type == "env_selected" and confirm_btn is not None:
        _mark_three_card_confirm(refresh_state, "env")
    return env_res


def _run_strategy_flow(
    ctx: PerceptionContext,
    executor: ActionExecutor,
    cards: List[Dict[str, Any]],
    refresh_btns: List[Dict[str, Any]],
    confirm_btn: Optional[Dict[str, Any]],
    strat_scored: List[Dict[str, Any]],
    refresh_state: Dict[str, Any],
    has_real_frame: bool,
) -> ActionResult:
    refreshed_cols = refresh_state.setdefault("strat_refreshed_cols", set())
    cur_ref_cnt = len(refreshed_cols)
    refresh_state["strat_refresh_count"] = cur_ref_cnt
    max_strat_ref = int(getattr(GLOBAL_SETTINGS.strategy, "max_strategy_refreshes", 3) or 3)

    cap_w, _cap_h = get_ctx_resolution(ctx)
    keep_threshold = float(getattr(GLOBAL_SETTINGS.strategy, "strat_high_tier_score", 85.0))
    available_unrefreshed: List[Tuple[int, Dict[str, Any]]] = []
    if cur_ref_cnt < max_strat_ref and refresh_btns:
        btn_col_pairs = [(_get_refresh_button_col(b, cards, cap_w), b) for b in refresh_btns]
        eligible: List[Tuple[float, int, Dict[str, Any]]] = []
        for col, b in btn_col_pairs:
            if col in refreshed_cols:
                continue
            entry = strat_scored[col] if 0 <= col < len(strat_scored) else None
            is_wishlist = bool(entry and "心愿目标" in (entry.get("synergy_tags") or ()))
            col_score = float(entry.get("score", 0.0)) if entry else 0.0
            if is_wishlist or col_score >= keep_threshold:
                continue
            eligible.append((col_score, col, b))
        eligible.sort(key=lambda item: (item[0], item[1]))
        available_unrefreshed = [(col, b) for _sc, col, b in eligible]

    strat_by_id = {id(entry["card"]): entry for entry in strat_scored}
    refresh_col_holder: Dict[str, int] = {}

    def _quota_resolver(_c: PerceptionContext) -> int:
        return 1 if available_unrefreshed else 0

    def _refresh_locator(_c: PerceptionContext, _cands: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not available_unrefreshed:
            return None
        target_col, target_btn = available_unrefreshed[0]
        refresh_col_holder["col"] = target_col
        return target_btn

    def _on_refreshed(_btn: Dict[str, Any], _c: PerceptionContext) -> None:
        col = refresh_col_holder.get("col", 0)
        refreshed_cols.add(col)
        refresh_state["strat_refresh_count"] = len(refreshed_cols)
        refresh_state["in_strat_flow"] = True

    def _on_complete(
        selected: Sequence[Dict[str, Any]],
        _c: PerceptionContext,
        _exe: ActionExecutor,
    ) -> None:
        if (confirm_btn is not None) or (not has_real_frame):
            _reset_three_card_refresh_state(refresh_state)
            if selected:
                best = strat_by_id.get(id(selected[0]))
                if best is not None:
                    try:
                        from core.state_machine.match_state import GLOBAL_MATCH_STATE

                        if hasattr(GLOBAL_MATCH_STATE, "add_investment_strategy"):
                            GLOBAL_MATCH_STATE.add_investment_strategy(best.get("id") or best["title"])
                    except Exception:
                        pass

    pick_flow = PickTopKAndConfirmFlow(
        scanner=lambda _c: [entry["card"] for entry in strat_scored],
        scorer=lambda card, _c: float((strat_by_id.get(id(card)) or {}).get("score", 0.0)),
        top_k=1,
        confirm_locator=lambda _c: confirm_btn,
        on_complete=_on_complete,
        dedup_same_button=False,
        refresh_state=refresh_state,
        idle_action_type="strategy_idle",
        picked_action_type="strategy_selected",
        failed_action_type="strategy_click_failed",
    )
    flow = RefreshQuotaThenPickFlow(
        scanner=lambda _c: cards,
        scorer=lambda card, _c: float((strat_by_id.get(id(card)) or {}).get("score", 0.0)),
        quota_resolver=_quota_resolver,
        refresh_locator=_refresh_locator,
        pick_flow=pick_flow,
        force_exhaust_quota=True,
        on_refreshed=_on_refreshed,
        idle_action_type="strategy_idle",
        refreshed_action_type="strategy_refreshed",
        refresh_failed_action_type="strategy_refresh_failed",
        picked_action_type="strategy_selected",
    )
    res = flow.run_detailed(ctx, executor)
    if res.refreshed:
        target_col = refresh_col_holder.get("col", 0)
        return ActionResult(
            success=True,
            action_type="strategy_refreshed",
            message=f"策略免费刷新：依次点击第{target_col + 1}个刷新按钮 (累计 {len(refreshed_cols)}/{max_strat_ref})",
        )
    if res.action_type == "strategy_refresh_failed":
        return ActionResult(
            success=False,
            action_type="strategy_refresh_failed",
            message="策略刷新按钮坐标无效或点击失败",
        )
    if not res.success:
        if not strat_scored and confirm_btn is not None:
            return ActionResult(
                success=False,
                action_type="strategy_confirm_failed",
                message="直接确认策略卡点击失败",
            )
        ranked = sorted(strat_scored, key=lambda sc: sc["score"], reverse=True)
        best_title = ranked[0]["title"] if ranked else "策略卡"
        return ActionResult(
            success=False,
            action_type="strategy_click_failed",
            message=f"点击策略卡【{best_title}】或确认按钮失败",
        )
    if res.selected_candidates:
        best = strat_by_id.get(id(res.selected_candidates[0])) or strat_scored[0]
        tag_desc = " ".join(best["synergy_tags"]) if best.get("synergy_tags") else "基础高权重"
        return ActionResult(
            success=True,
            action_type="strategy_selected",
            message=f"已选择策略【{best['title']}】(包含{tag_desc})并确认",
        )
    if res.action_type == "strategy_selected":
        return ActionResult(success=True, action_type="strategy_selected", message="直接确认策略卡")
    return ActionResult(success=True, action_type="strategy_idle", message="等待策略卡")


def _run_env_flow(
    ctx: PerceptionContext,
    executor: ActionExecutor,
    cards: List[Dict[str, Any]],
    refresh_btns: List[Dict[str, Any]],
    confirm_btn: Optional[Dict[str, Any]],
    env_scored: List[Dict[str, Any]],
    refresh_state: Dict[str, Any],
    has_real_frame: bool,
) -> ActionResult:
    cur_env_ref_cnt = int(refresh_state.get("env_refresh_count", 0))
    max_env_ref = int(getattr(GLOBAL_SETTINGS.strategy, "max_env_refreshes", 1) or 1)
    min_accept = float(getattr(GLOBAL_SETTINGS.strategy, "env_high_tier_score", 95.0))
    has_wishlist = any("心愿目标" in (entry.get("tags") or ()) for entry in env_scored)
    env_by_id = {id(entry["card"]): entry for entry in env_scored}

    def _quota_resolver(_c: PerceptionContext) -> int:
        if has_wishlist:
            return 0
        return 1 if (refresh_btns and cur_env_ref_cnt < max_env_ref) else 0

    def _refresh_locator(_c: PerceptionContext, _cands: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        return refresh_btns[0] if refresh_btns else None

    def _on_refreshed(_btn: Dict[str, Any], _c: PerceptionContext) -> None:
        refresh_state["env_refresh_count"] = cur_env_ref_cnt + 1

    def _on_complete(
        selected: Sequence[Dict[str, Any]],
        _c: PerceptionContext,
        _exe: ActionExecutor,
    ) -> None:
        if (confirm_btn is not None) or (not has_real_frame):
            _reset_three_card_refresh_state(refresh_state)
            if selected:
                best = env_by_id.get(id(selected[0]))
                if best is not None:
                    try:
                        from core.state_machine.match_state import GLOBAL_MATCH_STATE

                        env_val = best.get("id") or best["title"]
                        if hasattr(GLOBAL_MATCH_STATE, "add_investment_environment"):
                            GLOBAL_MATCH_STATE.add_investment_environment(env_val)
                        elif hasattr(GLOBAL_MATCH_STATE, "set_investment_environment"):
                            GLOBAL_MATCH_STATE.set_investment_environment(env_val)
                    except Exception:
                        pass

    pick_flow = PickTopKAndConfirmFlow(
        scanner=lambda _c: [entry["card"] for entry in env_scored],
        scorer=lambda card, _c: float((env_by_id.get(id(card)) or {}).get("score", 0.0)),
        top_k=1,
        confirm_locator=lambda _c: confirm_btn,
        on_complete=_on_complete,
        dedup_same_button=False,
        refresh_state=refresh_state,
        idle_action_type="env_idle",
        picked_action_type="env_selected",
        failed_action_type="env_click_failed",
    )
    flow = RefreshQuotaThenPickFlow(
        scanner=lambda _c: cards,
        scorer=lambda card, _c: float((env_by_id.get(id(card)) or {}).get("score", 0.0)),
        quota_resolver=_quota_resolver,
        refresh_locator=_refresh_locator,
        pick_flow=pick_flow,
        min_accept_score=min_accept,
        force_exhaust_quota=False,
        on_refreshed=_on_refreshed,
        idle_action_type="env_idle",
        refreshed_action_type="env_refreshed",
        refresh_failed_action_type="env_refresh_failed",
        picked_action_type="env_selected",
    )
    res = flow.run_detailed(ctx, executor)
    if res.refreshed:
        return ActionResult(
            success=True,
            action_type="env_refreshed",
            message="投资环境执行 1 次免费刷新后重新识别",
        )
    if res.action_type == "env_refresh_failed":
        return ActionResult(
            success=False,
            action_type="env_refresh_failed",
            message="环境刷新按钮坐标无效或点击失败",
        )
    if not res.success:
        if not env_scored and confirm_btn is not None:
            return ActionResult(
                success=False,
                action_type="env_confirm_failed",
                message="直接确认环境卡点击失败",
            )
        ranked = sorted(env_scored, key=lambda sc: sc["score"], reverse=True)
        best_title = ranked[0]["title"] if ranked else "环境卡"
        return ActionResult(
            success=False,
            action_type="env_click_failed",
            message=f"点击环境卡【{best_title}】或确认按钮失败",
        )
    if res.selected_candidates:
        best = env_by_id.get(id(res.selected_candidates[0])) or env_scored[0]
        return ActionResult(
            success=True,
            action_type="env_selected",
            message=f"环境选定：已选择最高权重环境卡【{best['title']}】({best['tier']})并确认",
        )
    if res.action_type == "env_selected":
        return ActionResult(success=True, action_type="env_selected", message="直接确认环境卡")
    return ActionResult(success=True, action_type="env_idle", message="等待环境卡")


__all__ = [
    "ThreeCardRefreshTracker",
    "_three_card_refresh_state",
    "_get_refresh_state",
    "_reset_shared_matchers",
    "_reset_three_card_refresh_state",
    "_get_card_ocr_text",
    "_calc_strat_synergy",
    "_get_dual_matchers",
    "_get_refresh_button_col",
    "_execute_three_card_select",
    "_mark_three_card_confirm",
    "_confirm_cooldown_remaining",
]
