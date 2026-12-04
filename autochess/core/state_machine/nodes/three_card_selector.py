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
from core.state_machine.subtasks import (card_left_axis, extract_slots_ocr_if_needed, find_confirm_target, get_ctx_resolution,)
from core.state_machine.subtasks.ocr_guards import extract_detection_ocr_text
logger = logging.getLogger("StateNodes.ThreeCardSelector"); DEFAULT_CONFIRM_COOLDOWN_S = 2.0
DEFAULT_STRAT_FLOW_TTL_S = 30.0
def _fresh_refresh_state() -> Dict[str, Any]: return {"env_refresh_count": 0, "strat_refresh_count": 0, "strat_refreshed_cols": set(), "strat_refreshed_centers": [], "in_strat_flow": False, "in_strat_flow_ts": 0.0, "last_clicked_card_center": None, "last_clicked_card_ts": 0.0, "last_confirm_ts": 0.0, "last_confirm_mode": "",}
def _confirm_cooldown_s() -> float:
    value = getattr(GLOBAL_SETTINGS.strategy, "confirm_cooldown_s", DEFAULT_CONFIRM_COOLDOWN_S)
    try: return max(0.0, float(value))
    except (TypeError, ValueError): return DEFAULT_CONFIRM_COOLDOWN_S
def _mark_three_card_confirm(refresh_state: Dict[str, Any], mode: str, ts: Optional[float] = None) -> None:
    if not isinstance(refresh_state, dict): return
    refresh_state["last_confirm_ts"] = float(ts if ts is not None else time.monotonic()); refresh_state["last_confirm_mode"] = str(mode or "")
def _strat_flow_ttl_s() -> float:
    value = getattr(GLOBAL_SETTINGS.strategy, "strat_flow_ttl_s", DEFAULT_STRAT_FLOW_TTL_S)
    try: return max(1.0, float(value))
    except (TypeError, ValueError): return DEFAULT_STRAT_FLOW_TTL_S
def _mark_in_strat_flow(refresh_state: Dict[str, Any], active: bool = True, ts: Optional[float] = None) -> None:
    if not isinstance(refresh_state, dict): return
    refresh_state["in_strat_flow"] = bool(active); refresh_state["in_strat_flow_ts"] = float(ts if ts is not None else time.monotonic()) if active else 0.0
def _in_strat_flow_active(refresh_state: Dict[str, Any], ts: Optional[float] = None) -> bool:
    if not isinstance(refresh_state, dict) or not refresh_state.get("in_strat_flow"): return False
    now = float(ts if ts is not None else time.monotonic()); since = float(refresh_state.get("in_strat_flow_ts", 0.0) or 0.0)
    if since <= 0.0: refresh_state["in_strat_flow_ts"] = now; return True
    if (now - since) > _strat_flow_ttl_s():
        refresh_state["in_strat_flow"] = False; refresh_state["in_strat_flow_ts"] = 0.0
        return False
    return True
def _confirm_cooldown_remaining(refresh_state: Dict[str, Any], ts: Optional[float] = None) -> float:
    if not isinstance(refresh_state, dict): return 0.0
    last_ts = float(refresh_state.get("last_confirm_ts", 0.0) or 0.0)
    if last_ts <= 0.0: return 0.0
    now = float(ts if ts is not None else time.monotonic()); return max(0.0, _confirm_cooldown_s() - (now - last_ts))
class ThreeCardRefreshTracker(dict):
    def __init__(self) -> None: super().__init__(); self.reset()
    def reset(self) -> None: self.update(_fresh_refresh_state())
_three_card_refresh_state: ThreeCardRefreshTracker = ThreeCardRefreshTracker()
def _get_refresh_state(target: Any = None) -> Dict[str, Any]:
    tracker = getattr(target, "refresh_tracker", None) if target is not None else None
    if isinstance(tracker, dict): return tracker
    if isinstance(target, dict): return target
    return _three_card_refresh_state
def _reset_shared_matchers() -> None:
    try:
        mgr = get_season_manager()
        if hasattr(mgr, "_env_matcher"): mgr._env_matcher = None
        if hasattr(mgr, "_strat_matcher"): mgr._strat_matcher = None
    except Exception: pass
def _reset_three_card_refresh_state(target: Any = None, preserve_confirm_cooldown: bool = True) -> None:
    tracker = _get_refresh_state(target); preserved_ts = 0.0; preserved_mode = ""
    if preserve_confirm_cooldown and isinstance(tracker, dict):
        try: preserved_ts = float(tracker.get("last_confirm_ts", 0.0) or 0.0)
        except (TypeError, ValueError): preserved_ts = 0.0
        preserved_mode = str(tracker.get("last_confirm_mode", "") or "")
    tracker.update(_fresh_refresh_state())
    if preserve_confirm_cooldown and preserved_ts > 0.0: tracker["last_confirm_ts"] = preserved_ts; tracker["last_confirm_mode"] = preserved_mode
def _get_card_ocr_text(card: Dict[str, Any], ctx: PerceptionContext) -> str:
    txt = ""
    for k in ("ocr_text", "text", "raw_text"):
        v = card.get(k)
        if v: txt = str(v).strip(); break
    if not txt:
        ocr_val = card.get("ocr")
        if isinstance(ocr_val, dict): txt = str(ocr_val.get("raw_text") or ocr_val.get("text") or "").strip()
        elif ocr_val: txt = str(ocr_val).strip()
    box = card.get("box", [])
    if not txt and hasattr(ctx, "get_tokens_in_box"):
        tokens = ctx.get_tokens_in_box(box); txt = " ".join(t.get("text", "") for t in tokens if t.get("text")) if tokens else txt
    if not txt and hasattr(ctx, "get_text_in_box"): txt = ctx.get_text_in_box(box)
    return txt.strip()
def _calc_strat_synergy(raw_text: str, active_roles: set[str], main_bond: str, sec_bonds: List[str]) -> Tuple[float, List[str]]:
    score = 0.0; tags: List[str] = []
    for r in active_roles:
        if r and r in raw_text:
            score += GLOBAL_SETTINGS.strategy.role_synergy_score; tags.append(f"主力角色【{r}】联动")
            break
    if main_bond and main_bond in raw_text: score += GLOBAL_SETTINGS.strategy.main_bond_synergy_score; tags.append(f"核心羁绊【{main_bond}】协同")
    for sb in sec_bonds:
        if sb and sb in raw_text:
            score += GLOBAL_SETTINGS.strategy.sec_bond_synergy_score; tags.append(f"次羁绊【{sb}】协同")
            break
    return score, tags
def _get_dual_matchers(env_m: Optional[Any] = None, strat_m: Optional[Any] = None) -> Tuple[Any, Any]: mgr = get_season_manager(); return (env_m if env_m is not None else mgr.environment_matcher, strat_m if strat_m is not None else mgr.strategy_matcher,)
def _det_cx(det: Dict[str, Any]) -> float:
    box = det.get("box") or [0, 0, 0, 0]
    if len(box) >= 4: return (box[0] + box[2]) / 2
    return float((det.get("center") or (0, 0))[0])
def _get_refresh_button_col(btn: Dict[str, Any], cards: List[Dict[str, Any]], cap_w: Optional[int]) -> int:
    btn_cx = _det_cx(btn)
    if len(cards) >= 2: best_col = min(range(len(cards)), key = lambda idx: abs(btn_cx - _det_cx(cards[idx]))); return min(best_col, 2)
    eff_w = (cap_w if (cap_w is not None and cap_w > 0) else int(getattr(getattr(GLOBAL_SETTINGS, "capture", None), "target_width", 1920))); ratio = btn_cx / eff_w
    if ratio < 0.45: return 0
    if ratio < 0.70: return 1
    return 2
def _calc_strat_impact_penalty(s_id: str, s_title: str, main_bond: str, sec_bonds: Sequence[str],) -> Tuple[float, List[str]]:
    penalty = 0.0; tags: List[str] = []
    try:
        from core.decision.investment_special_handler import get_investment_special_handler
        handler = get_investment_special_handler(); rule = None
        for ident in (s_id, s_title):
            if ident:
                rule = handler.match_rule(ident, source_type = "strategy")
                if rule is not None: break
        if rule is None:
            for ident in (s_id, s_title):
                if ident:
                    rule = handler.match_rule(ident)
                    if rule is not None: break
        if rule is None: return 0.0, []
        patch = rule.override_patch or {}; flags = rule.behavior_flags or {}
        if rule.bond_biases and main_bond:
            my_bonds = {str(main_bond).strip()} | {str(b).strip() for b in (sec_bonds or ()) if str(b).strip()}
            if not any(b in my_bonds and float(v) > 0 for b, v in rule.bond_biases.items()): penalty -= 25.0; tags.append("非本体系羁绊偏置(-25)")
        from core.state_machine.match_state import GLOBAL_MATCH_STATE
        cur_envs = [str(e).strip() for e in (getattr(GLOBAL_MATCH_STATE, "investment_environments", None) or ()) if str(e).strip()]
        single_env = getattr(GLOBAL_MATCH_STATE, "investment_environment", None)
        if not cur_envs and single_env: cur_envs = [str(single_env).strip()]
        cur_strats = [str(s).strip() for s in (getattr(GLOBAL_MATCH_STATE, "investment_strategies", ()) or ()) if str(s).strip()]
        if cur_envs or cur_strats:
            cur_assess = handler.assess(environments = cur_envs, strategies = cur_strats); cur_patch = cur_assess.override_patch
            cur_flags = cur_assess.behavior_flags; cur_no_interest = bool(cur_flags.get("no_interest")) or (cur_patch.interest_cap_override == 0)
            cand_raises = (int(patch.get("interest_cap_override") or 0) > 0 or bool(flags.get("interest_cap_boost")) or int(flags.get("interest_cap_gold") or 0) > 50); cur_raises = (int(cur_patch.interest_cap_override or 0) > 50 or bool(cur_flags.get("interest_cap_boost")) or int(cur_flags.get("interest_cap_gold") or 0) > 50)
            cand_no_interest = bool(flags.get("no_interest")) or (patch.get("interest_cap_override") == 0); conflict = (cur_no_interest and cand_raises) or (cur_raises and cand_no_interest)
            cur_shop_disabled = bool(cur_patch.combat_bidding_overrides.get("disable_shop_open", False)); cand_reroll = (patch.get("reroll_cost_override") is not None or bool(flags.get("prefer_active_reroll")) or bool(flags.get("free_refreshes_granted")))
            if cur_shop_disabled and cand_reroll: conflict = True
            cur_lvl_cap = cur_flags.get("max_level_cap"); cand_tgt_lvl = patch.get("target_level_override")
            if (isinstance(cur_lvl_cap, (int, float)) and isinstance(cand_tgt_lvl, (int, float)) and int(cand_tgt_lvl) > int(cur_lvl_cap)): conflict = True
            if not conflict:
                comb = handler.assess(environments = cur_envs, strategies = cur_strats + [rule.rule_id or rule.title])
                for ck in ("bench_constraint_conflict", "leftmost_bench_conflict", "equipment_uniqueness_conflict",):
                    if comb.behavior_flags.get(ck) and not cur_flags.get(ck): conflict = True; break
            if conflict: penalty -= 40.0; tags.append("与已选环境/策略冲突(-40)")
    except Exception as exc: logger.debug("策略防踩坑评估异常: %s", exc)
    return penalty, tags
def _env_entry(card, raw_text, tokens, matcher, model_scorer, model_ctx, active_roles, main_bond, wishlist):
    info, conf = matcher.match (raw_text, tokens = tokens); tier = info.get("tier", "T2") if info else "T2"
    weight = (float(info.get("weight", GLOBAL_SETTINGS.strategy.env_default_base_score_node)) if info else GLOBAL_SETTINGS.strategy.env_default_base_score_node); title = info.get("title", raw_text or "环境卡") if info else (raw_text or "环境卡")
    tags: List[str] = []
    if model_scorer is not None and getattr(model_scorer, "has_guides", False) and hasattr(model_scorer, "score_investment_environment"):
        try:
            bonus, bonus_tags = model_scorer.score_investment_environment(title, raw_text, owned_roles = list(active_roles), stage_plane = model_ctx.get("stage_plane", 1), strategies = model_ctx.get("strategies", ()), items = model_ctx.get("items", ()), main_bond = main_bond,)
            if abs(bonus) > 1e-6: weight += float(bonus); tags.extend(bonus_tags)
        except Exception: pass
    if wishlist and (title in wishlist or any(w in title or (raw_text and w in raw_text) for w in wishlist)): weight += GLOBAL_SETTINGS.strategy.target_strategy_bonus; tags.append("心愿目标")
    entry = {"card": card, "title": title, "id": str(info.get("content_id") or title) if info else title, "tier": tier, "score": weight, "conf": conf, "tags": tags,}; return entry, conf
def _strat_entry(card, raw_text, tokens, matcher, model_scorer, model_ctx, active_roles, main_bond, sec_bonds, wishlist,):
    info, conf = matcher.match (raw_text, tokens = tokens); tier = info.get("tier", "T2") if info else "T2"
    weight = (float(info.get("weight", GLOBAL_SETTINGS.strategy.strat_default_base_score)) if info else GLOBAL_SETTINGS.strategy.strat_default_base_score); title = info.get("title", raw_text or "策略卡") if info else (raw_text or "策略卡")
    sid = str(info.get("content_id") or title) if info else title; synergy, tags = _calc_strat_synergy(raw_text, active_roles, main_bond, sec_bonds)
    impact_penalty, impact_tags = _calc_strat_impact_penalty(sid, title, main_bond, sec_bonds); synergy += impact_penalty
    tags.extend(impact_tags)
    if model_scorer is not None and getattr(model_scorer, "has_guides", False) and hasattr(model_scorer, "score_investment_strategy"):
        try:
            bonus, bonus_tags = model_scorer.score_investment_strategy(title, raw_text, owned_roles = list(active_roles), stage_plane = model_ctx.get("stage_plane", 1), environment = model_ctx.get("environment", ""), strategies = model_ctx.get("strategies", ()), items = model_ctx.get("items", ()), main_bond = main_bond,)
            if abs(bonus) > 1e-6: synergy += float(bonus); tags.extend(bonus_tags)
        except Exception: pass
    if wishlist and (title in wishlist or any(w in title or (raw_text and w in raw_text) for w in wishlist)): synergy += GLOBAL_SETTINGS.strategy.target_strategy_bonus; tags.append("心愿目标")
    entry = {"card": card, "title": title, "id": sid, "tier": tier, "score": weight + synergy, "synergy_tags": tags, "conf": conf,}; return entry, conf
def _execute_three_card_select(node: BaseStateNode, ctx: PerceptionContext, executor: ActionExecutor, prefer_mode: str = "auto",) -> ActionResult:
    refresh_state = _get_refresh_state(node); cooldown_remaining = _confirm_cooldown_remaining(refresh_state)
    if cooldown_remaining > 0.0:
        mode = str(refresh_state.get("last_confirm_mode") or "").strip()
        if not mode: mode = "env" if prefer_mode == "env" else "strategy"
        logger.debug("%s 确认后淡出冷却中（剩余 %.2fs），拦截免费刷新/重入点击", mode, cooldown_remaining); return ActionResult(success = True, action_type = f"{mode}_confirm_cooldown", message = f"{mode} 确认后淡出冷却中（剩余 {cooldown_remaining:.1f}s），拦截免费刷新与重入点击",)
    dets = getattr(ctx, "detections", []) or []; cap_w, cap_h = get_ctx_resolution(ctx)
    eff_w = float(cap_w or 1920); eff_h = float(cap_h or 1080)
    raw_cards = (list(ctx.get_unique_cards("slot_shop")) if hasattr(ctx, "get_unique_cards") else [d for d in dets if d.get("class_name") == "slot_shop"]); cards = [c for c in raw_cards if not is_boss_preview_card(c, eff_w, eff_h)]
    cards.sort(key = card_left_axis); extract_slots_ocr_if_needed(cards, ctx)
    refresh_btns = [d for d in dets if d.get("class_name") == "btn_refresh"]; refresh_btns.sort(key = card_left_axis)
    confirm_btn = find_confirm_target(ctx); node_matcher = getattr(node, "matcher", None)
    from core.season.strategy_matcher import StrategyMatcher
    env_matcher, strat_matcher = _get_dual_matchers(node_matcher if isinstance(node_matcher, EnvironmentMatcher) else None, node_matcher if isinstance(node_matcher, StrategyMatcher) else None,); policy_engine = getattr(node, "policy_engine", None)
    board_ledger = getattr(node, "board_ledger", None); main_bond = getattr(policy_engine, "main_bond", "") if policy_engine else ""
    sec_bonds = getattr(policy_engine, "secondary_bonds", []) if policy_engine else []; active_roles = set(board_ledger.get_all_active_units()) if board_ledger else set()
    env_wishlist_targets: Set[str] = set(); strat_wishlist_targets: Set[str] = set()
    if policy_engine is not None:
        from core.state_machine.session_store import (expand_environment_identifiers, expand_strategy_identifiers,)
        env_overrides = getattr(policy_engine, "client_override_environments", None) or []; env_wishlist_targets = set(expand_environment_identifiers(env_overrides))
        strat_overrides = getattr(policy_engine, "client_override_strategies", None) or []; strat_wishlist_targets = set(expand_strategy_identifiers(strat_overrides))
    env_scored: List[Dict[str, Any]] = []; strat_scored: List[Dict[str, Any]] = []; total_env_conf = 0.0; total_strat_conf = 0.0
    model_scorer = getattr(policy_engine, "lineup_model_scorer", None) if policy_engine is not None else None; model_mctx: Dict[str, Any] = {}
    if model_scorer is not None and getattr(model_scorer, "has_guides", False):
        try:
            from core.decision.lineup_model_scorer import collect_live_match_context
            model_mctx = collect_live_match_context(policy_engine)
        except Exception: model_mctx = {}
    for c in cards:
        raw_text = _get_card_ocr_text(c, ctx); tokens = ctx.get_tokens_in_box(c.get("box", [])) if hasattr(ctx, "get_tokens_in_box") else None
        entry, env_conf = _env_entry(c, raw_text, tokens, env_matcher, model_scorer, model_mctx, active_roles, main_bond, env_wishlist_targets,); total_env_conf += float(env_conf)
        env_scored.append(entry); entry, strat_conf = _strat_entry(c, raw_text, tokens, strat_matcher, model_scorer, model_mctx, active_roles, main_bond, sec_bonds, strat_wishlist_targets,)
        total_strat_conf += float(strat_conf); strat_scored.append(entry)
    min_conf = GLOBAL_SETTINGS.strategy.dual_pool_min_conf
    if len(refresh_btns) >= 2 or _in_strat_flow_active(refresh_state): is_strategy_mode = True
    elif total_strat_conf > total_env_conf and total_strat_conf >= min_conf: is_strategy_mode = True
    elif total_env_conf > total_strat_conf and total_env_conf >= min_conf: is_strategy_mode = False
    else: is_strategy_mode = prefer_mode == "strategy"
    has_real_frame = (getattr(ctx, "frame", None) is not None and getattr(ctx.frame, "size", 0) > 0 and bool(np.any(ctx.frame)))
    if is_strategy_mode:
        strat_res = _run_strategy_flow(ctx, executor, cards, refresh_btns, confirm_btn, strat_scored, refresh_state, has_real_frame,)
        if strat_res.action_type == "strategy_selected" and confirm_btn is not None: _mark_three_card_confirm(refresh_state, "strategy")
        return strat_res
    env_res = _run_env_flow(ctx, executor, cards, refresh_btns, confirm_btn, env_scored, refresh_state, has_real_frame,)
    if env_res.action_type == "env_selected" and confirm_btn is not None: _mark_three_card_confirm(refresh_state, "env")
    return env_res
def _apply_env_selection(best: Dict[str, Any]) -> None:
    try:
        from core.state_machine.match_state import GLOBAL_MATCH_STATE
        env_val = best.get("id") or best["title"]
        if hasattr(GLOBAL_MATCH_STATE, "add_investment_environment"): GLOBAL_MATCH_STATE.add_investment_environment(env_val)
        elif hasattr(GLOBAL_MATCH_STATE, "set_investment_environment"): GLOBAL_MATCH_STATE.set_investment_environment(env_val)
    except Exception: pass
def _apply_strategy_selection(best: Dict[str, Any]) -> None:
    try:
        from core.state_machine.match_state import GLOBAL_MATCH_STATE
        if hasattr(GLOBAL_MATCH_STATE, "add_investment_strategy"): GLOBAL_MATCH_STATE.add_investment_strategy(best.get("id") or best["title"])
    except Exception: pass
def _make_on_complete(scored: Sequence[Dict[str, Any]], refresh_state: Dict[str, Any], confirm_btn: Optional[Dict[str, Any]], has_real_frame: bool, apply_selection,):
    by_id = {id(entry["card"]): entry for entry in scored}
    def _on_complete(selected: Sequence[Dict[str, Any]], _c: PerceptionContext, _exe: ActionExecutor) -> None:
        if confirm_btn is None and has_real_frame: return
        _reset_three_card_refresh_state(refresh_state)
        best = by_id.get(id(selected[0])) if selected else None
        if best is not None: apply_selection(best)
    return _on_complete
def _run_scored_flow(ctx: PerceptionContext, executor: ActionExecutor, cards: List[Dict[str, Any]], confirm_btn: Optional[Dict[str, Any]], scored: List[Dict[str, Any]], refresh_state: Dict[str, Any], has_real_frame: bool, *, prefix: str, quota_resolver, refresh_locator, on_refreshed, refreshed_msg, refresh_failed_msg: str, confirm_failed_msg: str, click_failed_msg, fallback_title: str, selected_msg, direct_confirm_msg: str, idle_msg: str, apply_selection, min_accept_score: Optional[float] = None,) -> ActionResult:
    by_id = {id(entry["card"]): entry for entry in scored}
    def _score(card: Dict[str, Any], _c: PerceptionContext) -> float: return float((by_id.get(id(card)) or {}).get("score", 0.0))
    pick_flow = PickTopKAndConfirmFlow(scanner = lambda _c: [entry["card"] for entry in scored], scorer = _score, top_k = 1, confirm_locator = lambda _c: confirm_btn, on_complete = _make_on_complete(scored, refresh_state, confirm_btn, has_real_frame, apply_selection), dedup_same_button = False, refresh_state = refresh_state, idle_action_type = f"{prefix}_idle", picked_action_type = f"{prefix}_selected", failed_action_type = f"{prefix}_click_failed",); flow_kwargs: Dict[str, Any] = dict(scanner = lambda _c: cards, scorer = _score, quota_resolver = quota_resolver, refresh_locator = refresh_locator, pick_flow = pick_flow, force_exhaust_quota = prefix == "strategy", on_refreshed = on_refreshed, idle_action_type = f"{prefix}_idle", refreshed_action_type = f"{prefix}_refreshed", refresh_failed_action_type = f"{prefix}_refresh_failed", picked_action_type = f"{prefix}_selected",)
    if min_accept_score is not None: flow_kwargs["min_accept_score"] = min_accept_score
    res = RefreshQuotaThenPickFlow(** flow_kwargs).run_detailed(ctx, executor)
    if res.refreshed: return ActionResult(success = True, action_type = f"{prefix}_refreshed", message = refreshed_msg())
    if res.action_type == f"{prefix}_refresh_failed": return ActionResult(success = False, action_type = f"{prefix}_refresh_failed", message = refresh_failed_msg)
    if not res.success:
        if not scored and confirm_btn is not None: return ActionResult(success = False, action_type = f"{prefix}_confirm_failed", message = confirm_failed_msg)
        ranked = sorted(scored, key = lambda sc: sc["score"], reverse = True); return ActionResult(success = False, action_type = f"{prefix}_click_failed", message = click_failed_msg(ranked[0]["title"] if ranked else fallback_title),)
    if res.selected_candidates: best = by_id.get(id(res.selected_candidates[0])) or scored[0]; return ActionResult(success = True, action_type = f"{prefix}_selected", message = selected_msg(best))
    if res.action_type == f"{prefix}_selected": return ActionResult(success = True, action_type = f"{prefix}_selected", message = direct_confirm_msg)
    return ActionResult(success = True, action_type = f"{prefix}_idle", message = idle_msg)
def _run_strategy_flow(ctx: PerceptionContext, executor: ActionExecutor, cards: List[Dict[str, Any]], refresh_btns: List[Dict[str, Any]], confirm_btn: Optional[Dict[str, Any]], strat_scored: List[Dict[str, Any]], refresh_state: Dict[str, Any], has_real_frame: bool,) -> ActionResult:
    refreshed_cols = refresh_state.setdefault("strat_refreshed_cols", set()); cur_ref_cnt = len(refreshed_cols)
    refresh_state["strat_refresh_count"] = cur_ref_cnt; max_strat_ref = int(getattr(GLOBAL_SETTINGS.strategy, "max_strategy_refreshes", 3) or 3)
    cap_w, _cap_h = get_ctx_resolution(ctx); keep_threshold = float(getattr(GLOBAL_SETTINGS.strategy, "strat_high_tier_score", 85.0))
    available_unrefreshed: List[Tuple[int, Dict[str, Any]]] = []
    if cur_ref_cnt < max_strat_ref and refresh_btns:
        eligible: List[Tuple[float, int, Dict[str, Any]]] = []
        for col, btn in [(_get_refresh_button_col(b, cards, cap_w), b) for b in refresh_btns]:
            if col in refreshed_cols: continue
            entry = strat_scored[col] if 0 <= col < len(strat_scored) else None; is_wishlist = bool(entry and "心愿目标" in (entry.get("synergy_tags") or ()))
            col_score = float(entry.get("score", 0.0)) if entry else 0.0
            if is_wishlist or col_score >= keep_threshold: continue
            eligible.append((col_score, col, btn))
        eligible.sort(key = lambda item: (item[0], item[1])); available_unrefreshed = [(col, btn) for _score, col, btn in eligible]
    refresh_col_holder: Dict[str, int] = {}
    def _quota_resolver(_c: PerceptionContext) -> int: return 1 if available_unrefreshed else 0
    def _refresh_locator(_c: PerceptionContext, _cands: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not available_unrefreshed: return None
        target_col, target_btn = available_unrefreshed[0]; refresh_col_holder["col"] = target_col
        return target_btn
    def _on_refreshed(_btn: Dict[str, Any], _c: PerceptionContext) -> None:
        refreshed_cols.add(refresh_col_holder.get("col", 0)); refresh_state["strat_refresh_count"] = len(refreshed_cols)
        _mark_in_strat_flow(refresh_state, True)
    def _refreshed_msg() -> str: target_col = refresh_col_holder.get("col", 0); return (f"策略免费刷新：依次点击第{target_col + 1}个刷新按钮 " f"(累计 {len(refreshed_cols)}/{max_strat_ref})")
    def _selected_msg(best: Dict[str, Any]) -> str: tag_desc = " ".join(best["synergy_tags"]) if best.get("synergy_tags") else "基础高权重"; return f"已选择策略【{best['title']}】(包含{tag_desc})并确认"
    return _run_scored_flow(ctx, executor, cards, confirm_btn, strat_scored, refresh_state, has_real_frame, prefix = "strategy", quota_resolver = _quota_resolver, refresh_locator = _refresh_locator, on_refreshed = _on_refreshed, refreshed_msg = _refreshed_msg, refresh_failed_msg = "策略刷新按钮坐标无效或点击失败", confirm_failed_msg = "直接确认策略卡点击失败", click_failed_msg = lambda title: f"点击策略卡【{title}】或确认按钮失败", fallback_title = "策略卡", selected_msg = _selected_msg, direct_confirm_msg = "直接确认策略卡", idle_msg = "等待策略卡", apply_selection = _apply_strategy_selection,)
def _run_env_flow(ctx: PerceptionContext, executor: ActionExecutor, cards: List[Dict[str, Any]], refresh_btns: List[Dict[str, Any]], confirm_btn: Optional[Dict[str, Any]], env_scored: List[Dict[str, Any]], refresh_state: Dict[str, Any], has_real_frame: bool,) -> ActionResult:
    cur_env_ref_cnt = int(refresh_state.get("env_refresh_count", 0)); max_env_ref = int(getattr(GLOBAL_SETTINGS.strategy, "max_env_refreshes", 1) or 1)
    min_accept = float(getattr(GLOBAL_SETTINGS.strategy, "env_high_tier_score", 95.0)); has_wishlist = any("心愿目标" in (entry.get("tags") or ()) for entry in env_scored)
    def _quota_resolver(_c: PerceptionContext) -> int:
        if has_wishlist: return 0
        return 1 if (refresh_btns and cur_env_ref_cnt < max_env_ref) else 0
    def _refresh_locator(_c: PerceptionContext, _cands: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]: return refresh_btns[0] if refresh_btns else None
    def _on_refreshed(_btn: Dict[str, Any], _c: PerceptionContext) -> None: refresh_state["env_refresh_count"] = cur_env_ref_cnt + 1
    return _run_scored_flow(ctx, executor, cards, confirm_btn, env_scored, refresh_state, has_real_frame, prefix="env", quota_resolver=_quota_resolver, refresh_locator=_refresh_locator,
        on_refreshed=_on_refreshed, refreshed_msg=lambda: "投资环境执行 1 次免费刷新后重新识别", refresh_failed_msg="环境刷新按钮坐标无效或点击失败", confirm_failed_msg="直接确认环境卡点击失败",
        click_failed_msg=lambda title: f"点击环境卡【{title}】或确认按钮失败", fallback_title="环境卡", direct_confirm_msg="直接确认环境卡", idle_msg="等待环境卡",
        selected_msg=lambda best: f"环境选定：已选择最高权重环境卡【{best['title']}】({best['tier']})并确认", apply_selection=_apply_env_selection, min_accept_score=min_accept)
__all__ = ["ThreeCardRefreshTracker", "_three_card_refresh_state", "_get_refresh_state", "_reset_shared_matchers", "_reset_three_card_refresh_state", "_get_card_ocr_text", "_calc_strat_synergy", "_get_dual_matchers", "_get_refresh_button_col", "_execute_three_card_select", "_mark_three_card_confirm", "_confirm_cooldown_remaining", "_mark_in_strat_flow", "_in_strat_flow_active",]
