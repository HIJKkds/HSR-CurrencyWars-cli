# -*- coding: utf-8 -*-
"""core/decision/rules/shop_rules.py - Layer III shop buy/refresh/star-upgrade/scoring rules."""
from __future__ import annotations

import logging; from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from core.decision._duck import _first, _get, _int; from core.decision.economy_willingness import classify_hp_tier, parse_stage_progress
from core.decision.mechanics.equipment_catalog import is_clickable_special_item; from core.decision.mechanics.ledger_models import count_effective_population
from core.decision.rules.synergy_and_role_rules import RoleValueFacts, RoleValuePolicy, compute_missing_role_gap_bonus; from core.infra.geometry import UILayoutAnchors
from core.settings import GLOBAL_SETTINGS, extract_slot_center

logger = logging.getLogger("ShopRules")

def _unit_star(unit: Any) -> int:
    return max(1, _int(_get(unit, "star", 1) or 1, 1))

def _raw_star(unit: Any) -> Any:
    return _get(unit, "star", 1) if isinstance(unit, dict) else (getattr(unit, "star", 1) or 1)

def _slot_empty(slot: Any) -> Any:
    is_empty = getattr(slot, "is_empty", None); return (not getattr(slot, "is_occupied", True) or not getattr(slot, "role_name", "")) if is_empty is None else is_empty

def _slot_occupied(engine: Any, slot: Any) -> bool:
    raw = engine._extract_unit_raw_name(slot)
    if raw and raw.strip().lower() != "empty": return True
    if not isinstance(slot, dict): return bool(getattr(slot, "is_occupied", False))
    return (slot.get("is_empty") is False and not slot.get("is_placeholder", False)) or bool(slot.get("is_occupied", False))

def _field_occupied(unit: Any) -> Any:
    if not isinstance(unit, dict): return getattr(unit, "is_occupied", False)
    return (not unit.get("is_empty", False)) and (unit.get("is_occupied", True) or unit.get("name") or unit.get("role_name"))

def _sustain_cost(engine: Any, raw: Any) -> int:
    """生存位费用：区分 0 费与缺失（缺失才回退默认 1），避免 0 费单位被抬成 1 费干扰升级判定。"""
    std_name = engine.resolve_role_name(raw) or raw
    raw_cost = engine._char_costs.get(std_name, None)
    if raw_cost is None: return 1
    try: return max(0, int(raw_cost))
    except (TypeError, ValueError): return 1

def _card_cost(engine: Any, card: Any, std_name: Any, default: int = 1) -> int:
    """卡面费用提取：显式 0 费（免费卡）与缺失 (None/空串) 必须区分，不能因 `or` 回退成默认费用。"""
    raw_cost = _get(card, "cost", None) if not isinstance(card, dict) else card.get("cost")
    if raw_cost is not None and not (isinstance(raw_cost, str) and not raw_cost.strip()):
        try:
            return max(0, int(float(raw_cost)))
        except (TypeError, ValueError):
            pass
    try:
        return max(0, int(engine._char_costs.get(std_name, default) or default))
    except (TypeError, ValueError):
        return int(default)

def _card_bonds(engine: Any, card: Dict[str, Any], std: Any, raw: Any) -> List[Any]:
    return list(card.get("bonds") or engine._get_effective_role_bonds(std, raw_input=raw))

def _is_wishlist(engine: Any, raw: Any, std: Any, card: Dict[str, Any]) -> bool:
    ov_chars, ov_bonds = engine.client_override_characters, engine.client_override_bonds
    if raw in ov_chars or std in ov_chars or engine._is_role_preferred_override(raw, std): return True
    return bool(ov_bonds and any(b in ov_bonds for b in _card_bonds(engine, card, std, raw)))

def _buy_action(item: Dict[str, Any], reason: str, **extra: Any) -> Dict[str, Any]:
    return {"action_type": "buy", "shop_index": item["index"], "role_name": item["role_name"], "center": item["center"], "box": item["box"], "cost": item["cost"], **extra, "reason": reason}

def _shop_result(action_type: str, reason: str, **extra: Any) -> Dict[str, Any]:
    return {"actions": [{"action_type": action_type, **extra, "reason": reason}], "buy_indices": []}

def _click_special_item(engine: Any, slots: Any, reason_fmt: str) -> Optional[Dict[str, Any]]:
    for slot in slots or ():
        cid = getattr(slot, "character_id", None) or getattr(slot, "role_name", ""); bbox = getattr(slot, "bbox", None) or getattr(slot, "box", None)
        if _slot_empty(slot) or getattr(slot, "low_confidence", False) or not is_clickable_special_item(cid) or not bbox: continue
        center = getattr(slot, "center", (0, 0))
        if not engine._click_allowed(center, whitelist=True, probe=True): continue
        slot_id, commit, reason = getattr(slot, "slot_id", 0), getattr(engine, "commit_click", None), reason_fmt.format(cid)
        if callable(commit): commit(center, whitelist=True)
        act = {"action": "click_item", "action_type": "click_item", "character_id": cid, "target_box": bbox, "box": bbox,
               "target": {"box": bbox, "center": center}, "slot_id": slot_id, "center": center, "reason": reason}
        return {"action": "click_item", "action_type": "click_item", "actions": [act], "character_id": cid, "target_box": bbox, "box": bbox, "slot_id": slot_id, "reason": reason}
    return None

def resolve_sell_anchor(ctx_obj: Any, settings: Any = None) -> Tuple[int, int]:
    cfg = settings or GLOBAL_SETTINGS; res = getattr(ctx_obj, "resolution", (1920, 1080)) if ctx_obj else (1920, 1080); ok = isinstance(res, (tuple, list)) and len(res) >= 2
    screen_w, screen_h = (int(res[0]) if ok and res[0] > 0 else 1920), (int(res[1]) if ok and res[1] > 0 else 1080)
    sell_pos = UILayoutAnchors.get_anchor_pos(cfg.ui.bench_zone_sell_left, screen_w, screen_h)
    if sell_pos == (0, 0): return (int(cfg.ui.sell_zone_fallback_x_ratio * screen_w), int(cfg.ui.sell_zone_fallback_y_ratio * screen_h))
    return sell_pos

def resolve_eval_stage(max_pop: int, cur_round: int, stage: Optional[str] = None) -> str:
    st_info = parse_stage_progress(stage)
    if st_info is not None:
        if st_info.plane <= 1: return "early"
        return "late" if st_info.plane >= 3 else "mid"
    if max_pop <= 5 or cur_round <= 4: return "early"
    return "late" if (max_pop >= 8 or cur_round >= 10) else "mid"

def get_bench_occupancy(engine: Any, ledger_or_bench: Any, settings: Any = None) -> Tuple[int, int]:
    cfg, ledger_cap = settings or GLOBAL_SETTINGS, None
    if hasattr(ledger_or_bench, "bench_slots"):
        slots, ledger_cap = list(ledger_or_bench.bench_slots), getattr(ledger_or_bench, "max_bench_capacity", None)
    elif isinstance(ledger_or_bench, (list, tuple)):
        slots = list(ledger_or_bench)
    else:
        return (0, 0)
    if not slots: return (0, int(ledger_cap)) if ledger_cap in (8, 9) else (0, max(1, int(cfg.bench.capacity_limit)))
    cap = (9 if len(slots) >= 9 else int(ledger_cap) if ledger_cap in (8, 9) else 8 if len(slots) == 8 else max(1, int(cfg.bench.capacity_limit)))
    return (sum(1 for s in slots if _slot_occupied(engine, s)), cap)

def count_existing_field_roles(occupied_field_units: Sequence[Any], ctx: Optional[Any] = None) -> int:
    ledger_cnt, live_cnt = sum(1 for f in (occupied_field_units or ()) if _field_occupied(f)), 0
    if ctx is not None and hasattr(ctx, "detections"):
        seen_centers: List[Tuple[int, int]] = []; tol = float(GLOBAL_SETTINGS.placement.cluster_tolerance)
        for d in getattr(ctx, "detections", ()) or ():
            if not isinstance(d, dict) or d.get("class_name") != "slot_front" or d.get("is_empty", False): continue
            pt = extract_slot_center(d)
            if pt != (0, 0) and any(abs(pt[0] - sx) <= tol and abs(pt[1] - sy) <= tol for sx, sy in seen_centers): continue
            if pt != (0, 0): seen_centers.append(pt)
            live_cnt += 1
    return max(ledger_cnt, live_cnt)

def resolve_live_stage(ctx_obj: Any = None, stage: Any = None) -> str:
    raw = stage
    if raw is None and ctx_obj is not None:
        extra = getattr(ctx_obj, "extra_info", None)
        if isinstance(extra, dict): raw = _first(extra, "stage_code", "stage", "_cached_stage_code")
    if raw is None:
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            raw = getattr(GLOBAL_MATCH_STATE, "stage", None)
        except Exception:
            raw = None
    return str(raw or "").strip()

def is_opening_save_gold_active(*, existing_field_count: int, effective_gold: int, cur_round: int, max_pop: int, stage: Optional[str] = None, shortage: int = 0, min_roles_threshold: int = 3) -> bool:
    if existing_field_count < min_roles_threshold or shortage > 0 or effective_gold >= 20: return False
    st_clean = str(stage or "").strip()
    if st_clean: return st_clean in ("1-1", "1-2")
    return cur_round <= 1 and max_pop <= 4

class ShopRules:
    @staticmethod
    def _resolve_effective_max_level_limit(engine: Any, settings: Any) -> int:
        base_limit = int(getattr(settings.shop, "max_pop_buy_exp_limit", 10) or 10); ov = getattr(engine, "special_overrides", None)
        cap_val = (getattr(ov, "combat_bidding_overrides", None) or {}).get("max_level_cap") if ov is not None else None
        if cap_val is None: return base_limit
        try:
            return max(1, min(base_limit, int(cap_val)))
        except (TypeError, ValueError):
            return base_limit

    @staticmethod
    def _evaluate_shop_refresh_or_exp(
        engine: Any, *, effective_gold: int, max_p: int, cur_p: Optional[int] = None, player_hp: int,
        stage: Optional[str] = None, occupied_field_units: List[Any], deployable_bench_std_names: Set[str],
        eff_tempo: str, settings: Any,
        bench_count: int = 0, primary_carry_star: int = 1, pair_count: int = 0,
        best_card_margin: float = -0.5, shop_buyable_good_count: int = 0,
        exp_progress: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        rm, ov = engine.runtime_modifiers, engine.special_overrides; ov_suppress = getattr(ov, "suppress_reroll_below_target", None) if ov is not None else None
        suppress_reroll = bool(ov_suppress) if ov_suppress is not None else ( bool(getattr(rm, "suppress_reroll_below_target", False)) if rm is not None else False)
        ov_target = getattr(ov, "target_level_override", None) if ov is not None else None
        target_level = int(ov_target) if ov_target is not None else (int(getattr(rm, "target_level", 9) or 9) if rm is not None else 9)
        raw_safe_hp = getattr(rm, "safe_hp_floor", None) if rm is not None else None; safe_hp_floor = int(raw_safe_hp) if raw_safe_hp is not None else 35
        amr = getattr(engine, "active_match_rules", None); combat_ov_shop = (getattr(ov, "combat_bidding_overrides", None) or {}) if ov is not None else {}
        flags = getattr(amr, "behavior_flags", None) if amr is not None and getattr(amr, "behavior_flags", None) else None
        flags = combat_ov_shop.get("investment_behavior_flags") if flags is None else flags
        if isinstance(flags, Mapping):
            raw_delta, raw_min_hp = flags.get("safe_hp_floor_delta"), flags.get("safe_hp_floor_min")
            if isinstance(raw_delta, (int, float)): safe_hp_floor = max(15, safe_hp_floor + int(raw_delta))
            if isinstance(raw_min_hp, (int, float)): safe_hp_floor = max(safe_hp_floor, int(raw_min_hp))
        reroll_cost, exp_mult = engine.get_effective_reroll_cost(), engine.get_effective_buy_exp_mult()
        roll_mult = float(engine.get_effective_roll_weight_mult()) if hasattr(engine, "get_effective_roll_weight_mult") else 1.0
        max_level_limit = ShopRules._resolve_effective_max_level_limit(engine, settings); stage_info = parse_stage_progress(stage)
        is_final_stage = bool(stage_info is not None and stage_info.is_final); hp_tier = classify_hp_tier(player_hp)

        def _intent(weight_multiplier: float, intent: str, extra_weight: float = 0.0) -> Any:
            return engine.check_gold_intention(effective_gold, field_units=occupied_field_units,
                                              extra_weight=extra_weight, weight_multiplier=weight_multiplier,
                                              hp=player_hp, stage=stage, max_pop=max_p, intent=intent)

        exp_clicks_needed = 0
        if isinstance(exp_progress, Mapping):
            try:
                exp_clicks_needed = max(0, int(exp_progress.get("clicks_to_level") or 0))
            except (TypeError, ValueError):
                exp_clicks_needed = 0
        interest_cap_eff = 50
        if hasattr(engine, "get_effective_interest_cap"):
            try:
                interest_cap_eff = max(0, int(engine.get_effective_interest_cap()))
            except (TypeError, ValueError):
                interest_cap_eff = 50

        def _compute_buy_exp_times(cost_per_click: int = 4) -> int:
            """结合 EXP 框 OCR 进度与不破息余钱，计算可一次性连续点击买经验的安全次数 (1..6)。"""
            c = max(1, int(cost_per_click or 4))
            if exp_clicks_needed <= 1:
                return 1
            max_affordable = effective_gold // c
            if max_affordable <= 1:
                return 1
            if is_final_stage or player_hp < 45 or interest_cap_eff <= 0:
                return max(1, min(6, exp_clicks_needed, max_affordable))
            # 健康血量：优先计算不跌破目标利息档的可用余钱（若余钱足够连点直接升级，或可不破当前 10 息档连点）
            cur_tier_floor = min(interest_cap_eff, (effective_gold // 10) * 10)
            surplus_clicks = max(0, (effective_gold - cur_tier_floor) // c)
            if is_fast_tempo:
                fast_floor = min(30, interest_cap_eff)
                surplus_clicks = max(surplus_clicks, max(0, (effective_gold - fast_floor) // c))
            return max(1, min(6, exp_clicks_needed, max_affordable, max(1, surplus_clicks)))

        is_fast_tempo = bool(suppress_reroll and target_level > max_p); effective_cur_p = int(cur_p) if cur_p is not None else len(occupied_field_units); field_full = effective_cur_p >= max_p > 0
        bench_waiting = len(deployable_bench_std_names) > 0 and effective_cur_p >= max_p
        exp_cost_val = 4
        if hasattr(engine, "get_effective_buy_exp_cost"):
            exp_cost_val = max(0, int(engine.get_effective_buy_exp_cost() or 4))
        can_buy_exp_legal = (not is_final_stage) and max_p < max_level_limit and effective_gold >= exp_cost_val and exp_mult > 0.0
        known_field_stars = [max(1, _unit_star(u)) for u in occupied_field_units if engine._extract_unit_raw_name(u) and not engine.is_placeholder_unit(u)]
        avg_board_star = (sum(known_field_stars) / float(len(known_field_stars))) if known_field_stars else 1.0
        lm_scorer = getattr(engine, "lineup_model_scorer", None)
        if lm_scorer is not None and getattr(lm_scorer, "has_economy_head", False):
            try:
                is_boss_node = bool(stage_info is not None and (stage_info.is_boss or stage_info.is_final))
                is_enc_node = bool(stage_info is not None and stage_info.is_encounter)
                stage_plane_val = int(stage_info.plane) if stage_info is not None else (1 if max_p <= 5 else (2 if max_p <= 7 else 3))
                econ = lm_scorer.predict_economy_action(
                    gold=int(effective_gold),
                    hp=int(player_hp),
                    stage_plane=stage_plane_val,
                    stage_code=str(stage or ""),
                    current_pop=int(effective_cur_p),
                    max_pop=int(max_p),
                    max_level=int(max_level_limit),
                    exp_cost=int(exp_cost_val),
                    reroll_cost=int(reroll_cost),
                    bench_count=int(bench_count),
                    deployable_bench_count=len(deployable_bench_std_names),
                    avg_board_star=float(avg_board_star),
                    primary_carry_star=int(primary_carry_star),
                    pair_count=int(pair_count),
                    is_boss_or_final=is_boss_node,
                    is_encounter=is_enc_node,
                    shop_open=True,
                    round_shop_opened=True,
                    shop_best_card_margin=float(best_card_margin),
                    shop_buyable_good_count=int(max(0, shop_buyable_good_count)),
                    allowed_actions=("hold_close", "buy_exp", "refresh_shop"),
                    can_buy_exp_override=bool(can_buy_exp_legal),
                    can_refresh_override=bool(effective_gold >= reroll_cost),
                )
                if isinstance(econ, dict):
                    act_choice = str(econ.get("action") or "hold_close")
                    conf = float(econ.get("confidence", 0.0) or 0.0)
                    probs = econ.get("probs") or {}
                    diag = (
                        f"v2.1 model economy(act={act_choice}, conf={conf:.2f}, gold={effective_gold}, "
                        f"exp={float(probs.get('buy_exp', 0.0)):.2f}, roll={float(probs.get('refresh_shop', 0.0)):.2f}, "
                        f"hold={float(probs.get('hold_close', 0.0)):.2f}, hp={player_hp}, pop={effective_cur_p}/{max_p}, "
                        f"star={avg_board_star:.2f}, pairs={pair_count}, good={shop_buyable_good_count})"
                    )
                    if act_choice == "buy_exp" and can_buy_exp_legal:
                        return _shop_result("buy_exp", diag, times=_compute_buy_exp_times(exp_cost_val))
                    if act_choice == "refresh_shop" and effective_gold >= reroll_cost:
                        return _shop_result("refresh_shop", diag, reroll_cost=reroll_cost)
                    return _shop_result("shop_close", diag)
            except Exception as exc:
                logger.debug("v2.2 economy head shop inference fallback: %s", exc)
        if suppress_reroll and max_p < target_level and player_hp > safe_hp_floor and not is_final_stage:
            if max_p < max_level_limit and effective_gold >= 4 and exp_mult > 0.0 and _intent(exp_mult, "exp"):
                return _shop_result("buy_exp", f"速高人口策略({eff_tempo})低于目标等级({max_p}/{target_level})且血量安全({player_hp}>{safe_hp_floor})：优先购买经验升级", times=_compute_buy_exp_times())
            if reroll_cost == 0: return _shop_result("refresh_shop", "触发免费刷新(reroll_cost=0)：白嫖刷新商店", reroll_cost=0)
            return _shop_result("shop_close", f"速高人口策略({eff_tempo})低于目标等级({max_p}/{target_level})：抑制低级搜牌留钱升人口")
        can_try_buy_exp = (can_buy_exp_legal and not (hp_tier == "critical" and max_p >= 9)
                           and (max_p < 9 or is_fast_tempo or field_full or bench_waiting or exp_mult >= 1.25))
        exp_extra_weight = 0.18 if bench_waiting else 0.0
        if reroll_cost == 0:
            if (can_try_buy_exp and exp_mult > 1.0 and (is_fast_tempo or field_full or bench_waiting) and _intent(exp_mult, "exp", exp_extra_weight)):
                return _shop_result("buy_exp", "金币意向判定通过且买经验权重偏高：优先购买经验升级人口", times=_compute_buy_exp_times())
            return _shop_result("refresh_shop", "触发免费刷新(reroll_cost=0)：直接白嫖刷新商店", reroll_cost=0)
        weak_board_stars = bool(known_field_stars and avg_board_star < 1.45)
        low_hp_roll_urgency = bool(
            (hp_tier == "critical" and max_p >= 5 and not bench_waiting)
            or (hp_tier == "danger" and max_p >= 6 and (weak_board_stars or not bench_waiting))
        )
        prefer_roll_first = bool(is_final_stage or max_p >= 9 or low_hp_roll_urgency)
        if prefer_roll_first:
            if effective_gold >= reroll_cost and _intent(roll_mult, "roll"):
                return _shop_result("refresh_shop", f"高人口/锁血/终局刷新通道通过(stage={stage or '-'}, hp={player_hp}, pop={max_p}, cost={reroll_cost})：优先刷店搜高费核心与辅助", reroll_cost=reroll_cost)
            if can_try_buy_exp and _intent(exp_mult, "exp", exp_extra_weight): return _shop_result("buy_exp", f"满息余钱买经验通道通过(stage={stage or '-'}, hp={player_hp}, pop={max_p})：购买经验冲击更高人口", times=_compute_buy_exp_times())
        elif can_try_buy_exp and _intent(exp_mult, "exp", exp_extra_weight):
            return _shop_result("buy_exp", f"升人口通道通过(stage={stage or '-'}, hp={player_hp}, pop={max_p})：优先购买经验升人口多上单位", times=_compute_buy_exp_times())
        elif effective_gold >= reroll_cost and _intent(roll_mult, "roll"):
            return _shop_result("refresh_shop", f"刷新通道通过(stage={stage or '-'}, hp={player_hp}, pop={max_p}, cost={reroll_cost})：刷新商店搜寻角色", reroll_cost=reroll_cost)
        return _shop_result("shop_close", "商店无目标角色且当前经济通道留存吃息，折叠收起商店")

    @classmethod
    def plan_shop_decision(cls, engine: Any, bench_units: Optional[Sequence[Any]] = None, gold: int = 0,
                           shop_cards: Optional[Sequence[Any]] = None, field_units: Optional[Sequence[Any]] = None,
                           current_gold: Optional[int] = None, current_pop: Optional[int] = None,
                           max_pop: Optional[int] = None, ctx: Optional[Any] = None, round_num: Optional[int] = None,
                           settings: Any = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        cfg = settings or GLOBAL_SETTINGS; ctx_obj = ctx or kwargs.get("ctx"); engine._reset_click_tracking(round_num if round_num is not None else kwargs.get("round_num", -1))
        effective_gold = current_gold if current_gold is not None else gold; f_units, b_units, s_cards = list(field_units or []), list(bench_units or []), list(shop_cards or [])
        ledger = kwargs.get("board_ledger"); occupied_bench_units = [b for b in b_units if engine._extract_unit_raw_name(b)]
        occupied_field_units = [f for f in f_units if engine._extract_unit_raw_name(f) or getattr(f, "is_placeholder", False)]; engine.derive_main_bond(occupied_field_units, occupied_bench_units)
        rule_pop_costs = getattr(ledger, "rule_unit_pop_costs", None) if ledger is not None else None
        field_pop = count_effective_population(occupied_field_units, unit_pop_costs=rule_pop_costs) if occupied_field_units else 0
        cur_p = max(int(current_pop), field_pop) if current_pop is not None else field_pop
        max_p = max_pop if max_pop is not None else (cur_p + 1); bench_occupied, bench_limit = get_bench_occupancy(engine, ledger if ledger is not None else b_units, settings=cfg)
        is_bench_full = bench_limit > 0 and bench_occupied >= bench_limit; bench_slots = getattr(ledger, "bench_slots", None) if ledger is not None else b_units
        # one shared normalization for every branch: stars, field keys, supports, bonds, stage, hp
        owned_max_star: Dict[str, int] = {}; owned_star_counts: Dict[str, Dict[int, int]] = {}; bench_counts: Dict[str, int] = {}
        for is_bench, units in ((False, occupied_field_units), (True, occupied_bench_units)):
            for u in units:
                raw_u = engine._extract_unit_raw_name(u)
                if not raw_u or raw_u == "empty" or engine.is_placeholder_unit(u): continue
                std_u, u_star = engine.resolve_role_name(raw_u) or raw_u, _unit_star(u)
                for k in set(engine._get_same_character_keys(std_u)) | {std_u}:
                    owned_max_star[k] = max(owned_max_star.get(k, 0), u_star); counts = owned_star_counts.setdefault(k, {}); counts[u_star] = counts.get(u_star, 0) + 1
                    bench_counts[k] = bench_counts.get(k, 0) + (1 if is_bench else 0)
        known_field_raws = [r for f, r in ((f, engine._extract_unit_raw_name(f)) for f in occupied_field_units) if r and engine.is_known_character(r) and not engine.is_placeholder_unit(f)]
        field_role_names: Set[str] = set()
        for f_raw in known_field_raws: field_role_names |= engine._get_same_character_keys(f_raw)
        field_std_names = {engine.resolve_role_name(r) for r in known_field_raws}; full_field_keys = {engine.resolve_role_name(r) or r for r in known_field_raws} | field_role_names
        deployable_bench_std_names = {engine.resolve_role_name(b) for b in
                                      (engine._extract_unit_raw_name(x) for x in occupied_bench_units)
                                      if b and not (engine._get_same_character_keys(b) & field_role_names)}
        all_owned_std_names = field_std_names | deployable_bench_std_names; protected_raw = engine.get_protected_support_names(occupied_field_units, occupied_bench_units)
        protected_supports: Set[str] = {engine.resolve_role_name(n) or n for n in protected_raw if n}; has_active_bonds = hasattr(engine, "get_active_support_bonds")
        active_support_bonds: Tuple[str, ...] = tuple(engine.get_active_support_bonds()) if has_active_bonds else tuple(
            b for b in (*(getattr(engine, "support_bonds", None) or ()), getattr(engine, "support_bond", "")) if str(b or "").strip())
        active_support_bond = active_support_bonds[0] if active_support_bonds else ""; merge_sup_bonds = active_support_bonds if has_active_bonds else ()
        buy_threshold = float(cfg.shop.buy_score_threshold); cur_round = int(round_num if round_num is not None else kwargs.get("round_num", 1) or 1)
        shortage = max(0, max_p - (cur_p + len(deployable_bench_std_names))); stage_kw = kwargs.get("stage"); stage_arg = stage_kw
        if stage_arg is None and ctx_obj is not None:
            stage_extra = getattr(ctx_obj, "extra_info", None)
            if isinstance(stage_extra, dict): stage_arg = stage_extra.get("stage_code") or stage_extra.get("stage")
        stage_str = resolve_live_stage(ctx_obj, stage_kw) or None; stage_arg = stage_arg or stage_str; rm = engine.runtime_modifiers
        eff_tempo = engine.tempo_mode if engine.tempo_mode != "auto" else str( getattr(rm, "tempo_mode", "auto") if rm is not None else "auto")
        eval_stage = resolve_eval_stage(max_p, cur_round, stage=stage_str); full_eval_stage = resolve_eval_stage(max_p, cur_round, stage=str(stage_arg or "").strip() or None)
        raw_hp = kwargs.get("player_hp"); ctx_extra = getattr(ctx_obj, "extra_info", None) if raw_hp is None and ctx_obj is not None else None
        if raw_hp is None and isinstance(ctx_extra, dict) and ctx_extra.get("hp") is not None:
            raw_hp = ctx_extra.get("hp")
        elif raw_hp is None and ctx_obj is not None and getattr(ctx_obj, "hp", None) is not None:
            raw_hp = getattr(ctx_obj, "hp", None)
        if raw_hp is None:
            try:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE; raw_hp = getattr(GLOBAL_MATCH_STATE, "hp", None)
            except Exception:
                pass
        if raw_hp is None and ledger is not None: raw_hp = getattr(ledger, "current_hp", None) if getattr(ledger, "current_hp", None) is not None else getattr(ledger, "player_hp", None)
        player_hp = _int(raw_hp, 100)

        # branch A: bench full -> open clickable special -> instant 3-star merge -> evict -> exp/close
        if is_bench_full:
            if (clicked := _click_special_item(engine, bench_slots, "备战席满且存在特殊物品 [{}]：优先点击开启释放槽位")) is not None: return clicked
            if s_cards and effective_gold >= 0:
                merge_candidates: List[Dict[str, Any]] = []
                for idx_m, card_m in enumerate(s_cards):
                    cname_m = engine._extract_unit_raw_name(card_m)
                    if not cname_m or not engine.is_known_character(cname_m): continue
                    std_m = engine.resolve_role_name(cname_m) or cname_m
                    if engine._is_role_forbidden_override(cname_m, std_m): continue
                    cost_m = _card_cost(engine, card_m, std_m)
                    if cost_m > effective_gold: continue
                    ckeys_m = set(engine._get_same_character_keys(std_m)) | {std_m}
                    if any(owned_max_star.get(k, 1) >= 3 for k in ckeys_m): continue
                    if max((owned_star_counts.get(k, {}).get(1, 0) for k in ckeys_m), default=0) < 2: continue
                    is_wish_m = _is_wishlist(engine, cname_m, std_m, card_m)
                    if any(owned_max_star.get(k, 1) >= 2 for k in ckeys_m):
                        from core.decision.rules.combat_bid_rules import should_chase_three_star
                        is_lc_m = bool(hasattr(engine, "is_locked_primary_carry") and engine.is_locked_primary_carry(std_m or cname_m))
                        two_star_m = sum(1 for u_m in list(occupied_field_units) + list(occupied_bench_units)
                                         if (engine.resolve_role_name(engine._extract_unit_raw_name(u_m)) or engine._extract_unit_raw_name(u_m)) == std_m and int(_raw_star(u_m)) == 2)
                        if not should_chase_three_star(engine, std_m, cost=cost_m, is_locked_carry=is_lc_m, is_wishlist=is_wish_m, two_star_count=two_star_m): continue
                    on_field_m = bool(ckeys_m & full_field_keys); bonds_m = _card_bonds(engine, card_m, std_m, cname_m); score_m = float(engine._score_role_effective(cname_m, stage=full_eval_stage))
                    if not (on_field_m or (engine.main_bond and engine.main_bond in bonds_m)
                            or (merge_sup_bonds and any(b in merge_sup_bonds for b in bonds_m)) or is_wish_m
                            or score_m > buy_threshold or std_m in protected_supports or engine.is_qualified_support(cname_m)):
                        continue
                    merge_candidates.append({"index": idx_m, "role_name": cname_m, "std_name": std_m, "score": score_m,
                                             "on_field": on_field_m, "cost": cost_m, "center": card_m.get("center", (0, 0)),
                                             "box": card_m.get("box", [0, 0, 0, 0])})
                if merge_candidates:
                    merge_candidates.sort(key=lambda x: (1 if x["on_field"] else 0, x["score"]), reverse=True); best = merge_candidates[0]
                    logger.info(f"备战席已满({bench_occupied}/{bench_limit})，但【{best['role_name']}】可直接三合一升星，免占槽位优先购买")
                    return {"actions": [_buy_action(best, f"备战席已满但购买【{best['role_name']}】可直接三合一升星，免占备战席位", immediate_merge=True)], "buy_indices": [best["index"]]}
            sell_pos = resolve_sell_anchor(ctx_obj, settings=cfg); evict = engine.get_eviction_candidate(ledger if ledger is not None else b_units, sell_pos=sell_pos)
            if evict:
                evict_name, evict_center = engine._extract_unit_raw_name(evict), extract_slot_center(evict); logger.info(f"备战席已满({bench_occupied}/{bench_limit})，出售权重最低角色【{evict_name}】(多个最低选最靠右)腾位")
                return {"actions": [{"action_type": "bench_cleanup_sell", "slot": evict, "from_pos": evict_center,
                                    "to_pos": sell_pos, "role_name": evict_name,
                                    "reason": f"备战席满，出售权重最低角色【{evict_name}】(多个最低选最靠右)腾位"}],
                        "buy_indices": []}
            exp_mult_full = engine.get_effective_buy_exp_mult()
            if (max_p < cls._resolve_effective_max_level_limit(engine, cfg) and effective_gold >= 4
                    and exp_mult_full > 0.0
                    and engine.check_gold_intention(effective_gold, field_units=occupied_field_units,
                                                   weight_multiplier=exp_mult_full,
                                                   hp=player_hp, stage=stage_arg, max_pop=max_p,
                                                   intent="exp")):
                return _shop_result("buy_exp", "备战席已满且无可售出角色，金币意向判定通过：购买经验升级人口腾位")
            return _shop_result("shop_close", "备战席已满且无可售出角色，跳过买牌折叠收起商店")
        # branch B: shop open -> free a bench slot by opening a clickable special item
        if (clicked := _click_special_item(engine, bench_slots, "商店态优先开启备战席特殊物品 [{}] 释放槽位")) is not None: return clicked

        missing_role_types = tuple(engine.get_missing_lineup_role_types(occupied_field_units + occupied_bench_units)
                                   if occupied_field_units and hasattr(engine, "get_missing_lineup_role_types") else ())
        missing_role_bonus = float(getattr(cfg.bench, "missing_role_type_bonus", 25.0) or 0.0); field_role_type_counts: Dict[str, int] = {}; best_owned_sustain_cost = 0
        if hasattr(engine, "get_character_role_types"):
            for fu in occupied_field_units:
                f_raw = engine._extract_unit_raw_name(fu)
                if not f_raw or engine.is_placeholder_unit(fu): continue
                f_rts = engine.get_character_role_types(f_raw)
                for rt in f_rts: field_role_type_counts[rt] = field_role_type_counts.get(rt, 0) + 1
                if "生存" in f_rts: best_owned_sustain_cost = max(best_owned_sustain_cost, _sustain_cost(engine, f_raw))
            for bu in occupied_bench_units:
                b_raw = engine._extract_unit_raw_name(bu)
                if b_raw and not engine.is_placeholder_unit(bu) and "生存" in engine.get_character_role_types(b_raw): best_owned_sustain_cost = max(best_owned_sustain_cost, _sustain_cost(engine, b_raw))
        model_bonus_map: Dict[str, float] = {}; lm_scorer = getattr(engine, "lineup_model_scorer", None)
        if lm_scorer is not None and getattr(lm_scorer, "is_available", False):
            try:
                cand_names = [engine.resolve_role_name(engine._extract_unit_raw_name(c)) for c in s_cards
                              if engine._extract_unit_raw_name(c) and engine.is_known_character(engine._extract_unit_raw_name(c))]
                cand_names = [n for n in cand_names if n]
                if cand_names:
                    from core.decision.lineup_model_scorer import build_live_score_kwargs
                    model_bonus_map = lm_scorer.score_candidates(
                        board_roles=occupied_field_units, bench_roles=occupied_bench_units, candidate_roles=cand_names,
                        **build_live_score_kwargs(engine, ctx=ctx_obj, ledger=ledger, board_roles=occupied_field_units,
                                                  bench_roles=occupied_bench_units, stage_code=stage_str or None,
                                                  round_num=cur_round, gold=int(effective_gold), current_pop=int(cur_p),
                                                  max_pop=int(max_p), main_bond=(engine.main_bond or None),
                                                  support_bond=(active_support_bond or None),
                                                  support_bonds=active_support_bonds or None))
            except Exception:
                model_bonus_map = {}
        locked_primary_carry = ""
        if hasattr(engine, "get_locked_primary_carry"):
            try:
                locked_primary_carry = str(engine.get_locked_primary_carry() or "").strip()
            except Exception:
                locked_primary_carry = ""
        actions: List[Dict[str, Any]] = []; buy_indices: List[int] = []; remaining_gold = int(effective_gold); remaining_bench_slots = max(0, bench_limit - bench_occupied)
        scored_cards: List[Dict[str, Any]] = []
        for idx, card in enumerate(s_cards):
            name = engine._extract_unit_raw_name(card)
            if not name or not engine.is_known_character(name): continue
            std_name = engine.resolve_role_name(name)
            if engine._is_role_forbidden_override(name, std_name): continue
            real_cost = _card_cost(engine, card, std_name)
            if real_cost > effective_gold: continue
            card_role_types = tuple(engine.get_character_role_types(std_name) if hasattr(engine, "get_character_role_types") else ())
            fills_missing_roles = tuple(rt for rt in missing_role_types if rt in card_role_types); is_sustain_card = "生存" in card_role_types
            has_missing_sustain = bool(is_sustain_card and occupied_field_units and "生存" in fills_missing_roles)
            is_sustain_upgrade = bool(is_sustain_card and occupied_field_units and not has_missing_sustain
                                      and best_owned_sustain_cost > 0 and real_cost >= 3 and real_cost > best_owned_sustain_cost
                                      and (eval_stage in ("mid", "late") or player_hp < 70))
            sustain_extra_bonus = 18.0 + 6.0 * (real_cost - best_owned_sustain_cost) if is_sustain_upgrade else 0.0; from core.decision.rules.synergy_and_role_rules import SynergyAndRoleRules
            score = SynergyAndRoleRules.evaluate_unified_role_score(
                engine, name, stage=eval_stage, ml_bonus=float(model_bonus_map.get(std_name, 0.0) or 0.0), ml_weight=1.0,
                extra_bonus=compute_missing_role_gap_bonus(fills_missing_roles, has_missing_sustain=has_missing_sustain,
                                                           cost=real_cost, player_hp=player_hp,
                                                           missing_role_bonus=missing_role_bonus) + sustain_extra_bonus,
                settings=cfg)
            bonds = _card_bonds(engine, card, std_name, name); on_field_now = (std_name in field_std_names or name in field_std_names or name.strip().lower() in field_role_names)
            card_keys = set(engine._get_same_character_keys(std_name)) | {std_name}; has_three_star = any(owned_max_star.get(k, 1) >= 3 for k in card_keys)
            has_two_star = any(owned_max_star.get(k, 1) >= 2 for k in card_keys); two_star_cnt = max((owned_star_counts.get(k, {}).get(2, 0) for k in card_keys), default=0)
            one_star_cnt = max((owned_star_counts.get(k, {}).get(1, 0) for k in card_keys), default=0)
            ledger_can_up = bool(ledger is not None and hasattr(ledger, "can_upgrade") and any(ledger.can_upgrade(k) for k in card_keys))
            can_upgrade_card = ledger_can_up or any( owned_star_counts.get(k, {}).get(1, 0) >= 3 or owned_star_counts.get(k, {}).get(2, 0) >= 3 for k in card_keys)
            bench_count_equiv = max((bench_counts.get(k, 0) for k in card_keys), default=0)
            is_locked_carry = bool(locked_primary_carry and hasattr(engine, "is_locked_primary_carry") and engine.is_locked_primary_carry(std_name or name))
            is_wishlist = _is_wishlist(engine, name, std_name, card); from core.decision.rules.combat_bid_rules import should_chase_three_star
            abandon_3star_at_2 = bool(has_two_star and not has_three_star and not should_chase_three_star(
                engine, std_name, cost=real_cost, role_types=card_role_types, is_locked_carry=is_locked_carry,
                is_wishlist=is_wishlist, two_star_count=two_star_cnt))
            is_bench_stalled_max = bool(has_three_star or abandon_3star_at_2 or (on_field_now and bench_count_equiv >= 3 and not can_upgrade_card)); is_unrelated_ext_carry = False
            if locked_primary_carry and not is_locked_carry and "主c" in card_role_types:
                try:
                    is_unrelated_ext_carry = bool(engine.is_unrelated_external_carry(std_name or name))
                except Exception:
                    is_unrelated_ext_carry = False
            has_main_bond = bool(engine.main_bond and engine.main_bond in bonds); matched_sup_bonds = [b for b in active_support_bonds if b in bonds]
            scored_cards.append({
                "index": idx, "role_name": name, "std_name": std_name, "score": score, "bonds": bonds,
                "is_bench_stalled_max": is_bench_stalled_max, "has_main_bond": has_main_bond,
                "has_support_bond": bool(matched_sup_bonds), "matched_support_bonds": matched_sup_bonds,
                "can_upgrade": can_upgrade_card, "owned_one_star_count": one_star_cnt, "fills_missing_roles": fills_missing_roles,
                "is_sustain_upgrade": is_sustain_upgrade, "is_wishlist": is_wishlist,
                "is_locked_carry": is_locked_carry, "is_unrelated_external_carry": is_unrelated_ext_carry,
                "on_field_now": on_field_now, "is_front": engine.is_front_row_role(name, primary_carry=locked_primary_carry),
                "box": card.get("box", [0, 0, 0, 0]), "center": card.get("center", (0, 0)), "cost": real_cost,
                "is_valuable_role": bool(RoleValuePolicy.is_worth_keeping(RoleValueFacts(
                    role_name=name, std_name=std_name, score=float(score), buy_threshold=float(buy_threshold),
                    fills_missing_roles=bool(fills_missing_roles and float(score) > float(buy_threshold)),
                    is_sole_field_role_provider=bool(on_field_now and any(field_role_type_counts.get(rt, 0) == 1 for rt in card_role_types)),
                    is_locked_carry=bool(is_locked_carry), is_qualified_support=bool(engine.is_qualified_support(name)),
                    is_wishlist=bool(is_wishlist), has_main_bond=bool(has_main_bond),
                    has_support_bond=bool(matched_sup_bonds),
                    is_protected_support=bool(std_name in protected_supports or name in protected_raw),
                    is_on_field=bool(on_field_now), include_on_field=False))),
            })
        scored_cards.sort(key=lambda x: (x["score"], 1 if x.get("is_locked_carry") else 0, 1 if x["is_front"] else 0), reverse=True)
        existing_field_cnt = count_existing_field_roles(occupied_field_units, ctx=ctx_obj)
        if is_opening_save_gold_active(existing_field_count=existing_field_cnt, effective_gold=int(effective_gold), cur_round=cur_round, max_pop=int(max_p), stage=stage_str, shortage=shortage):
            free_actions: List[Dict[str, Any]] = []; free_indices: List[int] = []; rem_g, rem_b = int(effective_gold), remaining_bench_slots
            for item in scored_cards:
                if item["is_bench_stalled_max"] or not (item["cost"] == 0 or item["is_wishlist"]): continue
                if item["cost"] <= rem_g and rem_b > 0:
                    rem_g, rem_b = rem_g - int(item["cost"]), rem_b - 1
                    free_actions.append(_buy_action(item, f"开局保底期内免费白嫖【{item['role_name']}】" if item["cost"] == 0 else f"开局保底期内命中显式心愿单【{item['role_name']}】")); free_indices.append(item["index"])
            if free_actions: return {"actions": free_actions, "buy_indices": free_indices}
            if engine.get_effective_reroll_cost() == 0: return _shop_result("refresh_shop", "开局保底期触发免费刷新(reroll_cost=0)：白嫖刷新商店", reroll_cost=0)
            return _shop_result("shop_close", f"开局场上已有 {existing_field_cnt} 名角色(≥3)，保留金币不在商店花钱，收起商店")
        new_deployable_bought = 0

        def _make_buy(it: Dict[str, Any], reason: str, *, immediate_merge: bool = False) -> bool:
            nonlocal remaining_gold, remaining_bench_slots, new_deployable_bought; cost_val = int(it.get("cost", 0) or 0)
            if cost_val > remaining_gold or (not immediate_merge and remaining_bench_slots <= 0): return False
            sname_it = it.get("std_name") or it.get("role_name") or ""
            if it.get("is_bench_stalled_max") or (it.get("on_field_now") and bench_counts.get(sname_it, 0) >= 3 and not it.get("can_upgrade")): return False
            remaining_gold -= cost_val
            if immediate_merge:
                min_bench_consumed = 1 if it.get("on_field_now") else 2
                if sname_it and bench_counts.get(sname_it, 0) >= min_bench_consumed:
                    remaining_bench_slots += 1
                    bench_counts[sname_it] = max(0, bench_counts.get(sname_it, 0) - 1)
            else:
                remaining_bench_slots -= 1
                if sname_it:
                    bench_counts[sname_it] = bench_counts.get(sname_it, 0) + 1
            if sname_it and sname_it not in all_owned_std_names:
                all_owned_std_names.add(sname_it); new_deployable_bought += 1
            actions.append(_buy_action(it, reason, **({"immediate_merge": True} if immediate_merge else {}))); buy_indices.append(it["index"]); return True

        # 3.1 score-threshold buy
        for item in scored_cards:
            if item["index"] in buy_indices or item["is_bench_stalled_max"]: continue
            if (item.get("is_unrelated_external_carry") and not item.get("on_field_now")
                    and not item.get("has_main_bond") and not item.get("has_support_bond")
                    and not item.get("fills_missing_roles") and not item.get("is_wishlist")):
                continue
            eval_score = round(item["score"], 4)
            if eval_score <= buy_threshold: continue
            reason = f"角色评分达到购买门槛【{eval_score:.1f} > {buy_threshold:.0f}】"
            if item.get("is_locked_carry"):
                reason = f"命中本局唯一主 C【{item['role_name']}】集中养成(评分={eval_score:.1f})"
            elif item.get("fills_missing_roles"):
                reason = f"补齐阵容缺失职责【{'/'.join(item['fills_missing_roles'])}】(评分={eval_score:.1f})"
            elif item.get("is_sustain_upgrade"):
                reason = f"升级高质量生存位【{item['role_name']}】({item['cost']}费, 评分={eval_score:.1f})"
            elif engine.main_bond and engine.main_bond in item["bonds"]:
                reason = f"命中主攻羁绊【{engine.main_bond}】且评分达标【{eval_score:.1f} > {buy_threshold:.0f}】"
            elif item.get("matched_support_bonds"):
                reason = f"命中搭配辅助羁绊【{item['matched_support_bonds'][0]}】且评分达标【{eval_score:.1f} > {buy_threshold:.0f}】"
            _make_buy(item, reason, immediate_merge=(item.get("owned_one_star_count", 0) >= 2))

        # 3.2 on-field same-name star-up & bench-pair instant 3-in-1 2★ merge
        for item in scored_cards:
            if item["index"] in buy_indices or item["is_bench_stalled_max"]: continue
            if item["on_field_now"] and item["is_valuable_role"]:
                _make_buy(item, f"场上已有同名角色【{item['role_name']}】购买用于升星", immediate_merge=(item.get("owned_one_star_count", 0) >= 2))
            elif item.get("owned_one_star_count", 0) >= 2 and item["is_valuable_role"] and not item.get("is_unrelated_external_carry"):
                _make_buy(item, f"已有2张1★【{item['role_name']}】，购入第3张直接三合一升2★", immediate_merge=True)

        # 3.3 shortage fill (non-duplicate names first; avoid burning >=3G on unrelated filler)
        remaining_shortage = max(0, shortage - new_deployable_bought)
        if remaining_shortage > 0 and scored_cards:
            fill_candidates = [
                it for it in scored_cards
                if it["index"] not in buy_indices
                and not it["is_bench_stalled_max"]
                and it["std_name"] not in all_owned_std_names
                and (it.get("is_valuable_role") or it["cost"] <= 2 or cur_p < 2)
            ]
            fill_candidates.sort(key=lambda x: (
                0 if x.get("is_valuable_role") else 1,
                1 if x.get("is_unrelated_external_carry") else 0,
                0 if x["cost"] <= remaining_gold else 1,
                x["cost"],
                -x["score"],
            ))
            for item in fill_candidates:
                if remaining_shortage <= 0: break
                if _make_buy(item, f"缺人补齐({cur_p}/{max_p})优先购买非重名角色【{item['role_name']}】"): remaining_shortage -= 1

        # 3.4 qualified support / secondary-bond plug (still bound by buy_score_threshold)
        existing_all_std = {engine.resolve_role_name(r) or r for r in (engine._extract_unit_raw_name(u) for u in (occupied_field_units + occupied_bench_units)) if r}

        def _min_sup_score() -> float:
            return min((engine._score_role_effective(n, stage=eval_stage) for n in protected_supports), default=0.0)

        min_existing_score = _min_sup_score()
        for item in scored_cards:
            if item["index"] in buy_indices or item["is_bench_stalled_max"]: continue
            rname, sname = item["role_name"], item["std_name"] or item["role_name"]
            if not engine.is_qualified_support(rname): continue
            if float(item["score"]) <= buy_threshold:
                logger.debug("A3 外援补入被购买门槛拦截：%s 得分 %.1f <= %.0f", rname, float(item["score"]), buy_threshold); continue
            if (sname in existing_all_std or len(protected_supports) < engine.max_support_units or item["score"] > min_existing_score):
                if _make_buy(item, f"购买强力辅助/副羁绊外援【{rname}】(得分:{item['score']:.1f})"):
                    protected_supports.add(sname); min_existing_score = _min_sup_score()
                    if len(protected_supports) >= engine.max_support_units: break
        if actions: return {"actions": actions, "buy_indices": buy_indices}
        primary_carry_star = 1
        if locked_primary_carry:
            primary_carry_star = max(1, int(owned_max_star.get(locked_primary_carry, 1) or 1))
        elif occupied_field_units:
            primary_carry_star = max(
                (max(1, _unit_star(u)) for u in occupied_field_units if engine._extract_unit_raw_name(u) and not engine.is_placeholder_unit(u)),
                default=1,
            )
        seen_pair_stds: Set[str] = set()
        for is_b, units_grp in ((False, occupied_field_units), (True, occupied_bench_units)):
            for u in units_grp:
                rn_u = engine._extract_unit_raw_name(u)
                if not rn_u or rn_u == "empty" or engine.is_placeholder_unit(u): continue
                std_u = engine.resolve_role_name(rn_u) or rn_u
                if std_u in seen_pair_stds: continue
                if owned_star_counts.get(std_u, {}).get(1, 0) >= 2 and owned_max_star.get(std_u, 1) < 3:
                    seen_pair_stds.add(std_u)
        best_margin = ((float(scored_cards[0]["score"]) - float(buy_threshold)) / 35.0) if scored_cards else -0.5
        buyable_good_cnt = sum(
            1 for it in scored_cards
            if (not it.get("is_bench_stalled_max"))
            and int(it.get("cost", 0) or 0) <= int(effective_gold)
            and (float(it.get("score", 0.0) or 0.0) >= float(buy_threshold) or bool(it.get("is_wishlist")))
        )
        exp_progress_ctx = None
        if isinstance(getattr(ctx_obj, "extra_info", None), Mapping):
            exp_progress_ctx = ctx_obj.extra_info.get("exp_progress")
        if exp_progress_ctx is None and ledger is not None:
            exp_progress_ctx = getattr(ledger, "exp_progress", None)
        return cls._evaluate_shop_refresh_or_exp(engine, effective_gold=effective_gold, max_p=max_p, cur_p=cur_p,
                                                 player_hp=player_hp, stage=stage_str,
                                                 occupied_field_units=occupied_field_units,
                                                 deployable_bench_std_names=deployable_bench_std_names,
                                                 eff_tempo=eff_tempo, settings=cfg,
                                                 bench_count=int(bench_occupied),
                                                 primary_carry_star=int(primary_carry_star),
                                                 pair_count=len(seen_pair_stds),
                                                 best_card_margin=float(best_margin),
                                                 shop_buyable_good_count=int(buyable_good_cnt),
                                                 exp_progress=exp_progress_ctx)

def score_cards_with_matcher(
    cards: Sequence[Dict[str, Any]], matcher: Any, targets: Sequence[str], type_prefix: str, def_tier: str,
    def_score: float, bonus_fn: Optional[Callable[[str, str], float]] = None, settings: Any = None,
) -> List[Dict[str, Any]]:
    cfg = settings or GLOBAL_SETTINGS; scored: List[Dict[str, Any]] = []
    for idx, card in enumerate(cards):
        text = card.get("ocr", ""); tokens = text.get("tokens") if isinstance(text, dict) else None; raw_text = text.get("raw_text", "") if isinstance(text, dict) else text
        item: Optional[Dict[str, Any]] = None
        if matcher:
            match_out = matcher.match(raw_text, tokens=tokens); item = match_out[0] if isinstance(match_out, tuple) else match_out
        tier = item.get("tier", def_tier) if item else def_tier; score = float(item.get("weight", item.get("score", def_score))) if item else def_score
        name = item.get("title", item.get("name", raw_text)) if item else (raw_text or f"{type_prefix}_{idx+1}")
        if bonus_fn: score += bonus_fn(name, tier)
        if targets and any(t in name for t in targets): score += cfg.strategy.target_strategy_bonus
        scored.append({"index": idx, "name": name, "tier": tier, "score": score, "card": card, "center": card.get("center", (0, 0)), "box": card.get("box", [0, 0, 0, 0])})
    return scored

__all__ = ["ShopRules", "resolve_sell_anchor", "resolve_eval_stage", "score_cards_with_matcher"]
