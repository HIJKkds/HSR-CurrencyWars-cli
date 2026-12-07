# -*- coding: utf-8 -*-
"""core/decision/rules/combat_bid_rules.py - combat prep, deployment, eviction and the bid ladder."""
from __future__ import annotations
import logging; import time; from typing import Any, Dict, List, Mapping, Optional, Set, Tuple
from core.decision._duck import _get; from core.decision.equipment_reforge_engine import ReforgeActionType; from core.decision.mechanics.bid_scheduler import ActionBid, ActionBidScheduler
from core.decision.mechanics.equipment_catalog import is_clickable_special_item, is_functional_item; from core.decision.mechanics.ledger_models import BenchSlotState, FieldSlotState
from core.decision.rules.shop_rules import (count_existing_field_roles, get_bench_occupancy, is_opening_save_gold_active, resolve_eval_stage, resolve_live_stage, resolve_sell_anchor)
from core.decision.rules.synergy_and_role_rules import (RoleValueFacts, RoleValuePolicy, compute_missing_role_gap_bonus, is_special_protected_unit)
from core.settings import GLOBAL_SETTINGS, extract_slot_center, extract_slot_id, extract_slot_role_name
logger = logging.getLogger("CombatBidRules")
# 16:9 标准战场前后排兜底坐标比例（YOLO 漏检空 slot_front 框但人口未满时使用）
_FALLBACK_FRONT_ANCHOR_RATIOS = ((0.38, 0.44), (0.46, 0.44), (0.54, 0.44), (0.62, 0.44)); _FALLBACK_BACK_ANCHOR_RATIOS = ((0.32, 0.62), (0.41, 0.62), (0.50, 0.62), (0.59, 0.62), (0.68, 0.62))

def _bid(tier: float, action_type: str, payload: Dict[str, Any]) -> ActionBid: return ActionBid(tier=tier, action_type=action_type, payload=payload)

def _drag(tier, action_type, role_name, from_pos, to_pos, reason, slot=None, target_role=None, inner_tier=None):
    extra = {k: v for k, v in (("slot", slot), ("target_role", target_role), ("tier", inner_tier)) if v is not None}
    return _bid(tier, action_type, {"from_pos": from_pos, "to_pos": to_pos, "role_name": role_name, **extra, "reason": reason})

def _click(tier, action_type, target, center, box, reason, extra=None): return _bid(tier, action_type, {"target": target, "center": center, "box": box, **(extra or {}), "reason": reason})

def _msg(tier, action_type, message, inner_tier=None): inner = {"tier": inner_tier} if inner_tier is not None else {}; return _bid(tier, action_type, {"reason": message, "message": message, **inner})

def _detection(ctx, class_name): return next((d for d in ctx.detections if d.get("class_name") == class_name), None) if (ctx and hasattr(ctx, "detections")) else None

def _role_sets(engine, raw_names): raw = {str(r).strip() for r in (raw_names or ()) if str(r).strip()}; return raw, {engine.resolve_role_name(r) or r for r in raw}

def _protected_role_sets(engine, ledger_or_bench, combat_ov, amr):
    raw = {str(r).strip() for r in (combat_ov.get("protected_roles") or ()) if str(r).strip()}
    for src, attr in ((ledger_or_bench, "rule_locked_bench_roles"), (amr, "locked_bench_roles")):
        for r in (getattr(src, attr, ()) or ()) if src is not None else ():
            rs = str(r or "").strip()
            if rs: raw.add(rs)
    return raw, {engine.resolve_role_name(r) or r for r in raw}

def _flag_on(flags, *keys): return bool(isinstance(flags, Mapping) and any(flags.get(k) for k in keys))

def _known_std_names(engine, slots):
    out: List[str] = []
    for sl in slots:
        rn = engine._extract_unit_raw_name(sl)
        if rn and rn.strip().lower() != "empty" and engine.is_known_character(rn):
            std = engine.resolve_role_name(rn) or rn
            if std not in out: out.append(std)
    return out

def _occupied_count(field_slots): return sum(1 for f in field_slots if bool(_get(f, "is_occupied", False)))

def _lineup_bonuses(engine, scorer, board, bench, cand_slots, extra_fn):
    try:
        from core.decision.lineup_model_scorer import build_live_score_kwargs; cands = _known_std_names(engine, cand_slots)
        if not cands: return {}
        kwargs = build_live_score_kwargs(engine, board_roles=board, bench_roles=bench, **(extra_fn() or {})); return scorer.score_candidates(board_roles=board, bench_roles=bench, candidate_roles=cands, **kwargs)
    except Exception: return {}

def _is_fresh_buy_slot(slot, raw_name, now_ts): """刚买卡动画落地前的占位/乐观买卡槽位绝不当成 0 分杂牌秒卖。"""; return str(raw_name or "").strip() == "新购角色" or float(_get(slot, "optimistic_buy_until", 0.0) or 0.0) > now_ts

def _slot_star(slot, obj_plain: bool = False):
    if isinstance(slot, dict): return int(slot.get("star", 1) or 1)
    star = getattr(slot, "star", 1); return star if obj_plain else int(star or 1)

def _star_stats(engine, field_slots, bench_slots, name_of, skip_empty=False, obj_plain=False):
    fmax: Dict[str, Any] = {}; two: Dict[str, int] = {}; three: Set[str] = set()
    for slots, track in ((field_slots, True), (bench_slots, False)):
        for s in slots:
            nm = name_of(s)
            if skip_empty and (not nm or str(nm).strip().lower() == "empty"): continue
            std = engine.resolve_role_name(nm) or nm; st = _slot_star(s, obj_plain)
            if track and st > fmax.get(std, 0): fmax[std] = st
            if st == 2: two[std] = two.get(std, 0) + 1
            elif st >= 3: three.add(std)
    return fmax, two, three

def _synthesize_vacant_field_pos(occupied_fields: List[FieldSlotState], ctx: Any, *, prefer_front: bool = True, cluster_tol: float = 60.0) -> Optional[Tuple[Tuple[int, int], str]]:
    res = getattr(ctx, "resolution", (1920, 1080)) if ctx is not None else (1920, 1080); sw = int(res[0]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[0] > 0 else 1920
    sh = int(res[1]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[1] > 0 else 1080; occ_pts = [f.center for f in occupied_fields if getattr(f, "center", (0, 0)) != (0, 0)]
    min_dist = max(48.0, float(cluster_tol)); front, back = "前排", "后排"
    order = ([(front, _FALLBACK_FRONT_ANCHOR_RATIOS), (back, _FALLBACK_BACK_ANCHOR_RATIOS)] if prefer_front else [(back, _FALLBACK_BACK_ANCHOR_RATIOS), (front, _FALLBACK_FRONT_ANCHOR_RATIOS)])
    from core.infra.geometry import get_anchor_pos
    for row_label, anchors in order:
        for rx, ry in anchors:
            px, py = get_anchor_pos((rx, ry), sw, sh)
            if all(abs(px - ox) > min_dist or abs(py - oy) > min_dist for ox, oy in occ_pts): return (px, py), row_label
    return None

def _required_role_types() -> Tuple[str, ...]: return tuple(getattr(GLOBAL_SETTINGS.bench, "required_lineup_role_types", ()) or ())

def _carry_role_types() -> Tuple[str, ...]: required = _required_role_types(); return required[:1] if required else ()

def should_chase_three_star( engine: Any, std_name: str, *, cost: Optional[int] = None, role_types: Sequence[str] = (), is_locked_carry: bool = False, is_wishlist: bool = False, two_star_count: int = 0, ) -> bool:
    if is_wishlist or int(two_star_count or 0) >= 2: return True
    c_val = cost
    if c_val is None and engine is not None:
        costs_map = getattr(engine, "_char_costs", None)
        if isinstance(costs_map, dict): c_val = costs_map.get(std_name)
    c_int = int(c_val) if c_val is not None else 1; role_type_set = {str(rt).strip() for rt in (role_types or ()) if str(rt).strip()}; is_carry_type = bool(role_type_set & set(_carry_role_types()))
    if is_locked_carry and c_int <= 3: return True
    if bool(role_type_set) and not is_carry_type: return False
    return bool(is_carry_type and c_int <= 3)

class CombatBidRules:

    @staticmethod
    def is_bench_full(engine: Any, ledger_or_bench: Any, settings: Any = None) -> bool: occupied_count, cap = get_bench_occupancy(engine, ledger_or_bench, settings=settings); return cap > 0 and occupied_count >= cap

    @staticmethod
    def get_eviction_candidate(engine: Any, ledger_or_bench: Any, settings: Any = None, *args: Any, **kwargs: Any) -> Optional[Any]:
        cfg = settings or GLOBAL_SETTINGS
        if hasattr(ledger_or_bench, "bench_slots"): bench_slots = list(ledger_or_bench.bench_slots)
        elif isinstance(ledger_or_bench, (list, tuple)): bench_slots = list(ledger_or_bench)
        else: return None
        field_slots_ctx = list(getattr(ledger_or_bench, "field_slots", []) or []); protected_supports = engine.get_protected_support_names(field_slots_ctx, bench_slots); ov = engine.special_overrides
        combat_ov = (getattr(ov, "combat_bidding_overrides", None) or {}) if ov is not None else {}; amr = getattr(engine, "active_match_rules", None)
        ov_protected_raw, ov_protected_std = _protected_role_sets(engine, ledger_or_bench, combat_ov, amr)
        rule_flags = getattr(amr, "behavior_flags", None) if amr is not None and getattr(amr, "behavior_flags", None) else combat_ov.get("investment_behavior_flags"); leftmost = None
        if _flag_on(rule_flags, "protect_leftmost_bench_slot", "leftmost_bench_role_driver"):
            with_x = [(extract_slot_center(bs)[0], bs) for bs in bench_slots if extract_slot_center(bs) != (0, 0)
                      and bool(engine._extract_unit_raw_name(bs)) and engine._extract_unit_raw_name(bs).strip().lower() != "empty"]
            if len(with_x) >= 2: leftmost = min(with_x, key=lambda pair: pair[0])[1]
        bonuses: Dict[str, float] = {}; scorer = getattr(engine, "lineup_model_scorer", None)
        if scorer is not None and getattr(scorer, "is_available", False):
            def _evict_extra():
                gold, max_pop = getattr(ledger_or_bench, "current_gold", None), getattr(ledger_or_bench, "max_capacity", None)
                return {"ledger": ledger_or_bench if hasattr(ledger_or_bench, "field_slots") else None,
                        "gold": int(gold) if gold is not None else None, "current_pop": _occupied_count(field_slots_ctx),
                        "max_pop": int(max_pop) if max_pop is not None else None}
            bonuses = _lineup_bonuses(engine, scorer, field_slots_ctx, bench_slots, bench_slots, _evict_extra)
        req_role_types = tuple(getattr(cfg.bench, "required_lineup_role_types", ("主c", "辅助", "生存")) or ()); role_type_counts: Dict[str, int] = {}
        if hasattr(engine, "get_character_role_types"):
            for unit_s in list(field_slots_ctx) + list(bench_slots):
                u_raw = engine._extract_unit_raw_name(unit_s)
                if not u_raw or u_raw.strip().lower() == "empty" or not engine.is_known_character(u_raw): continue
                for rt in engine.get_character_role_types(u_raw): role_type_counts[rt] = role_type_counts.get(rt, 0) + 1
        locked_carry_std = ""
        if hasattr(engine, "get_locked_primary_carry"):
            try: locked_carry_std = str(engine.get_locked_primary_carry() or "").strip()
            except Exception: locked_carry_std = ""
        f_max_star, two_star_cnt, three_star_stds = _star_stats( engine, field_slots_ctx, bench_slots, engine._extract_unit_raw_name, skip_empty=True, obj_plain=True); now_ts = time.time()
        sell_guard = getattr(ledger_or_bench, "is_sell_blocked", None); candidates: List[Dict[str, Any]] = []
        for s in bench_slots:
            raw_name = engine._extract_unit_raw_name(s)
            if isinstance(s, dict): is_occ = (not s.get("is_empty", False)) and bool(raw_name)
            else: is_occ = bool(getattr(s, "is_occupied", True)) and bool(raw_name or getattr(s, "is_placeholder", False))
            if not is_occ or (raw_name and raw_name.strip().lower() == "empty"): continue
            if _is_fresh_buy_slot(s, raw_name, now_ts) or is_special_protected_unit(s, raw_name): continue
            if bool(_get(s, "low_confidence", False)) or not raw_name or not engine.is_known_character(raw_name): continue
            if raw_name and (is_functional_item(raw_name) or is_clickable_special_item(raw_name)): continue
            std_check = engine.resolve_role_name(raw_name) or raw_name
            if (leftmost is not None and s is leftmost) or raw_name in ov_protected_raw or std_check in ov_protected_std: continue
            center = extract_slot_center(s)
            if center == (0, 0): continue
            is_sell_cd = False
            if callable(sell_guard):
                try: is_sell_cd = bool(sell_guard(raw_name, center))
                except Exception: is_sell_cd = False
            star = getattr(s, "star", 1) if not isinstance(s, dict) else int(s.get("star", 1)); is_surplus_2star_copy = False
            if raw_name and engine.is_known_character(raw_name):
                std_r = engine.resolve_role_name(raw_name) or raw_name; base_score = engine._score_role_effective(raw_name) + float(bonuses.get(std_r, 0.0) or 0.0)
                is_prot_sup = 1 if (raw_name in protected_supports or std_r in protected_supports) else 0; eff_bonds = engine._get_effective_role_bonds(std_r, raw_input=raw_name)
                active_sup_bonds = (set(engine.get_active_support_bonds()) if hasattr(engine, "get_active_support_bonds") else ({str(getattr(engine, "support_bond", "") or "").strip()} - {""}))
                bond_tier = 2 if (engine.main_bond and engine.main_bond in eff_bonds) else (1 if (active_sup_bonds and any(b in active_sup_bonds for b in eff_bonds)) else 0)
                u_role_types = set(engine.get_character_role_types(raw_name)) if hasattr(engine, "get_character_role_types") else set()
                is_sole_provider = 1 if any(rt in req_role_types and role_type_counts.get(rt, 0) == 1 for rt in u_role_types) else 0; ov_chars = getattr(engine, "client_override_characters", ())
                is_wl = bool(raw_name in ov_chars or std_r in ov_chars or (hasattr(engine, "_is_role_preferred_override") and engine._is_role_preferred_override(raw_name, std_r)))
                if std_r in three_star_stds or (f_max_star.get(std_r, 0) >= 2 and not should_chase_three_star(
                        engine, std_r, role_types=tuple(u_role_types), is_locked_carry=bool(locked_carry_std and std_r == locked_carry_std),
                        is_wishlist=is_wl, two_star_count=two_star_cnt.get(std_r, 0))):
                    is_surplus_2star_copy = True
            else: base_score, raw_name = cfg.bench.eviction_unknown_role_score, raw_name or "未知角色"; is_prot_sup = bond_tier = is_sole_provider = 0
            entry = {"slot": s, "role_name": raw_name, "score": base_score * (star if star > 1 else 1.0), "center_x": center[0],
                     "slot_id": extract_slot_id(s), "bond_tier": bond_tier, "is_sole_role_provider": is_sole_provider,
                     "is_protected_support": is_prot_sup, "is_surplus_2star_copy": is_surplus_2star_copy}
            if not is_sell_cd: candidates.append(entry)
        if not candidates: return None
        name_counts: Dict[str, int] = {}
        for c in candidates: name_key = engine.resolve_role_name(c["role_name"]) or str(c["role_name"] or ""); name_counts[name_key] = name_counts.get(name_key, 0) + 1
        # 淘汰全序：多余 2★ 复制卡最优先 -> 有效权重 -> 羁绊层级 -> 唯一职责 -> 保护辅助 -> 单张优先 -> 最靠右槽位
        candidates.sort(key=lambda c: (
            0 if c.get("is_surplus_2star_copy") else 1, round(float(c["score"]), 3), c.get("bond_tier", 0),
            c.get("is_sole_role_provider", 0), c.get("is_protected_support", 0),
            name_counts.get(engine.resolve_role_name(c["role_name"]) or str(c["role_name"] or ""), 1),
            -c["center_x"], -c["slot_id"]))
        sell_p, max_attempts = kwargs.get("sell_pos"), kwargs.get("max_attempts", 2)
        for c in candidates:
            s = c["slot"]
            if sell_p:
                c_name = c["role_name"]; key = ("bench_cleanup_sell", engine.resolve_role_name(c_name) or str(c_name or ""), engine._cell_grid(extract_slot_center(s)), engine._cell_grid(sell_p))
                if engine._drag_attempt_counts.get(key, 0) >= max_attempts: continue
            return s
        return None

    @classmethod
    def evaluate_combat_action_bidding(cls, engine: Any, ledger: Any, ctx: Any, equipment_mgr: Optional[Any] = None, settings: Any = None) -> Dict[str, Any]:
        """Evaluate the Tier 0.5..7.0 combat prep bidding ladder via ActionBidScheduler."""; cfg = settings or GLOBAL_SETTINGS; engine._reset_click_tracking(getattr(ledger, "round_num", -1))
        engine.derive_main_bond(ledger.field_slots, ledger.bench_slots); field_slots, bench_slots = ledger.field_slots, ledger.bench_slots
        protected_supports = engine.get_protected_support_names(field_slots, bench_slots); cur_round = int(getattr(ledger, "round_num", 1) or 1); max_cap = int(getattr(ledger, "max_capacity", 5) or 5)
        eval_stage = resolve_eval_stage(max_cap, cur_round); ov = engine.special_overrides; combat_ov = (getattr(ov, "combat_bidding_overrides", None) or {}) if ov is not None else {}
        disabled_actions = {str(a).strip() for a in (combat_ov.get("disable_actions") or ()) if str(a).strip()}
        disable_field_sell = bool(combat_ov.get("disable_field_low_score_sell", False)) or "field_low_score_sell" in disabled_actions
        disable_shop_open = bool(combat_ov.get("disable_shop_open", False)) or "shop_open" in disabled_actions; amr = getattr(engine, "active_match_rules", None)
        protected_ov, protected_std = _protected_role_sets(engine, ledger, combat_ov, amr); force_front_raw, force_front_std = _role_sets(engine, combat_ov.get("force_front_roles"))
        force_back_raw, force_back_std = _role_sets(engine, combat_ov.get("force_back_roles")); combat_model_bonuses: Dict[str, float] = {}; combat_mctx: Dict[str, Any] = {}
        combat_scorer = getattr(engine, "lineup_model_scorer", None)
        if combat_scorer is not None and (getattr(combat_scorer, "is_available", False) or getattr(combat_scorer, "has_guides", False)):
            try:
                from core.decision.lineup_model_scorer import collect_live_match_context; stage_plane_num = 1 if eval_stage == "early" else (2 if eval_stage == "mid" else 3)
                combat_mctx = collect_live_match_context(engine, stage_plane=stage_plane_num)
                if getattr(combat_scorer, "is_available", False):
                    def _combat_extra():
                        gold = getattr(ledger, "current_gold", None)
                        return {"ctx": ctx, "ledger": ledger, "gold": int(gold) if gold is not None else None, "current_pop": _occupied_count(field_slots), "max_pop": max_cap, "stage_plane": stage_plane_num}
                    combat_model_bonuses = _lineup_bonuses( engine, combat_scorer, field_slots, bench_slots, list(field_slots) + list(bench_slots), _combat_extra)
            except Exception: combat_model_bonuses = {}
        def _is_ov_protected(role_name):
            if not protected_ov: return False
            s_raw = str(role_name or "").strip(); return s_raw in protected_ov or (engine.resolve_role_name(s_raw) or s_raw) in protected_std
        def _eff_role_score(role_name):
            base = engine._score_role_effective(role_name, stage=eval_stage)
            return base if not combat_model_bonuses else base + float(combat_model_bonuses.get(engine.resolve_role_name(role_name) or str(role_name or "").strip(), 0.0) or 0.0)
        def _eff_pos_type(role_name):
            s_raw = str(role_name or "").strip(); s_std = engine.resolve_role_name(s_raw) or s_raw
            if s_raw in force_front_raw or s_std in force_front_std: return "前排"
            if s_raw in force_back_raw or s_std in force_back_std: return "后排"
            return engine.get_role_position_type(role_name)
        def _eff_is_front(role_name, front_row_has_vacancy=True):
            pos_type = _eff_pos_type(role_name)
            if pos_type == "前排": return True
            if pos_type == "后排": return False
            # DUAL_ROLE 非绝对主 C（如镜流配那刻夏）：防高自拐面板在自动战斗中抢走星期日/花火等单体拐，强制优先放后排
            if _is_dual_sub_carry(role_name): return False
            if combat_scorer is not None and getattr(combat_scorer, "has_guides", False):
                try:
                    guide_row = combat_scorer.get_guide_row_preference(
                        engine.resolve_role_name(role_name) or str(role_name or "").strip(),
                        owned_roles=list(field_slots) + list(bench_slots), stage_plane=combat_mctx.get("stage_plane", 1),
                        environment=combat_mctx.get("environment", ""), strategies=combat_mctx.get("strategies", ()),
                        items=combat_mctx.get("items", ()), main_bond=combat_mctx.get("main_bond", ""))
                    if guide_row == "前排": return bool(front_row_has_vacancy)
                    if guide_row == "后排": return False
                except Exception: pass
            return bool(front_row_has_vacancy)
        def _has_main_bond(role_name): return bool(engine.main_bond and engine.main_bond in engine._get_effective_role_bonds(role_name, raw_input=role_name))
        buy_threshold = float(cfg.shop.buy_score_threshold); sell_pos = resolve_sell_anchor(ctx, settings=cfg); occupied_fields = [f for f in field_slots if f.is_occupied and f.role_name and f.center != (0, 0)]
        raw_occupied_bench = [b for b in bench_slots if b.is_occupied and b.role_name and b.center != (0, 0)]
        blocked_roles = (list(getattr(ledger, "blocked_deploy_roles", set()) or set())
                         + list(getattr(ledger, "rule_blocked_deploy_roles", set()) or set())
                         + (list(getattr(amr, "blocked_deploy_roles", ()) or ()) if amr is not None else []))
        field_role_names: Set[str] = set().union(*[engine._get_same_character_keys(f.role_name) for f in field_slots
                                                  if f.is_occupied and f.role_name and not engine.is_placeholder_unit(f)],
                                              *[engine._get_same_character_keys(b) for b in blocked_roles])
        rule_unit_pop_costs: Dict[str, int] = dict(getattr(ledger, "rule_unit_pop_costs", {}) or {})
        if amr is not None:
            for rk, rv in (getattr(amr, "unit_pop_costs", None) or {}).items(): rule_unit_pop_costs[str(rk).strip()] = max(rule_unit_pop_costs.get(str(rk).strip(), 1), int(rv))
        if ctx and hasattr(ctx, "detections"):
            for det in getattr(ctx, "detections", []) or []:
                if isinstance(det, dict) and det.get("class_name") == "slot_front":
                    det_role = extract_slot_role_name(det)
                    if det_role and det_role != "empty" and engine.is_known_character(det_role): field_role_names |= engine._get_same_character_keys(det_role)
        def _is_already_on_field(role_name): return bool(role_name) and bool(engine._get_same_character_keys(role_name) & field_role_names)
        occupied_bench: List[BenchSlotState] = [b for b in raw_occupied_bench if not is_functional_item(b.role_name) and not is_clickable_special_item(b.role_name)]
        rule_flags = getattr(amr, "behavior_flags", None) if amr is not None and getattr(amr, "behavior_flags", None) else combat_ov.get("investment_behavior_flags")
        leftmost_bench_slot_obj: Optional[BenchSlotState] = None
        if _flag_on(rule_flags, "protect_leftmost_bench_slot", "leftmost_bench_role_driver"):
            with_x = [(extract_slot_center(bs)[0], bs) for bs in occupied_bench if extract_slot_center(bs) != (0, 0)]
            if with_x: leftmost_bench_slot_obj = min(with_x, key=lambda pair: pair[0])[1]
        def _is_unmovable(slot_obj: Any) -> bool:
            if getattr(slot_obj, "low_confidence", False) or getattr(slot_obj, "is_special_entity", False):
                return True
            rn_u = str(getattr(slot_obj, "role_name", "") or "").strip()
            if not rn_u:
                return True
            if is_special_protected_unit(slot_obj, rn_u):
                return True
            try:
                from core.decision.mechanics.traits import get_trait_registry
                return bool(get_trait_registry().is_unmovable(rn_u))
            except Exception:
                return False
        deployable_bench = [b for b in occupied_bench if not _is_unmovable(b) and engine.is_known_character(b.role_name) and not _is_already_on_field(b.role_name)]
        fallback_unknown_bench: List[BenchSlotState] = []  # 不认识/低置信度角色（多为策略特殊单位）一律不主动上阵
        def _is_sustain_role(role_name): return bool(role_name) and hasattr(engine, "get_character_role_types") and "生存" in engine.get_character_role_types(role_name)
        def _sustain_cost(role_name): return int(getattr(engine, "_char_costs", {}).get(engine.resolve_role_name(role_name) or role_name, 1) or 1)
        def _is_protected_sustain(role_name):
            """保护阵容唯一/最优生存位，以及备战席待补缺或更高费的升级生存位。"""
            if not _is_sustain_role(role_name): return False
            field_sustains = [f for f in occupied_fields if engine.is_known_character(f.role_name) and not engine.is_placeholder_unit(f) and _is_sustain_role(f.role_name)]
            sustain_key = lambda u: (_sustain_cost(u.role_name), int(getattr(u, "star", 1) or 1), _eff_role_score(u.role_name))
            if _is_already_on_field(role_name):
                if len(field_sustains) <= 1: return True
                return bool(engine.is_same_character(role_name, max(field_sustains, key=sustain_key).role_name))
            bench_sustains = [b for b in deployable_bench if _is_sustain_role(b.role_name)]
            if not bench_sustains or not engine.is_same_character(role_name, max(bench_sustains, key=sustain_key).role_name): return False
            if not field_sustains: return True
            return _sustain_cost(role_name) > min(_sustain_cost(f.role_name) for f in field_sustains)
        def _is_sole_field_role_provider(role_name):
            if not role_name or not hasattr(engine, "get_character_role_types"): return False
            try: rtypes = tuple(engine.get_character_role_types(role_name) or ())
            except Exception: return False
            if not rtypes: return False
            counts: Dict[str, int] = {}
            for field_slot in occupied_fields:
                raw_f = engine._extract_unit_raw_name(field_slot)
                if not raw_f or engine.is_placeholder_unit(field_slot): continue
                try:
                    for rt in engine.get_character_role_types(raw_f): counts[rt] = counts.get(rt, 0) + 1
                except Exception: continue
            return any(counts.get(rt, 0) == 1 for rt in rtypes)
        def _is_valuable(role_name, *, include_on_field=True):
            """统一 RoleValuePolicy 判定（与商店买入同一口径），避免补缺买入-判无关卖出死循环。"""; on_field = bool(_is_already_on_field(role_name))
            if include_on_field and on_field: return True
            std_r = engine.resolve_role_name(role_name); eff_bonds = engine._get_effective_role_bonds(std_r or role_name, raw_input=role_name); eff_score = float(_eff_role_score(role_name))
            try: missing_types = tuple(engine.get_missing_lineup_role_types(occupied_fields) if occupied_fields and hasattr(engine, "get_missing_lineup_role_types") else ())
            except Exception: missing_types = ()
            matched_missing: Tuple[str, ...] = ()
            if missing_types and engine.is_known_character(role_name) and hasattr(engine, "get_character_role_types"):
                matched_missing = tuple(rt for rt in missing_types if rt in engine.get_character_role_types(role_name))
            role_gap_bonus = 0.0
            if matched_missing:
                missing_role_bonus = float(getattr(cfg.bench, "missing_role_type_bonus", 25.0) or 0.0)
                has_missing_sustain = bool(_is_sustain_role(role_name) and not any( _is_sustain_role(f.role_name) for f in occupied_fields if engine.is_known_character(f.role_name) and not engine.is_placeholder_unit(f)))
                cur_hp = getattr(ledger, "player_hp", None)
                if cur_hp is None: cur_hp = getattr(ledger, "current_hp", 100)
                role_gap_bonus = compute_missing_role_gap_bonus(
                    matched_missing, has_missing_sustain=has_missing_sustain, cost=_sustain_cost(role_name),
                    player_hp=int(cur_hp if cur_hp is not None else 100), missing_role_bonus=missing_role_bonus)
            fills_missing = bool(matched_missing and (eff_score + role_gap_bonus) > float(buy_threshold))
            sole_provider = bool(on_field and hasattr(engine, "get_character_role_types") and _is_sole_field_role_provider(role_name)); support_bonds = (); getter = getattr(engine, "get_active_support_bonds", None)
            if callable(getter):
                try: support_bonds = tuple(getter() or ())
                except Exception: support_bonds = ()
            ov_chars = getattr(engine, "client_override_characters", None) or (); ov_bonds = getattr(engine, "client_override_bonds", None) or ()
            is_wishlist = bool(role_name in ov_chars or (std_r and std_r in ov_chars) or (ov_bonds and any(b in ov_bonds for b in eff_bonds)) or engine._is_role_preferred_override(role_name, std_r))
            return RoleValuePolicy.is_worth_keeping(RoleValueFacts(
                role_name=role_name, std_name=std_r or role_name, score=eff_score, buy_threshold=float(buy_threshold),
                fills_missing_roles=fills_missing, is_sole_field_role_provider=sole_provider,
                is_locked_carry=bool(_is_primary_carry(role_name)), is_qualified_support=bool(engine.is_qualified_support(role_name)),
                is_wishlist=is_wishlist, has_main_bond=bool(engine.main_bond and engine.main_bond in eff_bonds),
                has_support_bond=bool(any(b in eff_bonds for b in support_bonds)),
                is_protected_support=bool(role_name in protected_supports or (bool(std_r) and std_r in protected_supports)),
                is_protected_sustain=bool(_is_protected_sustain(role_name)), is_ov_protected=bool(_is_ov_protected(role_name)),
                is_on_field=on_field, include_on_field=include_on_field))
        live_stage = resolve_live_stage(ctx); existing_field_cnt = count_existing_field_roles(occupied_fields, ctx=ctx)
        vacant_fields = [f for f in field_slots if not f.is_occupied and f.center != (0, 0)]; vacant_front = sorted((f for f in vacant_fields if f.row == "前排"), key=lambda f: f.center[0])
        vacant_back = sorted((f for f in vacant_fields if f.row == "后排"), key=lambda f: f.center[0]); occupied_front = [f for f in occupied_fields if f.row == "前排"]; front_has_vacancy = len(vacant_front) > 0
        def _resolve_primary_carry():
            for getter in (getattr(engine, "get_locked_primary_carry", None), getattr(getattr(engine, "lineup_commitment", None), "get_locked_primary_carry", None)):
                if callable(getter):
                    try: locked_clean = str(getter() or "").strip()
                    except Exception: continue
                    if locked_clean: return engine.resolve_role_name(locked_clean) or locked_clean
            guide = getattr(engine, "active_guide_summary", None)
            if isinstance(guide, dict):
                for key in ("locked_primary_carry", "primary_carry", "main_carry"):
                    raw = guide.get(key); raw_clean = str(raw or "").strip() if isinstance(raw, str) else ""
                    if raw_clean:
                        resolved = engine.resolve_role_name(raw_clean) or raw_clean
                        if resolved: return resolved
            # 兜底：场上「唯一」可前排主 C 才升格 Tier 3，多名主 C 定位时交由通用全序裁决
            carry_candidates: List[Tuple[float, str]] = []
            for field_slot in occupied_fields:
                role = str(getattr(field_slot, "role_name", "") or "").strip()
                if not role or not engine.is_known_character(role) or _eff_pos_type(role) == "后排": continue
                try: role_types = tuple(engine.get_character_role_types(role) or ())
                except Exception: role_types = ()
                if "主c" not in role_types: continue
                std_role = engine.resolve_role_name(role) or role
                if any(std_role == existing for _s, existing in carry_candidates): continue
                carry_candidates.append((float(_eff_role_score(role)), std_role))
            return carry_candidates[0][1] if len(carry_candidates) == 1 else ""
        primary_carry_role: str = _resolve_primary_carry()
        def _is_primary_carry(role_name):
            if not primary_carry_role: return False
            raw = str(role_name or "").strip(); return bool(raw) and (engine.resolve_role_name(raw) or raw) == primary_carry_role
        req_role_types = tuple(getattr(cfg.bench, "required_lineup_role_types", ()) or ())
        def _is_dual_sub_carry(role_name):
            raw = str(role_name or "").strip()
            if not raw or not engine.is_known_character(raw) or _eff_pos_type(raw) != "前后排": return False
            if len(req_role_types) < 3: return False
            carry_tag, sup_tag, sus_tag = req_role_types[0], req_role_types[1], req_role_types[2]
            try: rtypes = set(engine.get_character_role_types(raw) or ())
            except Exception: rtypes = set()
            if carry_tag not in rtypes or sup_tag in rtypes or sus_tag in rtypes: return False
            if primary_carry_role: return not _is_primary_carry(raw)
            std_r = engine.resolve_role_name(raw) or raw
            for slot in occupied_fields:
                s_role = str(getattr(slot, "role_name", "") or "").strip()
                if not s_role or not engine.is_known_character(s_role): continue
                if (engine.resolve_role_name(s_role) or s_role) == std_r: continue
                try: s_rts = set(engine.get_character_role_types(s_role) or ())
                except Exception: s_rts = set()
                if carry_tag not in s_rts: continue
                if _eff_pos_type(s_role) == "前排": return True
                if int(getattr(slot, "star", 1) or 1) > 1 and _eff_role_score(s_role) > _eff_role_score(raw): return True
            return False
        def _front_standing_priority_key(role_name):
            """站位全序键 (tier_rank, 主羁绊标记, 有效权重)：主 C > 纯前排 > 灵活辅/生存 > 灵活副 C > 纯后排。"""; pos_type = _eff_pos_type(role_name)
            tier_rank = (4 if (pos_type != "后排" and _is_primary_carry(role_name)) else (3 if pos_type == "前排" else (1 if _is_dual_sub_carry(role_name) else (2 if pos_type == "前后排" else 0))))
            return (tier_rank, 1 if _has_main_bond(role_name) else 0, float(_eff_role_score(role_name)))
        def _front_key_strictly_above(key_a, key_b, tol=1e-4):
            if int(key_a[0]) != int(key_b[0]): return int(key_a[0]) > int(key_b[0])
            if int(key_a[1]) != int(key_b[1]): return int(key_a[1]) > int(key_b[1])
            return float(key_a[2]) > float(key_b[2]) + tol
        bid_state: Dict[str, Any] = {"pending_special_item": None}
        def _shop_gate():
            now = time.monotonic()
            blocked = ((now - float(getattr(ledger, "last_shop_open_ts", 0.0) or 0.0)) < 2.2
                       or (bool(live_stage) and getattr(ledger, "last_combat_started_stage", "") == live_stage
                           and (now - float(getattr(ledger, "last_combat_started_ts", 0.0) or 0.0)) < 8.0))
            visited = (ledger.has_visited_shop_in_stage(live_stage) if hasattr(ledger, "has_visited_shop_in_stage") else bool(getattr(ledger, "round_shop_opened", False)))
            return _detection(ctx, "num_gold"), visited, blocked
        def _eval_t05(_c):
            if not engine.is_bench_full(ledger): return None
            evict = engine.get_eviction_candidate(ledger, sell_pos=sell_pos)
            if not (evict and engine._drag_allowed("bench_cleanup_sell", engine._extract_unit_raw_name(evict), extract_slot_center(evict), sell_pos, probe=True)): return None
            name = engine._extract_unit_raw_name(evict); return _drag(0.5, "bench_cleanup_sell", name, extract_slot_center(evict), sell_pos, f"备战席满员，优先出售权重最低角色【{name}】(多个最低选最靠右)腾位", slot=evict)
        def _eval_t10(_c):
            raw_minerals = [
                d for d in (getattr(ctx, "detections", None) or ())
                if isinstance(d, dict) and d.get("class_name") == "drop_mineral"
            ]
            if not raw_minerals:
                return None
            # 按置信度去重（相距 <= 24px 视为同一颗），再按从左到右排序用于序列化连点
            deduped: List[Dict[str, Any]] = []
            for m in sorted(raw_minerals, key=lambda d: -float(d.get("conf", d.get("confidence", 0.0)) or 0.0)):
                pt = extract_slot_center(m)
                if pt == (0, 0):
                    continue
                if any(abs(pt[0] - extract_slot_center(ex)[0]) <= 24 and abs(pt[1] - extract_slot_center(ex)[1]) <= 24 for ex in deduped):
                    continue
                if engine._click_allowed(pt, whitelist=True, cooldown_s=0.8, probe=True):
                    deduped.append(m)
            if not deduped:
                return None
            deduped.sort(key=lambda d: (extract_slot_center(d)[0], extract_slot_center(d)[1]))
            first = deduped[0]
            msg = f"批量连续拾取 {len(deduped)} 颗掉落晶矿" if len(deduped) > 1 else "拾取掉落晶矿"
            return _click(1, "mineral_pickup", first, first.get("center", (0, 0)), first.get("box", [0, 0, 0, 0]), msg, {"targets": deduped})
        def _eval_t15(_c):
            if ledger.current_pop < ledger.max_capacity: return None
            can_sell_field = (len(occupied_fields) > 1 or len(raw_occupied_bench) > 0 or ledger.current_gold >= cfg.economy.min_gold_to_sell_field)
            if disable_field_sell or not can_sell_field or not occupied_fields: return None
            positive_playable = [x for x in occupied_fields if engine.is_known_character(x.role_name) and _eff_role_score(x.role_name) > 0] + [
                b for b in bench_slots if b.is_occupied and b.role_name and engine.is_known_character(b.role_name) and _eff_role_score(b.role_name) > 0]
            for f in occupied_fields:
                if (is_special_protected_unit(f, f.role_name) or _is_ov_protected(f.role_name) or engine.is_placeholder_unit(f) or not engine.is_known_character(f.role_name)): continue
                score = _eff_role_score(f.role_name)
                if score > engine.LOW_SCORE_SELL_THRESHOLD: continue
                std_n = engine.resolve_role_name(f.role_name)
                if int(engine._char_costs.get(std_n, 1)) >= 2 and not engine._is_role_forbidden_override(f.role_name, std_n): continue
                if not [x for x in positive_playable if x is not f]: continue
                if not engine._drag_allowed("field_low_score_sell", f.role_name, f.center, sell_pos, probe=True): continue
                return _drag(1.5, "field_low_score_sell", f.role_name, f.center, sell_pos, f"主动出售场上极低分角色【{f.role_name}】(分值:{score:.1f})", slot=f)
            return None
        def _eval_t30(_c):
            if ledger.current_pop >= ledger.max_capacity or "unit_deployment" in disabled_actions: return None
            missing_field_roles = tuple(engine.get_missing_lineup_role_types(occupied_fields)) if hasattr(engine, "get_missing_lineup_role_types") else ()
            raw_deploy_candidates = list(deployable_bench) + list(fallback_unknown_bench)
            if leftmost_bench_slot_obj is not None:
                filtered = [b for b in raw_deploy_candidates if b is not leftmost_bench_slot_obj]; all_deploy_candidates = filtered if (occupied_fields or filtered) else raw_deploy_candidates
            else: all_deploy_candidates = raw_deploy_candidates
            def _deploy_prio(b):
                if not engine.is_known_character(b.role_name): return (0, 0, 0, 0, 0.0)
                rtypes = engine.get_character_role_types(b.role_name) if hasattr(engine, "get_character_role_types") else ()
                fills_gap = 1 if (missing_field_roles and any(t in missing_field_roles for t in rtypes)) else 0; tier_rank, bond_rank, role_score = _front_standing_priority_key(b.role_name)
                if front_has_vacancy: pos_p = tier_rank
                else: pos_p = {"后排": 2, "前后排": 1}.get(_eff_pos_type(b.role_name), 0)
                return (1, fills_gap, pos_p, bond_rank, role_score)
            for candidate in sorted(all_deploy_candidates, key=_deploy_prio, reverse=True):
                if engine._is_role_forbidden_override(candidate.role_name): continue
                cand_std = engine.resolve_role_name(candidate.role_name) or candidate.role_name
                if ledger.current_pop + max(1, int(rule_unit_pop_costs.get(candidate.role_name, rule_unit_pop_costs.get(cand_std, 1)))) > ledger.max_capacity: continue
                prefer_front = (_eff_is_front(candidate.role_name, front_row_has_vacancy=front_has_vacancy) if engine.is_known_character(candidate.role_name) else (len(occupied_front) == 0 or front_has_vacancy))
                target_center, target_row = None, "前排"
                if vacant_fields:
                    if (len(occupied_front) == 0 and vacant_front) or (prefer_front and vacant_front):
                        cand_rts = set(engine.get_character_role_types(candidate.role_name)) if hasattr(engine, "get_character_role_types") and engine.is_known_character(candidate.role_name) else set()
                        is_cand_carry = _is_primary_carry(candidate.role_name) or ("主c" in cand_rts and "辅助" not in cand_rts)
                        if is_cand_carry or len(vacant_front) < 2 or any(_is_primary_carry(f.role_name) for f in occupied_front): target_field = vacant_front[0]
                        else: target_field = vacant_front[1]
                    elif not prefer_front and vacant_back: target_field = vacant_back[0]
                    else: target_field = vacant_fields[0]
                    target_center, target_row = target_field.center, target_field.row
                else:
                    synth = _synthesize_vacant_field_pos(occupied_fields, ctx, prefer_front=(len(occupied_front) == 0 or prefer_front), cluster_tol=float(cfg.placement.cluster_tolerance))
                    if synth is not None: target_center, target_row = synth
                if target_center and engine._drag_allowed("unit_deployment", candidate.role_name, candidate.center, target_center, max_attempts=3, cooldown_s=3.0, probe=True):
                    return _drag(1.2, "unit_deployment", candidate.role_name, candidate.center, target_center, f"优先上满人口({ledger.current_pop}/{ledger.max_capacity})，部署【{candidate.role_name}】至{target_row}", inner_tier=3)
            cur_gold = int(getattr(ledger, "current_gold", 0) or 0); gold_btn, visited, blocked = _shop_gate()
            if (not disable_shop_open and not blocked and not all_deploy_candidates and (not visited or (cur_gold >= 1 and int(getattr(ledger, "underpop_shop_reopens", 0) or 0) < 2)) and gold_btn):
                return _click(1.2, "shop_open", gold_btn, gold_btn.get("center", (0, 0)), gold_btn.get("box", [0, 0, 0, 0]),
                              f"场上未满人口({ledger.current_pop}/{ledger.max_capacity})且备战席无可上阵非重名角色，点击金币展开商店补人",
                              {"tier": 3, "is_underpop_reopen": bool(visited)})
            return None
        loo_swap_cache: Dict[Tuple[int, int], Tuple[float, float]] = {}

        def _loo_swap_pair_scores(victim_slot: Any, incoming_slot: Any) -> Tuple[float, float]:
            """Symmetric leave-one-out swap scoring via the 58-dim lineup model."""
            ckey = (id(victim_slot), id(incoming_slot))
            if ckey in loo_swap_cache:
                return loo_swap_cache[ckey]
            v_role = str(getattr(victim_slot, "role_name", "") or "").strip()
            in_role = str(getattr(incoming_slot, "role_name", "") or "").strip()
            v_base = float(engine._score_role_effective(v_role, stage=eval_stage))
            in_base = float(engine._score_role_effective(in_role, stage=eval_stage))
            v_ml = 0.0
            in_ml = 0.0
            if combat_scorer is not None and getattr(combat_scorer, "is_available", False):
                try:
                    board_loo = [f for f in field_slots if f is not victim_slot]
                    bench_loo = [b for b in bench_slots if b is not incoming_slot]
                    gold_v = getattr(ledger, "current_gold", None)
                    extra_kw = {
                        "ctx": ctx, "ledger": ledger,
                        "gold": int(gold_v) if gold_v is not None else None,
                        "current_pop": max(0, _occupied_count(field_slots) - 1),
                        "max_pop": max_cap,
                        "stage_plane": 1 if eval_stage == "early" else (2 if eval_stage == "mid" else 3),
                    }
                    v_eqs = []
                    if equipment_mgr is not None and hasattr(equipment_mgr, "get_hero_equipped_items"):
                        try: v_eqs = [str(x).strip() for x in (equipment_mgr.get_hero_equipped_items(victim_slot) or ()) if str(x).strip()]
                        except Exception: v_eqs = []
                    if not v_eqs:
                        v_eqs = [str(x).strip() for x in (getattr(victim_slot, "equipped_items", ()) or ()) if str(x).strip()]
                    if v_eqs:
                        extra_kw["items"] = tuple(v_eqs)
                    loo_bonuses = _lineup_bonuses(engine, combat_scorer, board_loo, bench_loo, [v_role, in_role], lambda: extra_kw)
                    v_std = engine.resolve_role_name(v_role) or v_role
                    in_std = engine.resolve_role_name(in_role) or in_role
                    v_ml = float(loo_bonuses.get(v_std, 0.0) or 0.0)
                    in_ml = float(loo_bonuses.get(in_std, 0.0) or 0.0)
                except Exception:
                    v_ml = float(combat_model_bonuses.get(engine.resolve_role_name(v_role) or v_role, 0.0) or 0.0)
                    in_ml = float(combat_model_bonuses.get(engine.resolve_role_name(in_role) or in_role, 0.0) or 0.0)
            v_star_delta = (max(1, _slot_star(victim_slot)) - max(1, _slot_star(incoming_slot))) * 15.0
            res_pair = ((v_base + v_ml + v_star_delta), (in_base + in_ml))
            loo_swap_cache[ckey] = res_pair
            return res_pair

        def _eval_t40(_c):
            if not (ledger.current_pop >= ledger.max_capacity or not vacant_fields) or "unit_replacement" in disabled_actions: return None
            bench_valuable = [b for b in deployable_bench if b is not leftmost_bench_slot_obj
                              and _is_valuable(b.role_name, include_on_field=False) and not _is_already_on_field(b.role_name)
                              and not engine._is_role_forbidden_override(b.role_name)]
            if not bench_valuable or not occupied_fields: return None
            best_bench = sorted(bench_valuable, key=lambda b: (1 if _has_main_bond(b.role_name) else 0, _eff_role_score(b.role_name)), reverse=True)[0]
            prefer_front = _eff_is_front(best_bench.role_name, front_row_has_vacancy=front_has_vacancy); target_row = "前排" if prefer_front else "后排"
            def _breaks_sole_role_coverage(victim_slot, incoming_role):
                if not hasattr(engine, "get_character_role_types"): return False
                req_types = tuple(getattr(cfg.bench, "required_lineup_role_types", ("主c", "辅助", "生存")) or ()); v_types = set(engine.get_character_role_types(victim_slot.role_name))
                if not v_types: return False
                in_types = set(engine.get_character_role_types(incoming_role)); other_types: Set[str] = set()
                for of in occupied_fields:
                    if of is not victim_slot: other_types.update(engine.get_character_role_types(of.role_name))
                return any(rt in v_types and rt not in other_types and rt not in in_types for rt in req_types)
            def _replace_prio(f):
                unsafe_front = 1 if (len(occupied_front) <= 1 and f.row == "前排" and not prefer_front) else 0; sole_role_guard = 1 if _breaks_sole_role_coverage(f, best_bench.role_name) else 0
                best_sustain_guard = 1 if (_is_protected_sustain(f.role_name) and not ( _is_sustain_role(best_bench.role_name) and _sustain_cost(best_bench.role_name) > _sustain_cost(f.role_name))) else 0
                v_sc, _in_sc = _loo_swap_pair_scores(f, best_bench)
                return (sole_role_guard, best_sustain_guard, unsafe_front, 0 if f.row == target_row else 1, v_sc)
            known_occupied = [f for f in occupied_fields if engine.is_known_character(f.role_name)
                              and not engine.is_placeholder_unit(f) and not _is_unmovable(f) and not _is_ov_protected(f.role_name)
                              and not engine.is_same_character(f.role_name, best_bench.role_name)]
            if _is_sustain_role(best_bench.role_name):
                bench_s_cost = _sustain_cost(best_bench.role_name); weaker = [f for f in known_occupied if _is_sustain_role(f.role_name) and _sustain_cost(f.role_name) < bench_s_cost]
                if weaker:
                    weak_s = sorted(weaker, key=lambda f: (_sustain_cost(f.role_name), _eff_role_score(f.role_name)))[0]
                    if engine._drag_allowed("unit_replacement", best_bench.role_name, best_bench.center, weak_s.center, probe=True):
                        return _drag(4, "unit_replacement", best_bench.role_name, best_bench.center, weak_s.center,
                                     f"升级高质量生存位：备战席【{best_bench.role_name}】({bench_s_cost}费)替换场上低费生存位【{weak_s.role_name}】({_sustain_cost(weak_s.role_name)}费)")
            field_filler = [f for f in known_occupied if not _is_valuable(f.role_name, include_on_field=False) and not _breaks_sole_role_coverage(f, best_bench.role_name)]
            if field_filler:
                victim = sorted(field_filler, key=_replace_prio)[0]
                if engine._drag_allowed("unit_replacement", best_bench.role_name, best_bench.center, victim.center, probe=True):
                    return _drag(4, "unit_replacement", best_bench.role_name, best_bench.center, victim.center, f"主力/辅助同排优先替换：备战席【{best_bench.role_name}】替换场上无关角色【{victim.role_name}】")
            elif known_occupied:
                has_loo_model = bool(combat_scorer is not None and getattr(combat_scorer, "is_available", False))
                replaceable = [
                    f for f in known_occupied
                    if (has_loo_model or not (_has_main_bond(f.role_name) and not _has_main_bond(best_bench.role_name)))
                    and not _breaks_sole_role_coverage(f, best_bench.role_name)
                ]
                if replaceable:
                    lowest_field = sorted(replaceable, key=_replace_prio)[0]
                    v_loo_sc, in_loo_sc = _loo_swap_pair_scores(lowest_field, best_bench)
                    if ((_has_main_bond(best_bench.role_name) and not _has_main_bond(lowest_field.role_name)) or in_loo_sc > v_loo_sc):
                        if engine._drag_allowed("unit_replacement", best_bench.role_name, best_bench.center, lowest_field.center, probe=True):
                            return _drag(4, "unit_replacement", best_bench.role_name, best_bench.center, lowest_field.center, f"择优替换：备战席高优【{best_bench.role_name}】替换场上【{lowest_field.role_name}】")
            return None
        def _eval_t42(_c):
            known_front = [f for f in occupied_front if not engine.is_placeholder_unit(f) and not _is_unmovable(f) and engine.is_known_character(f.role_name)]
            known_back = [f for f in occupied_fields if f.row == "后排" and not engine.is_placeholder_unit(f) and not _is_unmovable(f) and engine.is_known_character(f.role_name)]
            def _can_stand_front(role_name):
                pos_type = _eff_pos_type(role_name)
                if pos_type == "前排": return True
                if pos_type == "后排": return False
                return True if _is_primary_carry(role_name) else _eff_is_front(role_name, front_row_has_vacancy=True)
            def _front_key(f): return _front_standing_priority_key(f.role_name)
            back_front_candidates = [f for f in known_back if _can_stand_front(f.role_name)]; misplaced_in_front = [f for f in known_front if _eff_pos_type(f.role_name) == "后排" or _is_dual_sub_carry(f.role_name)]
            if back_front_candidates:
                best_back = max(back_front_candidates, key=_front_key); score_b, key_b = _eff_role_score(best_back.role_name), _front_standing_priority_key(best_back.role_name)
                if vacant_front and engine._drag_allowed("unit_row_adjust", best_back.role_name, best_back.center, vacant_front[0].center, probe=True):
                    return _drag(4.2, "unit_row_adjust", best_back.role_name, best_back.center, vacant_front[0].center, f"前排空位进驻：将能处于前排的角色【{best_back.role_name}】(得分:{score_b:.1f})移至前排空位", inner_tier=4)
                if misplaced_in_front:
                    victim = min(misplaced_in_front, key=_front_key)
                    if _front_key_strictly_above(key_b, _front_key(victim)) and engine._drag_allowed("unit_row_swap", best_back.role_name, best_back.center, victim.center, probe=True):
                        return _drag(4.2, "unit_row_swap", best_back.role_name, best_back.center, victim.center,
                                     f"前后排站位对调：【{best_back.role_name}】移至前排，后排专用角色【{victim.role_name}】移至后排",
                                     target_role=victim.role_name, inner_tier=4)
                if known_front:
                    worst_front = min(known_front, key=_front_key); key_f, score_f = _front_standing_priority_key(worst_front.role_name), _eff_role_score(worst_front.role_name)
                    if _front_key_strictly_above(key_b, key_f) and engine._drag_allowed("unit_row_swap", best_back.role_name, best_back.center, worst_front.center, probe=True):
                        return _drag(4.2, "unit_row_swap", best_back.role_name, best_back.center, worst_front.center,
                                     f"前排让路对调：低优角色【{worst_front.role_name}】(Tier:{key_f[0]}, 得分:{score_f:.1f})给高优角色【{best_back.role_name}】(Tier:{key_b[0]}, 得分:{score_b:.1f})让路",
                                     target_role=worst_front.role_name, inner_tier=4)
            if misplaced_in_front and vacant_back and len(occupied_front) > 1:
                for misplaced_unit in misplaced_in_front:
                    if engine._drag_allowed("unit_row_adjust", misplaced_unit.role_name, misplaced_unit.center, vacant_back[0].center, probe=True):
                        return _drag(4.2, "unit_row_adjust", misplaced_unit.role_name, misplaced_unit.center, vacant_back[0].center, f"站位修正：将后排专用角色【{misplaced_unit.role_name}】从前排移至后排空位", inner_tier=4)
            # 常驻主 C 优先前排最左 1 号位（零振荡：到位即停）
            want_slot1_carry = bool((amr is not None and getattr(amr, "priority_slot_1_carry", False)) or combat_ov.get("priority_slot_1_carry", False))
            if known_front:
                carries = [f for f in known_front if _is_primary_carry(f.role_name)]; target = max(carries, key=lambda f: _eff_role_score(f.role_name)) if carries else None
                if target is None:
                    pure = []
                    for f in known_front:
                        f_rts = set(engine.get_character_role_types(f.role_name)) if hasattr(engine, "get_character_role_types") else set()
                        if "主c" in f_rts and "辅助" not in f_rts: pure.append(f)
                    if pure: target = max(pure, key=lambda f: _eff_role_score(f.role_name))
                    elif want_slot1_carry and len(known_front) >= 2: target = max(known_front, key=lambda f: _eff_role_score(f.role_name))
                if target is not None:
                    left_vacants = [vf for vf in vacant_front if vf.center[0] < target.center[0] - 25]
                    if left_vacants:
                        leftmost_vac = min(left_vacants, key=lambda f: f.center[0])
                        if engine._drag_allowed("unit_row_adjust", target.role_name, target.center, leftmost_vac.center, probe=True):
                            return _drag(4.2, "unit_row_adjust", target.role_name, target.center, leftmost_vac.center, f"主C前排1号位站位：将主C【{target.role_name}】移至最左前排空位", inner_tier=4)
                    if len(known_front) >= 2:
                        slot_1 = min(known_front, key=lambda f: f.center[0]); same_priority = _is_primary_carry(slot_1.role_name)
                        score_better = True if (carries and not same_priority) else (_eff_role_score(target.role_name) > _eff_role_score(slot_1.role_name) + 1e-4)
                        if target is not slot_1 and not same_priority and score_better and engine._drag_allowed("unit_row_swap", target.role_name, target.center, slot_1.center, probe=True):
                            return _drag(4.2, "unit_row_swap", target.role_name, target.center, slot_1.center, f"主C前排1号位优先：将前排主C【{target.role_name}】换至最左1号位", target_role=slot_1.role_name, inner_tier=4)
            return None
        def _eval_t50(_c):
            if not (ledger.current_pop >= ledger.max_capacity or not vacant_fields) or "role_replacement_sell" in disabled_actions: return None
            f_max_star, two_star_cnts, three_star_stds = _star_stats(engine, occupied_fields, occupied_bench, lambda s: s.role_name)
            def _is_surplus_2star_bench(b_slot):
                if not b_slot.role_name or not engine.is_known_character(b_slot.role_name): return False
                b_std = engine.resolve_role_name(b_slot.role_name) or b_slot.role_name
                if b_std in three_star_stds: return True
                if f_max_star.get(b_std, 0) < 2: return False
                b_rts = tuple(engine.get_character_role_types(b_slot.role_name)) if hasattr(engine, "get_character_role_types") else (); ov_chars = getattr(engine, "client_override_characters", ())
                is_wl = bool(b_slot.role_name in ov_chars or b_std in ov_chars or (hasattr(engine, "_is_role_preferred_override") and engine._is_role_preferred_override(b_slot.role_name, b_std)))
                return not should_chase_three_star(engine, b_std, role_types=b_rts, is_locked_carry=_is_primary_carry(b_slot.role_name), is_wishlist=is_wl, two_star_count=two_star_cnts.get(b_std, 0))
            def _bench_weight(b_slot):
                st_b = max(1, int(getattr(b_slot, "star", 1) or 1)); sc = _eff_role_score(b_slot.role_name) * st_b if engine.is_known_character(b_slot.role_name) else float(cfg.bench.eviction_unknown_role_score)
                return (round(sc, 3), -float(extract_slot_center(b_slot)[0]))
            now_ts_t50 = time.time()
            def _sellable(b): return (b is not leftmost_bench_slot_obj and not getattr(b, "low_confidence", False) and bool(b.role_name) and engine.is_known_character(b.role_name) and not _is_fresh_buy_slot(b, b.role_name, now_ts_t50) and not is_special_protected_unit(b, b.role_name) and not _is_ov_protected(b.role_name))
            surplus_2star_bench = sorted([b for b in occupied_bench if _sellable(b) and _is_surplus_2star_bench(b)], key=_bench_weight)
            filler_bench = sorted([b for b in occupied_bench if _sellable(b) and not _is_valuable(b.role_name)], key=_bench_weight); bench_full_now = engine.is_bench_full(ledger)
            cur_gold = int(getattr(ledger, "current_gold", 0) or 0); auto_clean_unrelated = bool(getattr(cfg.bench, "auto_clean_unrelated_bench", True))
            sell_candidates: List[Tuple[Any, str]] = [(sb, f"场上【{sb.role_name}】已达2★放弃追3★，出售多余备战卡回收经济") for sb in surplus_2star_bench]
            if filler_bench:
                eff_cap = int(engine.get_effective_interest_cap() if hasattr(engine, "get_effective_interest_cap") else 50); sell_refund = max(1, int(getattr(cfg.economy, "shop_sell_refund", 1) or 1))
                can_hit_interest = eff_cap > 0 and cur_gold < eff_cap and ((cur_gold % 10) + sell_refund >= 10)
                for fb in filler_bench:
                    if bench_full_now: sell_candidates.append((fb, f"满人口清理备战席权重最低无关角色【{fb.role_name}】"))
                    elif can_hit_interest: sell_candidates.append((fb, f"卖权重最低杂牌【{fb.role_name}】凑整十利息档位(当前金币={cur_gold})"))
                    elif auto_clean_unrelated and engine.is_known_character(fb.role_name): sell_candidates.append((fb, f"整备阶段自动清理备战席无关角色【{fb.role_name}】"))
            if bench_full_now and not sell_candidates:
                evict_fb = engine.get_eviction_candidate(ledger, sell_pos=sell_pos)
                if evict_fb is not None: sell_candidates.append((evict_fb, f"备战席满且均为有用角色，出售权重最低角色【{engine._extract_unit_raw_name(evict_fb)}】腾位"))
            sell_guard_t50 = getattr(ledger, "is_sell_blocked", None)
            for fb, sell_reason in sell_candidates:
                fb_center = extract_slot_center(fb); fb_name = engine._extract_unit_raw_name(fb) or getattr(fb, "role_name", "")
                if callable(sell_guard_t50):
                    try:
                        if bool(sell_guard_t50(fb_name, fb_center)): continue
                    except Exception: pass
                if engine._drag_allowed("role_replacement_sell", fb_name, fb_center, sell_pos, probe=True): return _drag(5, "role_replacement_sell", fb_name, fb_center, sell_pos, sell_reason)
            return None
        def _eval_t52(_c):
            if not equipment_mgr: return None
            eq_actions = equipment_mgr.plan_equipment_actions(ledger, policy_engine=engine)
            if not eq_actions: return None
            act = eq_actions[0] if isinstance(eq_actions, list) else eq_actions
            if act.get("action_type", "equip_item") == "click_item":
                c_pt = act.get("center") or act.get("from_pos", (0, 0))
                if not engine._click_allowed(c_pt, whitelist=True, probe=True): return None
                return _click(5.2, "click_item", act.get("target") or {"box": act.get("box", [0, 0, 0, 0]), "center": c_pt},
                              c_pt, act.get("box", [0, 0, 0, 0]), act.get("reason", f"点击使用特殊物品【{act.get('item_name', '')}】"),
                              {"act": act, "item_name": act.get("item_name", "")})
            from_p = act.get("from_pos") or act.get("drag_from") or (0, 0); to_p = act.get("to_pos") or act.get("drag_to") or (0, 0)
            if from_p == (0, 0) or to_p == (0, 0): return None
            return _bid(5.2, "equip_item", {"act": act, "from_pos": from_p, "to_pos": to_p, "item_name": act.get("item_name", ""),
                                             "target_role": act.get("target_role", ""),
                                             "reason": act.get("reason", f"为【{act.get('target_role', '')}】穿戴装备【{act.get('item_name', '')}】")})
        def _eval_t525(_c):
            item_slots_ref = list(getattr(ledger, "item_slots", []) or [])
            if not (engine.reforge_engine and item_slots_ref and occupied_fields): return None
            known_carries = [f for f in occupied_fields if not getattr(f, "low_confidence", False) and engine.is_known_character(f.role_name) and not engine.is_placeholder_unit(f)]
            if not known_carries: return None
            best_carry = max(known_carries, key=lambda f: _eff_role_score(f.role_name), default=None)
            bag_payload = [{"slot_id": idx, "name": getattr(s, "item_name", ""),
                            "item_name": (equipment_mgr.resolve_equipment_name(getattr(s, "item_name", ""))
                                          if (equipment_mgr and hasattr(equipment_mgr, "resolve_equipment_name")) else getattr(s, "item_name", "")) or getattr(s, "item_name", "")}
                           for idx, s in enumerate(item_slots_ref)]
            field_payload = [{"slot_id": idx, "role_name": getattr(f, "role_name", ""), "star": int(getattr(f, "star", 1) or 1),
                              "equipped_items": (equipment_mgr.get_hero_equipped_items(f) if (equipment_mgr and hasattr(equipment_mgr, "get_hero_equipped_items"))
                                                 else list(getattr(f, "equipped_items", ()) or ()))}
                             for idx, f in enumerate(field_slots)]
            carry_name = best_carry.role_name if best_carry else ""
            desired_items = (equipment_mgr.get_character_optimal_equipments(carry_name) if (carry_name and equipment_mgr and hasattr(equipment_mgr, "get_character_optimal_equipments")) else [])
            ref_dec = engine.reforge_engine.plan_reforge_and_detachment(
                bag_items=bag_payload, field_units=field_payload, main_carry_name=carry_name,
                desired_completed_items=desired_items, round_num=getattr(ledger, "round_num", None))
            if ref_dec.action_type not in (ReforgeActionType.USE_WRENCH_DETACH, ReforgeActionType.USE_FURNACE_REFORGE) or not (0 <= ref_dec.tool_slot_index < len(item_slots_ref)): return None
            from_p = extract_slot_center(item_slots_ref[ref_dec.tool_slot_index]); to_p = (0, 0)
            if ref_dec.action_type == ReforgeActionType.USE_WRENCH_DETACH and 0 <= ref_dec.target_slot_index < len(field_slots): to_p = extract_slot_center(field_slots[ref_dec.target_slot_index])
            elif ref_dec.action_type == ReforgeActionType.USE_FURNACE_REFORGE and 0 <= ref_dec.target_slot_index < len(item_slots_ref): to_p = extract_slot_center(item_slots_ref[ref_dec.target_slot_index])
            if from_p == (0, 0) or to_p == (0, 0) or not engine._drag_allowed("reforge_tool_use", ref_dec.target_role_name or ref_dec.tool_name, from_p, to_p, probe=True): return None
            # 计划阶段保持纯计算：预留意图只随竞价载荷下发，真正胜出提交时才落账（见 commit_probed_action）
            return _bid(5.25, "equip_item", {"tier": 5.2, "from_pos": from_p, "to_pos": to_p, "item_name": ref_dec.tool_name,
                                             "target_role": ref_dec.target_role_name, "reforge_action_type": ref_dec.action_type.value,
                                             "reforge_reservations": ref_dec.reservation_payload(),
                                             "reforge_round": getattr(ledger, "round_num", None),
                                             "reason": ref_dec.reason})
        def _eval_t55(_c):
            cur_gold = int(getattr(ledger, "current_gold", 0) or 0); pop_shortage = max(0, int(ledger.max_capacity) - int(ledger.current_pop))
            if is_opening_save_gold_active(existing_field_count=existing_field_cnt, effective_gold=cur_gold, cur_round=cur_round, max_pop=int(ledger.max_capacity), stage=live_stage, shortage=pop_shortage): return None
            gold_btn, visited, blocked = _shop_gate()
            if disable_shop_open or blocked or engine.is_bench_full(ledger) or gold_btn is None: return None
            if combat_scorer is not None and getattr(combat_scorer, "has_economy_head", False):
                try:
                    raw_hp_t55 = getattr(ledger, "current_hp", None)
                    if raw_hp_t55 is None: raw_hp_t55 = getattr(ledger, "player_hp", 100)
                    hp_t55 = int(raw_hp_t55 if raw_hp_t55 is not None else 100)
                    known_f_stars = [max(1, _slot_star(f)) for f in occupied_fields if engine.is_known_character(f.role_name) and not engine.is_placeholder_unit(f)]
                    avg_st_t55 = (sum(known_f_stars) / float(len(known_f_stars))) if known_f_stars else 1.0
                    pc_star_t55 = max(known_f_stars, default=1)
                    if primary_carry_role:
                        pc_hits = [max(1, _slot_star(u)) for u in occupied_fields + occupied_bench if _is_primary_carry(u.role_name)]
                        if pc_hits: pc_star_t55 = max(pc_hits)
                    one_star_map: Dict[str, int] = {}; max_st_map: Dict[str, int] = {}
                    for u in occupied_fields + occupied_bench:
                        rn_u = engine._extract_unit_raw_name(u)
                        if not rn_u or not engine.is_known_character(rn_u): continue
                        std_u = engine.resolve_role_name(rn_u) or rn_u; st_u = max(1, _slot_star(u))
                        max_st_map[std_u] = max(max_st_map.get(std_u, 0), st_u)
                        if st_u == 1: one_star_map[std_u] = one_star_map.get(std_u, 0) + 1
                    pair_cnt_t55 = sum(1 for rn_k, cnt_k in one_star_map.items() if cnt_k >= 2 and max_st_map.get(rn_k, 1) < 3)
                    reroll_c_t55 = int(engine.get_effective_reroll_cost()) if hasattr(engine, "get_effective_reroll_cost") else 2
                    exp_c_t55 = int(engine.get_effective_buy_exp_cost()) if hasattr(engine, "get_effective_buy_exp_cost") else 4
                    stage_pl_t55 = 1 if eval_stage == "early" else (2 if eval_stage == "mid" else 3)
                    if not visited:
                        econ_p = combat_scorer.predict_economy_action(
                            gold=cur_gold, hp=hp_t55, stage_plane=stage_pl_t55, stage_code=str(live_stage or ""),
                            current_pop=int(ledger.current_pop), max_pop=int(ledger.max_capacity),
                            exp_cost=exp_c_t55, reroll_cost=reroll_c_t55,
                            bench_count=len(occupied_bench), deployable_bench_count=len(deployable_bench),
                            avg_board_star=avg_st_t55, primary_carry_star=pc_star_t55, pair_count=pair_cnt_t55,
                            shop_open=False, round_shop_opened=False, allowed_actions=("hold_close", "open_shop"),
                        )
                        if isinstance(econ_p, dict):
                            p_open = float((econ_p.get("probs") or {}).get("open_shop", 0.0) or 0.0)
                            if econ_p.get("action") == "open_shop" or reroll_c_t55 == 0:
                                return _click(5.5, "shop_open", gold_btn, gold_btn.get("center", (0, 0)), gold_btn.get("box", [0, 0, 0, 0]),
                                              f"v2.1 model prep open_shop (p={p_open:.2f}, gold={cur_gold}, hp={hp_t55})")
                            return None
                    else:
                        last_exit_g = int(getattr(ledger, "last_shop_exit_gold", -1))
                        reopens_used = int(getattr(ledger, "model_shop_reopens", 0) or 0)
                        if last_exit_g >= 0 and cur_gold >= max(4, last_exit_g + 2) and reopens_used < 2:
                            econ_re = combat_scorer.predict_economy_action(
                                gold=cur_gold, hp=hp_t55, stage_plane=stage_pl_t55, stage_code=str(live_stage or ""),
                                current_pop=int(ledger.current_pop), max_pop=int(ledger.max_capacity),
                                exp_cost=exp_c_t55, reroll_cost=reroll_c_t55,
                                bench_count=len(occupied_bench), deployable_bench_count=len(deployable_bench),
                                avg_board_star=avg_st_t55, primary_carry_star=pc_star_t55, pair_count=pair_cnt_t55,
                                shop_open=False, round_shop_opened=True, allowed_actions=("hold_close", "open_shop"),
                            )
                            if isinstance(econ_re, dict) and econ_re.get("action") == "open_shop":
                                return _click(5.5, "shop_open", gold_btn, gold_btn.get("center", (0, 0)), gold_btn.get("box", [0, 0, 0, 0]),
                                              f"v2.1 model reopen_shop after gold gain ({last_exit_g}->{cur_gold}, conf={float(econ_re.get('confidence', 0.0)):.2f})",
                                              {"is_model_reopen": True})
                        return None
                except Exception as exc:
                    logger.debug("v2.1 economy head prep open_shop fallback: %s", exc)
            if visited or not (cur_gold >= 3 or engine.check_gold_intention(cur_gold, field_units=occupied_fields)): return None
            return _click(5.5, "shop_open", gold_btn, gold_btn.get("center", (0, 0)), gold_btn.get("box", [0, 0, 0, 0]), "本回合尚未逛过商店，点击金币展开免费商店")
        def _eval_t58(_c):
            def _special_click(b, reason):
                if not engine._click_allowed(b.center, whitelist=True, probe=True):
                    if engine._is_click_on_cooldown(b.center, whitelist=True): bid_state["pending_special_item"] = b.role_name
                    return None
                return _click(5.8, "click_item", {"box": b.box, "center": b.center}, b.center, b.box, reason, {"item_name": b.role_name})
            for b in raw_occupied_bench:
                if getattr(b, "low_confidence", False) or is_functional_item(b.role_name): continue
                if is_clickable_special_item(b.role_name):
                    bid = _special_click(b, f"备战席检出特殊物品【{b.role_name}】，执行点击打开")
                    if bid is not None: return bid
            return None
        def _eval_t59(_c):
            if "open_train_shop" in disabled_actions or ctx is None: return None
            try: from core.state_machine.nodes.modals.train_shop import should_proactively_open_train_shop
            except Exception: return None
            try: should_open, target, open_reason = should_proactively_open_train_shop(ctx, ledger, engine)
            except Exception: return None
            if not should_open or not isinstance(target, dict): return None
            center = extract_slot_center(target)
            if not center or center == (0, 0) or not engine._click_allowed(center, whitelist=True, cooldown_s=2.0, probe=True): return None
            return _click(5.9, "open_train_shop", target, center, target.get("box", [0, 0, 0, 0]), open_reason)
        def _eval_t65(_c):
            known_fields = [f for f in occupied_fields if engine.is_known_character(f.role_name) and not engine.is_placeholder_unit(f)]
            if len(occupied_front) == 0 and known_fields and vacant_front:
                for chosen in sorted(known_fields, key=_front_standing_priority_key, reverse=True):
                    if engine._drag_allowed("unit_row_adjust", chosen.role_name, chosen.center, vacant_front[0].center, probe=True):
                        return _drag(6.5, "unit_row_adjust", chosen.role_name, chosen.center, vacant_front[0].center, f"出战前保底：当前前排无人，将【{chosen.role_name}】移至前排以确保可出战")
            return None
        def _eval_t68(_c):
            pending_special_item = bid_state.get("pending_special_item")
            if not pending_special_item: return None
            return _msg(6.8, "combat_idle", f"等待备战席特殊物品【{pending_special_item}】开启响应，暂缓点击出战", inner_tier=5.8)
        def _eval_t70(_c):
            battle_btn = _detection(ctx, "btn_battle")
            if not battle_btn: return _msg(7, "combat_idle", "整备就绪，等待对局流转")
            btn_txt = ""
            for k in ("ocr_text", "text", "raw_text"):
                v = battle_btn.get(k)
                if v: btn_txt = str(v); break
            if not btn_txt: ov_val = battle_btn.get("ocr"); btn_txt = (ov_val.get("raw_text") or ov_val.get("text") or "") if isinstance(ov_val, dict) else (ov_val if isinstance(ov_val, str) else "")
            if not btn_txt and hasattr(ctx, "get_text_in_box"): btn_txt = ctx.get_text_in_box(battle_btn.get("box", []))
            clean_txt = "".join(str(btn_txt).split())
            if any(kw in clean_txt for kw in cfg.ocr.action_in_progress_keywords): return _msg(7, "combat_in_progress", f"对局处于【{clean_txt}】阶段，等待对局流转")
            return _click(7, "combat_started", battle_btn, battle_btn.get("center", (0, 0)), battle_btn.get("box", [0, 0, 0, 0]), "整备就绪，点击出战")
        _reset_probe = getattr(engine, "reset_action_probe_records", None)
        if callable(_reset_probe): _reset_probe()
        scheduler = ActionBidScheduler(); t42_memo: Dict[int, Optional[ActionBid]] = {}
        def _eval_t42_memo(_c):
            # unit_row_adjust / unit_row_swap 共享同一次评估结果，避免拖拽冷却被双计
            key = id(_c)
            if key not in t42_memo: t42_memo[key] = _eval_t42(_c)
            return t42_memo[key]
        for name, tier, fn in (("bench_cleanup_sell", 0.5, _eval_t05), ("mineral_pickup", 1.0, _eval_t10),
                               ("unit_deployment", 1.2, _eval_t30), ("field_low_score_sell", 1.5, _eval_t15),
                               ("unit_replacement", 4.0, _eval_t40), ("unit_row_adjust", 4.2, _eval_t42_memo),
                               ("unit_row_swap", 4.2, _eval_t42_memo), ("role_replacement_sell", 5.0, _eval_t50),
                               ("equip_item", 5.2, _eval_t52), ("reforge_tool_use", 5.25, _eval_t525),
                               ("shop_open", 5.5, _eval_t55), ("bench_special_click", 5.8, _eval_t58),
                               ("open_train_shop", 5.9, _eval_t59), ("front_row_fallback", 6.5, _eval_t65),
                               ("pending_special_wait", 6.8, _eval_t68), ("combat_ready", 7.0, _eval_t70)):
            scheduler.register_tier(name, tier, fn)
        suppressed_actions: Optional[Set[str]] = None; ctx_extra = getattr(ctx, "extra_info", None)
        if isinstance(ctx_extra, dict) and isinstance(ctx_extra.get("suppressed_actions"), (set, frozenset, list, tuple)): suppressed_actions = {str(a).strip() for a in ctx_extra["suppressed_actions"] if str(a).strip()}
        idle_msg = "整备就绪，等待对局流转"; result = scheduler.evaluate_to_dict(ctx, suppressed_actions=suppressed_actions or None, default_bid={"tier": 7, "action_type": "combat_idle", "reason": idle_msg, "message": idle_msg})
        _commit_winner = getattr(engine, "commit_probed_action", None)
        if callable(_commit_winner):
            try: _commit_winner(str(result.get("action_type") or ""), result)
            except Exception as _commit_exc: logger.debug("commit probed action failed: %s", _commit_exc)
        skipped = list(getattr(scheduler, "last_suppressed_skips", []) or [])
        if skipped: logger.info("动作熔断跳过，顺延执行下一顺位：已跳过 %s，改选 %s", skipped, result.get("action_type"))
        return result
__all__ = ["CombatBidRules"]
