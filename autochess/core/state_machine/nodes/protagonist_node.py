from __future__ import annotations
import logging
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.economy_willingness import check_gold_intention
from core.decision.mechanics.traits import get_trait_registry
from core.infra.action import ActionExecutor
from core.season.fuzzy_matcher import ProtagonistHaloMatcher
from core.season.repository import get_data_repository
from core.settings import GLOBAL_SETTINGS, extract_slot_center, extract_slot_role_name
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.shared_helpers import (_drag_safe, _extract_slot_ocr_if_needed, _get_card_ocr_text,)
from core.state_machine.subtasks import (click_target, extract_detection_ocr_text, find_confirm_target, get_ctx_resolution,)
logger = logging.getLogger("StateNodes.Protagonist"); _RE_INT = re.compile(r"\d+")
_DEFAULT_SATISFACTORY_WEIGHT = 80.0; _DEFAULT_GOLD_WILLINGNESS_EXTRA_WEIGHT = 0.20
_MAX_PROTAGONIST_REFRESHES = 4; _DRAG_REPEAT_GUARD_S = 1.2
_MAX_CORE_MISSING_SKIPS = 3; _MAX_DRAG_FAILURES_BEFORE_DEGRADE = 3
_MAX_AWAIT_PLACEMENT_FRAMES = 3; _PICK_TIER_BACKROW_SURVIVAL_BLOCKED = - 1.0e6
_PICK_TIER_LOCKED_PRIMARY_CARRY = 1.0e5; _PICK_TIER_MAIN_CARRY = 1.0e3
_PICK_TIER_FRONT_ROW = 1.0e2; _PICK_TIER_SURVIVAL_ONLY = 1.0e3
_PICK_TIER_SUPPORT = 5.0e2
_TARGET_ROLE_ATTRS: Tuple[str, ...] = ("wishlist_roles", "target_roles", "core_carry_roles")
_GUIDE_ROLE_KEYS: Tuple[str, ...] = ("stage_roles", "final_roles", "carry_roles")
_CARRY_HINT_KEYS: Tuple[str, ...] = ("locked_primary_carry", "primary_carry", "main_carry")
def _match_state() -> Any:
    try:
        from core.state_machine.match_state import GLOBAL_MATCH_STATE
        return GLOBAL_MATCH_STATE
    except Exception: return None
def _ctx_extra(ctx: Any) -> Dict[str, Any]:
    extra = getattr(ctx, "extra_info", None)
    return extra if isinstance(extra, dict) else {}
def _as_int(value: Any) -> Optional[int]:
    try: return int(value)
    except (TypeError, ValueError): return None
def _as_float(value: Any, default: float = 0.0) -> float:
    try: return float(default if value is None else value)
    except (TypeError, ValueError): return default
def _det_center(det: Dict[str, Any]) -> Tuple[int, int]:
    c = extract_slot_center(det)
    if c and c != (0, 0): return int(c[0]), int(c[1])
    b = det.get("box")
    if isinstance(b, (list, tuple)) and len(b) >= 4 and float(b[2]) > float(b[0]): return int(round((float(b[0]) + float(b[2])) * 0.5)), int(round((float(b[1]) + float(b[3])) * 0.5))
    return (0, 0)
def _get_empty_placeholders() -> Tuple[str, ...]:
    try:
        kw = get_data_repository().get_ui_keywords("protagonist"); vals = kw.get("empty_placeholders") if isinstance(kw, dict) else None
        if isinstance(vals, (list, tuple)) and vals: return tuple(str(v).strip().lower() for v in vals if str(v).strip())
    except Exception: pass
    return ("empty", "空", "unknown")
def _is_special_protagonist_excluded(role_name: str, det: Optional[Dict[str, Any]] = None) -> bool:
    clean = (role_name or "").strip()
    if not clean or clean.lower() in _get_empty_placeholders(): return True
    if isinstance(det, dict) and (bool(det.get("low_confidence", False)) or bool(det.get("is_placeholder", False)) or bool(det.get("is_special_entity", False))):
        return True
    try:
        reg = get_trait_registry()
        return bool(reg.is_special_entity(clean) or reg.is_unmovable(clean))
    except Exception: return False
class ProtagonistSelectStateNode(BaseStateNode):
    state_id = getattr(StateID, "PROTAGONIST_SELECT", StateID.UNKNOWN)
    def __init__(self, policy_engine: Optional[CurrencyWarPolicyEngine] = None, board_ledger: Optional[BoardLedger] = None, session_store: Optional[Any] = None, refresh_tracker: Optional[Any] = None, halo_matcher: Optional[ProtagonistHaloMatcher] = None, satisfactory_weight: Optional[float] = None, gold_willingness_extra_weight: float = _DEFAULT_GOLD_WILLINGNESS_EXTRA_WEIGHT, * args: Any, ** kwargs: Any,) -> None:
        super().__init__(* args, ** kwargs); self.policy_engine = policy_engine or CurrencyWarPolicyEngine()
        self.board_ledger = board_ledger; self.session_store = session_store
        self.refresh_tracker = refresh_tracker; self.halo_matcher = halo_matcher or ProtagonistHaloMatcher()
        default_sat = getattr(self.halo_matcher, "default_satisfactory_weight", _DEFAULT_SATISFACTORY_WEIGHT)
        self.satisfactory_weight: float = float(satisfactory_weight) if satisfactory_weight is not None else float(default_sat)
        self.gold_willingness_extra_weight = float(gold_willingness_extra_weight); self._clear_tracking()
    def _clear_tracking(self) -> None:
        self._protagonist_refresh_count: int = 0; self._last_drag_target_role: Optional[str] = None; self._last_drag_target_ts: float = 0.0
        self._consecutive_drag_failures: int = 0; self._core_missing_streak: int = 0; self._awaiting_placement_streak: int = 0
    def reset_runtime_state(self) -> None: self._clear_tracking()
    def _resolve_role_name(self, raw_name: str) -> str:
        clean = str(raw_name or "").strip()
        if not clean or clean.lower() in _get_empty_placeholders(): return ""
        if self.policy_engine is not None and hasattr(self.policy_engine, "resolve_role_name"):
            try:
                resolved = self.policy_engine.resolve_role_name(clean)
                if resolved: return str(resolved).strip()
            except Exception: pass
        return clean
    def _add_roles(self, target: Set[str], raw_values: Any) -> Set[str]:
        for raw in raw_values or ():
            rn = self._resolve_role_name(raw)
            if rn: target.add(rn)
        return target
    def _known_role(self, raw: Any) -> str: return self._resolve_role_name(raw) or str(raw or "").strip()
    def _score_role(self, role_name: str) -> float:
        if not role_name: return 0.0
        if self.policy_engine is not None:
            for attr in ("_score_role_effective", "calculate_role_score"):
                if hasattr(self.policy_engine, attr):
                    try: return float(getattr(self.policy_engine, attr)(role_name))
                    except Exception: pass
        return 100.0
    def _read_current_gold(self, ctx: PerceptionContext) -> int:
        for d in getattr(ctx, "detections", []) or []:
            if d.get("class_name") != "num_gold": continue
            m = _RE_INT.search(str(extract_detection_ocr_text(d, ctx) or ""))
            if m and _as_int(m.group(0)) is not None: return int(m.group(0))
            value = _as_int(d["gold"] if d.get("gold") is not None else d.get("extracted_value"))
            if value is not None: return value
        extra = _ctx_extra(ctx); gold_value = _as_int(extra["current_gold"]) if extra.get("current_gold") is not None else None
        if gold_value is not None: return gold_value
        if self.board_ledger is not None: return int(getattr(self.board_ledger, "current_gold", 0) or 0)
        return 0
    def _get_target_lineup_roles(self) -> Set[str]:
        roles: Set[str] = set(); pe = self.policy_engine
        if pe is None: return roles
        try:
            main_bond = getattr(pe, "main_bond", None); self._add_roles(roles, pe.get_bond_characters(main_bond) if (main_bond and hasattr(pe, "get_bond_characters")) else None)
            for attr in _TARGET_ROLE_ATTRS: self._add_roles(roles, getattr(pe, attr, None))
            active_guide = getattr(pe, "active_guide_summary", None)
            if isinstance(active_guide, dict):
                for key in _GUIDE_ROLE_KEYS: self._add_roles(roles, active_guide.get(key))
        except Exception: pass
        return roles
    def _get_bond_member_roles(self, bond_name: str) -> Set[str]:
        members: Set[str] = set(); bond = str(bond_name or "").strip(); pe = self.policy_engine
        if not bond or pe is None: return members
        getter = getattr(pe, "get_bond_characters", None)
        if callable(getter):
            try: self._add_roles(members, getter(bond))
            except Exception: pass
        if members: return members
        char_bonds = getattr(pe, "_char_bonds", None)
        if isinstance(char_bonds, dict):
            for role, bonds in char_bonds.items():
                try:
                    if bond in (bonds or ()): self._add_roles(members, (role,))
                except Exception: continue
        return members
    def _get_core_lineup_roles(self) -> Set[str]:
        empty: Set[str] = set(); pe = self.policy_engine
        if pe is None: return empty
        guide = getattr(pe, "active_guide_summary", None); guide_dict: Dict[str, Any] = guide if isinstance(guide, dict) else {}
        locked_carry = self._resolve_locked_primary_carry(); main_bond = str(getattr(pe, "main_bond", "") or "").strip()
        bond_members = self._get_bond_member_roles(main_bond) if main_bond else set()
        wish_roles = self._add_roles(set(), (r for attr in _TARGET_ROLE_ATTRS for r in (getattr(pe, attr, None) or ())))
        guide_roles = self._add_roles(set(), (r for key in _GUIDE_ROLE_KEYS for r in (guide_dict.get(key) or ())))
        engine_roles: Set[str] = set(); core_getter = getattr(pe, "get_core_lineup_roles", None)
        if callable(core_getter):
            try: self._add_roles(engine_roles, core_getter())
            except Exception: pass
        commitment = getattr(pe, "lineup_commitment", None)
        if commitment is not None and hasattr(commitment, "get_core_lineup_roles"):
            try: core_roles_raw = commitment.get_core_lineup_roles(bond_members, wish_roles)
            except TypeError:
                try: core_roles_raw = commitment.get_core_lineup_roles()
                except Exception: core_roles_raw = ()
            except Exception: core_roles_raw = ()
            self._add_roles(engine_roles, core_roles_raw)
        if not (locked_carry or main_bond or guide_roles or wish_roles or engine_roles): return empty
        roles: Set[str] = set(engine_roles) | bond_members | wish_roles | guide_roles
        if locked_carry: roles.add(locked_carry)
        return roles
    def _resolve_locked_primary_carry(self) -> str:
        pe = self.policy_engine
        if pe is None: return ""
        candidates = [""]; carry_getter = getattr(pe, "get_locked_primary_carry", None)
        if callable(carry_getter):
            try: candidates.append(str(carry_getter() or ""))
            except Exception: pass
        commitment = getattr(pe, "lineup_commitment", None)
        if commitment is not None and hasattr(commitment, "get_locked_primary_carry"):
            try: candidates.append(str(commitment.get_locked_primary_carry() or ""))
            except Exception: pass
        guide = getattr(pe, "active_guide_summary", None)
        if isinstance(guide, dict):
            candidates.extend(raw for raw in (guide.get(key) for key in _CARRY_HINT_KEYS) if isinstance(raw, str))
        for raw in candidates:
            clean = str(raw or "").strip()
            if not clean: continue
            rn = self._resolve_role_name(clean)
            if rn: return rn
        return ""
    def _pair_refresh_buttons(self, shop_cards: List[Dict[str, Any]], refresh_btns: List[Dict[str, Any]],) -> Dict[int, Optional[Dict[str, Any]]]:
        mapping: Dict[int, Optional[Dict[str, Any]]] = {i: None for i in range(len(shop_cards))}
        if not shop_cards or not refresh_btns: return mapping
        card_order = sorted(range(len(shop_cards)), key = lambda i: _det_center(shop_cards[i])[0]); btn_order = sorted(refresh_btns, key = lambda b: _det_center(b)[0])
        if len(card_order) == len(btn_order):
            mapping.update(dict(zip(card_order, btn_order))); return mapping
        for idx in card_order:
            cx = _det_center(shop_cards[idx])[0]; mapping[idx] = min(btn_order, key = lambda b: abs(_det_center(b)[0] - cx))
        return mapping
    def _get_role_cost(self, role_name: str) -> Optional[int]:
        pe = self.policy_engine
        if pe is None or not role_name: return None
        try:
            char_costs = getattr(pe, "_char_costs", None)
            if isinstance(char_costs, dict):
                for key in (self._resolve_role_name(role_name) or role_name, role_name):
                    if key in char_costs: return int(char_costs[key])
        except Exception: pass
        return None
    def _get_role_bonds(self, role_name: str) -> List[str]:
        pe = self.policy_engine
        if pe is None or not role_name: return []
        try: return list(pe.get_character_bonds(role_name) or []) if hasattr(pe, "get_character_bonds") else []
        except Exception: return []
    def _read_current_hp(self, ctx: PerceptionContext) -> Optional[int]:
        for raw in (_ctx_extra(ctx).get("hp"), getattr(ctx, "hp", None)):
            hp = _as_int(raw)
            if hp is not None: return hp
        ms = _match_state()
        return _as_int(getattr(ms, "hp", None)) if ms is not None else None
    def _get_existing_halo_roles(self) -> Set[str]:
        haloed: Set[str] = set(); ms = _match_state()
        if ms is not None and hasattr(ms, "get_roles_with_protagonist_halo"):
            try:
                for raw_r in ms.get_roles_with_protagonist_halo() or ():
                    rn = self._known_role(raw_r)
                    if rn: haloed.add(rn)
            except Exception: pass
        store = self.session_store
        if store is not None:
            try:
                events = getattr(store, "events", None)
                if events is None and hasattr(store, "get_events"): events = store.get_events()
                for ev in events or ():
                    if not isinstance(ev, dict) or ev.get("event_type") != "protagonist_selected": continue
                    payload = ev.get("payload") or {}; rn = self._known_role(payload.get("selected_role") or payload.get("selected") or "")
                    if rn: haloed.add(rn)
            except Exception: pass
        return haloed
    def _eval_halo_rule_bus(self, token: str, field_roles_set: Set[str], haloed_set: Set[str], suitable_roles: List[str], field_units: Optional[List[Dict[str, Any]]], main_carry_role: str, current_gold: Optional[int], current_hp: Optional[int],) -> Tuple[bool, bool, bool, bool, float, Set[str], Dict[str, float]]:
        legal_field_roles: Set[str] = {r for r in field_roles_set if r not in haloed_set}; role_eval_deltas: Dict[str, float] = {}
        blocked = False; avoid = False; prefer = False; prefer_low = False; delta = 0.0
        if not token: return blocked, avoid, prefer, prefer_low, delta, legal_field_roles, role_eval_deltas
        try:
            from core.decision.match_rule_bus import get_match_rule_bus
            bus = get_match_rule_bus(); global_ev = bus.evaluate_halo_for_role(token, "", gold = current_gold, hp = current_hp,)
            avoid = bool(global_ev.avoid_main_carry); prefer = bool(global_ev.prefer_main_carry); prefer_low = bool(global_ev.prefer_low_weight_role)
            if not global_ev.allowed: blocked = True; delta += global_ev.score_delta
            units = field_units or []
            if units:
                unit_costs = [self._get_role_cost(u["role_name"]) for u in units]; valid_costs = [int(c) for c in unit_costs if c is not None]
                board_max_cost = max(valid_costs) if valid_costs else None; suitable_set = set(suitable_roles)
                allowed_roles: Set[str] = set(); best_unit_delta: Optional[float] = None
                for u, u_cost in zip(units, unit_costs):
                    rn = u["role_name"]; u_ev = bus.evaluate_halo_for_role(token, rn, role_cost = u_cost, role_bonds = self._get_role_bonds(rn), is_main_carry = (bool(main_carry_role) and rn == main_carry_role), is_special_entity = _is_special_protagonist_excluded(rn, u.get("det")), has_existing_halo = (rn in haloed_set), gold = current_gold, hp = current_hp, board_max_cost = board_max_cost, is_recommended_role = (rn in suitable_set) if suitable_set else False,)
                    role_eval_deltas[rn] = float(u_ev.score_delta)
                    avoid = avoid or bool(u_ev.avoid_main_carry); prefer = prefer or bool(u_ev.prefer_main_carry); prefer_low = prefer_low or bool(u_ev.prefer_low_weight_role)
                    if u_ev.allowed:
                        allowed_roles.add(rn)
                        if best_unit_delta is None or u_ev.score_delta > best_unit_delta: best_unit_delta = float(u_ev.score_delta)
                legal_field_roles = allowed_roles
                if not allowed_roles: blocked = True; delta -= 150.0
                elif best_unit_delta is not None and best_unit_delta > 0.0: delta += best_unit_delta
        except Exception as exc: logger.debug("MatchRuleBus 光环防呆评估失败: %s", exc)
        return blocked, avoid, prefer, prefer_low, delta, legal_field_roles, role_eval_deltas
    def _evaluate_halo_card(self, card: Dict[str, Any], ctx: PerceptionContext, field_roles_set: Set[str], target_roles_set: Set[str], *, field_units: Optional[List[Dict[str, Any]]] = None, already_haloed_roles: Optional[Set[str]] = None, main_carry_role: str = "", locked_carry_role: str = "", current_gold: Optional[int] = None, current_hp: Optional[int] = None, core_lineup_roles: Optional[Set[str]] = None,) -> Dict[str, Any]:
        raw_text = _get_card_ocr_text(card, ctx); matched_entry: Optional[Dict[str, Any]] = None; match_score = 0.0
        if raw_text and self.halo_matcher is not None and getattr(self.halo_matcher, "entries", None): matched_entry, match_score = self.halo_matcher.match (raw_text)
        title = ""; halo_id = ""; base_weight = 0.0; suitable_roles: List[str] = []; suitable_bonds: List[str] = []
        if matched_entry:
            title = str(matched_entry.get("title") or "").strip(); halo_id = str(matched_entry.get("halo_id") or matched_entry.get("content_id") or title).strip()
            base_weight = _as_float(matched_entry.get("weight", 0.0))
            for r in matched_entry.get("suitable_roles") or []:
                rn = self._resolve_role_name(r)
                if rn and rn not in suitable_roles: suitable_roles.append(rn)
            suitable_bonds = [str(b).strip() for b in (matched_entry.get("suitable_bonds") or []) if str(b).strip()]
        haloed_set: Set[str] = set(already_haloed_roles or ())
        rule_blocked, avoid_main_carry, prefer_main_carry, prefer_low_weight_role, rule_score_delta, legal_field_roles, role_eval_deltas = self._eval_halo_rule_bus(title or halo_id, field_roles_set, haloed_set, suitable_roles, field_units, main_carry_role, current_gold, current_hp,)
        matched_field_roles = [r for r in suitable_roles if r in field_roles_set and r in legal_field_roles]; matched_target_roles = [r for r in suitable_roles if r in target_roles_set]
        core_roles: Set[str] = {str(r).strip() for r in (core_lineup_roles or ()) if str(r).strip()}; matched_filler_roles: List[str] = []
        if core_roles: matched_filler_roles = [r for r in matched_field_roles if r not in core_roles]; matched_field_roles = [r for r in matched_field_roles if r in core_roles]
        filler_only = bool(matched_filler_roles) and not matched_field_roles
        main_bond = getattr(self.policy_engine, "main_bond", None) if self.policy_engine else None
        bond_bonus = 10.0 if (main_bond and main_bond in suitable_bonds) else 0.0
        model_halo_bonus = 0.0; model_halo_tags: List[str] = []
        scorer = getattr(self.policy_engine, "lineup_model_scorer", None) if self.policy_engine else None
        if scorer is not None and getattr(scorer, "has_guides", False) and hasattr(scorer, "score_protagonist_halo"):
            try:
                from core.decision.lineup_model_scorer import collect_live_match_context
                mctx = collect_live_match_context(self.policy_engine); model_halo_bonus, model_halo_tags = scorer.score_protagonist_halo(title or halo_id, raw_text, owned_roles = list(field_roles_set), stage_plane = max(2, int(mctx.get("stage_plane", 2))), environment = mctx.get("environment", ""), strategies = mctx.get("strategies", ()), items = mctx.get("items", ()), main_bond = str(main_bond or ""),)
            except Exception: model_halo_bonus = 0.0
        filler_only_penalty = - 30.0 if filler_only else 0.0; eff_weight = base_weight + bond_bonus + rule_score_delta + model_halo_bonus + filler_only_penalty
        locked_carry_pending = bool(locked_carry_role and locked_carry_role not in haloed_set and any(u["role_name"] == locked_carry_role for u in (field_units or ())))
        if locked_carry_pending:
            carry_hit = locked_carry_role in matched_field_roles; high_tier_output = bool(not filler_only and not avoid_main_carry and not prefer_low_weight_role and base_weight >= max(90.0, self.satisfactory_weight * 1.15))
            satisfactory = bool(not rule_blocked and (carry_hit or high_tier_output))
        else: satisfactory = (not rule_blocked and (bool(matched_field_roles) or (not filler_only and base_weight >= self.satisfactory_weight) or (not filler_only and model_halo_bonus >= 22.0 and eff_weight >= self.satisfactory_weight * 0.85)))
        best_matched_field_role: Optional[str] = None; best_matched_field_role_score = 0.0
        if matched_field_roles: best_matched_field_role = max(matched_field_roles, key = self._score_role); best_matched_field_role_score = self._score_role(best_matched_field_role)
        return {
            "card": card, "raw_text": raw_text, "matched": matched_entry is not None, "match_score": match_score,
            "title": title or (raw_text[:16] if raw_text else "未知光环"), "halo_id": halo_id or title or (raw_text[:16] if raw_text else "未知光环"),
            "base_weight": base_weight, "effective_weight": eff_weight, "core_lineup_roles": sorted(core_roles),
            "matched_field_roles": matched_field_roles, "matched_filler_roles": matched_filler_roles, "matched_target_roles": matched_target_roles,
            "filler_only_penalty": filler_only_penalty, "best_matched_field_role": best_matched_field_role, "best_matched_field_role_score": best_matched_field_role_score,
            "satisfactory": satisfactory, "rule_blocked": rule_blocked, "avoid_main_carry": avoid_main_carry,
            "prefer_main_carry": prefer_main_carry, "prefer_low_weight_role": prefer_low_weight_role, "legal_field_roles": legal_field_roles,
            "role_eval_deltas": role_eval_deltas, "center": _det_center(card),
        }
    def _choose_highest_field_role(self, field_units: List[Dict[str, Any]], *, locked_carry: str = "", offensive: bool = True,) -> Optional[Dict[str, Any]]:
        unique_by_role: Dict[str, Dict[str, Any]] = {}
        for u in field_units: unique_by_role.setdefault(u["role_name"], u)
        if not unique_by_role: return None
        pe = self.policy_engine
        def _role_types(rn: str) -> Set[str]:
            try: return set(pe.get_character_role_types(rn) or ()) if pe is not None else set()
            except Exception: return set()
        def _is_front(rn: str) -> bool:
            try: return bool(pe.is_front_row_role(rn)) if pe is not None else True
            except Exception: return True
        def _rank_key(u: Dict[str, Any]) -> Tuple[float, float, float]:
            rn = u["role_name"]; types = _role_types(rn); is_main_c = "主c" in types
            is_survival_only = ("生存" in types) and not is_main_c; is_back = not _is_front(rn)
            locked = 1.0 if (locked_carry and rn == locked_carry) else 0.0; cx = - float(u["center"][0])
            if offensive:
                if is_back and is_survival_only: return (_PICK_TIER_BACKROW_SURVIVAL_BLOCKED, float(u["score"]), cx)
                base = float(u["score"])
                if locked: base += _PICK_TIER_LOCKED_PRIMARY_CARRY
                elif is_main_c: base += _PICK_TIER_MAIN_CARRY
                elif not is_back: base += _PICK_TIER_FRONT_ROW
                return (base, 0.0 if is_back else 1.0, cx)
            base = float(u["score"])
            if is_survival_only: base += _PICK_TIER_SURVIVAL_ONLY
            elif "辅助" in types: base += _PICK_TIER_SUPPORT
            return (base, 0.0 if is_back else 1.0, cx)
        ranked = sorted(unique_by_role.values(), key = _rank_key, reverse = True); return ranked[0] if ranked else None
    def _unique_units(self, units: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        unique: Dict[str, Dict[str, Any]] = {}
        for u in units:
            if u["role_name"] not in unique or u["is_protagonist_slot"]: unique[u["role_name"]] = u
        return unique
    def _record_session_event(self, event_type: str, payload: Dict[str, Any], ctx: PerceptionContext) -> None:
        if self.session_store is None or not hasattr(self.session_store, "record_event"): return
        rnd = getattr(ctx, "round_num", None)
        if rnd is None and self.board_ledger is not None: rnd = getattr(self.board_ledger, "round_num", 1)
        try: self.session_store.record_event(event_type, payload, round_num = int(rnd or 1))
        except Exception as exc: logger.debug("记录 %s 事件失败: %s", event_type, exc)
    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        dets = getattr(ctx, "detections", []) or []; shop_cards = [d for d in dets if d.get("class_name") == "slot_shop"]
        refresh_btns = [d for d in dets if d.get("class_name") == "btn_refresh"]; front_slots = [d for d in dets if d.get("class_name") == "slot_front"]
        confirm_btn = find_confirm_target(ctx)
        if not shop_cards: return ActionResult(success = False, action_type = "protagonist_no_cards", message = "主角光环选择界面未检出 slot_shop")
        _extract_slot_ocr_if_needed(shop_cards, ctx); protagonist_slot: Optional[Dict[str, Any]] = None; protagonist_slot_role = ""; field_units: List[Dict[str, Any]] = []
        if front_slots:
            sw, sh = get_ctx_resolution(ctx)
            anchor_cx, anchor_cy = float(sw) * 0.501, float(sh) * 0.443
            centered = [
                fs for fs in front_slots
                if abs(float(_det_center(fs)[0]) - float(sw) * 0.50) <= float(sw) * 0.12
                and float(sh) * 0.30 <= float(_det_center(fs)[1]) <= float(sh) * 0.56
            ]
            if centered:
                protagonist_slot = min(
                    centered,
                    key=lambda d: (
                        ((float(_det_center(d)[0]) - anchor_cx) / max(1.0, float(sw))) ** 2
                        + ((float(_det_center(d)[1]) - anchor_cy) / max(1.0, float(sh))) ** 2
                    ),
                )
            else:
                protagonist_slot = min(front_slots, key = lambda d: _det_center(d)[1])
            for fs in front_slots:
                is_protag = fs is protagonist_slot; rn = self._resolve_role_name(extract_slot_role_name(fs))
                if _is_special_protagonist_excluded(rn, fs): continue
                if self.policy_engine is not None and hasattr(self.policy_engine, "is_known_character") and not self.policy_engine.is_known_character(rn):
                    continue
                if is_protag: protagonist_slot_role = rn
                field_units.append({"det": fs, "role_name": rn, "score": self._score_role(rn), "center": _det_center(fs), "is_protagonist_slot": is_protag,})
        if self.policy_engine is not None and field_units:
            try: self.policy_engine.derive_main_bond([u["role_name"] for u in field_units], [])
            except Exception: pass
        already_haloed_roles = self._get_existing_halo_roles(); eligible_field_units = [u for u in field_units if u["role_name"] not in already_haloed_roles]
        all_roles_already_haloed = bool(field_units) and not eligible_field_units
        if already_haloed_roles and eligible_field_units: logger.info("主角光环防覆盖过滤：排除已持有光环角色 %s，剩余可选角色 %s", sorted(already_haloed_roles), [u["role_name"] for u in eligible_field_units],)
        elif all_roles_already_haloed: logger.warning("场上全部候选角色均已持有主角光环 %s，兜底将避开高分主C选择最低权重角色覆盖", sorted(already_haloed_roles),)
        candidate_units = eligible_field_units if eligible_field_units else field_units; field_roles_set = {u["role_name"] for u in candidate_units}
        target_roles_set = {r for r in self._get_target_lineup_roles() if r not in already_haloed_roles}; core_lineup_roles = self._get_core_lineup_roles()
        eligible_core_units = [u for u in candidate_units if u["role_name"] in core_lineup_roles]; core_missing_on_field = bool(core_lineup_roles) and not eligible_core_units
        selection_pool = eligible_core_units if eligible_core_units else candidate_units; core_restricted = bool(eligible_core_units) and bool(core_lineup_roles)
        if core_lineup_roles: logger.info("主角光环核心阵容守卫：核心阵容=%s，合规核心候选=%s，候选池=%s", sorted(core_lineup_roles), [u["role_name"] for u in eligible_core_units], [u["role_name"] for u in selection_pool],)
        locked_carry_role = self._resolve_locked_primary_carry(); main_carry_role = locked_carry_role
        if not main_carry_role and field_units: main_carry_role = max(field_units, key = lambda u: (u["score"], - u["center"][0]))["role_name"]
        current_gold_for_eval = self._read_current_gold(ctx); current_hp_for_eval = self._read_current_hp(ctx)
        evals = [self._evaluate_halo_card(card, ctx, field_roles_set, target_roles_set, field_units = candidate_units, already_haloed_roles = set() if all_roles_already_haloed else already_haloed_roles, main_carry_role = main_carry_role, locked_carry_role = locked_carry_role, current_gold = current_gold_for_eval, current_hp = current_hp_for_eval, core_lineup_roles = core_lineup_roles,) for card in shop_cards]
        refresh_map = self._pair_refresh_buttons(shop_cards, refresh_btns); halo_db_nonempty = bool(self.halo_matcher is not None and getattr(self.halo_matcher, "entries", None))
        any_matched_in_db = any(e["matched"] for e in evals); any_satisfactory = any(e["satisfactory"] for e in evals); can_refresh_more = self._protagonist_refresh_count < _MAX_PROTAGONIST_REFRESHES
        if halo_db_nonempty and any_matched_in_db and not any_satisfactory and refresh_btns and can_refresh_more:
            current_gold = self._read_current_gold(ctx); pe = self.policy_engine
            min_gold_ov = (pe.get_effective_gold_floor() if (pe is not None and hasattr(pe, "get_effective_gold_floor")) else None); int_cap_ov = (pe.get_effective_interest_cap() if (pe is not None and hasattr(pe, "get_effective_interest_cap") and (getattr(pe, "runtime_modifiers", None) is not None or getattr(getattr(pe, "special_overrides", None), "interest_cap_override", None) is not None)) else None)
            ctx_extra = _ctx_extra(ctx); ms = _match_state()
            live_hp = ctx_extra.get("hp"); live_stage = ctx_extra.get("stage_code") or ctx_extra.get("stage") or ctx_extra.get("_cached_stage_code")
            live_max_pop = getattr(ms, "max_pop", None) if ms is not None else None
            if ms is not None:
                live_hp = getattr(ms, "hp", None) if live_hp is None else live_hp; live_stage = live_stage or getattr(ms, "stage", None)
            if live_max_pop is None and self.board_ledger is not None: live_max_pop = getattr(self.board_ledger, "max_capacity", None)
            wants_refresh = check_gold_intention(current_gold, field_units = [u["role_name"] for u in field_units], main_bond = getattr(pe, "main_bond", None), get_character_bonds = getattr(pe, "get_character_bonds", None), extra_weight = self.gold_willingness_extra_weight, min_gold_override = min_gold_ov, interest_cap_override = int_cap_ov, hp = live_hp, stage = live_stage, max_pop = live_max_pop, intent = "protagonist_roll",)
            if wants_refresh:
                weak_idx = min(range(len(evals)), key = lambda i: (1 if evals[i]["matched_field_roles"] else 0, evals[i]["effective_weight"], evals[i]["base_weight"],),); target_refresh_btn = refresh_map.get(weak_idx) or refresh_btns[0]
                if click_target(executor, target_refresh_btn, ctx = ctx):
                    self._protagonist_refresh_count += 1; self._record_session_event("protagonist_rerolled", {"refreshed_card_idx": weak_idx, "refreshed_title": evals[weak_idx]["title"], "gold": current_gold,}, ctx,)
                    return ActionResult(success = True, action_type = "protagonist_rerolled", message = (f"未出现满意主角光环(当前金币={current_gold}, 意愿通过)，" f"刷新弱卡[{weak_idx}]【{evals[weak_idx]['title']}】"),)
                return ActionResult(success = False, action_type = "protagonist_refresh_failed", message = "主角光环刷新按钮坐标无效或点击失败",)
        if core_missing_on_field:
            self._core_missing_streak += 1
            if self._core_missing_streak <= _MAX_CORE_MISSING_SKIPS: logger.info("Protagonist core-lineup guard: core lineup=%s but no core role on field," " skip grant (prefer refresh/wait core on board %d/%d)", sorted(core_lineup_roles), self._core_missing_streak, _MAX_CORE_MISSING_SKIPS,); return ActionResult(success = False, action_type = "protagonist_skip_no_core", message = "本局核心阵容已确立但场上无核心角色，跳过主角光环授予以避免光环落到凑数挂件",)
            logger.warning("Protagonist core lineup still missing on field after %d frames, degrading to direct high-score halo confirm", self._core_missing_streak,)
        else: self._core_missing_streak = 0
        role_hit_evals = [e for e in evals if e["matched_field_roles"] and not e.get("rule_blocked", False)]; selection_mode = "weight"
        target_role_entry: Optional[Dict[str, Any]] = None
        if role_hit_evals:
            selection_mode = "role_match"; winner_eval = max(role_hit_evals, key = lambda e: (e["best_matched_field_role_score"], e["effective_weight"], - e["center"][0]),)
            desired_role_name = winner_eval["best_matched_field_role"]; same_role_units = [u for u in selection_pool if u["role_name"] == desired_role_name]
            target_role_entry = next((u for u in same_role_units if u["is_protagonist_slot"]), None) or (same_role_units[0] if same_role_units else None)
        else:
            winner_eval = max(evals, key = lambda e: (0 if e.get("rule_blocked", False) else 1, 1 if e["matched_target_roles"] else 0, e["effective_weight"], e["base_weight"], - e["center"][0],),)
            pref_low = winner_eval.get("prefer_low_weight_role", False)
            if all_roles_already_haloed:
                target_role_entry = min(self._unique_units(selection_pool).values(), key = lambda u: (u["score"], 0 if u["is_protagonist_slot"] else 1, u["center"][0]),)
            else:
                legal_roles: Set[str] = set(winner_eval.get("legal_field_roles") or ()); role_deltas: Dict[str, float] = dict(winner_eval.get("role_eval_deltas") or {})
                legal_units = [u for u in candidate_units if u["role_name"] in legal_roles] if legal_roles else []; has_rule_constraint = bool(winner_eval.get("avoid_main_carry", False) or winner_eval.get("prefer_main_carry", False) or pref_low or (legal_units and len(legal_units) < len(candidate_units)) or any(d > 0.0 for d in role_deltas.values()))
                pool_names = {u["role_name"] for u in selection_pool}; legal_pool_units = [u for u in legal_units if u["role_name"] in pool_names]
                constraint_units = (legal_units or list(candidate_units)) if pref_low else (legal_pool_units or legal_units)
                if has_rule_constraint and constraint_units:
                    unique_legal = self._unique_units(constraint_units)
                    if pref_low: target_role_entry = min(unique_legal.values(), key = lambda u: (- role_deltas.get(u["role_name"], 0.0), u["score"], 0 if u["is_protagonist_slot"] else 1, u["center"][0],),)
                    else: target_role_entry = max(unique_legal.values(), key = lambda u: (role_deltas.get(u["role_name"], 0.0), u["score"], 1 if u["is_protagonist_slot"] else 0, - u["center"][0],),)
                else: target_role_entry = self._choose_highest_field_role(selection_pool, locked_carry = locked_carry_role, offensive = not (winner_eval.get("avoid_main_carry", False) or pref_low),)
        if (protagonist_slot is not None and target_role_entry is not None and not target_role_entry["is_protagonist_slot"] and target_role_entry["role_name"] != protagonist_slot_role):
            target_role_name = target_role_entry["role_name"]; now_ts = time.time()
            if (self._last_drag_target_role == target_role_name and (now_ts - self._last_drag_target_ts) < _DRAG_REPEAT_GUARD_S):
                self._awaiting_placement_streak += 1
                if self._awaiting_placement_streak < _MAX_AWAIT_PLACEMENT_FRAMES: return ActionResult(success = False, action_type = "protagonist_awaiting_placement", message = (f"目标主角【{target_role_name}】已拖拽待就位，等待感知刷新后确认，避免重复拖拽"),)
                logger.warning("Protagonist drag target %s still not placed after %d await frames, degrading to direct halo confirm", target_role_name, self._awaiting_placement_streak,); self._awaiting_placement_streak = 0
                self._last_drag_target_role = None; self._last_drag_target_ts = 0.0
            else:
                from_pt = target_role_entry["center"]; to_pt = _det_center(protagonist_slot); cap_w, cap_h = get_ctx_resolution(ctx)
                if _drag_safe(executor, from_pt, to_pt, cap_w, cap_h):
                    self._last_drag_target_role = target_role_name; self._last_drag_target_ts = now_ts; self._awaiting_placement_streak = 0
                    self._consecutive_drag_failures = 0
                    return ActionResult(success = True, action_type = "protagonist_role_placed", message = (f"已将目标主角【{target_role_name}】({selection_mode}) " f"拖至最上方主角位，等待下帧确认选定光环【{winner_eval['title']}】"),)
                self._consecutive_drag_failures += 1
                if self._consecutive_drag_failures < _MAX_DRAG_FAILURES_BEFORE_DEGRADE: return ActionResult(success = False, action_type = "protagonist_drag_failed", message = f"拖拽角色【{target_role_name}】至主角位坐标非法",)
                logger.warning("Protagonist drag failed %d times consecutively, degrading to direct halo confirm", self._consecutive_drag_failures,); self._consecutive_drag_failures = 0
        halo_fail_msg = f"主角光环【{winner_eval['title']}】或确认按钮点击失败"; confirm_ok = True
        if not bool(click_target(executor, winner_eval["card"], ctx = ctx)): return ActionResult(success = False, action_type = "protagonist_click_failed", message = halo_fail_msg,)
        if confirm_btn is not None:
            delay_s = float(getattr(GLOBAL_SETTINGS.timing, "modal_card_to_confirm_delay_s", 0.0) or 0.0)
            if delay_s > 0.0 and not getattr(executor, "dry_run", False): time.sleep(delay_s)
            confirm_ok = bool(click_target(executor, confirm_btn, ctx = ctx))
        if not confirm_ok: return ActionResult(success = False, action_type = "protagonist_confirm_failed", message = halo_fail_msg,)
        chosen_role = target_role_entry["role_name"] if target_role_entry else protagonist_slot_role; chosen_halo_id = str(winner_eval.get("halo_id") or winner_eval["title"])
        ms = _match_state()
        if chosen_role and ms is not None:
            try: ms.assign_protagonist_halo(chosen_role, chosen_halo_id)
            except Exception: pass
        self._record_session_event("protagonist_selected", {"selected_halo": winner_eval["title"], "halo_id": chosen_halo_id, "selected_role": chosen_role, "mode": selection_mode, "weight": winner_eval["base_weight"], "core_restricted": core_restricted, "core_lineup_roles": sorted(core_lineup_roles), "matched_filler_roles": list(winner_eval.get("matched_filler_roles") or ()),}, ctx,)
        self._clear_tracking()
        return ActionResult(success = True, action_type = "protagonist_selected", message = (f"已选定主角光环【{winner_eval['title']}】" f"(模式={selection_mode}, 主角={chosen_role or '当前主角位'}, 核心阵容限定={core_restricted}) 并确认"),)
__all__ = ["ProtagonistSelectStateNode"]
