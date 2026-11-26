# -*- coding: utf-8 -*-
"""
core/decision/rules/combat_bid_rules.py - Layer III combat preparation,
deployment, population/row positioning, bench eviction, and bidding ladder rules.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from core.decision.equipment_reforge_engine import ReforgeActionType
from core.decision.mechanics.bid_scheduler import ActionBid, ActionBidScheduler
from core.decision.mechanics.equipment_catalog import (
    is_clickable_special_item,
    is_functional_item,
)
from core.decision.mechanics.ledger_models import BenchSlotState, FieldSlotState
from core.decision.rules.shop_rules import resolve_eval_stage, resolve_sell_anchor
from core.decision.rules.synergy_and_role_rules import is_special_protected_unit
from core.settings import GLOBAL_SETTINGS, extract_slot_center, extract_slot_id, extract_slot_role_name


class CombatBidRules:
    """Business rules for bench management, eviction, and Tier 0.5..7.0 combat bidding."""

    @staticmethod
    def is_bench_full(engine: Any, ledger_or_bench: Any, settings: Any = None) -> bool:
        cfg = settings or GLOBAL_SETTINGS
        bench_slots = []
        ledger_cap = None
        if hasattr(ledger_or_bench, "bench_slots"):
            bench_slots = list(ledger_or_bench.bench_slots)
            ledger_cap = getattr(ledger_or_bench, "max_bench_capacity", None)
        elif isinstance(ledger_or_bench, (list, tuple)):
            bench_slots = list(ledger_or_bench)
        else:
            return False

        if not bench_slots:
            return False

        if len(bench_slots) >= 9:
            cap = 9
        elif ledger_cap in (8, 9):
            cap = int(ledger_cap)
        elif len(bench_slots) == 8:
            cap = 8
        else:
            cap = max(1, int(cfg.bench.capacity_limit))

        def _is_slot_occupied(s: Any) -> bool:
            raw_name = engine._extract_unit_raw_name(s)
            if raw_name and raw_name.strip().lower() != "empty":
                return True
            if isinstance(s, dict):
                if s.get("is_empty") is False and not s.get("is_placeholder", False):
                    return True
                return bool(s.get("is_occupied", False))
            return bool(getattr(s, "is_occupied", False))

        occupied_count = sum(1 for s in bench_slots if _is_slot_occupied(s))
        if occupied_count < len(bench_slots):
            return False
        return occupied_count >= cap

    @staticmethod
    def get_eviction_candidate(
        engine: Any,
        ledger_or_bench: Any,
        settings: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Optional[Any]:
        cfg = settings or GLOBAL_SETTINGS
        if hasattr(ledger_or_bench, "bench_slots"):
            bench_slots = list(ledger_or_bench.bench_slots)
        elif isinstance(ledger_or_bench, (list, tuple)):
            bench_slots = list(ledger_or_bench)
        else:
            return None

        field_slots_ctx = list(getattr(ledger_or_bench, "field_slots", []) or [])
        protected_supports = engine.get_protected_support_names(field_slots_ctx, bench_slots)
        ov = engine.special_overrides
        combat_ov = (getattr(ov, "combat_bidding_overrides", None) or {}) if ov is not None else {}
        ov_protected_raw = {
            str(r).strip() for r in (combat_ov.get("protected_roles") or ()) if str(r).strip()
        }
        for r in getattr(ledger_or_bench, "rule_locked_bench_roles", ()) or ():
            rs = str(r or "").strip()
            if rs:
                ov_protected_raw.add(rs)
        amr = getattr(engine, "active_match_rules", None)
        if amr is not None:
            for r in getattr(amr, "locked_bench_roles", ()) or ():
                rs = str(r or "").strip()
                if rs:
                    ov_protected_raw.add(rs)
        ov_protected_std = {engine.resolve_role_name(r) or r for r in ov_protected_raw}
        rule_flags_ev = (
            getattr(amr, "behavior_flags", None)
            if amr is not None and getattr(amr, "behavior_flags", None)
            else combat_ov.get("investment_behavior_flags")
        )
        protect_leftmost = bool(
            isinstance(rule_flags_ev, dict)
            and (
                rule_flags_ev.get("protect_leftmost_bench_slot")
                or rule_flags_ev.get("leftmost_bench_role_driver")
            )
        )
        leftmost_bench_slot_obj = None
        if protect_leftmost:
            occ_with_x = [
                (extract_slot_center(bs)[0], bs)
                for bs in bench_slots
                if extract_slot_center(bs) != (0, 0)
                and bool(engine._extract_unit_raw_name(bs))
                and engine._extract_unit_raw_name(bs).strip().lower() != "empty"
            ]
            if len(occ_with_x) >= 2:
                leftmost_bench_slot_obj = min(occ_with_x, key=lambda pair: pair[0])[1]

        candidates = []
        for s in bench_slots:
            if leftmost_bench_slot_obj is not None and s is leftmost_bench_slot_obj:
                continue
            raw_name = engine._extract_unit_raw_name(s)
            if isinstance(s, dict):
                is_occ = (not s.get("is_empty", False)) and bool(raw_name)
            else:
                is_occ = bool(getattr(s, "is_occupied", True)) and bool(raw_name or getattr(s, "is_placeholder", False))
            if not is_occ:
                continue
            if raw_name and raw_name.strip().lower() == "empty":
                continue
            if is_special_protected_unit(s, raw_name):
                continue
            if raw_name and (is_functional_item(raw_name) or is_clickable_special_item(raw_name)):
                continue
            std_check = engine.resolve_role_name(raw_name) or raw_name
            if raw_name in ov_protected_raw or std_check in ov_protected_std:
                continue

            center = extract_slot_center(s)
            if center == (0, 0):
                continue
            slot_id = extract_slot_id(s)
            star = getattr(s, "star", 1) if not isinstance(s, dict) else int(s.get("star", 1))

            if raw_name and engine.is_known_character(raw_name):
                base_score = engine._score_role_effective(raw_name)
                std_r = engine.resolve_role_name(raw_name) or raw_name
                is_prot_sup = 1 if (raw_name in protected_supports or std_r in protected_supports) else 0
                eff_bonds = engine._get_effective_role_bonds(std_r, raw_input=raw_name)
                is_main_b = 1 if (engine.main_bond and engine.main_bond in eff_bonds) else 0
            else:
                base_score = cfg.bench.eviction_unknown_role_score
                raw_name = raw_name or "未知角色"
                is_prot_sup = 0
                is_main_b = 0
            eff_score = base_score * (star if star > 1 else 1.0)
            candidates.append({
                "slot": s,
                "role_name": raw_name,
                "score": eff_score,
                "center_x": center[0],
                "slot_id": slot_id,
                "is_main_bond": is_main_b,
                "is_protected_support": is_prot_sup,
            })

        if not candidates:
            return None

        name_counts: Dict[str, int] = {}
        for c in candidates:
            name_counts[c["role_name"]] = name_counts.get(c["role_name"], 0) + 1

        candidates.sort(
            key=lambda c: (
                c.get("is_main_bond", 0),
                c.get("is_protected_support", 0),
                c["score"],
                name_counts.get(c["role_name"], 1),
                -c["center_x"],
                -c["slot_id"],
            )
        )
        for c in candidates:
            s = c["slot"]
            sell_p = kwargs.get("sell_pos")
            if sell_p:
                c_name = c["role_name"]
                c_center = extract_slot_center(s)
                std_r = engine.resolve_role_name(c_name) or str(c_name or "")
                key = ("bench_cleanup_sell", std_r, engine._cell_grid(c_center), engine._cell_grid(sell_p))
                if engine._drag_attempt_counts.get(key, 0) >= kwargs.get("max_attempts", 2):
                    continue
            return s
        return None

    @classmethod
    def evaluate_combat_action_bidding(
        cls,
        engine: Any,
        ledger: Any,
        ctx: Any,
        equipment_mgr: Optional[Any] = None,
        settings: Any = None,
    ) -> Dict[str, Any]:
        """Evaluate Tier 0.5..7.0 combat prep bidding ladder via ActionBidScheduler."""
        cfg = settings or GLOBAL_SETTINGS
        engine._reset_click_tracking(getattr(ledger, "round_num", -1))
        engine.derive_main_bond(ledger.field_slots, ledger.bench_slots)
        protected_supports = engine.get_protected_support_names(ledger.field_slots, ledger.bench_slots)

        cur_round = int(getattr(ledger, "round_num", 1) or 1)
        max_cap = int(getattr(ledger, "max_capacity", 5) or 5)
        eval_stage = resolve_eval_stage(max_cap, cur_round)

        ov = engine.special_overrides
        combat_ov = (getattr(ov, "combat_bidding_overrides", None) or {}) if ov is not None else {}
        disabled_actions = {
            str(a).strip() for a in (combat_ov.get("disable_actions") or ()) if str(a).strip()
        }
        disable_field_sell = bool(combat_ov.get("disable_field_low_score_sell", False)) or (
            "field_low_score_sell" in disabled_actions
        )
        disable_shop_open = bool(combat_ov.get("disable_shop_open", False)) or (
            "shop_open" in disabled_actions
        )
        protected_roles_ov = {
            str(r).strip() for r in (combat_ov.get("protected_roles") or ()) if str(r).strip()
        }
        for r in getattr(ledger, "rule_locked_bench_roles", ()) or ():
            rs = str(r or "").strip()
            if rs:
                protected_roles_ov.add(rs)
        amr = getattr(engine, "active_match_rules", None)
        if amr is not None:
            for r in getattr(amr, "locked_bench_roles", ()) or ():
                rs = str(r or "").strip()
                if rs:
                    protected_roles_ov.add(rs)
        protected_roles_std = {engine.resolve_role_name(r) or r for r in protected_roles_ov}
        force_front_ov = {
            str(r).strip() for r in (combat_ov.get("force_front_roles") or ()) if str(r).strip()
        }
        force_front_std = {engine.resolve_role_name(r) or r for r in force_front_ov}
        force_back_ov = {
            str(r).strip() for r in (combat_ov.get("force_back_roles") or ()) if str(r).strip()
        }
        force_back_std = {engine.resolve_role_name(r) or r for r in force_back_ov}

        def _is_ov_protected(role_name: str) -> bool:
            if not protected_roles_ov:
                return False
            s_raw = str(role_name or "").strip()
            s_std = engine.resolve_role_name(s_raw) or s_raw
            return (s_raw in protected_roles_ov) or (s_std in protected_roles_std)

        def _eff_role_score(role_name: str) -> float:
            return engine._score_role_effective(role_name, stage=eval_stage)

        def _eff_pos_type(role_name: str) -> str:
            s_raw = str(role_name or "").strip()
            s_std = engine.resolve_role_name(s_raw) or s_raw
            if s_raw in force_front_ov or s_std in force_front_std:
                return "前排"
            if s_raw in force_back_ov or s_std in force_back_std:
                return "后排"
            return engine.get_role_position_type(role_name)

        def _eff_is_front(role_name: str, front_row_has_vacancy: bool = True) -> bool:
            pt = _eff_pos_type(role_name)
            if pt == "前排":
                return True
            if pt == "后排":
                return False
            return bool(front_row_has_vacancy)

        def _has_main_bond(role_name: str) -> bool:
            return bool(engine.main_bond and engine.main_bond in engine._get_effective_role_bonds(role_name, raw_input=role_name))

        buy_threshold = float(cfg.shop.buy_score_threshold)

        def _is_wishlist_role(role_name: str, std_r: str, eff_bonds: List[str]) -> bool:
            ov_chars = getattr(engine, "client_override_characters", None) or ()
            ov_bonds = getattr(engine, "client_override_bonds", None) or ()
            return bool(
                role_name in ov_chars
                or (std_r and std_r in ov_chars)
                or (ov_bonds and any(b in ov_bonds for b in eff_bonds))
                or engine._is_role_preferred_override(role_name, std_r)
            )

        def _is_valuable(role_name: str, *, include_on_field: bool = True) -> bool:
            if include_on_field and _is_already_on_field(role_name):
                return True
            std_r = engine.resolve_role_name(role_name)
            eff_bonds = engine._get_effective_role_bonds(std_r or role_name, raw_input=role_name)
            return (
                bool(engine.main_bond and engine.main_bond in eff_bonds)
                or (role_name in protected_supports)
                or (bool(std_r) and std_r in protected_supports)
                or _is_ov_protected(role_name)
                or _is_wishlist_role(role_name, std_r, eff_bonds)
                or (_eff_role_score(role_name) > buy_threshold)
            )

        sell_pos = resolve_sell_anchor(ctx, settings=cfg)

        occupied_fields = [f for f in ledger.field_slots if f.is_occupied and f.role_name and f.center != (0, 0)]
        raw_occupied_bench = [b for b in ledger.bench_slots if b.is_occupied and b.role_name and b.center != (0, 0)]
        field_role_names: Set[str] = set()
        for f in ledger.field_slots:
            if f.is_occupied and f.role_name and not engine.is_placeholder_unit(f):
                field_role_names |= engine._get_same_character_keys(f.role_name)
        for blocked_role in getattr(ledger, "blocked_deploy_roles", set()) or set():
            field_role_names |= engine._get_same_character_keys(blocked_role)
        for blocked_role in getattr(ledger, "rule_blocked_deploy_roles", set()) or set():
            field_role_names |= engine._get_same_character_keys(blocked_role)
        if amr is not None:
            for blocked_role in getattr(amr, "blocked_deploy_roles", ()) or ():
                field_role_names |= engine._get_same_character_keys(blocked_role)
        rule_unit_pop_costs: Dict[str, int] = dict(getattr(ledger, "rule_unit_pop_costs", {}) or {})
        if amr is not None:
            for rk, rv in (getattr(amr, "unit_pop_costs", None) or {}).items():
                rule_unit_pop_costs[str(rk).strip()] = max(rule_unit_pop_costs.get(str(rk).strip(), 1), int(rv))
        if ctx and hasattr(ctx, "detections"):
            for det in getattr(ctx, "detections", []) or []:
                if isinstance(det, dict) and det.get("class_name") == "slot_front":
                    det_role = extract_slot_role_name(det)
                    if det_role and det_role != "empty" and engine.is_known_character(det_role):
                        field_role_names |= engine._get_same_character_keys(det_role)

        def _is_already_on_field(role_name: str) -> bool:
            if not role_name:
                return False
            return bool(engine._get_same_character_keys(role_name) & field_role_names)

        occupied_bench: List[BenchSlotState] = [
            b for b in raw_occupied_bench
            if not is_functional_item(b.role_name) and not is_clickable_special_item(b.role_name)
        ]
        deployable_bench = [
            b for b in occupied_bench
            if engine.is_known_character(b.role_name)
            and not _is_already_on_field(b.role_name)
        ]
        vacant_fields = [f for f in ledger.field_slots if not f.is_occupied and f.center != (0, 0)]
        vacant_front = [f for f in vacant_fields if f.row == "前排"]
        vacant_back = [f for f in vacant_fields if f.row == "后排"]
        occupied_front = [f for f in occupied_fields if f.row == "前排"]
        front_has_vacancy = len(vacant_front) > 0

        bid_state: Dict[str, Any] = {"pending_special_item": None}

        def _eval_t05(_c: Any) -> Optional[ActionBid]:
            if not engine.is_bench_full(ledger):
                return None
            evict = engine.get_eviction_candidate(ledger, sell_pos=sell_pos)
            if evict and engine._drag_allowed("bench_cleanup_sell", engine._extract_unit_raw_name(evict), extract_slot_center(evict), sell_pos):
                evict_name = engine._extract_unit_raw_name(evict)
                evict_center = extract_slot_center(evict)
                return ActionBid(
                    tier=0.5,
                    action_type="bench_cleanup_sell",
                    payload={
                        "slot": evict,
                        "from_pos": evict_center,
                        "to_pos": sell_pos,
                        "role_name": evict_name,
                        "reason": f"备战席满员，优先出售权重最低角色【{evict_name}】(多个最低选最靠右)腾位",
                    },
                )
            return None

        def _eval_t10(_c: Any) -> Optional[ActionBid]:
            if ctx and hasattr(ctx, "detections"):
                mineral = next((d for d in ctx.detections if d.get("class_name") == "drop_mineral"), None)
                if mineral:
                    m_center = extract_slot_center(mineral)
                    if engine._click_allowed(m_center, whitelist=True, cooldown_s=0.8):
                        return ActionBid(
                            tier=1,
                            action_type="mineral_pickup",
                            payload={
                                "target": mineral,
                                "center": mineral.get("center", (0, 0)),
                                "box": mineral.get("box", [0, 0, 0, 0]),
                                "reason": "拾取掉落晶矿",
                            },
                        )
            return None

        def _eval_t15(_c: Any) -> Optional[ActionBid]:
            can_sell_field = (
                len(occupied_fields) > 1
                or len(raw_occupied_bench) > 0
                or ledger.current_gold >= cfg.economy.min_gold_to_sell_field
            )
            if disable_field_sell or not can_sell_field or not occupied_fields:
                return None
            positive_playable = [
                x for x in occupied_fields
                if engine.is_known_character(x.role_name) and _eff_role_score(x.role_name) > 0
            ] + [
                b for b in ledger.bench_slots
                if b.is_occupied and b.role_name and engine.is_known_character(b.role_name)
                and _eff_role_score(b.role_name) > 0
            ]
            for f in occupied_fields:
                if (
                    is_special_protected_unit(f, f.role_name)
                    or _is_ov_protected(f.role_name)
                    or engine.is_placeholder_unit(f)
                    or not engine.is_known_character(f.role_name)
                ):
                    continue
                score = _eff_role_score(f.role_name)
                if score <= engine.LOW_SCORE_SELL_THRESHOLD:
                    std_n = engine.resolve_role_name(f.role_name)
                    cost = int(engine._char_costs.get(std_n, 1))
                    if cost >= 2 and not engine._is_role_forbidden_override(f.role_name, std_n):
                        continue
                    remaining = [x for x in positive_playable if x is not f]
                    if not remaining:
                        continue
                    if not engine._drag_allowed("field_low_score_sell", f.role_name, f.center, sell_pos):
                        continue
                    return ActionBid(
                        tier=1.5,
                        action_type="field_low_score_sell",
                        payload={
                            "slot": f,
                            "from_pos": f.center,
                            "to_pos": sell_pos,
                            "role_name": f.role_name,
                            "reason": f"主动出售场上极低分角色【{f.role_name}】(分值:{score:.1f})",
                        },
                    )
            return None

        def _eval_t30(_c: Any) -> Optional[ActionBid]:
            if ledger.current_pop >= ledger.max_capacity or "unit_deployment" in disabled_actions:
                return None
            if vacant_fields and deployable_bench:
                def _deploy_prio(b: BenchSlotState) -> Tuple[int, int, float]:
                    pt = _eff_pos_type(b.role_name)
                    pos_p = (2 if pt == "前排" else (1 if pt == "前后排" else 0)) if front_has_vacancy else (2 if pt == "后排" else (1 if pt == "前后排" else 0))
                    return (1 if _has_main_bond(b.role_name) else 0, pos_p, _eff_role_score(b.role_name))

                for candidate_bench in sorted(deployable_bench, key=_deploy_prio, reverse=True):
                    if engine._is_role_forbidden_override(candidate_bench.role_name):
                        continue
                    cand_std = engine.resolve_role_name(candidate_bench.role_name) or candidate_bench.role_name
                    cand_pop_cost = max(
                        1,
                        int(
                            rule_unit_pop_costs.get(
                                candidate_bench.role_name,
                                rule_unit_pop_costs.get(cand_std, 1),
                            )
                        ),
                    )
                    if ledger.current_pop + cand_pop_cost > ledger.max_capacity:
                        continue
                    prefer_front = _eff_is_front(candidate_bench.role_name, front_row_has_vacancy=front_has_vacancy)
                    if (len(occupied_front) == 0 and vacant_front) or (prefer_front and vacant_front):
                        target_field = vacant_front[0]
                    elif not prefer_front and vacant_back:
                        target_field = vacant_back[0]
                    else:
                        target_field = vacant_fields[0]

                    if engine._drag_allowed("unit_deployment", candidate_bench.role_name, candidate_bench.center, target_field.center):
                        return ActionBid(
                            tier=3,
                            action_type="unit_deployment",
                            payload={
                                "from_pos": candidate_bench.center,
                                "to_pos": target_field.center,
                                "role_name": candidate_bench.role_name,
                                "reason": f"未满人口({ledger.current_pop}/{ledger.max_capacity})，部署【{candidate_bench.role_name}】至{target_field.row}",
                            },
                        )
            elif not deployable_bench and not getattr(ledger, "round_shop_opened", False) and not disable_shop_open:
                gold_btn = next((d for d in getattr(ctx, "detections", []) if d.get("class_name") == "num_gold"), None)
                if gold_btn:
                    return ActionBid(
                        tier=3,
                        action_type="shop_open",
                        payload={
                            "target": gold_btn,
                            "center": gold_btn.get("center", (0, 0)),
                            "box": gold_btn.get("box", [0, 0, 0, 0]),
                            "reason": f"场上未满人口({ledger.current_pop}/{ledger.max_capacity})且备战席无可上阵非重名角色，点击金币展开商店补人",
                        },
                    )
            return None

        def _eval_t40(_c: Any) -> Optional[ActionBid]:
            if not (ledger.current_pop >= ledger.max_capacity or not vacant_fields) or "unit_replacement" in disabled_actions:
                return None
            bench_valuable = [
                b for b in deployable_bench
                if _is_valuable(b.role_name, include_on_field=False)
                and not _is_already_on_field(b.role_name)
                and not engine._is_role_forbidden_override(b.role_name)
            ]
            if not bench_valuable or not occupied_fields:
                return None
            best_bench = sorted(
                bench_valuable,
                key=lambda b: (1 if _has_main_bond(b.role_name) else 0, _eff_role_score(b.role_name)),
                reverse=True,
            )[0]
            prefer_front = _eff_is_front(best_bench.role_name, front_row_has_vacancy=front_has_vacancy)
            target_row = "前排" if prefer_front else "后排"

            def _replace_prio(f: FieldSlotState) -> Tuple[int, int, float]:
                unsafe_front = 1 if (len(occupied_front) <= 1 and f.row == "前排" and not prefer_front) else 0
                row_mismatch = 0 if f.row == target_row else 1
                return (unsafe_front, row_mismatch, _eff_role_score(f.role_name))

            known_occupied = [
                f for f in occupied_fields
                if engine.is_known_character(f.role_name)
                and not engine.is_placeholder_unit(f)
                and not _is_ov_protected(f.role_name)
                and not engine.is_same_character(f.role_name, best_bench.role_name)
            ]
            field_filler = [f for f in known_occupied if not _is_valuable(f.role_name, include_on_field=False)]
            if field_filler:
                victim = sorted(field_filler, key=_replace_prio)[0]
                if engine._drag_allowed("unit_replacement", best_bench.role_name, best_bench.center, victim.center):
                    return ActionBid(
                        tier=4,
                        action_type="unit_replacement",
                        payload={
                            "from_pos": best_bench.center,
                            "to_pos": victim.center,
                            "role_name": best_bench.role_name,
                            "reason": f"主力/辅助同排优先替换：备战席【{best_bench.role_name}】替换场上无关角色【{victim.role_name}】",
                        },
                    )
            elif known_occupied:
                replaceable_occupied = [
                    f for f in known_occupied
                    if not (_has_main_bond(f.role_name) and not _has_main_bond(best_bench.role_name))
                ]
                if replaceable_occupied:
                    lowest_field = sorted(replaceable_occupied, key=_replace_prio)[0]
                    if (
                        (_has_main_bond(best_bench.role_name) and not _has_main_bond(lowest_field.role_name))
                        or _eff_role_score(best_bench.role_name) > _eff_role_score(lowest_field.role_name)
                    ):
                        if engine._drag_allowed("unit_replacement", best_bench.role_name, best_bench.center, lowest_field.center):
                            return ActionBid(
                                tier=4,
                                action_type="unit_replacement",
                                payload={
                                    "from_pos": best_bench.center,
                                    "to_pos": lowest_field.center,
                                    "role_name": best_bench.role_name,
                                    "reason": f"择优替换：备战席高优【{best_bench.role_name}】替换场上【{lowest_field.role_name}】",
                                },
                            )
            return None

        def _eval_t42(_c: Any) -> Optional[ActionBid]:
            known_occupied_front = [
                f for f in occupied_front
                if not engine.is_placeholder_unit(f) and engine.is_known_character(f.role_name) and f.center != (0, 0)
            ]
            known_occupied_back = [
                f for f in occupied_fields
                if f.row == "后排" and not engine.is_placeholder_unit(f) and engine.is_known_character(f.role_name) and f.center != (0, 0)
            ]
            back_front_candidates = [
                f for f in known_occupied_back
                if _eff_pos_type(f.role_name) in ("前排", "前后排")
            ]
            misplaced_in_front = [
                f for f in known_occupied_front
                if _eff_pos_type(f.role_name) == "后排"
            ]

            def _front_standing_prio(f: FieldSlotState) -> Tuple[int, float, int]:
                pt = _eff_pos_type(f.role_name)
                return (
                    1 if _has_main_bond(f.role_name) else 0,
                    _eff_role_score(f.role_name),
                    1 if pt == "前排" else 0,
                )

            if back_front_candidates:
                best_back = sorted(back_front_candidates, key=_front_standing_prio, reverse=True)[0]
                score_b = _eff_role_score(best_back.role_name)

                if vacant_front:
                    if engine._drag_allowed("unit_row_adjust", best_back.role_name, best_back.center, vacant_front[0].center):
                        return ActionBid(
                            tier=4.2,
                            action_type="unit_row_adjust",
                            payload={
                                "tier": 4,
                                "from_pos": best_back.center,
                                "to_pos": vacant_front[0].center,
                                "role_name": best_back.role_name,
                                "reason": f"前排空位进驻：将能处于前排的角色【{best_back.role_name}】(得分:{score_b:.1f})移至前排空位",
                            },
                        )

                if misplaced_in_front:
                    victim = sorted(misplaced_in_front, key=lambda f: _eff_role_score(f.role_name))[0]
                    if engine._drag_allowed("unit_row_swap", best_back.role_name, best_back.center, victim.center):
                        return ActionBid(
                            tier=4.2,
                            action_type="unit_row_swap",
                            payload={
                                "tier": 4,
                                "from_pos": best_back.center,
                                "to_pos": victim.center,
                                "role_name": best_back.role_name,
                                "target_role": victim.role_name,
                                "reason": f"前后排站位对调：【{best_back.role_name}】移至前排，后排专用角色【{victim.role_name}】移至后排",
                            },
                        )

                if known_occupied_front:
                    worst_front = sorted(known_occupied_front, key=_front_standing_prio)[0]
                    score_f = _eff_role_score(worst_front.role_name)
                    pt_b = _eff_pos_type(best_back.role_name)
                    pt_f = _eff_pos_type(worst_front.role_name)
                    mb_b = _has_main_bond(best_back.role_name)
                    mb_f = _has_main_bond(worst_front.role_name)

                    if mb_f and not mb_b:
                        should_yield = False
                    elif pt_f == "前排" and pt_b == "前后排" and not mb_b:
                        should_yield = False
                    elif mb_b and not mb_f:
                        should_yield = True
                    else:
                        should_yield = (score_b > score_f + 1e-4) or (
                            abs(score_b - score_f) <= 1e-4 and pt_b == "前排" and pt_f == "前后排"
                        )

                    if should_yield:
                        if engine._drag_allowed("unit_row_swap", best_back.role_name, best_back.center, worst_front.center):
                            reason = (
                                f"前排让路对调：低优角色【{worst_front.role_name}】(得分:{score_f:.1f})给高优角色【{best_back.role_name}】(得分:{score_b:.1f})让路"
                                if score_b > score_f + 1e-4
                                else f"前排站位优化：灵活角色【{worst_front.role_name}】让路给专用前排角色【{best_back.role_name}】"
                            )
                            return ActionBid(
                                tier=4.2,
                                action_type="unit_row_swap",
                                payload={
                                    "tier": 4,
                                    "from_pos": best_back.center,
                                    "to_pos": worst_front.center,
                                    "role_name": best_back.role_name,
                                    "target_role": worst_front.role_name,
                                    "reason": reason,
                                },
                            )

            if misplaced_in_front and vacant_back and len(occupied_front) > 1:
                for misplaced_unit in misplaced_in_front:
                    if engine._drag_allowed("unit_row_adjust", misplaced_unit.role_name, misplaced_unit.center, vacant_back[0].center):
                        return ActionBid(
                            tier=4.2,
                            action_type="unit_row_adjust",
                            payload={
                                "tier": 4,
                                "from_pos": misplaced_unit.center,
                                "to_pos": vacant_back[0].center,
                                "role_name": misplaced_unit.role_name,
                                "reason": f"站位修正：将后排专用角色【{misplaced_unit.role_name}】从前排移至后排空位",
                            },
                        )

            # 消费 priority_slot_1_carry 原语（如 1 号位强力增益光环）：确保前排最高分主 C 位于最左 1 号位
            want_slot1_carry = bool(
                (amr is not None and getattr(amr, "priority_slot_1_carry", False))
                or combat_ov.get("priority_slot_1_carry", False)
            )
            if want_slot1_carry and len(known_occupied_front) >= 2:
                slot_1 = min(known_occupied_front, key=lambda f: f.center[0])
                best_front = max(known_occupied_front, key=lambda f: _eff_role_score(f.role_name))
                if (
                    best_front is not slot_1
                    and _eff_role_score(best_front.role_name) > _eff_role_score(slot_1.role_name) + 1e-4
                    and engine._drag_allowed("unit_row_swap", best_front.role_name, best_front.center, slot_1.center)
                ):
                    return ActionBid(
                        tier=4.2,
                        action_type="unit_row_swap",
                        payload={
                            "tier": 4,
                            "from_pos": best_front.center,
                            "to_pos": slot_1.center,
                            "role_name": best_front.role_name,
                            "target_role": slot_1.role_name,
                            "reason": f"1号位主C优先规则：将前排主C【{best_front.role_name}】换至最左1号位",
                        },
                    )
            return None

        def _eval_t50(_c: Any) -> Optional[ActionBid]:
            if not (ledger.current_pop >= ledger.max_capacity or not vacant_fields) or "role_replacement_sell" in disabled_actions:
                return None
            filler_bench = [
                b for b in occupied_bench
                if not _is_valuable(b.role_name)
                and not is_special_protected_unit(b, b.role_name)
                and not _is_ov_protected(b.role_name)
            ]
            if not filler_bench:
                return None
            bench_full_now = engine.is_bench_full(ledger)
            cur_gold = int(getattr(ledger, "current_gold", 0) or 0)
            if not bench_full_now:
                eff_cap = int(
                    engine.get_effective_interest_cap()
                    if hasattr(engine, "get_effective_interest_cap")
                    else 50
                )
                sell_refund = max(1, int(getattr(cfg.economy, "shop_sell_refund", 1) or 1))
                can_hit_interest = (
                    eff_cap > 0
                    and cur_gold < eff_cap
                    and ((cur_gold % 10) + sell_refund >= 10)
                )
                if not can_hit_interest:
                    return None
            for fb in filler_bench:
                if engine._drag_allowed("role_replacement_sell", fb.role_name, fb.center, sell_pos):
                    return ActionBid(
                        tier=5,
                        action_type="role_replacement_sell",
                        payload={
                            "from_pos": fb.center,
                            "to_pos": sell_pos,
                            "role_name": fb.role_name,
                            "reason": (
                                f"满人口清理备战席无关角色【{fb.role_name}】"
                                if bench_full_now
                                else f"卖杂牌【{fb.role_name}】凑整十利息档位(当前金币={cur_gold})"
                            ),
                        },
                    )
            return None

        def _eval_t52(_c: Any) -> Optional[ActionBid]:
            if not equipment_mgr:
                return None
            eq_actions = equipment_mgr.plan_equipment_actions(ledger, policy_engine=engine)
            if not eq_actions:
                return None
            act = eq_actions[0] if isinstance(eq_actions, list) else eq_actions
            act_type = act.get("action_type", "equip_item")
            if act_type == "click_item":
                c_pt = act.get("center") or act.get("from_pos", (0, 0))
                if engine._click_allowed(c_pt, whitelist=True):
                    return ActionBid(
                        tier=5.2,
                        action_type="click_item",
                        payload={
                            "act": act,
                            "target": act.get("target") or {"box": act.get("box", [0, 0, 0, 0]), "center": c_pt},
                            "center": c_pt,
                            "box": act.get("box", [0, 0, 0, 0]),
                            "item_name": act.get("item_name", ""),
                            "reason": act.get("reason", f"点击使用特殊物品【{act.get('item_name', '')}】"),
                        },
                    )
            else:
                from_p = act.get("from_pos") or act.get("drag_from") or (0, 0)
                to_p = act.get("to_pos") or act.get("drag_to") or (0, 0)
                if from_p != (0, 0) and to_p != (0, 0):
                    return ActionBid(
                        tier=5.2,
                        action_type="equip_item",
                        payload={
                            "act": act,
                            "from_pos": from_p,
                            "to_pos": to_p,
                            "item_name": act.get("item_name", ""),
                            "target_role": act.get("target_role", ""),
                            "reason": act.get("reason", f"为【{act.get('target_role', '')}】穿戴装备【{act.get('item_name', '')}】"),
                        },
                    )
            return None

        def _eval_t525(_c: Any) -> Optional[ActionBid]:
            item_slots_ref = list(getattr(ledger, "item_slots", []) or [])
            if not (engine.reforge_engine and item_slots_ref and occupied_fields):
                return None
            known_carries = [
                f for f in occupied_fields
                if engine.is_known_character(f.role_name) and not engine.is_placeholder_unit(f)
            ] or occupied_fields
            best_carry = max(known_carries, key=lambda f: _eff_role_score(f.role_name), default=None)
            bag_payload = [
                {
                    "slot_id": idx,
                    "name": getattr(s, "item_name", ""),
                    "item_name": (
                        equipment_mgr.resolve_equipment_name(getattr(s, "item_name", ""))
                        if (equipment_mgr and hasattr(equipment_mgr, "resolve_equipment_name"))
                        else getattr(s, "item_name", "")
                    ) or getattr(s, "item_name", ""),
                }
                for idx, s in enumerate(item_slots_ref)
            ]
            field_payload = [
                {
                    "slot_id": idx,
                    "role_name": getattr(f, "role_name", ""),
                    "star": int(getattr(f, "star", 1) or 1),
                    "equipped_items": (
                        equipment_mgr.get_hero_equipped_items(f)
                        if (equipment_mgr and hasattr(equipment_mgr, "get_hero_equipped_items"))
                        else list(getattr(f, "equipped_items", ()) or ())
                    ),
                }
                for idx, f in enumerate(ledger.field_slots)
            ]
            carry_name = best_carry.role_name if best_carry else ""
            desired_items = (
                equipment_mgr.get_character_optimal_equipments(carry_name)
                if (carry_name and equipment_mgr and hasattr(equipment_mgr, "get_character_optimal_equipments"))
                else []
            )
            ref_dec = engine.reforge_engine.plan_reforge_and_detachment(
                bag_items=bag_payload,
                field_units=field_payload,
                main_carry_name=carry_name,
                desired_completed_items=desired_items,
            )
            if (
                ref_dec.action_type in (ReforgeActionType.USE_WRENCH_DETACH, ReforgeActionType.USE_FURNACE_REFORGE)
                and 0 <= ref_dec.tool_slot_index < len(item_slots_ref)
            ):
                tool_slot = item_slots_ref[ref_dec.tool_slot_index]
                from_p = extract_slot_center(tool_slot)
                to_p = (0, 0)
                if ref_dec.action_type == ReforgeActionType.USE_WRENCH_DETACH and 0 <= ref_dec.target_slot_index < len(ledger.field_slots):
                    to_p = extract_slot_center(ledger.field_slots[ref_dec.target_slot_index])
                elif ref_dec.action_type == ReforgeActionType.USE_FURNACE_REFORGE and 0 <= ref_dec.target_slot_index < len(item_slots_ref):
                    to_p = extract_slot_center(item_slots_ref[ref_dec.target_slot_index])
                if from_p != (0, 0) and to_p != (0, 0) and engine._drag_allowed(
                    "reforge_tool_use", ref_dec.target_role_name or ref_dec.tool_name, from_p, to_p
                ):
                    return ActionBid(
                        tier=5.25,
                        action_type="equip_item",
                        payload={
                            "tier": 5.2,
                            "from_pos": from_p,
                            "to_pos": to_p,
                            "item_name": ref_dec.tool_name,
                            "target_role": ref_dec.target_role_name,
                            "reason": ref_dec.reason,
                        },
                    )
            return None

        def _eval_t55(_c: Any) -> Optional[ActionBid]:
            cur_gold = int(getattr(ledger, "current_gold", 0) or 0)
            if (
                not disable_shop_open
                and not getattr(ledger, "round_shop_opened", False)
                and not engine.is_bench_full(ledger)
                and (cur_gold >= 3 or engine.check_gold_intention(cur_gold, field_units=occupied_fields))
            ):
                gold_btn = next((d for d in getattr(ctx, "detections", []) if d.get("class_name") == "num_gold"), None)
                if gold_btn:
                    return ActionBid(
                        tier=5.5,
                        action_type="shop_open",
                        payload={
                            "target": gold_btn,
                            "center": gold_btn.get("center", (0, 0)),
                            "box": gold_btn.get("box", [0, 0, 0, 0]),
                            "reason": "本回合尚未逛过商店，点击金币展开免费商店",
                        },
                    )
            return None

        def _eval_t58(_c: Any) -> Optional[ActionBid]:
            for b in raw_occupied_bench:
                if is_functional_item(b.role_name):
                    continue
                if is_clickable_special_item(b.role_name):
                    if not engine._click_allowed(b.center, whitelist=True):
                        if engine._is_click_on_cooldown(b.center, whitelist=True):
                            bid_state["pending_special_item"] = b.role_name
                        continue
                    return ActionBid(
                        tier=5.8,
                        action_type="click_item",
                        payload={
                            "target": {"box": b.box, "center": b.center},
                            "center": b.center,
                            "box": b.box,
                            "item_name": b.role_name,
                            "reason": f"备战席检出特殊物品【{b.role_name}】，执行点击打开",
                        },
                    )

            for b in raw_occupied_bench:
                if is_functional_item(b.role_name) or engine._is_non_character_label(b.role_name):
                    continue
                if is_special_protected_unit(b, b.role_name):
                    continue
                if b.role_name in ("未知角色", "unknown", "empty"):
                    continue
                if not engine.is_known_character(b.role_name):
                    if not engine._click_allowed(b.center, whitelist=True):
                        if engine._is_click_on_cooldown(b.center, whitelist=True):
                            bid_state["pending_special_item"] = b.role_name
                        continue
                    return ActionBid(
                        tier=5.8,
                        action_type="click_item",
                        payload={
                            "target": {"box": b.box, "center": b.center},
                            "center": b.center,
                            "box": b.box,
                            "item_name": b.role_name,
                            "reason": f"备战席检出未识别掉落【{b.role_name}】，执行点击打开",
                        },
                    )
            return None

        def _eval_t65(_c: Any) -> Optional[ActionBid]:
            known_occupied_fields = [
                f for f in occupied_fields
                if engine.is_known_character(f.role_name) and not engine.is_placeholder_unit(f)
            ]
            if len(occupied_front) == 0 and known_occupied_fields and vacant_front:
                def _front_prio(f: FieldSlotState) -> Tuple[int, float]:
                    pt = _eff_pos_type(f.role_name)
                    pt_prio = 2 if pt == "前排" else (1 if pt == "前后排" else 0)
                    return (pt_prio, _eff_role_score(f.role_name))

                for chosen_to_front in sorted(known_occupied_fields, key=_front_prio, reverse=True):
                    if engine._drag_allowed("unit_row_adjust", chosen_to_front.role_name, chosen_to_front.center, vacant_front[0].center):
                        return ActionBid(
                            tier=6.5,
                            action_type="unit_row_adjust",
                            payload={
                                "from_pos": chosen_to_front.center,
                                "to_pos": vacant_front[0].center,
                                "role_name": chosen_to_front.role_name,
                                "reason": f"出战前保底：当前前排无人，将【{chosen_to_front.role_name}】移至前排以确保可出战",
                            },
                        )
            return None

        def _eval_t68(_c: Any) -> Optional[ActionBid]:
            pending_special_item = bid_state.get("pending_special_item")
            if pending_special_item:
                wait_msg = f"等待备战席特殊物品【{pending_special_item}】开启响应，暂缓点击出战"
                return ActionBid(
                    tier=6.8,
                    action_type="combat_idle",
                    payload={
                        "tier": 5.8,
                        "reason": wait_msg,
                        "message": wait_msg,
                    },
                )
            return None

        def _eval_t70(_c: Any) -> Optional[ActionBid]:
            if ctx and hasattr(ctx, "detections"):
                battle_btn = next((d for d in ctx.detections if d.get("class_name") == "btn_battle"), None)
                if battle_btn:
                    btn_txt = ""
                    for k in ("ocr_text", "text", "raw_text"):
                        v = battle_btn.get(k)
                        if v:
                            btn_txt = str(v)
                            break
                    if not btn_txt:
                        ov_val = battle_btn.get("ocr")
                        if isinstance(ov_val, dict):
                            btn_txt = ov_val.get("raw_text") or ov_val.get("text") or ""
                        elif isinstance(ov_val, str):
                            btn_txt = ov_val
                    if not btn_txt and hasattr(ctx, "get_text_in_box"):
                        btn_txt = ctx.get_text_in_box(battle_btn.get("box", []))

                    clean_txt = "".join(str(btn_txt).split())
                    if any(kw in clean_txt for kw in cfg.ocr.action_in_progress_keywords):
                        in_prog_msg = f"对局处于【{clean_txt}】阶段，等待对局流转"
                        return ActionBid(
                            tier=7,
                            action_type="combat_in_progress",
                            payload={"reason": in_prog_msg, "message": in_prog_msg},
                        )

                    return ActionBid(
                        tier=7,
                        action_type="combat_started",
                        payload={
                            "target": battle_btn,
                            "center": battle_btn.get("center", (0, 0)),
                            "box": battle_btn.get("box", [0, 0, 0, 0]),
                            "reason": "整备就绪，点击出战",
                        },
                    )
            idle_msg = "整备就绪，等待对局流转"
            return ActionBid(
                tier=7,
                action_type="combat_idle",
                payload={"reason": idle_msg, "message": idle_msg},
            )

        scheduler = ActionBidScheduler()
        scheduler.register_tier("bench_cleanup_sell", 0.5, _eval_t05)
        scheduler.register_tier("mineral_pickup", 1.0, _eval_t10)
        scheduler.register_tier("field_low_score_sell", 1.5, _eval_t15)
        scheduler.register_tier("unit_deployment", 3.0, _eval_t30)
        scheduler.register_tier("unit_replacement", 4.0, _eval_t40)
        scheduler.register_tier("unit_row_adjust", 4.2, _eval_t42)
        scheduler.register_tier("role_replacement_sell", 5.0, _eval_t50)
        scheduler.register_tier("equip_item", 5.2, _eval_t52)
        scheduler.register_tier("reforge_tool_use", 5.25, _eval_t525)
        scheduler.register_tier("shop_open", 5.5, _eval_t55)
        scheduler.register_tier("bench_special_click", 5.8, _eval_t58)
        scheduler.register_tier("front_row_fallback", 6.5, _eval_t65)
        scheduler.register_tier("pending_special_wait", 6.8, _eval_t68)
        scheduler.register_tier("combat_ready", 7.0, _eval_t70)

        return scheduler.evaluate_to_dict(
            ctx,
            default_bid={"tier": 7, "action_type": "combat_idle", "reason": "整备就绪，等待对局流转", "message": "整备就绪，等待对局流转"},
        )


__all__ = ["CombatBidRules"]
