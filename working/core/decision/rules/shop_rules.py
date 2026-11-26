# -*- coding: utf-8 -*-
"""
core/decision/rules/shop_rules.py - Layer III shop purchasing, refresh,
star-upgrade, and canonical strategy/environment card scoring rules.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

from core.decision.economy_willingness import classify_hp_tier, parse_stage_progress
from core.decision.mechanics.equipment_catalog import is_clickable_special_item
from core.decision.mechanics.ledger_models import count_effective_population
from core.infra.geometry import UILayoutAnchors
from core.settings import GLOBAL_SETTINGS, extract_slot_center

logger = logging.getLogger("ShopRules")


def resolve_sell_anchor(ctx_obj: Any, settings: Any = None) -> Tuple[int, int]:
    """Compute canonical bench sell-zone anchor with settings fallback."""
    cfg = settings or GLOBAL_SETTINGS
    res = getattr(ctx_obj, "resolution", (1920, 1080)) if ctx_obj else (1920, 1080)
    screen_w = int(res[0]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[0] > 0 else 1920
    screen_h = int(res[1]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[1] > 0 else 1080
    sell_pos = UILayoutAnchors.get_anchor_pos(cfg.ui.bench_zone_sell_left, screen_w, screen_h)
    if sell_pos == (0, 0):
        sell_pos = (
            int(cfg.ui.sell_zone_fallback_x_ratio * screen_w),
            int(cfg.ui.sell_zone_fallback_y_ratio * screen_h),
        )
    return sell_pos


def resolve_eval_stage(max_pop: int, cur_round: int, stage: Optional[str] = None) -> str:
    st_info = parse_stage_progress(stage)
    if st_info is not None:
        if st_info.plane <= 1:
            return "early"
        if st_info.plane >= 3:
            return "late"
        return "mid"
    if max_pop <= 5 or cur_round <= 4:
        return "early"
    if max_pop >= 8 or cur_round >= 10:
        return "late"
    return "mid"


class ShopRules:
    """Business rules for shop buying, star-chasing, EXP leveling, and rerolls."""

    @staticmethod
    def _resolve_effective_max_level_limit(engine: Any, settings: Any) -> int:
        base_limit = int(getattr(settings.shop, "max_pop_buy_exp_limit", 10) or 10)
        ov = getattr(engine, "special_overrides", None)
        if ov is not None:
            combat_ov = getattr(ov, "combat_bidding_overrides", None) or {}
            cap_val = combat_ov.get("max_level_cap")
            if cap_val is not None:
                try:
                    return max(1, min(base_limit, int(cap_val)))
                except (TypeError, ValueError):
                    pass
        return base_limit

    @staticmethod
    def _evaluate_shop_refresh_or_exp(
        engine: Any,
        *,
        effective_gold: int,
        max_p: int,
        player_hp: int,
        stage: Optional[str] = None,
        occupied_field_units: List[Any],
        deployable_bench_std_names: Set[str],
        eff_tempo: str,
        settings: Any,
    ) -> Dict[str, Any]:
        rm = engine.runtime_modifiers
        ov = engine.special_overrides
        ov_suppress = getattr(ov, "suppress_reroll_below_target", None) if ov is not None else None
        suppress_reroll = (
            bool(ov_suppress)
            if ov_suppress is not None
            else (bool(getattr(rm, "suppress_reroll_below_target", False)) if rm is not None else False)
        )
        ov_target = getattr(ov, "target_level_override", None) if ov is not None else None
        target_level = (
            int(ov_target)
            if ov_target is not None
            else (int(getattr(rm, "target_level", 9) or 9) if rm is not None else 9)
        )
        raw_safe_hp = getattr(rm, "safe_hp_floor", None) if rm is not None else None
        safe_hp_floor = int(raw_safe_hp) if raw_safe_hp is not None else 35
        amr = getattr(engine, "active_match_rules", None)
        combat_ov_shop = (getattr(ov, "combat_bidding_overrides", None) or {}) if ov is not None else {}
        rule_flags_shop = (
            getattr(amr, "behavior_flags", None)
            if amr is not None and getattr(amr, "behavior_flags", None)
            else combat_ov_shop.get("investment_behavior_flags")
        )
        if isinstance(rule_flags_shop, dict):
            raw_delta = rule_flags_shop.get("safe_hp_floor_delta")
            if isinstance(raw_delta, (int, float)):
                safe_hp_floor = max(15, safe_hp_floor + int(raw_delta))
            raw_min_hp = rule_flags_shop.get("safe_hp_floor_min")
            if isinstance(raw_min_hp, (int, float)):
                safe_hp_floor = max(safe_hp_floor, int(raw_min_hp))
        reroll_cost = engine.get_effective_reroll_cost()
        exp_mult = engine.get_effective_buy_exp_mult()
        roll_mult = (
            float(engine.get_effective_roll_weight_mult())
            if hasattr(engine, "get_effective_roll_weight_mult")
            else 1.0
        )
        max_level_limit = ShopRules._resolve_effective_max_level_limit(engine, settings)

        stage_info = parse_stage_progress(stage)
        is_final_stage = bool(stage_info is not None and stage_info.is_final)
        hp_tier = classify_hp_tier(player_hp)

        if suppress_reroll and max_p < target_level and player_hp > safe_hp_floor and not is_final_stage:
            if (
                max_p < max_level_limit
                and effective_gold >= 4
                and exp_mult > 0.0
                and engine.check_gold_intention(
                    effective_gold,
                    field_units=occupied_field_units,
                    weight_multiplier=exp_mult,
                    hp=player_hp,
                    stage=stage,
                    max_pop=max_p,
                    intent="exp",
                )
            ):
                return {
                    "actions": [{
                        "action_type": "buy_exp",
                        "reason": f"速高人口策略({eff_tempo})低于目标等级({max_p}/{target_level})且血量安全({player_hp}>{safe_hp_floor})：优先购买经验升级",
                    }],
                    "buy_indices": [],
                }
            if reroll_cost == 0:
                return {
                    "actions": [{
                        "action_type": "refresh_shop",
                        "reroll_cost": 0,
                        "reason": "触发免费刷新(reroll_cost=0)：白嫖刷新商店",
                    }],
                    "buy_indices": [],
                }
            return {
                "actions": [{
                    "action_type": "shop_close",
                    "reason": f"速高人口策略({eff_tempo})低于目标等级({max_p}/{target_level})：抑制低级搜牌留钱升人口",
                }],
                "buy_indices": [],
            }

        is_fast_tempo = bool(suppress_reroll and target_level > max_p)
        field_full = len(occupied_field_units) >= max_p > 0
        bench_waiting = len(deployable_bench_std_names) > 0 and len(occupied_field_units) >= max_p

        can_try_buy_exp = (
            (not is_final_stage)
            and hp_tier != "critical"
            and max_p < max_level_limit
            and effective_gold >= 4
            and exp_mult > 0.0
            and (max_p < 9 or is_fast_tempo or field_full or bench_waiting or exp_mult >= 1.25)
        )

        if reroll_cost == 0:
            if (
                can_try_buy_exp
                and exp_mult > 1.0
                and (is_fast_tempo or field_full or bench_waiting)
                and engine.check_gold_intention(
                    effective_gold,
                    field_units=occupied_field_units,
                    weight_multiplier=exp_mult,
                    hp=player_hp,
                    stage=stage,
                    max_pop=max_p,
                    intent="exp",
                )
            ):
                return {
                    "actions": [{
                        "action_type": "buy_exp",
                        "reason": "金币意向判定通过且买经验权重偏高：优先购买经验升级人口",
                    }],
                    "buy_indices": [],
                }
            return {
                "actions": [{
                    "action_type": "refresh_shop",
                    "reroll_cost": 0,
                    "reason": "触发免费刷新(reroll_cost=0)：直接白嫖刷新商店",
                }],
                "buy_indices": [],
            }

        # 人口 >= 9、危险/濒死锁血 (hp < 30)、或 3-7 终局：优先评估刷店搜高费核心/强力辅助与保命战力
        prefer_roll_first = bool(is_final_stage or hp_tier in ("danger", "critical") or max_p >= 9)

        if prefer_roll_first:
            if effective_gold >= reroll_cost and engine.check_gold_intention(
                effective_gold,
                field_units=occupied_field_units,
                weight_multiplier=roll_mult,
                hp=player_hp,
                stage=stage,
                max_pop=max_p,
                intent="roll",
            ):
                return {
                    "actions": [{
                        "action_type": "refresh_shop",
                        "reroll_cost": reroll_cost,
                        "reason": (
                            f"高人口/锁血/终局刷新通道通过(stage={stage or '-'}, hp={player_hp}, pop={max_p}, cost={reroll_cost})：优先刷店搜高费核心与辅助"
                        ),
                    }],
                    "buy_indices": [],
                }
            if can_try_buy_exp and engine.check_gold_intention(
                effective_gold,
                field_units=occupied_field_units,
                weight_multiplier=exp_mult,
                hp=player_hp,
                stage=stage,
                max_pop=max_p,
                intent="exp",
            ):
                return {
                    "actions": [{
                        "action_type": "buy_exp",
                        "reason": f"满息余钱买经验通道通过(stage={stage or '-'}, hp={player_hp}, pop={max_p})：购买经验冲击更高人口",
                    }],
                    "buy_indices": [],
                }
        else:
            # 人口 <= 8 且血量非危急且非 3-7：优先走买经验通道冲 8/9 人口，不触发再评刷店通道
            if can_try_buy_exp and engine.check_gold_intention(
                effective_gold,
                field_units=occupied_field_units,
                weight_multiplier=exp_mult,
                hp=player_hp,
                stage=stage,
                max_pop=max_p,
                intent="exp",
            ):
                return {
                    "actions": [{
                        "action_type": "buy_exp",
                        "reason": f"升人口通道通过(stage={stage or '-'}, hp={player_hp}, pop={max_p})：满息余钱优先购买经验冲高等级",
                    }],
                    "buy_indices": [],
                }
            if effective_gold >= reroll_cost and engine.check_gold_intention(
                effective_gold,
                field_units=occupied_field_units,
                weight_multiplier=roll_mult,
                hp=player_hp,
                stage=stage,
                max_pop=max_p,
                intent="roll",
            ):
                return {
                    "actions": [{
                        "action_type": "refresh_shop",
                        "reroll_cost": reroll_cost,
                        "reason": f"刷新通道通过(stage={stage or '-'}, hp={player_hp}, pop={max_p}, cost={reroll_cost})：刷新商店搜寻角色",
                    }],
                    "buy_indices": [],
                }

        return {
            "actions": [{
                "action_type": "shop_close",
                "reason": "商店无目标角色且当前经济通道留存吃息，折叠收起商店",
            }],
            "buy_indices": [],
        }

    @classmethod
    def plan_shop_decision(
        cls,
        engine: Any,
        bench_units: Optional[Sequence[Any]] = None,
        gold: int = 0,
        shop_cards: Optional[Sequence[Any]] = None,
        field_units: Optional[Sequence[Any]] = None,
        current_gold: Optional[int] = None,
        current_pop: Optional[int] = None,
        max_pop: Optional[int] = None,
        ctx: Optional[Any] = None,
        round_num: Optional[int] = None,
        settings: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        cfg = settings or GLOBAL_SETTINGS
        ctx_obj = ctx or kwargs.get("ctx")
        engine._reset_click_tracking(round_num if round_num is not None else kwargs.get("round_num", -1))
        effective_gold = current_gold if current_gold is not None else gold
        f_units = list(field_units or [])
        b_units = list(bench_units or [])
        s_cards = list(shop_cards or [])
        ledger = kwargs.get("board_ledger")

        occupied_bench_units = [b for b in b_units if engine._extract_unit_raw_name(b)]
        occupied_field_units = [
            f for f in f_units
            if engine._extract_unit_raw_name(f) or getattr(f, "is_placeholder", False)
        ]
        engine.derive_main_bond(occupied_field_units, occupied_bench_units)

        if current_pop is not None:
            cur_p = current_pop
        else:
            rule_pop_costs = getattr(ledger, "rule_unit_pop_costs", None) if ledger is not None else None
            cur_p = (
                count_effective_population(occupied_field_units, unit_pop_costs=rule_pop_costs)
                if occupied_field_units
                else 0
            )
        max_p = max_pop if max_pop is not None else (cur_p + 1)

        bench_limit = int(
            getattr(ledger, "max_bench_capacity", None)
            if getattr(ledger, "max_bench_capacity", None) in (8, 9)
            else (len(b_units) if len(b_units) in (8, 9) else cfg.bench.capacity_limit)
        )
        is_bench_full = engine.is_bench_full(ledger if ledger is not None else b_units)

        # 1. 备战席满员处理：严格置于商店所有操作之前
        if is_bench_full:
            sell_pos = resolve_sell_anchor(ctx_obj, settings=cfg)
            evict = engine.get_eviction_candidate(ledger if ledger is not None else b_units, sell_pos=sell_pos)
            if evict:
                evict_name = engine._extract_unit_raw_name(evict)
                evict_center = extract_slot_center(evict)
                logger.info(
                    f"备战席已满({len(occupied_bench_units)}/{bench_limit})，出售权重最低角色【{evict_name}】(多个最低选最靠右)腾位"
                )
                return {
                    "actions": [{
                        "action_type": "bench_cleanup_sell",
                        "slot": evict,
                        "from_pos": evict_center,
                        "to_pos": sell_pos,
                        "role_name": evict_name,
                        "reason": f"备战席满，出售权重最低角色【{evict_name}】(多个最低选最靠右)腾位",
                    }],
                    "buy_indices": [],
                }
            exp_mult_full = engine.get_effective_buy_exp_mult()
            max_lvl_full = cls._resolve_effective_max_level_limit(engine, cfg)
            full_stage = kwargs.get("stage")
            if full_stage is None and ctx_obj is not None:
                ce = getattr(ctx_obj, "extra_info", None)
                if isinstance(ce, dict):
                    full_stage = ce.get("stage_code") or ce.get("stage")
            full_hp = kwargs.get("player_hp")
            if (
                max_p < max_lvl_full
                and effective_gold >= 4
                and exp_mult_full > 0.0
                and engine.check_gold_intention(
                    effective_gold,
                    field_units=occupied_field_units,
                    weight_multiplier=exp_mult_full,
                    hp=full_hp,
                    stage=full_stage,
                    max_pop=max_p,
                    intent="exp",
                )
            ):
                return {
                    "actions": [{
                        "action_type": "buy_exp",
                        "reason": "备战席已满且无可售出角色，金币意向判定通过：购买经验升级人口腾位",
                    }],
                    "buy_indices": [],
                }
            return {
                "actions": [{
                    "action_type": "shop_close",
                    "reason": "备战席已满且无可售出角色，跳过买牌折叠收起商店",
                }],
                "buy_indices": [],
            }

        # 2. 商店展开态开启备战席特殊物品释放槽位
        bench_slots_to_check = getattr(ledger, "bench_slots", None) if ledger is not None else b_units
        if bench_slots_to_check:
            for b_slot in bench_slots_to_check:
                is_empty = getattr(b_slot, "is_empty", None)
                if is_empty is None:
                    is_empty = not getattr(b_slot, "is_occupied", True) or not getattr(b_slot, "role_name", "")
                cid = getattr(b_slot, "character_id", None) or getattr(b_slot, "role_name", "")
                bbox = getattr(b_slot, "bbox", None) or getattr(b_slot, "box", None)
                if not is_empty and is_clickable_special_item(cid) and bbox:
                    slot_id = getattr(b_slot, "slot_id", 0)
                    center = getattr(b_slot, "center", (0, 0))
                    if not engine._click_allowed(center, whitelist=True):
                        continue
                    reason_msg = f"商店态优先开启备战席特殊物品 [{cid}] 释放槽位"
                    return {
                        "action": "click_item",
                        "action_type": "click_item",
                        "actions": [{
                            "action": "click_item",
                            "action_type": "click_item",
                            "character_id": cid,
                            "target_box": bbox,
                            "box": bbox,
                            "target": {"box": bbox, "center": center},
                            "slot_id": slot_id,
                            "center": center,
                            "reason": reason_msg,
                        }],
                        "character_id": cid,
                        "target_box": bbox,
                        "box": bbox,
                        "slot_id": slot_id,
                        "reason": reason_msg,
                    }

        field_std_names: Set[str] = {
            engine.resolve_role_name(engine._extract_unit_raw_name(f))
            for f in occupied_field_units
            if engine._extract_unit_raw_name(f)
            and engine.is_known_character(engine._extract_unit_raw_name(f))
            and not engine.is_placeholder_unit(f)
        }
        field_role_names: Set[str] = set()
        for f in occupied_field_units:
            f_raw = engine._extract_unit_raw_name(f)
            if f_raw and engine.is_known_character(f_raw) and not engine.is_placeholder_unit(f):
                field_role_names |= engine._get_same_character_keys(f_raw)

        deployable_bench_std_names: Set[str] = {
            engine.resolve_role_name(engine._extract_unit_raw_name(b))
            for b in occupied_bench_units
            if engine._extract_unit_raw_name(b)
            and not (engine._get_same_character_keys(engine._extract_unit_raw_name(b)) & field_role_names)
        }
        all_owned_std_names: Set[str] = field_std_names | deployable_bench_std_names

        shortage = max(0, max_p - (cur_p + len(deployable_bench_std_names)))
        raw_hp = kwargs.get("player_hp")
        if raw_hp is None and ctx_obj is not None:
            ctx_extra = getattr(ctx_obj, "extra_info", None)
            if isinstance(ctx_extra, dict) and ctx_extra.get("hp") is not None:
                raw_hp = ctx_extra.get("hp")
            elif getattr(ctx_obj, "hp", None) is not None:
                raw_hp = getattr(ctx_obj, "hp", None)
        if raw_hp is None:
            try:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE

                ms_hp = getattr(GLOBAL_MATCH_STATE, "hp", None)
                if ms_hp is not None:
                    raw_hp = ms_hp
            except Exception:
                pass
        if raw_hp is None and ledger is not None:
            cur_hp = getattr(ledger, "current_hp", None)
            raw_hp = cur_hp if cur_hp is not None else getattr(ledger, "player_hp", None)
        try:
            player_hp = int(raw_hp) if raw_hp is not None else 100
        except (TypeError, ValueError):
            player_hp = 100
        cur_round = int(round_num if round_num is not None else kwargs.get("round_num", 1) or 1)
        raw_stage = kwargs.get("stage")
        if raw_stage is None and ctx_obj is not None:
            ctx_extra = getattr(ctx_obj, "extra_info", None)
            if isinstance(ctx_extra, dict):
                raw_stage = ctx_extra.get("stage_code") or ctx_extra.get("stage") or ctx_extra.get("_cached_stage_code")
        if raw_stage is None:
            try:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE

                ms_stage = getattr(GLOBAL_MATCH_STATE, "stage", None)
                if ms_stage:
                    raw_stage = ms_stage
            except Exception:
                pass
        stage_str = str(raw_stage or "").strip() or None
        rm = engine.runtime_modifiers
        eff_tempo = (
            engine.tempo_mode
            if engine.tempo_mode != "auto"
            else str(getattr(rm, "tempo_mode", "auto") if rm is not None else "auto")
        )
        use_personalized_eval = (
            rm is not None
            or engine.account_profile is not None
            or engine.tempo_mode != "auto"
        )
        eval_stage = resolve_eval_stage(max_p, cur_round, stage=stage_str)

        bench_counts_by_char: Dict[str, int] = {}
        for u in occupied_bench_units:
            raw_u = engine._extract_unit_raw_name(u)
            if not raw_u or raw_u == "empty" or engine.is_placeholder_unit(u):
                continue
            std_u = engine.resolve_role_name(raw_u) or raw_u
            bench_counts_by_char[std_u] = bench_counts_by_char.get(std_u, 0) + 1

        protected_raw = engine.get_protected_support_names(occupied_field_units, occupied_bench_units)
        protected_supports: Set[str] = {
            engine.resolve_role_name(n) or n for n in protected_raw if n
        }
        buy_threshold = float(cfg.shop.buy_score_threshold)

        actions: List[Dict[str, Any]] = []
        buy_indices: List[int] = []
        remaining_gold = int(effective_gold)
        remaining_bench_slots = max(0, bench_limit - len(occupied_bench_units))

        scored_cards = []
        for idx, card in enumerate(s_cards):
            name = engine._extract_unit_raw_name(card)
            if not name or not engine.is_known_character(name):
                continue
            std_name = engine.resolve_role_name(name)
            if engine._is_role_forbidden_override(name, std_name):
                continue
            real_cost = int(card.get("cost") or engine._char_costs.get(std_name, 1))
            if real_cost > effective_gold:
                continue
            score = (
                engine.evaluate_personalized_role_score(name, stage=eval_stage)
                if use_personalized_eval
                else engine.calculate_role_score(name)
            )
            bonds = list(card.get("bonds") or engine._get_effective_role_bonds(std_name, raw_input=name))
            on_field_now = (
                std_name in field_std_names
                or name in field_std_names
                or name.strip().lower() in field_role_names
            )
            is_bench_stalled_max = bool(on_field_now and bench_counts_by_char.get(std_name, 0) >= 3)
            has_main_bond = bool(engine.main_bond and engine.main_bond in bonds)
            is_wishlist = bool(
                name in engine.client_override_characters
                or std_name in engine.client_override_characters
                or engine._is_role_preferred_override(name, std_name)
                or (engine.client_override_bonds and any(b in engine.client_override_bonds for b in bonds))
            )
            is_valuable_role = bool(
                has_main_bond
                or is_wishlist
                or score > buy_threshold
                or std_name in protected_supports
                or name in protected_raw
                or engine.is_qualified_support(name)
            )
            scored_cards.append({
                "index": idx,
                "role_name": name,
                "std_name": std_name,
                "score": score,
                "is_bench_stalled_max": is_bench_stalled_max,
                "has_main_bond": has_main_bond,
                "is_wishlist": is_wishlist,
                "is_valuable_role": is_valuable_role,
                "on_field_now": on_field_now,
                "is_front": engine.is_front_row_role(name),
                "bonds": bonds,
                "box": card.get("box", [0, 0, 0, 0]),
                "center": card.get("center", (0, 0)),
                "cost": real_cost,
            })

        scored_cards.sort(
            key=lambda x: (x["score"], 1 if x["is_front"] else 0),
            reverse=True,
        )

        def _make_buy(it: Dict[str, Any], reason: str) -> bool:
            nonlocal remaining_gold, remaining_bench_slots
            cost_val = int(it.get("cost", 0) or 0)
            if cost_val > remaining_gold or remaining_bench_slots <= 0:
                return False
            sname_it = it.get("std_name") or it.get("role_name") or ""
            if it.get("on_field_now") and bench_counts_by_char.get(sname_it, 0) >= 3:
                return False
            remaining_gold -= cost_val
            remaining_bench_slots -= 1
            if sname_it:
                bench_counts_by_char[sname_it] = bench_counts_by_char.get(sname_it, 0) + 1
            actions.append({
                "action_type": "buy",
                "shop_index": it["index"],
                "role_name": it["role_name"],
                "center": it["center"],
                "box": it["box"],
                "cost": it["cost"],
                "reason": reason,
            })
            buy_indices.append(it["index"])
            return True

        # 3.1 评分门槛购买
        for item in scored_cards:
            if item["index"] in buy_indices or item["is_bench_stalled_max"]:
                continue
            eval_score = round(item["score"], 4)
            if eval_score > buy_threshold:
                reason = f"角色评分达到购买门槛【{eval_score:.1f} > {buy_threshold:.0f}】"
                if engine.main_bond and engine.main_bond in item["bonds"]:
                    reason = f"命中主羁绊【{engine.main_bond}】且评分达标【{eval_score:.1f} > {buy_threshold:.0f}】"
                elif engine.secondary_bonds and any(sb in item["bonds"] for sb in engine.secondary_bonds):
                    reason = f"命中副羁绊且评分达标【{eval_score:.1f} > {buy_threshold:.0f}】"
                _make_buy(item, reason)

        # 3.2 优先级 A1.5：场上有同名有价值角色 -> 购买用于升星
        for item in scored_cards:
            if item["index"] in buy_indices or item["is_bench_stalled_max"]:
                continue
            rname = item["role_name"]
            if item["on_field_now"] and item["is_valuable_role"]:
                _make_buy(item, f"场上已有同名角色【{rname}】购买用于升星")

        # 3.3 优先级 A2：缺人补齐
        if not actions and shortage > 0 and scored_cards:
            for item in [
                it for it in scored_cards
                if not it["is_bench_stalled_max"] and it["std_name"] not in all_owned_std_names
            ][:shortage]:
                if _make_buy(item, f"缺人补齐({cur_p}/{max_p})购买非重名角色【{item['role_name']}】"):
                    all_owned_std_names.add(item["std_name"])

        # 3.4 优先级 A3：强力辅助外援 / 派生副羁绊拼图
        existing_all_std = {
            engine.resolve_role_name(raw_n) or raw_n
            for raw_n in (engine._extract_unit_raw_name(u) for u in (occupied_field_units + occupied_bench_units))
            if raw_n
        }
        min_existing_score = min(
            (engine._score_role_effective(n, stage=eval_stage) for n in protected_supports),
            default=0.0,
        )

        for item in scored_cards:
            if item["index"] in buy_indices or item["is_bench_stalled_max"]:
                continue
            rname = item["role_name"]
            sname = item["std_name"] or rname
            if engine.is_qualified_support(rname):
                if (
                    sname in existing_all_std
                    or len(protected_supports) < engine.max_support_units
                    or item["score"] > min_existing_score
                ):
                    if _make_buy(item, f"购买强力辅助/副羁绊外援【{rname}】(得分:{item['score']:.1f})"):
                        protected_supports.add(sname)
                        min_existing_score = min(
                            (engine._score_role_effective(n, stage=eval_stage) for n in protected_supports),
                            default=0.0,
                        )
                        if len(protected_supports) >= engine.max_support_units:
                            break

        if actions:
            return {"actions": actions, "buy_indices": buy_indices}

        return cls._evaluate_shop_refresh_or_exp(
            engine,
            effective_gold=effective_gold,
            max_p=max_p,
            player_hp=player_hp,
            stage=stage_str,
            occupied_field_units=occupied_field_units,
            deployable_bench_std_names=deployable_bench_std_names,
            eff_tempo=eff_tempo,
            settings=cfg,
        )


def score_cards_with_matcher(
    cards: Sequence[Dict[str, Any]],
    matcher: Any,
    targets: Sequence[str],
    type_prefix: str,
    def_tier: str,
    def_score: float,
    bonus_fn: Optional[Callable[[str, str], float]] = None,
    settings: Any = None,
) -> List[Dict[str, Any]]:
    cfg = settings or GLOBAL_SETTINGS
    scored: List[Dict[str, Any]] = []
    for idx, card in enumerate(cards):
        text = card.get("ocr", "")
        tokens = text.get("tokens") if isinstance(text, dict) else None
        raw_text = text.get("raw_text", "") if isinstance(text, dict) else text

        item: Optional[Dict[str, Any]] = None
        if matcher:
            match_out = matcher.match(raw_text, tokens=tokens)
            item = match_out[0] if isinstance(match_out, tuple) else match_out

        tier = item.get("tier", def_tier) if item else def_tier
        score = float(item.get("weight", item.get("score", def_score))) if item else def_score
        name = item.get("title", item.get("name", raw_text)) if item else (raw_text or f"{type_prefix}_{idx+1}")

        if bonus_fn:
            score += bonus_fn(name, tier)
        if targets and any(t in name for t in targets):
            score += cfg.strategy.target_strategy_bonus

        scored.append({
            "index": idx,
            "name": name,
            "tier": tier,
            "score": score,
            "card": card,
            "center": card.get("center", (0, 0)),
            "box": card.get("box", [0, 0, 0, 0]),
        })
    return scored


def score_strategy_card_canonical(
    card_name: str,
    *,
    main_bond: Optional[str] = None,
    target_strategies: Sequence[str] = (),
    strategy_matcher: Optional[Any] = None,
    settings: Any = None,
) -> float:
    cfg = settings or GLOBAL_SETTINGS
    clean = str(card_name or "").strip()
    if not clean:
        return 0.0
    matcher = strategy_matcher
    if matcher is None:
        from core.season.manager import get_season_manager

        matcher = get_season_manager().strategy_matcher
    scored = score_cards_with_matcher(
        [{"ocr": clean}],
        matcher,
        list(target_strategies),
        "策略卡",
        "T3",
        float(cfg.strategy.strat_default_base_score),
        lambda name, _tier: (
            float(cfg.strategy.main_bond_synergy_score)
            if (main_bond and main_bond in name)
            else 0.0
        ),
        settings=cfg,
    )
    return float(scored[0]["score"]) if scored else 0.0


def parse_refresh_count(value: Any) -> int:
    if isinstance(value, bool):
        return 1 if value else 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def evaluate_environment_options_canonical(
    cards: Sequence[Dict[str, Any]],
    *,
    has_refreshed: Union[bool, int] = False,
    refresh_count: int = 0,
    target_environments: Sequence[str] = (),
    env_matcher: Optional[Any] = None,
    settings: Any = None,
) -> Dict[str, Any]:
    cfg = settings or GLOBAL_SETTINGS
    max_env_refreshes = max(0, int(getattr(cfg.strategy, "max_env_refreshes", 1) or 0))
    effective_refreshes = max(parse_refresh_count(has_refreshed), parse_refresh_count(refresh_count))

    matcher = env_matcher
    if matcher is None:
        from core.season.manager import get_season_manager

        matcher = get_season_manager().environment_matcher
    scored = score_cards_with_matcher(
        cards,
        matcher,
        list(target_environments),
        "环境卡",
        "T2",
        cfg.strategy.env_default_base_score_reroll,
        lambda _name, tier: cfg.strategy.env_t0_bonus if tier == "T0" else 0.0,
        settings=cfg,
    )
    has_t0 = any(c["tier"] == "T0" or c["score"] >= cfg.strategy.env_high_tier_score for c in scored)
    if not has_t0 and effective_refreshes < max_env_refreshes:
        return {
            "action_type": "env_refresh",
            "refresh_index": effective_refreshes,
            "reason": f"未刷出 T0 最高权重环境，执行第 {effective_refreshes + 1} 次刷新（上限 {max_env_refreshes} 次）",
        }
    best = max(scored, key=lambda c: c["score"], default=None)
    return {
        "action_type": "env_selected",
        "best_card": best,
        "reason": f"选定环境【{best['name']}】(评分: {best['score']})" if best else "无可用环境卡",
    }


def evaluate_strategy_options_canonical(
    cards: Sequence[Dict[str, Any]],
    *,
    refresh_buttons_clicked: int = 0,
    total_refresh_buttons: Optional[int] = None,
    main_bond: Optional[str] = None,
    target_strategies: Sequence[str] = (),
    strategy_matcher: Optional[Any] = None,
    settings: Any = None,
) -> Dict[str, Any]:
    cfg = settings or GLOBAL_SETTINGS
    if total_refresh_buttons is None:
        total_refresh_buttons = max(0, int(getattr(cfg.strategy, "max_strategy_refreshes", 3) or 0))
    total_refresh_buttons = max(0, int(total_refresh_buttons))

    matcher = strategy_matcher
    if matcher is None:
        from core.season.manager import get_season_manager

        matcher = get_season_manager().strategy_matcher
    scored = score_cards_with_matcher(
        cards,
        matcher,
        list(target_strategies),
        "策略卡",
        "T3",
        cfg.strategy.strat_default_base_score,
        lambda name, _tier: cfg.strategy.main_bond_synergy_score if (main_bond and main_bond in name) else 0.0,
        settings=cfg,
    )
    has_high_tier = any(
        c["tier"] in ("T0", "T1") or c["score"] >= cfg.strategy.strat_high_tier_score for c in scored
    )
    if not has_high_tier and refresh_buttons_clicked < total_refresh_buttons:
        return {
            "action_type": "strategy_refreshed",
            "refresh_index": refresh_buttons_clicked,
            "reason": f"未出现 T1 及以上策略，刷新第 {refresh_buttons_clicked + 1} 个骰子",
        }
    best = max(scored, key=lambda c: c["score"], default=None)
    return {
        "action_type": "strategy_selected",
        "best_card": best,
        "reason": f"选定策略【{best['name']}】(评分: {best['score']})" if best else "无可用策略卡",
    }


__all__ = [
    "ShopRules",
    "resolve_sell_anchor",
    "resolve_eval_stage",
    "score_cards_with_matcher",
    "score_strategy_card_canonical",
    "evaluate_environment_options_canonical",
    "evaluate_strategy_options_canonical",
    "parse_refresh_count",
]
