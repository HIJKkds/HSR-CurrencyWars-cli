# -*- coding: utf-8 -*-
"""
core/decision/rules/combat_bid_rules.py - Layer III combat preparation,
deployment, population/row positioning, bench eviction, and bidding ladder rules.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from core.decision.equipment_reforge_engine import ReforgeActionType
from core.decision.mechanics.bid_scheduler import ActionBid, ActionBidScheduler
from core.decision.mechanics.equipment_catalog import (
    is_clickable_special_item,
    is_functional_item,
)
from core.decision.mechanics.ledger_models import BenchSlotState, FieldSlotState
from core.decision.rules.shop_rules import (
    count_existing_field_roles,
    get_bench_occupancy,
    is_opening_save_gold_active,
    resolve_eval_stage,
    resolve_sell_anchor,
)
from core.decision.rules.synergy_and_role_rules import is_special_protected_unit
from core.settings import GLOBAL_SETTINGS, extract_slot_center, extract_slot_id, extract_slot_role_name

logger = logging.getLogger("CombatBidRules")

# 16:9 标准战场前后排兜底坐标比例（当 YOLO 漏检空 slot_front 框但人口未满时使用）
_FALLBACK_FRONT_ANCHOR_RATIOS: Tuple[Tuple[float, float], ...] = (
    (0.38, 0.44),
    (0.46, 0.44),
    (0.54, 0.44),
    (0.62, 0.44),
)
_FALLBACK_BACK_ANCHOR_RATIOS: Tuple[Tuple[float, float], ...] = (
    (0.32, 0.62),
    (0.41, 0.62),
    (0.50, 0.62),
    (0.59, 0.62),
    (0.68, 0.62),
)


def _synthesize_vacant_field_pos(
    occupied_fields: List[FieldSlotState],
    ctx: Any,
    *,
    prefer_front: bool = True,
    cluster_tol: float = 60.0,
) -> Optional[Tuple[Tuple[int, int], str]]:
    """当未满人口但 YOLO 未检出空位 slot_front 框时，按棋盘几何推算一个未占用的安全落点。"""
    res = getattr(ctx, "resolution", (1920, 1080)) if ctx is not None else (1920, 1080)
    sw = int(res[0]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[0] > 0 else 1920
    sh = int(res[1]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[1] > 0 else 1080

    occ_pts = [f.center for f in occupied_fields if getattr(f, "center", (0, 0)) != (0, 0)]
    min_dist = max(48.0, float(cluster_tol))
    order = (
        [("前排", _FALLBACK_FRONT_ANCHOR_RATIOS), ("后排", _FALLBACK_BACK_ANCHOR_RATIOS)]
        if prefer_front
        else [("后排", _FALLBACK_BACK_ANCHOR_RATIOS), ("前排", _FALLBACK_FRONT_ANCHOR_RATIOS)]
    )
    from core.infra.geometry import get_anchor_pos

    for row_label, anchors in order:
        for rx, ry in anchors:
            px, py = get_anchor_pos((rx, ry), sw, sh)
            if all(abs(px - ox) > min_dist or abs(py - oy) > min_dist for ox, oy in occ_pts):
                return (px, py), row_label
    return None


def should_chase_three_star(
    engine: Any,
    std_name: str,
    *,
    cost: Optional[int] = None,
    role_types: Sequence[str] = (),
    is_locked_carry: bool = False,
    is_wishlist: bool = False,
    two_star_count: int = 0,
) -> bool:
    """判定某角色已达 2★ 后是否继续追 3★（大部分角色追到 2★ 即可放弃追 3★）。

    放行追 3★ 的条件：
      1. 用户显式心愿单；
      2. 当前核心锁定主 C 且费用 <= 3（1~3 费主核追 3★ 质变明显；4~5 费主核默认 2★ 即止步，除非已凑齐两张 2★）；
      3. 已持有 >= 2 张 2★（距离 3★ 仅临门一脚）。
    其余辅助、生存、副 C、羁绊挂件与非核心卡达到 2★ 后一律放弃追 3★，避免挤占备战席与经济。
    """
    if is_wishlist:
        return True
    if int(two_star_count or 0) >= 2:
        return True
    c_val = cost
    if c_val is None and engine is not None:
        costs_map = getattr(engine, "_char_costs", None)
        if isinstance(costs_map, dict):
            c_val = costs_map.get(std_name)
    c_int = int(c_val) if c_val is not None else 1
    if is_locked_carry and c_int <= 3:
        return True
    return False


class CombatBidRules:
    """Business rules for bench management, eviction, and Tier 0.5..7.0 combat bidding."""

    @staticmethod
    def is_bench_full(engine: Any, ledger_or_bench: Any, settings: Any = None) -> bool:
        occupied_count, cap = get_bench_occupancy(engine, ledger_or_bench, settings=settings)
        if cap <= 0:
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

        # 批量调用阵容推理模型对备战席候选角色打分（卖卡与买卡统一口径，防止“买完立刻被静态分卖掉”）
        evict_model_bonuses: Dict[str, float] = {}
        scorer = getattr(engine, "lineup_model_scorer", None)
        if scorer is not None and getattr(scorer, "is_available", False):
            try:
                from core.decision.lineup_model_scorer import build_live_score_kwargs

                bench_known_names = []
                for bs in bench_slots:
                    rn = engine._extract_unit_raw_name(bs)
                    if rn and rn.strip().lower() != "empty" and engine.is_known_character(rn):
                        std_rn = engine.resolve_role_name(rn) or rn
                        if std_rn not in bench_known_names:
                            bench_known_names.append(std_rn)
                if bench_known_names:
                    raw_gold = getattr(ledger_or_bench, "current_gold", None)
                    raw_max_pop = getattr(ledger_or_bench, "max_capacity", None)
                    occ_cnt = sum(
                        1 for f in field_slots_ctx
                        if (bool(f.get("is_occupied", False)) if isinstance(f, dict) else bool(getattr(f, "is_occupied", False)))
                    )
                    score_kwargs = build_live_score_kwargs(
                        engine,
                        ledger=ledger_or_bench if hasattr(ledger_or_bench, "field_slots") else None,
                        board_roles=field_slots_ctx,
                        bench_roles=bench_slots,
                        gold=int(raw_gold) if raw_gold is not None else None,
                        current_pop=occ_cnt,
                        max_pop=int(raw_max_pop) if raw_max_pop is not None else None,
                    )
                    evict_model_bonuses = scorer.score_candidates(
                        board_roles=field_slots_ctx,
                        bench_roles=bench_slots,
                        candidate_roles=bench_known_names,
                        **score_kwargs,
                    )
            except Exception:
                evict_model_bonuses = {}

        req_role_types = tuple(getattr(cfg.bench, "required_lineup_role_types", ("主c", "辅助", "生存")) or ())
        role_type_counts: Dict[str, int] = {}
        if hasattr(engine, "get_character_role_types"):
            for unit_s in list(field_slots_ctx) + list(bench_slots):
                u_raw = engine._extract_unit_raw_name(unit_s)
                if not u_raw or u_raw.strip().lower() == "empty" or not engine.is_known_character(u_raw):
                    continue
                for rt in engine.get_character_role_types(u_raw):
                    role_type_counts[rt] = role_type_counts.get(rt, 0) + 1

        # 统计场上与备战席星级分布，识别「已 2★ 且放弃追 3★」的备战席多余复制卡（优先级最高淘汰）
        locked_carry_std = ""
        if hasattr(engine, "get_locked_primary_carry"):
            try:
                locked_carry_std = str(engine.get_locked_primary_carry() or "").strip()
            except Exception:
                locked_carry_std = ""
        field_max_star_by_std: Dict[str, int] = {}
        two_star_cnt_by_std: Dict[str, int] = {}
        any_three_star_std: Set[str] = set()
        for fs in field_slots_ctx:
            f_raw = engine._extract_unit_raw_name(fs)
            if not f_raw or f_raw.strip().lower() == "empty":
                continue
            f_std = engine.resolve_role_name(f_raw) or f_raw
            f_star = getattr(fs, "star", 1) if not isinstance(fs, dict) else int(fs.get("star", 1) or 1)
            if f_star > field_max_star_by_std.get(f_std, 0):
                field_max_star_by_std[f_std] = f_star
            if f_star == 2:
                two_star_cnt_by_std[f_std] = two_star_cnt_by_std.get(f_std, 0) + 1
            elif f_star >= 3:
                any_three_star_std.add(f_std)
        for bs_cnt in bench_slots:
            b_raw = engine._extract_unit_raw_name(bs_cnt)
            if not b_raw or b_raw.strip().lower() == "empty":
                continue
            b_std = engine.resolve_role_name(b_raw) or b_raw
            b_star = getattr(bs_cnt, "star", 1) if not isinstance(bs_cnt, dict) else int(bs_cnt.get("star", 1) or 1)
            if b_star == 2:
                two_star_cnt_by_std[b_std] = two_star_cnt_by_std.get(b_std, 0) + 1
            elif b_star >= 3:
                any_three_star_std.add(b_std)

        now_ts = time.time()
        candidates = []
        relaxed_candidates = []
        for s in bench_slots:
            is_leftmost_prot = bool(leftmost_bench_slot_obj is not None and s is leftmost_bench_slot_obj)
            raw_name = engine._extract_unit_raw_name(s)
            if isinstance(s, dict):
                is_occ = (not s.get("is_empty", False)) and bool(raw_name)
                opt_until = float(s.get("optimistic_buy_until", 0.0) or 0.0)
            else:
                is_occ = bool(getattr(s, "is_occupied", True)) and bool(raw_name or getattr(s, "is_placeholder", False))
                opt_until = float(getattr(s, "optimistic_buy_until", 0.0) or 0.0)
            if not is_occ:
                continue
            if raw_name and raw_name.strip().lower() == "empty":
                continue
            # 严禁在刚买卡动画落地前将「新购角色」占位或乐观买卡槽位当成 0 分杂牌秒卖（防止 买A -> 卖新购角色 死循环）
            if raw_name == "新购角色" or (opt_until > now_ts):
                continue
            if is_special_protected_unit(s, raw_name):
                continue
            if raw_name and (is_functional_item(raw_name) or is_clickable_special_item(raw_name)):
                continue
            std_check = engine.resolve_role_name(raw_name) or raw_name
            is_ov_prot = bool(raw_name in ov_protected_raw or std_check in ov_protected_std)
            if is_leftmost_prot or is_ov_prot:
                continue

            center = extract_slot_center(s)
            if center == (0, 0):
                continue
            # 同角色重复卖牌防抖：中文名/拼音别名共享标准名 + 槽位网格，冷却窗口内绝不重复选中
            sell_guard = getattr(ledger_or_bench, "is_sell_blocked", None)
            is_sell_cd = False
            if callable(sell_guard):
                try:
                    is_sell_cd = bool(sell_guard(raw_name, center))
                except Exception:
                    is_sell_cd = False
            slot_id = extract_slot_id(s)
            star = getattr(s, "star", 1) if not isinstance(s, dict) else int(s.get("star", 1))

            is_surplus_2star_copy = False
            if raw_name and engine.is_known_character(raw_name):
                std_r = engine.resolve_role_name(raw_name) or raw_name
                base_score = engine._score_role_effective(raw_name) + float(evict_model_bonuses.get(std_r, 0.0) or 0.0)
                is_prot_sup = 1 if (raw_name in protected_supports or std_r in protected_supports) else 0
                eff_bonds = engine._get_effective_role_bonds(std_r, raw_input=raw_name)
                active_sup_bonds = (
                    set(engine.get_active_support_bonds())
                    if hasattr(engine, "get_active_support_bonds")
                    else ({str(getattr(engine, "support_bond", "") or "").strip()} - {""})
                )
                if engine.main_bond and engine.main_bond in eff_bonds:
                    bond_tier = 2
                elif active_sup_bonds and any(b in active_sup_bonds for b in eff_bonds):
                    bond_tier = 1
                else:
                    bond_tier = 0
                u_role_types = (
                    set(engine.get_character_role_types(raw_name))
                    if hasattr(engine, "get_character_role_types")
                    else set()
                )
                is_sole_provider = 1 if any(
                    rt in req_role_types and role_type_counts.get(rt, 0) == 1
                    for rt in u_role_types
                ) else 0
                # 若该角色在场上已达 2★（或已 3★）且不满足追 3★ 条件，备战席上的多余复制卡视为低价值冗余卡优先淘汰
                is_lc = bool(locked_carry_std and std_r == locked_carry_std)
                is_wl = bool(
                    raw_name in getattr(engine, "client_override_characters", ())
                    or std_r in getattr(engine, "client_override_characters", ())
                    or (hasattr(engine, "_is_role_preferred_override") and engine._is_role_preferred_override(raw_name, std_r))
                )
                if std_r in any_three_star_std or (
                    field_max_star_by_std.get(std_r, 0) >= 2
                    and not should_chase_three_star(
                        engine,
                        std_r,
                        role_types=tuple(u_role_types),
                        is_locked_carry=is_lc,
                        is_wishlist=is_wl,
                        two_star_count=two_star_cnt_by_std.get(std_r, 0),
                    )
                ):
                    is_surplus_2star_copy = True
            else:
                base_score = cfg.bench.eviction_unknown_role_score
                raw_name = raw_name or "未知角色"
                is_prot_sup = 0
                bond_tier = 0
                is_sole_provider = 0
            eff_score = base_score * (star if star > 1 else 1.0)
            entry = {
                "slot": s,
                "role_name": raw_name,
                "score": eff_score,
                "center_x": center[0],
                "slot_id": slot_id,
                "bond_tier": bond_tier,
                "is_sole_role_provider": is_sole_provider,
                "is_protected_support": is_prot_sup,
                "is_surplus_2star_copy": is_surplus_2star_copy,
            }
            if not is_sell_cd:
                candidates.append(entry)
            relaxed_candidates.append(entry)

        if not candidates:
            return None

        name_counts: Dict[str, int] = {}
        for c in candidates:
            # 同名别名（中文名 vs 拼音码）必须归并为同一角色键，避免误判成两张不同卡
            name_key = engine.resolve_role_name(c["role_name"]) or str(c["role_name"] or "")
            name_counts[name_key] = name_counts.get(name_key, 0) + 1

        # 备战席淘汰严格排序：
        #   1. 已 2★ 放弃追 3★ 的多余复制卡最先腾出；
        #   2. 严格按综合有效权重（score = 基础+羁绊+模型+星级）从低到高淘汰，确保绝不因“都是有用角色”而不卖，
        #      也绝不因次级标签颠倒权重顺序；
        #   3. 同权重下依次按羁绊层级、唯一职责、单张优先、最靠右槽位打破平局。
        candidates.sort(
            key=lambda c: (
                0 if c.get("is_surplus_2star_copy") else 1,
                round(float(c["score"]), 3),
                c.get("bond_tier", 0),
                c.get("is_sole_role_provider", 0),
                c.get("is_protected_support", 0),
                name_counts.get(engine.resolve_role_name(c["role_name"]) or str(c["role_name"] or ""), 1),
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

        # 批量调用阵容推理模型为场上 + 备战席角色统一注入阶段分数（驱动上阵替换与低分淘汰，与买卡同源）
        combat_model_bonuses: Dict[str, float] = {}
        combat_mctx: Dict[str, Any] = {}
        combat_scorer = getattr(engine, "lineup_model_scorer", None)
        if combat_scorer is not None and (getattr(combat_scorer, "is_available", False) or getattr(combat_scorer, "has_guides", False)):
            try:
                from core.decision.lineup_model_scorer import build_live_score_kwargs, collect_live_match_context

                stage_plane_num = 1 if eval_stage == "early" else (2 if eval_stage == "mid" else 3)
                combat_mctx = collect_live_match_context(engine, stage_plane=stage_plane_num)
                if getattr(combat_scorer, "is_available", False):
                    all_cands: List[str] = []
                    for sl in list(getattr(ledger, "field_slots", ()) or ()) + list(getattr(ledger, "bench_slots", ()) or ()):
                        rn = engine._extract_unit_raw_name(sl)
                        if rn and rn.strip().lower() != "empty" and engine.is_known_character(rn):
                            std_rn = engine.resolve_role_name(rn) or rn
                            if std_rn not in all_cands:
                                all_cands.append(std_rn)
                    if all_cands:
                        raw_gold = getattr(ledger, "current_gold", None)
                        occ_cnt = sum(
                            1 for f in ledger.field_slots
                            if (bool(f.get("is_occupied", False)) if isinstance(f, dict) else bool(getattr(f, "is_occupied", False)))
                        )
                        score_kwargs = build_live_score_kwargs(
                            engine,
                            ctx=ctx,
                            ledger=ledger,
                            board_roles=ledger.field_slots,
                            bench_roles=ledger.bench_slots,
                            gold=int(raw_gold) if raw_gold is not None else None,
                            current_pop=occ_cnt,
                            max_pop=max_cap,
                            stage_plane=stage_plane_num,
                        )
                        combat_model_bonuses = combat_scorer.score_candidates(
                            board_roles=ledger.field_slots,
                            bench_roles=ledger.bench_slots,
                            candidate_roles=all_cands,
                            **score_kwargs,
                        )
            except Exception:
                combat_model_bonuses = {}

        def _eff_role_score(role_name: str) -> float:
            base = engine._score_role_effective(role_name, stage=eval_stage)
            if combat_model_bonuses:
                std_rn = engine.resolve_role_name(role_name) or str(role_name or "").strip()
                base += float(combat_model_bonuses.get(std_rn, 0.0) or 0.0)
            return base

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
            # 对前后排通用角色，上阵排位软性参考推理模型匹配到的官方攻略阶段站位先验（不伪装为硬专用位）
            if combat_scorer is not None and getattr(combat_scorer, "has_guides", False):
                try:
                    s_std = engine.resolve_role_name(role_name) or str(role_name or "").strip()
                    guide_row = combat_scorer.get_guide_row_preference(
                        s_std,
                        owned_roles=list(getattr(ledger, "field_slots", ()) or ()) + list(getattr(ledger, "bench_slots", ()) or ()),
                        stage_plane=combat_mctx.get("stage_plane", 1),
                        environment=combat_mctx.get("environment", ""),
                        strategies=combat_mctx.get("strategies", ()),
                        items=combat_mctx.get("items", ()),
                        main_bond=combat_mctx.get("main_bond", ""),
                    )
                    if guide_row == "前排":
                        return bool(front_row_has_vacancy)
                    if guide_row == "后排":
                        return False
                except Exception:
                    pass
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

        # ------------------------------------------------------------------
        # 前后排严格站位分层（唯一主 C 必占前排 / 纯前排压过灵活前后排 / 严格全序零振荡）
        # ------------------------------------------------------------------
        def _resolve_primary_carry() -> str:
            """解析本局唯一主 C，供站位分层 Tier 3 使用。

            取值优先级：engine.get_locked_primary_carry() -> active_guide_summary 锁定主 C ->
            场上最高分且被角色分类为主 C、且不限定纯后排的可前排角色。
            """
            locked_candidates: List[str] = []
            getter = getattr(engine, "get_locked_primary_carry", None)
            if callable(getter):
                try:
                    locked_candidates.append(str(getter() or ""))
                except Exception:
                    pass
            commitment = getattr(engine, "lineup_commitment", None)
            if commitment is not None and hasattr(commitment, "get_locked_primary_carry"):
                try:
                    locked_candidates.append(str(commitment.get_locked_primary_carry() or ""))
                except Exception:
                    pass
            for locked_raw in locked_candidates:
                locked_clean = str(locked_raw or "").strip()
                if not locked_clean:
                    continue
                resolved = engine.resolve_role_name(locked_clean) or locked_clean
                if resolved:
                    return resolved
            guide = getattr(engine, "active_guide_summary", None)
            if isinstance(guide, dict):
                for key in ("locked_primary_carry", "primary_carry", "main_carry"):
                    raw = guide.get(key)
                    raw_clean = str(raw or "").strip() if isinstance(raw, str) else ""
                    if raw_clean:
                        resolved = engine.resolve_role_name(raw_clean) or raw_clean
                        if resolved:
                            return resolved
            # 兜底：仅当场上存在「唯一」可前排主 C 时才升格 Tier 3。
            # 场上同时存在 2 名及以上主 C 定位角色时不存在唯一主 C，交由
            # (tier, 主羁绊, 有效权重) 的通用全序自然裁决，避免主 C 判定随模型加分抖动。
            carry_candidates: List[Tuple[float, str]] = []
            for field_slot in occupied_fields:
                role = str(getattr(field_slot, "role_name", "") or "").strip()
                if not role or not engine.is_known_character(role):
                    continue
                if _eff_pos_type(role) == "后排":
                    continue
                try:
                    role_types = tuple(engine.get_character_role_types(role) or ())
                except Exception:
                    role_types = ()
                if "主c" not in role_types:
                    continue
                std_role = engine.resolve_role_name(role) or role
                if any(std_role == existing for _s, existing in carry_candidates):
                    continue
                carry_candidates.append((float(_eff_role_score(role)), std_role))
            if len(carry_candidates) != 1:
                return ""
            return carry_candidates[0][1]

        primary_carry_role: str = _resolve_primary_carry()

        def _is_primary_carry(role_name: str) -> bool:
            """判定角色是否为当前唯一主 C（空主 C 时恒为 False）。"""
            if not primary_carry_role:
                return False
            raw = str(role_name or "").strip()
            if not raw:
                return False
            return (engine.resolve_role_name(raw) or raw) == primary_carry_role

        def _front_standing_priority_key(role_name: str) -> Tuple[int, int, float]:
            """前后排严格站位全序键 (tier_rank, 主羁绊标记, 有效权重)。

            Tier 3：唯一主 C 且非纯后排（前排/前后排均可，严格压过任何非主 C）；
            Tier 2：纯前排专用角色（严格压过非主 C 的灵活前后排角色）；
            Tier 1：非主 C 的灵活前后排角色（前排有空位时进驻，满员时让位）；
            Tier 0：纯后排专用角色（绝不占用前排）。
            """
            pos_type = _eff_pos_type(role_name)
            if pos_type != "后排" and _is_primary_carry(role_name):
                tier_rank = 3
            elif pos_type == "前排":
                tier_rank = 2
            elif pos_type == "前后排":
                tier_rank = 1
            else:
                tier_rank = 0
            return (
                tier_rank,
                1 if _has_main_bond(role_name) else 0,
                float(_eff_role_score(role_name)),
            )

        def _front_key_strictly_above(
            key_a: Tuple[int, int, float],
            key_b: Tuple[int, int, float],
            tol: float = 1e-4,
        ) -> bool:
            """带浮点容差的严格全序比较：仅当 a 严格优于 b 时成立（保证 100% 零振荡）。"""
            if int(key_a[0]) != int(key_b[0]):
                return int(key_a[0]) > int(key_b[0])
            if int(key_a[1]) != int(key_b[1]):
                return int(key_a[1]) > int(key_b[1])
            return float(key_a[2]) > float(key_b[2]) + tol

        occupied_bench: List[BenchSlotState] = [
            b for b in raw_occupied_bench
            if not is_functional_item(b.role_name) and not is_clickable_special_item(b.role_name)
        ]
        rule_flags_bid = (
            getattr(amr, "behavior_flags", None)
            if amr is not None and getattr(amr, "behavior_flags", None)
            else combat_ov.get("investment_behavior_flags")
        )
        protect_leftmost_bid = bool(
            isinstance(rule_flags_bid, dict)
            and (
                rule_flags_bid.get("protect_leftmost_bench_slot")
                or rule_flags_bid.get("leftmost_bench_role_driver")
            )
        )
        leftmost_bench_slot_obj: Optional[BenchSlotState] = None
        if protect_leftmost_bid:
            occ_bench_with_x = [
                (extract_slot_center(bs)[0], bs)
                for bs in occupied_bench
                if extract_slot_center(bs) != (0, 0)
            ]
            if occ_bench_with_x:
                leftmost_bench_slot_obj = min(occ_bench_with_x, key=lambda pair: pair[0])[1]

        deployable_bench = [
            b for b in occupied_bench
            if engine.is_known_character(b.role_name)
            and not _is_already_on_field(b.role_name)
        ]
        # 未知角色占位符兜底部署池：仅限特征匹配缺失产生的 "未知角色"/"unknown"，绝不误拖神秘掉落/装备箱
        fallback_unknown_bench = [
            b for b in occupied_bench
            if b not in deployable_bench
            and str(b.role_name or "").strip().lower() in ("未知角色", "unknown")
            and not _is_already_on_field(b.role_name)
        ]
        # 解析当前阶段与开局保底标志（先检查场上已有角色）
        live_stage = ""
        ctx_extra = getattr(ctx, "extra_info", None) if ctx is not None else None
        if isinstance(ctx_extra, dict):
            live_stage = str(ctx_extra.get("stage_code") or ctx_extra.get("stage") or ctx_extra.get("_cached_stage_code") or "").strip()
        if not live_stage:
            try:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE

                live_stage = str(getattr(GLOBAL_MATCH_STATE, "stage", "") or "").strip()
            except Exception:
                live_stage = ""
        existing_field_cnt = count_existing_field_roles(occupied_fields, ctx=ctx)
        vacant_fields = [f for f in ledger.field_slots if not f.is_occupied and f.center != (0, 0)]
        # 前排空位按从左到右（center.x 升序）排列，确保主 C 优先落位前排最左 1 号位
        vacant_front = sorted((f for f in vacant_fields if f.row == "前排"), key=lambda f: f.center[0])
        vacant_back = sorted((f for f in vacant_fields if f.row == "后排"), key=lambda f: f.center[0])
        occupied_front = [f for f in occupied_fields if f.row == "前排"]
        front_has_vacancy = len(vacant_front) > 0

        bid_state: Dict[str, Any] = {"pending_special_item": None, "underpop_deploy_waiting": False}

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
            # 未满人口时严禁先卖场上角色
            if ledger.current_pop < ledger.max_capacity:
                return None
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
            missing_field_roles = tuple(
                engine.get_missing_lineup_role_types(occupied_fields)
                if hasattr(engine, "get_missing_lineup_role_types")
                else ()
            )
            raw_deploy_candidates = list(deployable_bench) + list(fallback_unknown_bench)
            if leftmost_bench_slot_obj is not None:
                filtered_deploy_candidates = [
                    b for b in raw_deploy_candidates if b is not leftmost_bench_slot_obj
                ]
                all_deploy_candidates = (
                    filtered_deploy_candidates
                    if (occupied_fields or filtered_deploy_candidates)
                    else raw_deploy_candidates
                )
            else:
                all_deploy_candidates = raw_deploy_candidates
            if all_deploy_candidates:
                def _deploy_prio(b: BenchSlotState) -> Tuple[int, int, int, int, float]:
                    is_known = 1 if engine.is_known_character(b.role_name) else 0
                    if not is_known:
                        return (0, 0, 0, 0, 0.0)
                    rtypes = (
                        engine.get_character_role_types(b.role_name)
                        if hasattr(engine, "get_character_role_types")
                        else ()
                    )
                    fills_gap = 1 if (missing_field_roles and any(t in missing_field_roles for t in rtypes)) else 0
                    tier_rank, bond_rank, role_score = _front_standing_priority_key(b.role_name)
                    if front_has_vacancy:
                        # 前排有空位：严格按站位全序（主 C > 纯前排 > 灵活前后排 > 纯后排）
                        pos_p = tier_rank
                    else:
                        # 前排已满：优先补后排专用角色填后排，避免把纯前排塞进后排
                        pt = _eff_pos_type(b.role_name)
                        pos_p = 2 if pt == "后排" else (1 if pt == "前后排" else 0)
                    return (1, fills_gap, pos_p, bond_rank, role_score)

                any_fit_candidate = False
                for candidate_bench in sorted(all_deploy_candidates, key=_deploy_prio, reverse=True):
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
                    any_fit_candidate = True
                    prefer_front = (
                        _eff_is_front(candidate_bench.role_name, front_row_has_vacancy=front_has_vacancy)
                        if engine.is_known_character(candidate_bench.role_name)
                        else (len(occupied_front) == 0 or front_has_vacancy)
                    )
                    target_center: Optional[Tuple[int, int]] = None
                    target_row = "前排"
                    if vacant_fields:
                        if (len(occupied_front) == 0 and vacant_front) or (prefer_front and vacant_front):
                            cand_rts = (
                                set(engine.get_character_role_types(candidate_bench.role_name))
                                if hasattr(engine, "get_character_role_types") and engine.is_known_character(candidate_bench.role_name)
                                else set()
                            )
                            is_cand_carry = _is_primary_carry(candidate_bench.role_name) or ("主c" in cand_rts and "辅助" not in cand_rts)
                            # 主 C 优先放前排最左 1 号位；非主 C 在前排仍有 >=2 空位且前排暂无主 C 时优先让出最左 1 号位
                            if is_cand_carry:
                                target_field = vacant_front[0]
                            elif len(vacant_front) >= 2 and not any(_is_primary_carry(f.role_name) for f in occupied_front):
                                target_field = vacant_front[1]
                            else:
                                target_field = vacant_front[0]
                        elif not prefer_front and vacant_back:
                            target_field = vacant_back[0]
                        else:
                            target_field = vacant_fields[0]
                        target_center = target_field.center
                        target_row = target_field.row
                    else:
                        # YOLO 未检出空位框但人口明确未满时，推算棋盘几何空位落点确保强制上满人口
                        synth = _synthesize_vacant_field_pos(
                            occupied_fields,
                            ctx,
                            prefer_front=(len(occupied_front) == 0 or prefer_front),
                            cluster_tol=float(cfg.placement.cluster_tolerance),
                        )
                        if synth is not None:
                            target_center, target_row = synth

                    if target_center and engine._drag_allowed(
                        "unit_deployment",
                        candidate_bench.role_name,
                        candidate_bench.center,
                        target_center,
                        max_attempts=3,
                        cooldown_s=3.0,
                    ):
                        return ActionBid(
                            tier=1.2,
                            action_type="unit_deployment",
                            payload={
                                "tier": 3,
                                "from_pos": candidate_bench.center,
                                "to_pos": target_center,
                                "role_name": candidate_bench.role_name,
                                "reason": f"优先上满人口({ledger.current_pop}/{ledger.max_capacity})，部署【{candidate_bench.role_name}】至{target_row}",
                            },
                        )
                if any_fit_candidate and not vacant_fields:
                    bid_state["underpop_deploy_waiting"] = False

            cur_gold = int(getattr(ledger, "current_gold", 0) or 0)
            now_mono = time.monotonic()
            shop_open_cd = (now_mono - float(getattr(ledger, "last_shop_open_ts", 0.0) or 0.0)) < 2.2
            post_combat_same_stage = (
                bool(live_stage)
                and getattr(ledger, "last_combat_started_stage", "") == live_stage
                and (now_mono - float(getattr(ledger, "last_combat_started_ts", 0.0) or 0.0)) < 8.0
            )
            already_visited_shop = (
                ledger.has_visited_shop_in_stage(live_stage)
                if hasattr(ledger, "has_visited_shop_in_stage")
                else bool(getattr(ledger, "round_shop_opened", False))
            )
            can_open_for_underpop = (
                not disable_shop_open
                and not shop_open_cd
                and not post_combat_same_stage
                and not all_deploy_candidates
                and (
                    not already_visited_shop
                    or (cur_gold >= 1 and int(getattr(ledger, "underpop_shop_reopens", 0) or 0) < 2)
                )
            )
            if can_open_for_underpop:
                gold_btn = next((d for d in getattr(ctx, "detections", []) if d.get("class_name") == "num_gold"), None)
                if gold_btn:
                    is_reopen = bool(already_visited_shop)
                    return ActionBid(
                        tier=1.2,
                        action_type="shop_open",
                        payload={
                            "tier": 3,
                            "target": gold_btn,
                            "center": gold_btn.get("center", (0, 0)),
                            "box": gold_btn.get("box", [0, 0, 0, 0]),
                            "is_underpop_reopen": is_reopen,
                            "reason": f"场上未满人口({ledger.current_pop}/{ledger.max_capacity})且备战席无可上阵非重名角色，点击金币展开商店补人",
                        },
                    )
            return None

        def _eval_t40(_c: Any) -> Optional[ActionBid]:
            if not (ledger.current_pop >= ledger.max_capacity or not vacant_fields) or "unit_replacement" in disabled_actions:
                return None
            bench_valuable = [
                b for b in deployable_bench
                if b is not leftmost_bench_slot_obj
                and _is_valuable(b.role_name, include_on_field=False)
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

            def _breaks_sole_role_coverage(victim_slot: FieldSlotState, incoming_role: str) -> bool:
                """防止替换掉场上唯一的主c / 辅助 / 生存角色（除非换上的角色也具备该职责）。"""
                if not hasattr(engine, "get_character_role_types"):
                    return False
                req_types = tuple(getattr(cfg.bench, "required_lineup_role_types", ("主c", "辅助", "生存")) or ())
                v_types = set(engine.get_character_role_types(victim_slot.role_name))
                if not v_types:
                    return False
                in_types = set(engine.get_character_role_types(incoming_role))
                other_types: Set[str] = set()
                for of in occupied_fields:
                    if of is victim_slot:
                        continue
                    other_types.update(engine.get_character_role_types(of.role_name))
                for rt in req_types:
                    if rt in v_types and rt not in other_types and rt not in in_types:
                        return True
                return False

            def _replace_prio(f: FieldSlotState) -> Tuple[int, int, int, float]:
                unsafe_front = 1 if (len(occupied_front) <= 1 and f.row == "前排" and not prefer_front) else 0
                sole_role_guard = 1 if _breaks_sole_role_coverage(f, best_bench.role_name) else 0
                row_mismatch = 0 if f.row == target_row else 1
                return (sole_role_guard, unsafe_front, row_mismatch, _eff_role_score(f.role_name))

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
            def _can_stand_front(role_name: str) -> bool:
                """角色是否可站前排：纯前排恒可、纯后排恒不可、唯一主 C 恒可、灵活位按攻略先验/空位。"""
                pos_type = _eff_pos_type(role_name)
                if pos_type == "前排":
                    return True
                if pos_type == "后排":
                    return False
                if _is_primary_carry(role_name):
                    return True
                return _eff_is_front(role_name, front_row_has_vacancy=True)

            back_front_candidates = [f for f in known_occupied_back if _can_stand_front(f.role_name)]
            misplaced_in_front = [
                f for f in known_occupied_front
                if _eff_pos_type(f.role_name) == "后排"
            ]

            def _front_key(f: FieldSlotState) -> Tuple[int, int, float]:
                return _front_standing_priority_key(f.role_name)

            if back_front_candidates:
                best_back = max(back_front_candidates, key=_front_key)
                score_b = _eff_role_score(best_back.role_name)
                key_b = _front_standing_priority_key(best_back.role_name)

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
                    # 纯后排角色误站前排：任何可站前排的候选（Tier>=1）都严格优先，无条件对调让位
                    victim = min(misplaced_in_front, key=_front_key)
                    if _front_key_strictly_above(key_b, _front_key(victim)) and engine._drag_allowed(
                        "unit_row_swap", best_back.role_name, best_back.center, victim.center
                    ):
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
                    worst_front = min(known_occupied_front, key=_front_key)
                    key_f = _front_standing_priority_key(worst_front.role_name)
                    score_f = _eff_role_score(worst_front.role_name)
                    # 严格全序零振荡：仅当 best_back 严格优于 worst_front（tier -> 主羁绊 -> 权重，带 1e-4 容差）才换位
                    if _front_key_strictly_above(key_b, key_f):
                        if engine._drag_allowed("unit_row_swap", best_back.role_name, best_back.center, worst_front.center):
                            reason = (
                                f"前排让路对调：低优角色【{worst_front.role_name}】(Tier:{key_f[0]}, 得分:{score_f:.1f})"
                                f"给高优角色【{best_back.role_name}】(Tier:{key_b[0]}, 得分:{score_b:.1f})让路"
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

            # 常驻主 C 优先前排 1 号位（最左槽位）规则：
            #   - 优先把前排核心主 C（或唯一纯主 C；若激活 priority_slot_1_carry 规则则兼容前排最高分单位）放在前排最左 1 号位；
            #   - 若左侧存在前排空位则直接左移，否则与最左 1 号位的非主 C 对调（零振荡：到位后立刻停止）。
            want_slot1_carry = bool(
                (amr is not None and getattr(amr, "priority_slot_1_carry", False))
                or combat_ov.get("priority_slot_1_carry", False)
            )
            if known_occupied_front:
                front_primary_carries = [f for f in known_occupied_front if _is_primary_carry(f.role_name)]
                front_slot1_target: Optional[FieldSlotState] = None
                if front_primary_carries:
                    front_slot1_target = max(front_primary_carries, key=lambda f: _eff_role_score(f.role_name))
                else:
                    pure_front_carries = []
                    for f in known_occupied_front:
                        f_rts = (
                            set(engine.get_character_role_types(f.role_name))
                            if hasattr(engine, "get_character_role_types")
                            else set()
                        )
                        if "主c" in f_rts and "辅助" not in f_rts:
                            pure_front_carries.append(f)
                    if pure_front_carries:
                        front_slot1_target = max(pure_front_carries, key=lambda f: _eff_role_score(f.role_name))
                    elif want_slot1_carry and len(known_occupied_front) >= 2:
                        front_slot1_target = max(known_occupied_front, key=lambda f: _eff_role_score(f.role_name))

                if front_slot1_target is not None:
                    # 1) 若主 C 左侧有前排空位，直接左移至最左空位（1 号位）
                    left_vacants = [vf for vf in vacant_front if vf.center[0] < front_slot1_target.center[0] - 25]
                    if left_vacants:
                        leftmost_vac = min(left_vacants, key=lambda f: f.center[0])
                        if engine._drag_allowed(
                            "unit_row_adjust", front_slot1_target.role_name, front_slot1_target.center, leftmost_vac.center
                        ):
                            return ActionBid(
                                tier=4.2,
                                action_type="unit_row_adjust",
                                payload={
                                    "tier": 4,
                                    "from_pos": front_slot1_target.center,
                                    "to_pos": leftmost_vac.center,
                                    "role_name": front_slot1_target.role_name,
                                    "reason": f"主C前排1号位站位：将主C【{front_slot1_target.role_name}】移至最左前排空位",
                                },
                            )
                    # 2) 若最左前排 1 号位被其他角色占据，将其与前排主 C 对调
                    if len(known_occupied_front) >= 2:
                        slot_1 = min(known_occupied_front, key=lambda f: f.center[0])
                        slot1_is_same_priority = _is_primary_carry(slot_1.role_name)
                        score_better = (
                            True
                            if (front_primary_carries and not slot1_is_same_priority)
                            else (_eff_role_score(front_slot1_target.role_name) > _eff_role_score(slot_1.role_name) + 1e-4)
                        )
                        if (
                            front_slot1_target is not slot_1
                            and not slot1_is_same_priority
                            and score_better
                            and engine._drag_allowed(
                                "unit_row_swap", front_slot1_target.role_name, front_slot1_target.center, slot_1.center
                            )
                        ):
                            return ActionBid(
                                tier=4.2,
                                action_type="unit_row_swap",
                                payload={
                                    "tier": 4,
                                    "from_pos": front_slot1_target.center,
                                    "to_pos": slot_1.center,
                                    "role_name": front_slot1_target.role_name,
                                    "target_role": slot_1.role_name,
                                    "reason": f"主C前排1号位优先：将前排主C【{front_slot1_target.role_name}】换至最左1号位",
                                },
                            )
            return None

        def _eval_t50(_c: Any) -> Optional[ActionBid]:
            if not (ledger.current_pop >= ledger.max_capacity or not vacant_fields) or "role_replacement_sell" in disabled_actions:
                return None

            # 识别场上已 2★（或已 3★）且不再追 3★ 的角色，其备战席多余复制卡直接视为冗余可售（防止 2★ 后继续占满备战席）
            f_max_star: Dict[str, int] = {}
            two_star_cnts: Dict[str, int] = {}
            three_star_stds: Set[str] = set()
            for f_u in occupied_fields:
                f_std = engine.resolve_role_name(f_u.role_name) or f_u.role_name
                st_f = int(getattr(f_u, "star", 1) or 1)
                if st_f > f_max_star.get(f_std, 0):
                    f_max_star[f_std] = st_f
                if st_f == 2:
                    two_star_cnts[f_std] = two_star_cnts.get(f_std, 0) + 1
                elif st_f >= 3:
                    three_star_stds.add(f_std)
            for b_u in occupied_bench:
                b_std = engine.resolve_role_name(b_u.role_name) or b_u.role_name
                st_b = int(getattr(b_u, "star", 1) or 1)
                if st_b == 2:
                    two_star_cnts[b_std] = two_star_cnts.get(b_std, 0) + 1
                elif st_b >= 3:
                    three_star_stds.add(b_std)

            def _is_surplus_2star_bench(b_slot: BenchSlotState) -> bool:
                if not b_slot.role_name or not engine.is_known_character(b_slot.role_name):
                    return False
                b_std = engine.resolve_role_name(b_slot.role_name) or b_slot.role_name
                if b_std in three_star_stds:
                    return True
                if f_max_star.get(b_std, 0) < 2:
                    return False
                b_rts = (
                    tuple(engine.get_character_role_types(b_slot.role_name))
                    if hasattr(engine, "get_character_role_types")
                    else ()
                )
                is_wl = bool(
                    b_slot.role_name in getattr(engine, "client_override_characters", ())
                    or b_std in getattr(engine, "client_override_characters", ())
                    or (hasattr(engine, "_is_role_preferred_override") and engine._is_role_preferred_override(b_slot.role_name, b_std))
                )
                return not should_chase_three_star(
                    engine,
                    b_std,
                    role_types=b_rts,
                    is_locked_carry=_is_primary_carry(b_slot.role_name),
                    is_wishlist=is_wl,
                    two_star_count=two_star_cnts.get(b_std, 0),
                )

            def _bench_weight(b_slot: BenchSlotState) -> Tuple[float, float]:
                st_b = max(1, int(getattr(b_slot, "star", 1) or 1))
                sc = _eff_role_score(b_slot.role_name) * st_b if engine.is_known_character(b_slot.role_name) else float(cfg.bench.eviction_unknown_role_score)
                return (round(sc, 3), -float(extract_slot_center(b_slot)[0]))

            now_ts_t50 = time.time()

            def _is_fresh_buy_protected(b_slot: BenchSlotState) -> bool:
                raw_rn = str(getattr(b_slot, "role_name", "") or "").strip()
                if raw_rn == "新购角色":
                    return True
                opt_until = float(getattr(b_slot, "optimistic_buy_until", 0.0) or 0.0)
                return opt_until > now_ts_t50

            surplus_2star_bench = sorted(
                (
                    b for b in occupied_bench
                    if b is not leftmost_bench_slot_obj
                    and not _is_fresh_buy_protected(b)
                    and not is_special_protected_unit(b, b.role_name)
                    and not _is_ov_protected(b.role_name)
                    and _is_surplus_2star_bench(b)
                ),
                key=_bench_weight,
            )
            filler_bench = sorted(
                (
                    b for b in occupied_bench
                    if b is not leftmost_bench_slot_obj
                    and not _is_fresh_buy_protected(b)
                    and not _is_valuable(b.role_name)
                    and not is_special_protected_unit(b, b.role_name)
                    and not _is_ov_protected(b.role_name)
                ),
                key=_bench_weight,
            )
            bench_full_now = engine.is_bench_full(ledger)
            cur_gold = int(getattr(ledger, "current_gold", 0) or 0)
            auto_clean_unrelated = bool(getattr(cfg.bench, "auto_clean_unrelated_bench", True))

            sell_candidates: List[Tuple[BenchSlotState, str]] = []
            # 1) 已 2★ 且放弃追 3★ 的多余备战席复制卡：随时可卖（清理备战席并回收金币）
            for sb in surplus_2star_bench:
                sell_candidates.append((sb, f"场上【{sb.role_name}】已达2★放弃追3★，出售多余备战卡回收经济"))
            # 2) 无关低权重杂牌：开启每回合整备自助清理时直接出售已知无关角色（无需等到满席/凑整十利息）；
            #    未开启时维持原有「备战席满或可凑整十利息」门槛。未识别掉落保留给 Tier 5.8 点击开启。
            if filler_bench:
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
                for fb in filler_bench:
                    if bench_full_now:
                        sell_candidates.append((fb, f"满人口清理备战席权重最低无关角色【{fb.role_name}】"))
                    elif can_hit_interest:
                        sell_candidates.append((fb, f"卖权重最低杂牌【{fb.role_name}】凑整十利息档位(当前金币={cur_gold})"))
                    elif auto_clean_unrelated and engine.is_known_character(fb.role_name):
                        sell_candidates.append((fb, f"整备阶段自动清理备战席无关角色【{fb.role_name}】"))
            # 3) 备战席已满且全都是“有用角色”：绝不僵持拒卖，直接按统一最低权重出售最弱的一张腾位！
            if bench_full_now and not sell_candidates:
                evict_fb = engine.get_eviction_candidate(ledger, sell_pos=sell_pos)
                if evict_fb is not None:
                    ev_name = engine._extract_unit_raw_name(evict_fb)
                    sell_candidates.append((evict_fb, f"备战席满且均为有用角色，出售权重最低角色【{ev_name}】腾位"))

            for fb, sell_reason in sell_candidates:
                fb_center = extract_slot_center(fb)
                fb_name = engine._extract_unit_raw_name(fb) or getattr(fb, "role_name", "")
                sell_guard_t50 = getattr(ledger, "is_sell_blocked", None)
                if callable(sell_guard_t50):
                    try:
                        if bool(sell_guard_t50(fb_name, fb_center)):
                            continue
                    except Exception:
                        pass
                if engine._drag_allowed("role_replacement_sell", fb_name, fb_center, sell_pos):
                    return ActionBid(
                        tier=5,
                        action_type="role_replacement_sell",
                        payload={
                            "from_pos": fb_center,
                            "to_pos": sell_pos,
                            "role_name": fb_name,
                            "reason": sell_reason,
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
                round_num=getattr(ledger, "round_num", None),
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
            pop_shortage = max(0, int(ledger.max_capacity) - int(ledger.current_pop))
            # 开局保底：先检查场上已有角色，开局阶段场上已满 >= 3 人且不缺人口时，一般不展开商店花钱
            if is_opening_save_gold_active(
                existing_field_count=existing_field_cnt,
                effective_gold=cur_gold,
                cur_round=cur_round,
                max_pop=int(ledger.max_capacity),
                stage=live_stage,
                shortage=pop_shortage,
            ):
                return None
            now_mono = time.monotonic()
            shop_open_cd = (now_mono - float(getattr(ledger, "last_shop_open_ts", 0.0) or 0.0)) < 2.2
            post_combat_same_stage = (
                bool(live_stage)
                and getattr(ledger, "last_combat_started_stage", "") == live_stage
                and (now_mono - float(getattr(ledger, "last_combat_started_ts", 0.0) or 0.0)) < 8.0
            )
            already_visited_shop = (
                ledger.has_visited_shop_in_stage(live_stage)
                if hasattr(ledger, "has_visited_shop_in_stage")
                else bool(getattr(ledger, "round_shop_opened", False))
            )
            if (
                not disable_shop_open
                and not shop_open_cd
                and not post_combat_same_stage
                and not already_visited_shop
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

        def _eval_t59(_c: Any) -> Optional[ActionBid]:
            # 主动打开列车商店：羁绊已激活 + 左上角开拓力徽章可点 + 读数够最低定价 + 防抖冷却
            # 优先级放在拾取晶矿/基础布阵/卖卡腾位/开店与商店动作之后、出战与保底前排之前，
            # 保证每回合整备期必然主动点开一次，且不耽误拾晶矿与防满备战席。
            if "open_train_shop" in disabled_actions:
                return None
            if ctx is None:
                return None
            try:
                from core.state_machine.nodes.modals.train_shop import (
                    should_proactively_open_train_shop,
                )
            except Exception:
                return None
            try:
                should_open, target, open_reason = should_proactively_open_train_shop(
                    ctx, ledger, engine
                )
            except Exception:
                return None
            if not should_open or not isinstance(target, dict):
                return None
            center = extract_slot_center(target)
            if not center or center == (0, 0):
                return None
            if not engine._click_allowed(center, whitelist=True, cooldown_s=2.0):
                return None
            return ActionBid(
                tier=5.9,
                action_type="open_train_shop",
                payload={
                    "target": target,
                    "center": center,
                    "box": target.get("box", [0, 0, 0, 0]),
                    "reason": open_reason,
                },
            )

        def _eval_t65(_c: Any) -> Optional[ActionBid]:
            known_occupied_fields = [
                f for f in occupied_fields
                if engine.is_known_character(f.role_name) and not engine.is_placeholder_unit(f)
            ]
            if len(occupied_front) == 0 and known_occupied_fields and vacant_front:
                # 与 _eval_t42 共用同一严格站位全序（主 C > 纯前排 > 灵活前后排 > 纯后排）
                for chosen_to_front in sorted(
                    known_occupied_fields, key=_front_standing_priority_key, reverse=True
                ):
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
        # 看门狗键名对齐：unit_row_adjust / unit_row_swap 两个动作键各自注册，
        # 共享同一次评估结果（memo），避免重复执行 _eval_t42 造成拖拽冷却计数被双计
        _t42_memo: Dict[int, Optional[ActionBid]] = {}

        def _eval_t42_memo(_c: Any) -> Optional[ActionBid]:
            key = id(_c)
            if key not in _t42_memo:
                _t42_memo[key] = _eval_t42(_c)
            return _t42_memo[key]

        scheduler.register_tier("bench_cleanup_sell", 0.5, _eval_t05)
        scheduler.register_tier("mineral_pickup", 1.0, _eval_t10)
        scheduler.register_tier("unit_deployment", 1.2, _eval_t30)
        scheduler.register_tier("field_low_score_sell", 1.5, _eval_t15)
        scheduler.register_tier("unit_replacement", 4.0, _eval_t40)
        scheduler.register_tier("unit_row_adjust", 4.2, _eval_t42_memo)
        scheduler.register_tier("unit_row_swap", 4.2, _eval_t42_memo)
        scheduler.register_tier("role_replacement_sell", 5.0, _eval_t50)
        scheduler.register_tier("equip_item", 5.2, _eval_t52)
        scheduler.register_tier("reforge_tool_use", 5.25, _eval_t525)
        scheduler.register_tier("shop_open", 5.5, _eval_t55)
        scheduler.register_tier("bench_special_click", 5.8, _eval_t58)
        scheduler.register_tier("open_train_shop", 5.9, _eval_t59)
        scheduler.register_tier("front_row_fallback", 6.5, _eval_t65)
        scheduler.register_tier("pending_special_wait", 6.8, _eval_t68)
        scheduler.register_tier("combat_ready", 7.0, _eval_t70)

        # 读取动作级熔断抑制集合：跳过高优空转动作，顺延执行下一顺位合法动作
        suppressed_actions: Optional[Set[str]] = None
        ctx_extra = getattr(ctx, "extra_info", None)
        if isinstance(ctx_extra, dict):
            raw_suppressed = ctx_extra.get("suppressed_actions")
            if isinstance(raw_suppressed, (set, frozenset, list, tuple)):
                suppressed_actions = {
                    str(action).strip() for action in raw_suppressed if str(action).strip()
                }
        result = scheduler.evaluate_to_dict(
            ctx,
            suppressed_actions=suppressed_actions or None,
            default_bid={"tier": 7, "action_type": "combat_idle", "reason": "整备就绪，等待对局流转", "message": "整备就绪，等待对局流转"},
        )
        skipped = list(getattr(scheduler, "last_suppressed_skips", []) or [])
        if skipped:
            logger.info(
                "动作熔断跳过，顺延执行下一顺位：已跳过 %s，改选 %s",
                skipped,
                result.get("action_type"),
            )
        return result


__all__ = ["CombatBidRules"]
