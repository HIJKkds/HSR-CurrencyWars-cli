# -*- coding: utf-8 -*-
"""
core/decision/mechanics/ledger_sync.py - Perception-to-ledger synchronization engine.

Handles shop-occlusion shielding, UUID instance inheritance across frames,
placeholder recovery, Bayesian star arbitration, deploy-bounce detection,
and right-zone bag item synchronization under the ledger RLock.
"""
from __future__ import annotations

import math
import time
from typing import Any, List, Optional, Set

from core.decision.mechanics.ledger_models import (
    BenchSlotState,
    FieldSlotState,
    ItemSlotState,
    StarLevel,
    count_effective_population,
    extract_name_and_center,
    is_special_role,
    new_instance_id,
)
from core.decision.mechanics.traits import TraitRegistry, get_trait_registry
from core.settings import GLOBAL_SETTINGS


def _canonical_role_name(ledger: Any, name: Any) -> str:
    """统一角色标准名：拼音码/别名与中文名归并为同一实体，避免同一张卡被当成两张。"""
    raw = str(name or "").strip()
    if not raw:
        return raw
    pe = getattr(ledger, "policy_engine", None)
    if pe is None:
        return raw
    try:
        is_known = getattr(pe, "is_known_character", None)
        if callable(is_known) and not bool(is_known(raw)):
            return raw
        resolver = getattr(pe, "resolve_role_name", None)
        if callable(resolver):
            resolved = str(resolver(raw) or "").strip()
            if resolved:
                return resolved
    except Exception:
        pass
    return raw


def _attach_item_to_owner(owner: Any, item_det: Any, max_items: int) -> None:
    """把归属于某角色槽位的 slot_item 记入该角色 equipped_items（去重 + 槽位上限）。"""
    name, _center = extract_name_and_center(item_det)
    if not name:
        return
    items = getattr(owner, "equipped_items", None)
    if items is None:
        return
    if name in items:
        return
    if len(items) >= max(1, int(max_items)):
        return
    try:
        items.append(name)
    except Exception:
        pass


class LedgerPerceptionSyncer:
    """Thread-safe synchronizer translating PerceptionContext detections into BoardLedger state."""

    def __init__(self, trait_registry: Optional[TraitRegistry] = None) -> None:
        self._trait_registry = trait_registry

    def sync_from_perception(
        self,
        ledger: Any,
        ctx: Any,
        placement_mgr: Optional[Any] = None,
        trait_registry: Optional[TraitRegistry] = None,
    ) -> None:
        if not ctx or not hasattr(ctx, "detections"):
            return

        reg = trait_registry or self._trait_registry or get_trait_registry()
        lock = getattr(ledger, "_lock", None)
        if lock is not None:
            with lock:
                self._sync_locked(ledger, ctx, placement_mgr, reg)
        else:
            self._sync_locked(ledger, ctx, placement_mgr, reg)

    def _sync_locked(
        self,
        ledger: Any,
        ctx: Any,
        placement_mgr: Optional[Any],
        reg: TraitRegistry,
    ) -> None:
        res = getattr(ctx, "resolution", (1920, 1080))
        screen_w = int(res[0]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[0] > 0 else 1920
        screen_h = int(res[1]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[1] > 0 else 1080

        if getattr(ctx, "gold", None) is not None:
            ledger.current_gold = int(ctx.gold)

        shop_open_now = (
            sum(1 for d in ctx.detections if d.get("class_name") == "slot_shop")
            >= GLOBAL_SETTINGS.shop.shop_open_min_cards
        )
        if shop_open_now:
            ledger._combat_dispatched_in_round = False

        if placement_mgr is None:
            from core.decision.placement_engine import PlacementManager
            pm_cls = PlacementManager
        else:
            pm_cls = placement_mgr

        pm_result = pm_cls.classify_field_slots(
            ctx,
            screen_w=screen_w,
            screen_h=screen_h,
            policy_engine=getattr(ledger, "policy_engine", None),
        )
        pm_slots = pm_result.get("all_slots", [])

        prev_all_fields = list(ledger.field_slots)
        prev_all_benches = list(ledger.bench_slots)
        used_instance_ids: Set[str] = set()

        # 1. Field slot sync (shop occlusion protection + UUID tracking)
        has_known_field = any(
            f.is_occupied and f.role_name and not f.is_placeholder for f in ledger.field_slots
        )
        can_update_field = bool(pm_slots) and (
            not shop_open_now or len(ledger.field_slots) == 0 or not has_known_field
        )
        if can_update_field:
            cluster_tol = float(GLOBAL_SETTINGS.placement.cluster_tolerance)
            prev_known_fields = [
                f for f in prev_all_fields
                if f.is_occupied and f.role_name and not f.is_placeholder and f.center != (0, 0)
            ]
            ledger.field_slots.clear()
            ordered_slots = sorted(
                pm_slots,
                key=lambda s: (
                    int(s.get("center", (0, 0))[1]),
                    int(s.get("center", (0, 0))[0]),
                ),
            )
            recognized_names = {
                str(s.get("role_name", "")).strip()
                for s in ordered_slots
                if s.get("is_occupied") and not s.get("is_placeholder") and s.get("role_name")
            }
            for idx, p_slot in enumerate(ordered_slots):
                c_pt = tuple(p_slot.get("center", (0, 0)))
                r_name = _canonical_role_name(ledger, p_slot.get("role_name", ""))
                is_occ = bool(p_slot.get("is_occupied", False))
                is_ph = bool(p_slot.get("is_placeholder", False))
                matched_prev = None
                if c_pt != (0, 0):
                    same_role_cands = [
                        pf for pf in prev_all_fields
                        if pf.is_occupied and pf.role_name == r_name
                        and (not pf.instance_id or pf.instance_id not in used_instance_ids)
                        and math.hypot(c_pt[0] - pf.center[0], c_pt[1] - pf.center[1]) <= cluster_tol
                    ]
                    if same_role_cands:
                        matched_prev = min(
                            same_role_cands,
                            key=lambda pf: math.hypot(c_pt[0] - pf.center[0], c_pt[1] - pf.center[1]),
                        )

                if is_occ and is_ph and c_pt != (0, 0) and prev_known_fields:
                    prev_match = next(
                        (
                            pf for pf in prev_known_fields
                            if (not pf.instance_id or pf.instance_id not in used_instance_ids)
                            and math.hypot(c_pt[0] - pf.center[0], c_pt[1] - pf.center[1]) <= cluster_tol
                            and pf.role_name not in recognized_names
                        ),
                        None,
                    )
                    if prev_match is not None:
                        r_name = prev_match.role_name
                        is_ph = False
                        recognized_names.add(r_name)
                        matched_prev = prev_match

                inst_id = ""
                if is_occ and r_name:
                    if matched_prev is not None and getattr(matched_prev, "instance_id", ""):
                        inst_id = matched_prev.instance_id
                        used_instance_ids.add(inst_id)
                    else:
                        inst_id = new_instance_id(r_name)

                is_spec = bool(is_occ and (is_special_role(r_name, reg) or p_slot.get("is_special_entity", False)))
                if is_spec:
                    cur_star = int(StarLevel.NON_STAR)
                else:
                    cur_star = int(p_slot.get("star") or p_slot.get("star_level") or (getattr(matched_prev, "star", 1) if matched_prev else 1) or 1)
                    if is_occ and p_slot.get("star_probs"):
                        arb_key = inst_id or f"field_{idx}_{r_name}"
                        cur_star = ledger.arbiter.arbitrate(
                            arb_key,
                            cur_star,
                            p_slot.get("star_probs", {cur_star: 1.0}),
                            p_slot.get("ocr_match", {cur_star: 1.0}),
                        )

                # Direct overwrite on unoccluded frames; freeze/preserve fallback only during shop occlusion
                if not shop_open_now:
                    eq_items = list(p_slot.get("equipped_items") or [])
                    vis_synced = True
                else:
                    eq_items = list(
                        p_slot.get("equipped_items")
                        or (getattr(matched_prev, "equipped_items", []) if matched_prev else [])
                    )
                    vis_synced = False

                ledger.field_slots.append(FieldSlotState(
                    slot_id=idx,
                    box=p_slot.get("box", [0, 0, 0, 0]),
                    center=c_pt,
                    row=p_slot.get("row", "前排"),
                    role_name=r_name,
                    star=cur_star,
                    is_occupied=is_occ,
                    is_placeholder=is_ph,
                    equipped_items=eq_items,
                    instance_id=inst_id,
                    is_special_entity=is_spec,
                    special_tier=ledger.aha_tier if is_spec else 1,
                    visual_items_synced=vis_synced,
                ))

        # 2. Population & capacity sync
        extra_info = getattr(ctx, "extra_info", None)
        ocr_cur_pop = getattr(ctx, "current_pop", None)
        ocr_max_pop = getattr(ctx, "max_pop", None)
        if isinstance(extra_info, dict):
            if ocr_cur_pop is None and extra_info.get("current_pop") is not None:
                ocr_cur_pop = extra_info.get("current_pop")
            if ocr_max_pop is None and extra_info.get("max_pop") is not None:
                ocr_max_pop = extra_info.get("max_pop")

        if ocr_max_pop is not None and 1 <= int(ocr_max_pop) <= 12:
            ledger.max_capacity = int(ocr_max_pop)
            ledger._max_capacity_observed = True
        else:
            # Recover previously observed match max_pop if current frame missed num_pop OCR
            try:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE

                ms_max_pop = getattr(GLOBAL_MATCH_STATE, "max_pop", None)
                if ms_max_pop is not None and 1 <= int(ms_max_pop) <= 12:
                    if not getattr(ledger, "_max_capacity_observed", False) or int(ms_max_pop) > int(ledger.max_capacity):
                        ledger.max_capacity = int(ms_max_pop)
                        ledger._max_capacity_observed = True
            except Exception:
                pass

        visual_pop = (
            count_effective_population(
                ledger.field_slots,
                trait_registry=reg,
                unit_pop_costs=getattr(ledger, "rule_unit_pop_costs", None),
            )
            if can_update_field
            else None
        )
        if ocr_cur_pop is not None and 0 <= int(ocr_cur_pop) <= ledger.max_capacity:
            ledger.current_pop = int(ocr_cur_pop)
        elif visual_pop is not None:
            ledger.current_pop = visual_pop

        # 3. Bench slot sync (X-sorted, geometric slot_item match, UUID/star inheritance, shop occlusion freeze)
        if hasattr(pm_cls, "classify_bench_slots"):
            bench_dets = pm_cls.classify_bench_slots(
                ctx,
                screen_w=screen_w,
                screen_h=screen_h,
                policy_engine=getattr(ledger, "policy_engine", None),
                field_slots=pm_slots,
            )
        else:
            from core.decision.placement_engine import PlacementManager

            bench_dets = PlacementManager.classify_bench_slots(
                ctx,
                screen_w=screen_w,
                screen_h=screen_h,
                policy_engine=getattr(ledger, "policy_engine", None),
                field_slots=pm_slots,
            )
        bench_limit = min(
            int(GLOBAL_SETTINGS.bench.capacity_limit),
            int(GLOBAL_SETTINGS.bench.max_capacity),
        )
        if bench_dets:
            ledger._bench_miss_frames = 0
            if len(bench_dets) == 8:
                ledger.max_bench_capacity = 8
            elif len(bench_dets) >= 9:
                ledger.max_bench_capacity = 9
            bench_dets.sort(key=lambda d: d.get("center", (0, 0))[0])
            old_occupied = [b for b in prev_all_benches if b.is_occupied and b.role_name and b.role_name != "empty"]
            bench_tol = float(GLOBAL_SETTINGS.placement.cluster_tolerance)
            new_slots: List[BenchSlotState] = []
            for idx, bd in enumerate(bench_dets[:bench_limit]):
                name, center = extract_name_and_center(bd)
                is_occ = bool(bd.get("is_occupied", False)) or (
                    bool(name) and name != "empty" and not bd.get("is_empty", False)
                )
                if is_occ and not name:
                    name = "未知角色"
                elif not is_occ:
                    name = ""
                elif name:
                    name = _canonical_role_name(ledger, name)
                matched_prev_b = None
                if is_occ and name and center != (0, 0):
                    b_cands = [
                        pb for pb in prev_all_benches
                        if pb.is_occupied and pb.role_name == name
                        and (not pb.instance_id or pb.instance_id not in used_instance_ids)
                        and math.hypot(center[0] - pb.center[0], center[1] - pb.center[1]) <= bench_tol
                    ]
                    if b_cands:
                        matched_prev_b = min(
                            b_cands,
                            key=lambda pb: math.hypot(center[0] - pb.center[0], center[1] - pb.center[1]),
                        )

                b_inst_id = ""
                if is_occ and name:
                    if matched_prev_b is not None and getattr(matched_prev_b, "instance_id", ""):
                        b_inst_id = matched_prev_b.instance_id
                        used_instance_ids.add(b_inst_id)
                    else:
                        b_inst_id = new_instance_id(name)

                b_is_spec = bool(is_occ and (is_special_role(name, reg) or bd.get("is_special_entity", False)))
                if b_is_spec:
                    b_star = int(StarLevel.NON_STAR)
                else:
                    b_star = int(bd.get("star") or bd.get("star_level") or (getattr(matched_prev_b, "star", 1) if matched_prev_b else 1) or 1)
                    if is_occ and bd.get("star_probs"):
                        b_arb_key = b_inst_id or f"bench_{idx + 1}_{name}"
                        b_star = ledger.arbiter.arbitrate(
                            b_arb_key,
                            b_star,
                            bd.get("star_probs", {b_star: 1.0}),
                            bd.get("ocr_match", {b_star: 1.0}),
                        )

                if not shop_open_now:
                    b_items = list(bd.get("equipped_items") or [])
                    b_vis_synced = True
                else:
                    b_items = list(
                        bd.get("equipped_items")
                        or (getattr(matched_prev_b, "equipped_items", []) if matched_prev_b else [])
                    )
                    b_vis_synced = False
                new_slots.append(BenchSlotState(
                    slot_id=idx + 1,
                    box=bd.get("box", [0, 0, 0, 0]),
                    center=center,
                    role_name=name,
                    star=b_star,
                    is_occupied=bool(is_occ),
                    equipped_items=b_items,
                    instance_id=b_inst_id,
                    is_special_entity=b_is_spec,
                    special_tier=ledger.aha_tier if b_is_spec else 1,
                    visual_items_synced=b_vis_synced,
                    optimistic_buy_until=float(getattr(matched_prev_b, "optimistic_buy_until", 0.0) or 0.0) if matched_prev_b else 0.0,
                ))
            new_occ_count = sum(1 for s in new_slots if s.is_occupied and s.role_name and s.role_name != "empty")
            now_ts = time.time()
            if shop_open_now and now_ts < ledger._optimistic_buy_until and len(old_occupied) > new_occ_count:
                diff = len(old_occupied) - new_occ_count
                unmatched_old = [
                    ob for ob in old_occupied
                    if not ob.instance_id or ob.instance_id not in used_instance_ids
                ]
                unmatched_old.sort(
                    key=lambda ob: (
                        float(getattr(ob, "optimistic_buy_until", 0.0) or 0.0),
                        int(getattr(ob, "slot_id", 0) or 0),
                    ),
                    reverse=True,
                )
                for s in new_slots:
                    if diff <= 0:
                        break
                    if not s.is_occupied or not s.role_name or s.role_name == "empty":
                        picked_old = None
                        for u_idx, ob in enumerate(unmatched_old):
                            if getattr(ob, "slot_id", None) == s.slot_id:
                                picked_old = unmatched_old.pop(u_idx)
                                break
                        if picked_old is None and unmatched_old:
                            picked_old = unmatched_old.pop(0)
                        s.is_occupied = True
                        if picked_old is not None and picked_old.role_name:
                            s.role_name = picked_old.role_name
                            s.star = int(getattr(picked_old, "star", 1) or 1)
                            s.instance_id = picked_old.instance_id or new_instance_id(picked_old.role_name)
                            s.is_special_entity = bool(getattr(picked_old, "is_special_entity", False))
                            s.special_tier = int(getattr(picked_old, "special_tier", 1) or 1)
                            s.optimistic_buy_until = max(
                                float(getattr(picked_old, "optimistic_buy_until", 0.0) or 0.0),
                                float(ledger._optimistic_buy_until),
                            )
                        else:
                            s.role_name = "新购角色"
                            s.instance_id = new_instance_id("新购角色")
                            s.optimistic_buy_until = float(ledger._optimistic_buy_until)
                        diff -= 1

            ledger.bench_slots.clear()
            ledger.bench_slots.extend(new_slots)
        elif not shop_open_now:
            ledger._bench_miss_frames += 1
            if ledger._bench_miss_frames > 3 and ledger.bench_slots:
                ledger.bench_slots.clear()

        # Deploy bounce detection
        if not shop_open_now and can_update_field and bench_dets and ledger._last_deploy_attempt is not None:
            att_role = ledger._last_deploy_attempt[0]
            att_from = ledger._last_deploy_attempt[1]
            att_to = ledger._last_deploy_attempt[2]
            att_is_replace = bool(ledger._last_deploy_attempt[4]) if len(ledger._last_deploy_attempt) > 4 else True
            ledger._last_deploy_attempt = None
            tol = float(GLOBAL_SETTINGS.placement.cluster_tolerance)
            bounced_on_bench = any(
                b.is_occupied and b.role_name == att_role
                and math.hypot(b.center[0] - att_from[0], b.center[1] - att_from[1]) <= tol
                for b in ledger.bench_slots
            )
            landed_on_field = any(
                f.is_occupied and f.role_name == att_role
                and math.hypot(f.center[0] - att_to[0], f.center[1] - att_to[1]) <= tol
                for f in ledger.field_slots
            )
            if bounced_on_bench and not landed_on_field:
                if att_is_replace or any(f.is_occupied and f.is_placeholder for f in ledger.field_slots):
                    ledger.blocked_deploy_roles.add(att_role)
                # Only infer capacity cap from a bounce when max_capacity was never confirmed via OCR;
                # never crush a real OCR-confirmed max_capacity due to a transient drag failure.
                if (
                    not att_is_replace
                    and ocr_max_pop is None
                    and not getattr(ledger, "_max_capacity_observed", False)
                    and ledger.current_pop > 0
                ):
                    ledger.max_capacity = ledger.current_pop

        # 4. Right-zone equipment bag sync (x >= right_zone_x_ratio * screen_w)
        #    归属守卫（Bug 3）：slot_item 若几何归属于任意 slot_front / slot_bench 槽位，
        #    必须计入该角色的 equipped_items，绝不允许进入 unassigned_items（右侧背包闲置装备），
        #    否则程序会把角色身上已穿的装备当成闲置装备直接拖拽穿戴（必然失败并空耗回合）。
        from core.decision.placement_engine import resolve_item_owner_slot

        right_zone_x = int(screen_w * GLOBAL_SETTINGS.equipment.right_zone_x_ratio)
        max_items_per_hero = int(GLOBAL_SETTINGS.equipment.max_non_basic_per_hero)
        owner_slots = list(ledger.bench_slots) + list(ledger.field_slots)
        item_dets = []
        for d in ctx.detections:
            if not isinstance(d, dict) or d.get("class_name") != "slot_item":
                continue
            owner = resolve_item_owner_slot(d, owner_slots, screen_w=screen_w, screen_h=screen_h)
            if owner is not None:
                _attach_item_to_owner(owner, d, max_items_per_hero)
                continue
            if d.get("center", (0, 0))[0] < right_zone_x:
                continue
            item_dets.append(d)
        item_dets.sort(key=lambda d: (d.get("center", (0, 0))[1], d.get("center", (0, 0))[0]))
        ledger.item_slots.clear()
        ledger.unassigned_items.clear()
        for idx, idet in enumerate(item_dets):
            name, center = extract_name_and_center(idet)
            istate = ItemSlotState(
                slot_id=idx,
                item_name=name,
                box=idet.get("box", [0, 0, 0, 0]),
                center=center,
            )
            ledger.item_slots.append(istate)
            if name:
                ledger.unassigned_items.append(istate)
        ledger._refresh_aha_state()
        ledger._notify_board_changed()


__all__ = ["LedgerPerceptionSyncer"]
