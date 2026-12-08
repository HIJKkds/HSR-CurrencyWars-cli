# -*- coding: utf-8 -*-
"""core/state_machine/unified_v3_bridge.py - Phase 6 live decision-loop bridge for Unified Policy V3.

Provides:
1. Live PerceptionContext + BoardLedger + MatchState -> V3 unified observation adapter;
2. Read-only Shadow Mode telemetry (`unified_policy.shadow_mode=True`) with zero legacy side effects;
3. Grayscale Live Execution (`unified_policy.enabled=True`, default False) with strict physical
   guardrails (`unified_v3_guard`) and automatic fallback to legacy state nodes whenever model,
   confidence, or physical UI coordinates are unavailable.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.decision.unified_v3_guard import (
    MAX_BAG_SLOTS,
    MAX_BENCH_SLOTS,
    MAX_FIELD_SLOTS,
    MAX_MODAL_SLOTS,
    MAX_SHOP_SLOTS,
    build_unified_affordance_mask,
    decode_unified_action,
    is_unified_v3_active,
)
from core.ml.unified_policy_v3 import (
    UnifiedPolicyV3OnnxRunner,
    _load_v3_semantic_catalog,
    encode_observation_to_v3_tensors,
    is_wrench_item,
)
from core.settings import GLOBAL_SETTINGS, extract_slot_center, extract_slot_role_name
from core.state_machine.base import ActionResult, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.scene_features import _STATE_TO_AFFORDANCE

logger = logging.getLogger("UnifiedV3Bridge")

_MODAL_CARD_CLASSES: Tuple[str, ...] = (
    "card_strategy",
    "card_env",
    "card_protagonist",
    "card_encounter",
    "card_supply",
    "slot_special_shop",
)


def _valid_xy(xy: Tuple[int, int]) -> bool:
    return bool(xy and len(xy) >= 2 and (int(xy[0]) > 0 or int(xy[1]) > 0))


def _first_det_center(ctx: PerceptionContext, class_names: Sequence[str]) -> Optional[Tuple[int, int]]:
    for cname in class_names:
        dets = ctx.get_detections(cname)
        if not dets:
            continue
        best = max(dets, key=lambda d: float(d.get("conf", 0.0) or 0.0))
        xy = extract_slot_center(best)
        if _valid_xy(xy):
            return xy
    return None


def _parse_stage_plane_round(stage_str: str) -> Tuple[int, int]:
    clean = str(stage_str or "1-1").strip()
    parts = clean.replace("~", "-").split("-")
    try:
        plane = max(1, min(3, int(parts[0])))
        node = max(1, min(9, int(parts[1]))) if len(parts) >= 2 else 1
    except (ValueError, IndexError):
        return 1, 1
    round_idx = (plane - 1) * 8 + node
    return plane, round_idx


def _resolve_preferred_row(role_name: str) -> str:
    try:
        meta = (_load_v3_semantic_catalog().get("chars") or {}).get(str(role_name or "").strip())
        if isinstance(meta, Mapping) and meta.get("preferred_row"):
            return str(meta["preferred_row"]).strip().lower()
    except Exception:
        pass
    return "both"


def _load_live_account_profile(extra: Mapping[str, Any]) -> Dict[str, Any]:
    raw = extra.get("account_profile") if isinstance(extra, Mapping) else None
    if isinstance(raw, Mapping) and raw:
        return dict(raw)
    try:
        import json
        p = Path(__file__).resolve().parents[2] / "data" / "user_account_profile.json"
        if p.is_file():
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, Mapping):
                return dict(doc)
    except Exception:
        pass
    return {}


def _extract_mineral_centers(ctx: PerceptionContext) -> List[Tuple[int, int]]:
    raw = [d for d in (getattr(ctx, "detections", None) or ()) if isinstance(d, dict) and d.get("class_name") == "drop_mineral"]
    if not raw:
        return []
    out: List[Tuple[int, int]] = []
    for d in sorted(raw, key=lambda x: -float(x.get("conf", x.get("confidence", 0.0)) or 0.0)):
        xy = extract_slot_center(d)
        if not _valid_xy(xy):
            continue
        if all(abs(xy[0] - ox) + abs(xy[1] - oy) >= 24 for ox, oy in out):
            out.append((int(xy[0]), int(xy[1])))
    return out


def _find_open_slot_centers(
    ctx: PerceptionContext,
    board_ledger: Any,
    resolution: Tuple[int, int],
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    w = max(640, int(resolution[0] if len(resolution) >= 1 else 1920))
    h = max(360, int(resolution[1] if len(resolution) >= 2 else 1080))
    open_front: Optional[Tuple[int, int]] = None
    open_back: Optional[Tuple[int, int]] = None
    open_bench: Optional[Tuple[int, int]] = None

    if board_ledger is not None:
        for sl in (getattr(board_ledger, "field_slots", ()) or ()):
            if getattr(sl, "is_occupied", False):
                continue
            xy = extract_slot_center(sl)
            if not _valid_xy(xy):
                continue
            z = str(getattr(sl, "zone", getattr(sl, "row", "front")) or "front").lower()
            if "back" in z:
                if open_back is None:
                    open_back = (int(xy[0]), int(xy[1]))
            else:
                if open_front is None:
                    open_front = (int(xy[0]), int(xy[1]))
        for sl in (getattr(board_ledger, "bench_slots", ()) or ()):
            if getattr(sl, "is_occupied", False):
                continue
            xy = extract_slot_center(sl)
            if _valid_xy(xy):
                open_bench = (int(xy[0]), int(xy[1]))
                break

    if open_front is None:
        for det in ctx.get_unique_cards("slot_front"):
            if det.get("is_empty", False):
                xy = extract_slot_center(det)
                if _valid_xy(xy):
                    open_front = (int(xy[0]), int(xy[1]))
                    break
    if open_back is None:
        for det in ctx.get_unique_cards("slot_back"):
            if det.get("is_empty", False):
                xy = extract_slot_center(det)
                if _valid_xy(xy):
                    open_back = (int(xy[0]), int(xy[1]))
                    break
    if open_bench is None:
        for det in ctx.get_unique_cards("slot_bench"):
            if det.get("is_empty", False):
                xy = extract_slot_center(det)
                if _valid_xy(xy):
                    open_bench = (int(xy[0]), int(xy[1]))
                    break

    return (
        open_front or (int(w * 0.48), int(h * 0.44)),
        open_back or (int(w * 0.48), int(h * 0.62)),
        open_bench or (int(w * 0.24), int(h * 0.80)),
    )


def _resolve_ssot_cost(role_name: str, fallback: Any = 1) -> int:
    try:
        meta = (_load_v3_semantic_catalog().get("chars") or {}).get(str(role_name or "").strip())
        if isinstance(meta, Mapping) and int(meta.get("cost", 0) or 0) > 0:
            return int(meta["cost"])
    except Exception:
        pass
    try:
        v = int(fallback or 1)
        return v if v > 0 else 1
    except (TypeError, ValueError):
        return 1


def _infer_node_type(stage_id: str, state_id: StateID) -> str:
    st_val = str(getattr(state_id, "value", "") or "").lower()
    if "supply" in st_val:
        return "supply"
    if "encounter" in st_val:
        return "encounter"
    clean = str(stage_id or "").strip()
    if clean in ("1-9", "2-7", "3-7"):
        return "boss"
    if clean in ("1-4", "2-3", "3-3"):
        return "supply"
    return "combat"


def _parse_live_modal_effect(text: str, modal_kind: str = "strategy") -> Dict[str, Any]:
    s = str(text or "").strip()
    if not s:
        return {}
    try:
        from cw_sim.effect_parser import parse_modal_effect
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        title = lines[0] if lines else s
        desc = " ".join(lines[1:]) if len(lines) > 1 else s
        kind_norm = "environment" if "env" in str(modal_kind).lower() else "strategy"
        parsed = parse_modal_effect(title, desc, kind=kind_norm)
        if isinstance(parsed, Mapping):
            return dict(parsed)
    except Exception:
        pass
    return {}


def _build_cw_sim_parity_148(
    *,
    field_count: int,
    bench_count: int,
    shop_count: int,
    bag_count: int,
    hp: int,
    gold: int,
    level: int,
    round_idx: int,
    affordance: str,
) -> List[float]:
    """Build exact 148-dim parity vector aligned with cw_sim.export_perception_parity_features()."""
    vec = [0.0] * 148
    vec[126] = min(1.0, max(0.0, float(field_count) / 10.0))
    vec[127] = min(1.0, max(0.0, float(bench_count) / 9.0))
    vec[128] = min(1.0, max(0.0, float(shop_count) / 5.0))
    vec[129] = min(1.0, max(0.0, float(bag_count) / 10.0))
    vec[130] = min(1.0, max(0.0, float(hp) / 100.0))
    vec[131] = min(1.0, max(0.0, float(gold) / 100.0))
    vec[132] = min(1.0, max(0.0, float(level) / 10.0))
    vec[133] = min(1.0, max(0.0, float(round_idx) / 23.0))
    vec[134] = 1.0 if affordance == "board_prep" else 0.0
    vec[135] = 1.0 if affordance == "card_modal_pick" else 0.0
    vec[136] = 1.0 if affordance == "confirm_advance" else 0.0
    return vec


def _can_immediate_merge(role_name: str, field_units: Sequence[Mapping[str, Any]], bench_units: Sequence[Mapping[str, Any]]) -> bool:
    if not role_name:
        return False
    c1 = sum(1 for u in list(field_units) + list(bench_units) if str(u.get("role_name") or "") == role_name and int(u.get("star", 1) or 1) == 1)
    return c1 >= 2


_LIFECYCLE_PASSTHROUGH_STATES = frozenset({
    StateID.LOBBY,
    StateID.BOSS_PREVIEW,
    StateID.SETTLEMENT,
    StateID.UNKNOWN,
})


def _is_live_combat_active(ctx: PerceptionContext, extra: Mapping[str, Any]) -> bool:
    if bool(extra.get("in_action", False)) or bool(extra.get("auto_combat", False)):
        return True
    if ctx.get_detections("btn_auto_battle"):
        return True
    return False


def build_live_v3_observation(
    ctx: PerceptionContext,
    state_id: StateID,
    *,
    board_ledger: Any = None,
    match_state: Any = None,
    active_rules: Any = None,
    action_history: Sequence[Mapping[str, Any]] = (),
    max_bag_slots: int = MAX_BAG_SLOTS,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build a V3-compatible observation dict + screen UI target map from live perception."""
    extra = ctx.extra_info if isinstance(getattr(ctx, "extra_info", None), dict) else {}
    if state_id == StateID.COMBAT and _is_live_combat_active(ctx, extra):
        affordance = "combat_wait"
    else:
        affordance = _STATE_TO_AFFORDANCE.get(state_id.value, "abstain_unknown")

    gold = int(ctx.gold if ctx.gold is not None else (getattr(board_ledger, "current_gold", 0) or 0))
    hp_raw = getattr(match_state, "hp", None) if match_state is not None else None
    hp = int(hp_raw if hp_raw is not None else (extra.get("hp", 100) or 100))
    cur_pop = int(ctx.current_pop if ctx.current_pop is not None else 0)
    max_pop = int(ctx.max_pop if ctx.max_pop is not None else (getattr(board_ledger, "max_capacity", 3) or 3))
    level = max(1, min(10, int(extra.get("level", max_pop) or max_pop)))
    stage_id = str((getattr(match_state, "stage", None) if match_state is not None else None) or extra.get("stage", "1-1") or "1-1")
    plane, round_idx = _parse_stage_plane_round(stage_id)

    # Field & bench units (prefer BoardLedger enriched slots, fall back to live YOLO detections)
    field_units: List[Dict[str, Any]] = []
    field_centers: List[Optional[Tuple[int, int]]] = []
    ledger_field = list(getattr(board_ledger, "field_slots", ()) or ()) if board_ledger is not None else []
    if ledger_field:
        for sl in ledger_field[:MAX_FIELD_SLOTS]:
            if not getattr(sl, "is_occupied", False) or getattr(sl, "is_placeholder", False):
                continue
            rname = extract_slot_role_name(sl)
            if not rname:
                continue
            zone = str(getattr(sl, "zone", "front") or "front").lower()
            items = list(getattr(sl, "equipped_items", ()) or getattr(sl, "items", ()) or ())
            field_units.append({
                "role_name": rname,
                "star": int(getattr(sl, "star", 1) or 1),
                "cost": _resolve_ssot_cost(rname, getattr(sl, "cost", 1)),
                "zone": "back" if "back" in zone else "front",
                "items": items,
                "equipped_items": items,
                "bonds": list(getattr(sl, "bonds", ()) or ()),
                "unmovable": bool(getattr(sl, "unmovable", False)),
                "equipment_locked": bool(getattr(sl, "equipment_locked", False)),
                "unsellable": bool(getattr(sl, "unsellable", False)),
            })
            xy = extract_slot_center(sl)
            field_centers.append(xy if _valid_xy(xy) else None)
    else:
        for det in ctx.get_unique_cards("slot_front")[:MAX_FIELD_SLOTS]:
            if det.get("is_empty", False):
                continue
            rname = extract_slot_role_name(det)
            if not rname:
                continue
            items = list(det.get("equipped_items") or det.get("items") or ())
            field_units.append({
                "role_name": rname,
                "star": int(det.get("star", 1) or 1),
                "cost": _resolve_ssot_cost(rname, det.get("cost", 1)),
                "zone": str(det.get("zone", "front") or "front"),
                "items": items,
                "equipped_items": items,
            })
            xy = extract_slot_center(det)
            field_centers.append(xy if _valid_xy(xy) else None)

    bench_units: List[Dict[str, Any]] = []
    bench_centers: List[Optional[Tuple[int, int]]] = []
    ledger_bench = list(getattr(board_ledger, "bench_slots", ()) or ()) if board_ledger is not None else []
    if ledger_bench:
        for sl in ledger_bench[:MAX_BENCH_SLOTS]:
            if not getattr(sl, "is_occupied", False) or getattr(sl, "is_placeholder", False):
                continue
            rname = extract_slot_role_name(sl)
            if not rname:
                continue
            items = list(getattr(sl, "equipped_items", ()) or getattr(sl, "items", ()) or ())
            bench_units.append({
                "role_name": rname,
                "star": int(getattr(sl, "star", 1) or 1),
                "cost": _resolve_ssot_cost(rname, getattr(sl, "cost", 1)),
                "items": items,
                "equipped_items": items,
                "bonds": list(getattr(sl, "bonds", ()) or ()),
                "unsellable": bool(getattr(sl, "unsellable", False)),
            })
            xy = extract_slot_center(sl)
            bench_centers.append(xy if _valid_xy(xy) else None)
    else:
        for det in ctx.get_unique_cards("slot_bench")[:MAX_BENCH_SLOTS]:
            if det.get("is_empty", False):
                continue
            rname = extract_slot_role_name(det)
            if not rname:
                continue
            bench_units.append({
                "role_name": rname,
                "star": int(det.get("star", 1) or 1),
                "cost": _resolve_ssot_cost(rname, det.get("cost", 1)),
                "items": [],
                "equipped_items": [],
            })
            xy = extract_slot_center(det)
            bench_centers.append(xy if _valid_xy(xy) else None)

    # Shop slots from live YOLO detections
    shop_slots: List[Dict[str, Any]] = []
    shop_centers: List[Optional[Tuple[int, int]]] = []
    for i, det in enumerate(ctx.get_unique_cards("slot_shop")[:MAX_SHOP_SLOTS]):
        rname = extract_slot_role_name(det)
        purchased = bool(det.get("is_empty", False)) or (not rname)
        cost = _resolve_ssot_cost(rname, det.get("cost", 1)) if rname else 1
        shop_slots.append({"slot_idx": i, "role_name": rname, "cost": cost, "purchased": purchased})
        xy = extract_slot_center(det)
        shop_centers.append(xy if _valid_xy(xy) else None)

    # Bag items from live YOLO detections
    bag_items: List[str] = []
    bag_centers: List[Optional[Tuple[int, int]]] = []
    for det in ctx.get_unique_cards("slot_item")[:max_bag_slots]:
        if det.get("is_empty", False):
            continue
        iname = extract_slot_role_name(det) or str(det.get("item_name", "") or "").strip()
        if not iname:
            continue
        bag_items.append(iname)
        xy = extract_slot_center(det)
        bag_centers.append(xy if _valid_xy(xy) else None)

    # Modal options when in card_modal_pick
    modal_options: List[Dict[str, Any]] = []
    modal_centers: List[Optional[Tuple[int, int]]] = []
    if affordance == "card_modal_pick":
        raw_modals: List[Dict[str, Any]] = []
        for cname in _MODAL_CARD_CLASSES:
            raw_modals.extend(ctx.get_unique_cards(cname))
        if not raw_modals:
            raw_modals = ctx.get_unique_cards("slot_shop")
        for i, det in enumerate(raw_modals[:MAX_MODAL_SLOTS]):
            txt = ctx.get_text_in_box(det.get("box", ())) or str(det.get("label", "") or det.get("name", "") or f"opt_{i}")
            eff = det.get("effect") if isinstance(det.get("effect"), Mapping) and det.get("effect") else _parse_live_modal_effect(txt, state_id.value)
            modal_options.append({"index": i, "kind": state_id.value, "label": txt, "effect": eff})
            xy = extract_slot_center(det)
            modal_centers.append(xy if _valid_xy(xy) else None)

    btn_buy_exp = _first_det_center(ctx, ("btn_buy_exp",))
    btn_refresh = _first_det_center(ctx, ("btn_refresh",))
    btn_battle = _first_det_center(ctx, ("btn_battle",))
    btn_confirm = _first_det_center(ctx, ("btn_confirm", "btn_battle"))
    btn_lock = _first_det_center(ctx, ("btn_lock", "btn_shop_lock"))
    resolution = tuple(getattr(ctx, "resolution", (1920, 1080)) or (1920, 1080))
    open_front_center, open_back_center, open_bench_center = _find_open_slot_centers(ctx, board_ledger, resolution)
    ui_cfg = getattr(GLOBAL_SETTINGS, "ui", None)
    sell_rx = float(getattr(ui_cfg, "sell_zone_fallback_x_ratio", 0.0475) or 0.0475)
    sell_ry = float(getattr(ui_cfg, "sell_zone_fallback_y_ratio", 0.85) or 0.85)
    sell_zone_center = (int(resolution[0] * sell_rx), int(resolution[1] * sell_ry))
    mineral_centers = _extract_mineral_centers(ctx)

    wrench_idx = next((bi for bi, nm in enumerate(bag_items) if is_wrench_item(nm) and bag_centers[bi] is not None), -1)
    wrench_center = bag_centers[wrench_idx] if wrench_idx >= 0 else None
    wrench_count = sum(1 for nm in bag_items if is_wrench_item(nm))
    free_bag_slots = max(0, int(max_bag_slots) - len(bag_items))

    # Raw affordance mask aligned with physical UI availability
    bench_full = len(bench_units) >= MAX_BENCH_SLOTS
    buy_slot_mask = [
        (not sl["purchased"])
        and bool(sl["role_name"])
        and (gold >= int(sl["cost"]))
        and ((not bench_full) or _can_immediate_merge(sl["role_name"], field_units, bench_units))
        and (shop_centers[i] is not None)
        for i, sl in enumerate(shop_slots)
    ]
    deploy_mask = [(cur_pop < max_pop) and (bench_centers[i] is not None) for i in range(len(bench_units))]
    retract_mask = [(len(bench_units) < MAX_BENCH_SLOTS) and (field_centers[i] is not None) for i in range(len(field_units))]
    swap_mask = [(field_centers[i] is not None) for i in range(len(field_units))]
    sell_field_mask = [(field_centers[i] is not None) for i in range(len(field_units))]
    sell_bench_mask = [(bench_centers[i] is not None) for i in range(len(bench_units))]
    equip_mask = [
        [
            (not is_wrench_item(bag_items[bi]))
            and (bag_centers[bi] is not None)
            and (field_centers[ui] is not None)
            and (len(field_units[ui].get("equipped_items", ())) < 3)
            for ui in range(len(field_units))
        ]
        for bi in range(len(bag_items))
    ]
    wrench_detach_mask = [
        (wrench_center is not None)
        and (free_bag_slots >= 2)
        and (field_centers[ui] is not None)
        and (len(field_units[ui].get("equipped_items", ())) > 0)
        for ui in range(len(field_units))
    ]
    raw_mask = {
        "affordance": affordance,
        "buy_exp": (btn_buy_exp is not None) and (gold >= 4) and (level < 10),
        "refresh_shop": (btn_refresh is not None) and (gold >= 2),
        "toggle_shop_lock": (btn_lock is not None) and (affordance == "board_prep"),
        "modal_refresh": (affordance == "card_modal_pick") and (btn_refresh is not None),
        "end_prep": (btn_battle is not None) if affordance == "board_prep" else False,
        "buy_slot": buy_slot_mask,
        "sell_field": sell_field_mask,
        "sell_bench": sell_bench_mask,
        "deploy": deploy_mask,
        "retract": retract_mask,
        "swap_zone": swap_mask,
        "wrench_detach": wrench_detach_mask,
        "modal_pick": [(modal_centers[i] is not None) for i in range(len(modal_options))],
        "equip": equip_mask,
    }

    parity_148 = _build_cw_sim_parity_148(
        field_count=len(field_units),
        bench_count=len(bench_units),
        shop_count=len(shop_slots),
        bag_count=len(bag_items),
        hp=hp,
        gold=gold,
        level=level,
        round_idx=round_idx,
        affordance=affordance,
    )

    obj_rule_vec = (
        active_rules.to_objective_feature_vector()
        if active_rules is not None and hasattr(active_rules, "to_objective_feature_vector")
        else [0.0] * 16
    )

    boss_vec = [0.0] * 8
    try:
        bosses_raw = getattr(match_state, "bosses", None) if match_state is not None else None
        if bosses_raw:
            from core.decision.boss_counter import evaluate_match_boss_plan
            plan = evaluate_match_boss_plan(bosses_raw, current_plane=plane)
            if plan is not None and hasattr(plan, "to_feature_vector"):
                boss_vec = plan.to_feature_vector()
    except Exception:
        boss_vec = [0.0] * 8

    exp_cur = 0
    exp_prog = extra.get("exp_progress")
    if isinstance(exp_prog, Mapping):
        exp_cur = int(exp_prog.get("current", 0) or 0)
    elif board_ledger is not None:
        exp_cur = int(getattr(board_ledger, "current_exp", 0) or 0)
    win_streak = int(getattr(match_state, "win_streak", 0) or 0) if match_state is not None else 0

    affixes_live = [str(a).strip() for a in (getattr(match_state, "affixes", None) or extra.get("affixes") or ()) if str(a).strip()]
    bosses_live = [str(b).strip() for b in (getattr(match_state, "bosses", None) or extra.get("bosses") or ()) if str(b).strip()]
    account_profile = _load_live_account_profile(extra)
    difficulty = str((getattr(match_state, "difficulty", None) if match_state is not None else None) or extra.get("difficulty") or "A8_20")
    ov_patch = getattr(active_rules, "override_patch", None) if active_rules is not None else None
    reroll_cost_live = int(getattr(ov_patch, "reroll_cost_override", None) if getattr(ov_patch, "reroll_cost_override", None) is not None else 2)
    interest_cap_live = int(getattr(ov_patch, "interest_cap_override", None) if getattr(ov_patch, "interest_cap_override", None) is not None else 5)

    obs: Dict[str, Any] = {
        "affordance": affordance,
        "affordance_mask": raw_mask,
        "stage_id": stage_id,
        "plane": plane,
        "round_index": round_idx,
        "node_type": _infer_node_type(stage_id, state_id),
        "gold": gold,
        "hp": hp,
        "level": level,
        "exp": exp_cur,
        "win_streak": win_streak,
        "difficulty": difficulty,
        "account_profile": account_profile,
        "affixes": affixes_live,
        "match_bosses": bosses_live,
        "wrench_count": wrench_count,
        "free_refreshes": int(extra.get("free_refreshes", 0) or 0),
        "reroll_cost": reroll_cost_live,
        "interest_cap": interest_cap_live,
        "current_pop": cur_pop if cur_pop > 0 else len(field_units),
        "max_pop": max_pop,
        "field_units": field_units,
        "bench_units": bench_units,
        "shop_slots": shop_slots,
        "bag_items": bag_items,
        "modal_kind": state_id.value if affordance == "card_modal_pick" else "",
        "modal_options": modal_options,
        "action_history": list(action_history[-12:]),
        "parity_features_148": parity_148,
        "perception_parity_features": parity_148,
        "objective_rule_features": obj_rule_vec,
        "boss_feature_vec": boss_vec,
    }
    ui_targets: Dict[str, Any] = {
        "btn_buy_exp": btn_buy_exp,
        "btn_refresh": btn_refresh,
        "btn_battle": btn_battle,
        "btn_confirm": btn_confirm,
        "btn_lock": btn_lock,
        "shop_centers": shop_centers,
        "field_centers": field_centers,
        "bench_centers": bench_centers,
        "bag_centers": bag_centers,
        "modal_centers": modal_centers,
        "open_front_center": open_front_center,
        "open_back_center": open_back_center,
        "open_bench_center": open_bench_center,
        "sell_zone_center": sell_zone_center,
        "wrench_center": wrench_center,
        "mineral_centers": mineral_centers,
        "resolution": resolution,
    }
    return obs, ui_targets


class UnifiedPolicyV3LiveBridge:
    """Lazy-loaded ONNX inference bridge with Shadow Mode telemetry and Safe Fallback live execution."""

    def __init__(self, settings: Any = None, onnx_path: Optional[Path] = None) -> None:
        self._settings = settings
        self._onnx_path_override = Path(onnx_path) if onnx_path is not None else None
        self._runner: Optional[UnifiedPolicyV3OnnxRunner] = None
        self._load_attempted: bool = False
        self._action_history: List[Dict[str, Any]] = []
        self.last_shadow: Optional[Dict[str, Any]] = None

    def reset_history(self) -> None:
        self._action_history.clear()
        self.last_shadow = None

    def _get_up_settings(self) -> Any:
        cfg = self._settings if self._settings is not None else GLOBAL_SETTINGS
        return getattr(cfg, "unified_policy", None)

    def _resolve_onnx_path(self) -> Path:
        if self._onnx_path_override is not None:
            return self._onnx_path_override
        up = self._get_up_settings()
        rel = str(getattr(up, "model_onnx_path", "data/ml/unified_policy_v3.onnx") or "data/ml/unified_policy_v3.onnx")
        p = Path(rel)
        if p.is_file():
            return p
        return Path(__file__).resolve().parents[2] / rel

    def _ensure_runner(self) -> Optional[UnifiedPolicyV3OnnxRunner]:
        if self._runner is not None:
            return self._runner
        if self._load_attempted:
            return None
        self._load_attempted = True
        model_path = self._resolve_onnx_path()
        if not model_path.is_file():
            logger.warning("UnifiedPolicyV3 ONNX model not found at %s; falling back to legacy policy.", model_path)
            return None
        try:
            self._runner = UnifiedPolicyV3OnnxRunner(model_path)
            logger.info("Loaded UnifiedPolicyV3 ONNX model from %s", model_path)
        except Exception as exc:
            logger.warning("Failed to load UnifiedPolicyV3 ONNX model (%s): %s", model_path, exc)
            self._runner = None
        return self._runner

    def infer(
        self,
        ctx: PerceptionContext,
        state_id: StateID,
        *,
        board_ledger: Any = None,
        match_state: Any = None,
        active_rules: Any = None,
        forbidden_roles: Optional[Sequence[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        runner = self._ensure_runner()
        if runner is None:
            return None
        up = self._get_up_settings()
        enforce_guards = bool(getattr(up, "enforce_hard_guardrails", True)) if up is not None else True
        obs, ui_targets = build_live_v3_observation(
            ctx,
            state_id,
            board_ledger=board_ledger,
            match_state=match_state,
            active_rules=active_rules,
            action_history=self._action_history,
        )
        if obs["affordance"] in ("combat_wait", "abstain_unknown"):
            return None

        t0 = time.perf_counter()
        feed = encode_observation_to_v3_tensors(
            obs,
            objective_rule_vec=obs.get("objective_rule_features"),
            boss_feature_vec=obs.get("boss_feature_vec"),
            forbidden_roles=set(forbidden_roles or ()),
            enforce_hard_guardrails=enforce_guards,
        )
        probs, val, hp_delta = runner.predict(feed)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        p0 = probs[0]
        if not np.all(np.isfinite(p0)):
            return None
        top_idxs = np.argsort(-p0)[:3].tolist()
        best_idx = int(top_idxs[0])
        best_prob = float(p0[best_idx])
        best_act = decode_unified_action(best_idx)

        rec = {
            "state_id": state_id.value,
            "affordance": obs["affordance"],
            "action_idx": best_idx,
            "action": best_act,
            "confidence": round(best_prob, 4),
            "top3": [{"idx": int(i), "action": decode_unified_action(int(i)), "prob": round(float(p0[i]), 4)} for i in top_idxs],
            "value": round(float(np.asarray(val).reshape(-1)[0]), 4),
            "hp_delta": round(float(np.asarray(hp_delta).reshape(-1)[0]), 3),
            "latency_ms": round(latency_ms, 3),
            "obs": obs,
            "ui_targets": ui_targets,
        }
        return rec

    def evaluate_shadow(
        self,
        ctx: PerceptionContext,
        state_id: StateID,
        *,
        board_ledger: Any = None,
        match_state: Any = None,
        active_rules: Any = None,
    ) -> Optional[Dict[str, Any]]:
        """Read-only shadow inference attached to ctx.extra_info['unified_v3_shadow']."""
        try:
            pred = self.infer(
                ctx,
                state_id,
                board_ledger=board_ledger,
                match_state=match_state,
                active_rules=active_rules,
            )
            if pred is None:
                return None
            summary = {k: v for k, v in pred.items() if k not in ("obs", "ui_targets")}
            self.last_shadow = summary
            extra = getattr(ctx, "extra_info", None)
            if isinstance(extra, dict):
                extra["unified_v3_shadow"] = summary
            return summary
        except Exception as exc:
            logger.debug("UnifiedPolicyV3 shadow skipped: %s", exc)
            return None

    def try_execute_live(
        self,
        ctx: PerceptionContext,
        state_id: StateID,
        executor: Any,
        *,
        board_ledger: Any = None,
        match_state: Any = None,
        active_rules: Any = None,
        forbidden_roles: Optional[Sequence[str]] = None,
    ) -> Optional[ActionResult]:
        """Execute V3 action on live ActionExecutor when enabled; return None to fall back safely."""
        if not is_unified_v3_active(self._settings):
            return None
        if state_id in _LIFECYCLE_PASSTHROUGH_STATES:
            return None
        pred = self.infer(
            ctx,
            state_id,
            board_ledger=board_ledger,
            match_state=match_state,
            active_rules=active_rules,
            forbidden_roles=forbidden_roles,
        )
        if pred is None:
            return None

        up = self._get_up_settings()
        min_conf = float(getattr(up, "min_confidence", 0.15) or 0.15)
        summary = {k: v for k, v in pred.items() if k not in ("obs", "ui_targets")}
        self.last_shadow = summary
        extra = getattr(ctx, "extra_info", None)
        if isinstance(extra, dict):
            extra["unified_v3_shadow"] = summary

        if float(pred["confidence"]) < min_conf:
            logger.info("UnifiedPolicyV3 confidence %.3f < %.3f; falling back to legacy node.", pred["confidence"], min_conf)
            return None

        act = pred["action"]
        atype = str(act.get("type") or "")
        ui = pred["ui_targets"]
        obs = pred["obs"]
        executed = False
        desc = atype

        try:
            # 0. Pre-step batch mineral auto-pickup during board_prep
            minerals = list(ui.get("mineral_centers") or ())
            if obs.get("affordance") == "board_prep" and minerals:
                for mx, my in minerals:
                    executor.click(mx, my)
                desc = f"v3_mineral_pickup_batch:x{len(minerals)}"
                return ActionResult(
                    success=True,
                    action_type=desc,
                    next_state=state_id,
                    message=f"UnifiedPolicyV3 batch picked {len(minerals)} minerals",
                )

            if atype == "buy_slot":
                idx = int(act.get("slot_idx", -1))
                centers = ui["shop_centers"]
                if 0 <= idx < len(centers) and centers[idx] is not None:
                    executor.click(centers[idx][0], centers[idx][1])
                    if board_ledger is not None and 0 <= idx < len(obs.get("shop_slots") or ()):
                        cost_c = int(obs["shop_slots"][idx].get("cost", 1) or 1)
                        try:
                            board_ledger.current_gold = max(0, int(getattr(board_ledger, "current_gold", 0) or 0) - cost_c)
                        except Exception:
                            pass
                    executed, desc = True, f"v3_buy_slot:{idx}"
            elif atype == "buy_exp" and ui["btn_buy_exp"] is not None:
                executor.click(ui["btn_buy_exp"][0], ui["btn_buy_exp"][1])
                executed, desc = True, "v3_buy_exp"
            elif atype == "refresh_shop" and ui["btn_refresh"] is not None:
                executor.click(ui["btn_refresh"][0], ui["btn_refresh"][1])
                executed, desc = True, "v3_refresh_shop"
            elif atype == "toggle_shop_lock" and ui.get("btn_lock") is not None:
                executor.click(ui["btn_lock"][0], ui["btn_lock"][1])
                executed, desc = True, "v3_toggle_shop_lock"
            elif atype == "deploy":
                idx = int(act.get("index", -1))
                bc = ui["bench_centers"]
                b_units = obs.get("bench_units") or ()
                if 0 <= idx < len(bc) and bc[idx] is not None:
                    rname = str(b_units[idx].get("role_name") or "") if idx < len(b_units) else ""
                    prow = _resolve_preferred_row(rname)
                    target_xy = ui["open_back_center"] if prow == "back" else ui["open_front_center"]
                    executor.drag(start_x=bc[idx][0], start_y=bc[idx][1], end_x=target_xy[0], end_y=target_xy[1])
                    executed, desc = True, f"v3_deploy:{idx}"
            elif atype == "retract":
                idx = int(act.get("index", -1))
                fc = ui["field_centers"]
                f_units = obs.get("field_units") or ()
                if 0 <= idx < len(fc) and fc[idx] is not None and not (idx < len(f_units) and f_units[idx].get("unmovable")):
                    target_xy = ui["open_bench_center"]
                    executor.drag(start_x=fc[idx][0], start_y=fc[idx][1], end_x=target_xy[0], end_y=target_xy[1])
                    executed, desc = True, f"v3_retract:{idx}"
            elif atype == "swap_zone":
                idx = int(act.get("index", -1))
                fc = ui["field_centers"]
                f_units = obs.get("field_units") or ()
                if 0 <= idx < len(fc) and fc[idx] is not None and not (idx < len(f_units) and f_units[idx].get("unmovable")):
                    cur_zone = str(f_units[idx].get("zone", "front") or "front").lower() if idx < len(f_units) else "front"
                    target_xy = ui["open_back_center"] if cur_zone == "front" else ui["open_front_center"]
                    executor.drag(start_x=fc[idx][0], start_y=fc[idx][1], end_x=target_xy[0], end_y=target_xy[1])
                    executed, desc = True, f"v3_swap_zone:{idx}"
            elif atype == "sell_field":
                idx = int(act.get("index", -1))
                fc = ui["field_centers"]
                f_units = obs.get("field_units") or ()
                if 0 <= idx < len(fc) and fc[idx] is not None and not (idx < len(f_units) and f_units[idx].get("unsellable")):
                    sz = ui["sell_zone_center"]
                    executor.drag(start_x=fc[idx][0], start_y=fc[idx][1], end_x=sz[0], end_y=sz[1])
                    executed, desc = True, f"v3_sell_field:{idx}"
            elif atype == "sell_bench":
                idx = int(act.get("index", -1))
                bc = ui["bench_centers"]
                b_units = obs.get("bench_units") or ()
                if 0 <= idx < len(bc) and bc[idx] is not None and not (idx < len(b_units) and b_units[idx].get("unsellable")):
                    sz = ui["sell_zone_center"]
                    executor.drag(start_x=bc[idx][0], start_y=bc[idx][1], end_x=sz[0], end_y=sz[1])
                    executed, desc = True, f"v3_sell_bench:{idx}"
            elif atype == "wrench_detach":
                ui_idx = int(act.get("unit_idx", -1))
                fc = ui["field_centers"]
                wc = ui.get("wrench_center")
                f_units = obs.get("field_units") or ()
                if wc is not None and 0 <= ui_idx < len(fc) and fc[ui_idx] is not None and not (ui_idx < len(f_units) and f_units[ui_idx].get("equipment_locked")):
                    executor.drag(start_x=wc[0], start_y=wc[1], end_x=fc[ui_idx][0], end_y=fc[ui_idx][1])
                    executed, desc = True, f"v3_wrench_detach:{ui_idx}"
            elif atype == "end_prep" and ui["btn_battle"] is not None:
                # Never end prep prematurely when empty board slots can be filled from bench
                f_names = {str(u.get("role_name") or "") for u in (obs.get("field_units") or ())}
                has_deployable_bench = any(
                    str(u.get("role_name") or "") and str(u.get("role_name") or "") not in f_names
                    for u in (obs.get("bench_units") or ())
                )
                if int(obs.get("current_pop", 0) or 0) < int(obs.get("max_pop", 0) or 0) and has_deployable_bench:
                    logger.info("UnifiedPolicyV3 deferred end_prep to legacy deploy node (open pop slot with bench unit).")
                    return None
                executor.click(ui["btn_battle"][0], ui["btn_battle"][1])
                executed, desc = True, "v3_end_prep"
            elif atype == "modal_pick":
                idx = int(act.get("index", -1))
                centers = ui["modal_centers"]
                if 0 <= idx < len(centers) and centers[idx] is not None:
                    executor.click(centers[idx][0], centers[idx][1])
                    executed, desc = True, f"v3_modal_pick:{idx}"
            elif atype == "modal_refresh" and ui["btn_refresh"] is not None:
                executor.click(ui["btn_refresh"][0], ui["btn_refresh"][1])
                executed, desc = True, "v3_modal_refresh"
            elif atype == "confirm_advance" and ui["btn_confirm"] is not None:
                executor.click(ui["btn_confirm"][0], ui["btn_confirm"][1])
                executed, desc = True, "v3_confirm_advance"
            elif atype == "equip":
                bi = int(act.get("bag_idx", -1))
                ui_idx = int(act.get("unit_idx", -1))
                bc, fc = ui["bag_centers"], ui["field_centers"]
                f_units = obs.get("field_units") or ()
                if (
                    0 <= bi < len(bc) and 0 <= ui_idx < len(fc)
                    and bc[bi] is not None and fc[ui_idx] is not None
                    and not (ui_idx < len(f_units) and f_units[ui_idx].get("equipment_locked"))
                ):
                    executor.drag(start_x=bc[bi][0], start_y=bc[bi][1], end_x=fc[ui_idx][0], end_y=fc[ui_idx][1])
                    executed, desc = True, f"v3_equip:{bi}->{ui_idx}"
        except Exception as exc:
            logger.warning("UnifiedPolicyV3 live execution failed (%s), falling back to legacy node: %s", atype, exc)
            return None

        if not executed:
            # Missing UI target or drag action delegated to legacy node's geometry engine
            return None

        self._action_history.append({
            "type": atype,
            "valid": True,
            "gold": int(obs.get("gold", 0) or 0),
            "hp": int(obs.get("hp", 100) or 100),
            "level": int(obs.get("level", 1) or 1),
        })
        if len(self._action_history) > 24:
            self._action_history = self._action_history[-24:]

        return ActionResult(
            success=True,
            action_type=desc,
            next_state=state_id,
            message=f"UnifiedPolicyV3 executed {desc} (conf={pred['confidence']:.3f}, {pred['latency_ms']:.2f}ms)",
        )


__all__ = ["build_live_v3_observation", "UnifiedPolicyV3LiveBridge"]
