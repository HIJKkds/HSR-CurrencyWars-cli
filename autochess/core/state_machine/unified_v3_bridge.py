# -*- coding: utf-8 -*-
"""core/state_machine/unified_v3_bridge.py - Live Two-Layer UI Bridge for Unified Policy V3.

Bridges `cw_sim`'s unified single-screen `board_prep` abstraction onto HSR Currency Wars'
mutually-exclusive live UI layers:
1. `shop_overlay` (`StateID.SHOP_DECISION`): shop-domain actions ONLY (`buy_slot`, `buy_exp`,
   `refresh_shop`, `toggle_shop_lock`), mapping `end_prep` -> `v3_shop_close` (click `num_gold`)
   after syncing `BoardLedger` and disambiguating dock buttons (`_pick_shop_dock_buttons`).
2. `board_prep` (`StateID.COMBAT`, non-battle): board/bag actions ONLY (`deploy`, `retract`,
   `swap_zone`, `sell_*`, `equip`, `wrench_detach`, `end_prep`), strictly filtering `slot_item`
   to SSOT wearable equipment/emblems, enforcing `_drag_safe` + `BoardLedger` accounting, and
   auto-blacklisting repeated ineffective drags/buys within the same round.
3. Lifecycle & multi-step modals (`LOBBY`, `BOSS_PREVIEW`, `SETTLEMENT`, `STRATEGY_SELECT`,
   live `ENV_SELECT`, `PROTAGONIST_SELECT`, `SUPPLY`, `ENCOUNTER`, `ARMAMENT_BOX`, `TEA_BREAK`,
   `SPECIAL_MULTI_SELECT`, `UNKNOWN`): passthrough to dedicated state nodes so OCR, per-card
   refresh quotas, 2-step confirm flows, and `GLOBAL_MATCH_STATE` rule sync stay intact.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from core.decision.unified_v3_guard import (
    MAX_BAG_SLOTS,
    MAX_BENCH_SLOTS,
    MAX_FIELD_SLOTS,
    MAX_MODAL_SLOTS,
    MAX_SHOP_SLOTS,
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
from core.state_machine.subtasks.interaction import click_target, drag_safe

logger = logging.getLogger("UnifiedV3Bridge")

_MODAL_CARD_CLASSES: Tuple[str, ...] = (
    "card_strategy",
    "card_env",
    "card_protagonist",
    "card_encounter",
    "card_supply",
    "slot_special_shop",
)

_LIFECYCLE_PASSTHROUGH_STATES = frozenset({
    StateID.LOBBY,
    StateID.BOSS_PREVIEW,
    StateID.SETTLEMENT,
    StateID.UNKNOWN,
    # Multi-step / state-recording UI modals handled by dedicated nodes
    # (OCR + per-card refresh quota + card->confirm 2-step flow + GLOBAL_MATCH_STATE sync)
    StateID.STRATEGY_SELECT,
    StateID.PROTAGONIST_SELECT,
    StateID.SPECIAL_MULTI_SELECT,
    StateID.SUPPLY,
    StateID.ENCOUNTER,
    StateID.ARMAMENT_BOX,
    StateID.TEA_BREAK,
})


def _valid_xy(xy: Optional[Tuple[int, int]]) -> bool:
    return bool(xy and len(xy) >= 2 and (int(xy[0]) > 0 or int(xy[1]) > 0))


def _first_det(ctx: PerceptionContext, class_names: Sequence[str]) -> Optional[Dict[str, Any]]:
    for cname in class_names:
        dets = ctx.get_detections(cname)
        if not dets:
            continue
        best = max(dets, key=lambda d: float(d.get("conf", d.get("confidence", 0.0)) or 0.0))
        xy = extract_slot_center(best)
        if _valid_xy(xy) and isinstance(best, dict):
            return best
    return None


def _first_det_center(ctx: PerceptionContext, class_names: Sequence[str]) -> Optional[Tuple[int, int]]:
    best = _first_det(ctx, class_names)
    return _det_center(best)


def _det_center(det: Optional[Mapping[str, Any]]) -> Optional[Tuple[int, int]]:
    if not isinstance(det, Mapping):
        return None
    xy = extract_slot_center(det)
    return (int(xy[0]), int(xy[1])) if _valid_xy(xy) else None


def _click_det(executor: Any, target: Any, ctx: Optional[PerceptionContext] = None) -> bool:
    """Click a detection dict or (x, y) capture-frame center via click_target (capture->screen)."""
    if target is None or executor is None:
        return False
    if isinstance(target, Mapping):
        det = dict(target)
    elif isinstance(target, (tuple, list)) and len(target) >= 2:
        xy = (int(target[0]), int(target[1]))
        if not _valid_xy(xy):
            return False
        det = {"center": xy}
    else:
        return False
    return bool(click_target(executor, det, ctx=ctx))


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


def _extract_suppressed_actions(extra: Mapping[str, Any]) -> Set[str]:
    out: Set[str] = set()
    if not isinstance(extra, Mapping):
        return out
    raw = extra.get("suppressed_actions")
    if isinstance(raw, (list, tuple, set, frozenset)):
        out.update(str(x).strip() for x in raw if str(x).strip())
    pw = extra.get("progress_watchdog")
    if isinstance(pw, Mapping):
        pw_raw = pw.get("suppressed_actions")
        if isinstance(pw_raw, (list, tuple, set, frozenset)):
            out.update(str(x).strip() for x in pw_raw if str(x).strip())
    return out


def _is_action_suppressed(suppressed: Set[str], action_name: str) -> bool:
    if not suppressed or not action_name:
        return False
    if action_name in suppressed:
        return True
    base = action_name.split(":", 1)[0]
    return any(s == base or s.startswith(base + ":") for s in suppressed)


def _is_strictly_equippable_item(item_name: str) -> bool:
    """True ONLY for SSOT wearable equipment / emblems (excludes boxes, consumables, tools, noise)."""
    clean = str(item_name or "").strip()
    if not clean or is_wrench_item(clean):
        return False
    try:
        from core.decision.mechanics.equipment_catalog import (
            is_basic_equipment,
            is_clickable_special_item,
            is_consumable_item,
            is_functional_item,
            is_wearable_equipment,
        )
        if is_functional_item(clean) or is_clickable_special_item(clean) or is_consumable_item(clean):
            return False
        if not is_wearable_equipment(clean):
            return False
        if is_basic_equipment(clean):
            return True
    except Exception:
        pass
    try:
        from core.season.manager import get_season_manager
        mgr = get_season_manager()
        if mgr is not None and mgr.get_equipment(clean) is not None:
            return True
    except Exception:
        pass
    try:
        items_cat = _load_v3_semantic_catalog().get("items") or {}
        if clean in items_cat:
            return True
    except Exception:
        pass
    return False


def _iter_right_bag_slot_item_dets(
    ctx: PerceptionContext,
    board_ledger: Any = None,
) -> List[Dict[str, Any]]:
    """Return ONLY unequipped right-side bag `slot_item` detections.

    Strictly excludes:
    1. Any `slot_item` geometrically attached to an occupied field/bench hero slot
       (checked via `resolve_item_owner_slot` against both `board_ledger` and raw
       `slot_front`/`slot_bench` detections — prevents equipped hero icons from
       ever leaking into wearable `bag_items`, even for rightmost board units).
    2. Any `slot_item` whose center x lies left of `right_zone_x_ratio * screen_w`.
    """
    res = tuple(getattr(ctx, "resolution", (1920, 1080)) or (1920, 1080))
    sw = max(1, int(res[0] or 1920))
    sh = max(1, int(res[1] or 1080))
    eq_cfg = getattr(GLOBAL_SETTINGS, "equipment", None)
    right_ratio = float(getattr(eq_cfg, "right_zone_x_ratio", 0.75) or 0.75)
    right_zone_x = int(sw * right_ratio)

    owner_slots: List[Any] = []
    if board_ledger is not None:
        owner_slots.extend(getattr(board_ledger, "field_slots", ()) or ())
        owner_slots.extend(getattr(board_ledger, "bench_slots", ()) or ())
    for d in (getattr(ctx, "detections", None) or ()):
        if not isinstance(d, dict):
            continue
        if d.get("class_name") not in ("slot_front", "slot_bench") or d.get("is_empty", False):
            continue
        xy_u = extract_slot_center(d)
        if not _valid_xy(xy_u):
            continue
        owner_slots.append({
            "box": list(d.get("box", [0, 0, 0, 0]) or [0, 0, 0, 0]),
            "center": (int(xy_u[0]), int(xy_u[1])),
            "is_occupied": True,
        })

    resolve_owner = None
    if owner_slots:
        try:
            from core.state_machine.ui_helpers import resolve_item_owner_slot as _ros
            resolve_owner = _ros
        except Exception:
            resolve_owner = None

    valid_bag: List[Tuple[int, int, Dict[str, Any]]] = []
    for det in ctx.get_unique_cards("slot_item"):
        if not isinstance(det, dict) or det.get("is_empty", False):
            continue
        xy = extract_slot_center(det)
        if not _valid_xy(xy):
            continue
        cx, cy = int(xy[0]), int(xy[1])
        if resolve_owner is not None:
            try:
                if resolve_owner(det, owner_slots, screen_w=sw, screen_h=sh) is not None:
                    continue
            except Exception:
                pass
        if cx < right_zone_x:
            continue
        valid_bag.append((cy, cx, det))

    valid_bag.sort(key=lambda item: (item[0], item[1]))
    return [det for _, _, det in valid_bag]


def _has_clickable_special_item(ctx: PerceptionContext, board_ledger: Any = None) -> bool:
    try:
        from core.decision.mechanics.equipment_catalog import is_clickable_special_item
    except Exception:
        return False
    for det in _iter_right_bag_slot_item_dets(ctx, board_ledger=board_ledger):
        iname = extract_slot_role_name(det) or str(det.get("item_name", "") or "").strip()
        if iname and is_clickable_special_item(iname):
            return True
    return False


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


def _pick_shop_buttons(
    ctx: PerceptionContext,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Disambiguate `(btn_buy_exp, btn_refresh, btn_gold)` detections using DecisionMakeNode's dock filter."""
    dets = getattr(ctx, "detections", None) or ()
    try:
        from core.state_machine.nodes.shop_node import DecisionMakeNode
        exp_b, ref_b, gold_b = DecisionMakeNode._pick_shop_dock_buttons(dets, ctx)
        return exp_b, ref_b, gold_b
    except Exception:
        return (
            _first_det(ctx, ("btn_buy_exp",)),
            _first_det(ctx, ("btn_refresh",)),
            _first_det(ctx, ("num_gold",)),
        )


def _is_shop_overlay_special_modal(
    ctx: PerceptionContext,
    board_ledger: Any = None,
    policy_engine: Any = None,
) -> bool:
    """Return True when `SHOP_DECISION` actually shows a train/special shop or confirm modal."""
    dets = getattr(ctx, "detections", None) or ()
    if any(isinstance(d, dict) and d.get("class_name") == "slot_special_shop" for d in dets):
        return True
    shop_cards = [d for d in dets if isinstance(d, dict) and d.get("class_name") == "slot_shop"]
    try:
        from core.state_machine.ui_helpers import SHOP_SURFACE_TRAIN, classify_shop_surface
        surf = classify_shop_surface(
            ctx,
            extra=getattr(ctx, "extra_info", None),
            shop_cards=shop_cards,
            board_ledger=board_ledger,
            policy_engine=policy_engine,
        )
        if surf == SHOP_SURFACE_TRAIN:
            return True
    except Exception:
        pass
    try:
        from core.season.repository import get_data_repository
        from core.state_machine.subtasks import find_confirm_button_by_ocr
        three_kw = get_data_repository().get_ui_keywords("three_card_and_modal")
        req_kws = three_kw.get("modal_confirm_keywords") or list(GLOBAL_SETTINGS.ocr.confirm_required_keywords)
        forb_kws = three_kw.get("modal_forbidden_keywords") or list(GLOBAL_SETTINGS.ocr.confirm_forbidden_keywords)
        confirm_btn = find_confirm_button_by_ocr(ctx, required_keywords=req_kws, forbidden_keywords=forb_kws)
        metric_unavailable = bool((getattr(ctx, "extra_info", None) or {}).get("metric_unavailable", False))
        if confirm_btn is not None and not (metric_unavailable and shop_cards):
            return True
    except Exception:
        pass
    return False


def _pick_non_colliding_fallback(
    candidates: Sequence[Tuple[int, int]],
    occupied: Sequence[Tuple[int, int]],
    min_dist: int = 48,
) -> Tuple[int, int]:
    for cx, cy in candidates:
        if all(abs(cx - ox) + abs(cy - oy) >= min_dist for ox, oy in occupied):
            return (cx, cy)
    return candidates[0]


def _find_open_slot_centers(
    ctx: PerceptionContext,
    board_ledger: Any,
    resolution: Tuple[int, int],
    occupied_centers: Sequence[Tuple[int, int]] = (),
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

    front_fb = _pick_non_colliding_fallback(
        [(int(w * r), int(h * 0.44)) for r in (0.48, 0.38, 0.58, 0.28, 0.68)],
        occupied_centers,
    )
    back_fb = _pick_non_colliding_fallback(
        [(int(w * r), int(h * 0.62)) for r in (0.48, 0.38, 0.58, 0.28, 0.68)],
        occupied_centers,
    )
    bench_fb = _pick_non_colliding_fallback(
        [(int(w * r), int(h * 0.80)) for r in (0.24, 0.34, 0.44, 0.54, 0.64)],
        occupied_centers,
    )
    return (open_front or front_fb, open_back or back_fb, open_bench or bench_fb)


def _safe_drag(
    executor: Any,
    start_xy: Tuple[int, int],
    end_xy: Tuple[int, int],
    resolution: Tuple[int, int],
) -> bool:
    if not _valid_xy(start_xy) or not _valid_xy(end_xy) or executor is None:
        return False
    cap_w = max(640, int(resolution[0] if len(resolution) >= 1 else 1920))
    cap_h = max(360, int(resolution[1] if len(resolution) >= 2 else 1080))
    if drag_safe is not None:
        return bool(drag_safe(executor, start_xy, end_xy, cap_w=cap_w, cap_h=cap_h))
    try:
        res = executor.drag(
            start_x=int(start_xy[0]),
            start_y=int(start_xy[1]),
            end_x=int(end_xy[0]),
            end_y=int(end_xy[1]),
            is_capture_coords=True,
            cap_w=cap_w,
            cap_h=cap_h,
        )
    except TypeError:
        res = executor.drag(int(start_xy[0]), int(start_xy[1]), int(end_xy[0]), int(end_xy[1]))
    if isinstance(res, dict) and res.get("skipped"):
        return False
    return True if res is None else bool(res)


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


def _is_live_combat_active(ctx: PerceptionContext, extra: Mapping[str, Any]) -> bool:
    if bool(extra.get("in_action", False)) or bool(extra.get("auto_combat", False)):
        return True
    if ctx.get_detections("btn_auto_battle"):
        return True
    battle_dets = ctx.get_detections("btn_battle")
    if battle_dets:
        try:
            from core.state_machine.subtasks import is_btn_battle_in_action
            if any(is_btn_battle_in_action(d, ctx) for d in battle_dets):
                return True
        except Exception:
            pass
    return False


def build_live_v3_observation(
    ctx: PerceptionContext,
    state_id: StateID,
    *,
    board_ledger: Any = None,
    match_state: Any = None,
    active_rules: Any = None,
    equipment_mgr: Any = None,
    policy_engine: Any = None,
    action_history: Sequence[Mapping[str, Any]] = (),
    blocked_drag_keys: Optional[Set[str]] = None,
    blocked_buy_keys: Optional[Set[Tuple[int, str]]] = None,
    blocked_buy_exp: bool = False,
    blocked_equip_item_roles: Optional[Set[Tuple[str, str]]] = None,
    blocked_retracted_roles: Optional[Set[str]] = None,
    blocked_swapped_roles: Optional[Set[str]] = None,
    blocked_wrench_roles: Optional[Set[str]] = None,
    max_bag_slots: int = MAX_BAG_SLOTS,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build a V3-compatible observation dict + two-layer screen UI target map from live perception."""
    extra = ctx.extra_info if isinstance(getattr(ctx, "extra_info", None), dict) else {}
    if state_id == StateID.COMBAT and _is_live_combat_active(ctx, extra):
        affordance = "combat_wait"
        ui_layer = "combat_wait"
    else:
        affordance = _STATE_TO_AFFORDANCE.get(state_id.value, "abstain_unknown")
        if state_id == StateID.SHOP_DECISION:
            ui_layer = "shop_overlay"
        elif state_id == StateID.COMBAT:
            ui_layer = "board_prep"
        elif affordance == "card_modal_pick":
            ui_layer = "modal"
        else:
            ui_layer = affordance

    gold = int(ctx.gold if ctx.gold is not None else (getattr(board_ledger, "current_gold", 0) or 0))
    hp_raw = getattr(match_state, "hp", None) if match_state is not None else None
    hp = int(hp_raw if hp_raw is not None else (extra.get("hp", 100) or 100))
    cur_pop = int(ctx.current_pop if ctx.current_pop is not None else (getattr(board_ledger, "current_pop", 0) or 0))
    max_pop = int(ctx.max_pop if ctx.max_pop is not None else (getattr(board_ledger, "max_capacity", 3) or 3))
    level = max(1, min(10, int(extra.get("level", max_pop) or max_pop)))
    stage_id = str((getattr(match_state, "stage", None) if match_state is not None else None) or extra.get("stage", "1-1") or "1-1")
    plane, round_idx = _parse_stage_plane_round(stage_id)

    # Field & bench units (prefer BoardLedger enriched slots, but sync centers to live YOLO detections)
    live_field_dets = list(ctx.get_unique_cards("slot_front")) + list(ctx.get_unique_cards("slot_back"))
    live_bench_dets = list(ctx.get_unique_cards("slot_bench"))

    def _match_live_center(role_name: str, fallback_xy: Optional[Tuple[int, int]], candidates: Sequence[Mapping[str, Any]], used_ids: Set[int]) -> Optional[Tuple[int, int]]:
        best_idx = -1
        best_score = 1e18
        for ci, det in enumerate(candidates):
            if ci in used_ids or det.get("is_empty", False):
                continue
            dxy = extract_slot_center(det)
            if not _valid_xy(dxy):
                continue
            dr = extract_slot_role_name(det)
            if role_name and dr and dr == role_name:
                dist = (abs(dxy[0] - fallback_xy[0]) + abs(dxy[1] - fallback_xy[1])) if fallback_xy is not None else 0
                if dist < best_score:
                    best_score = dist
                    best_idx = ci
        if best_idx >= 0:
            used_ids.add(best_idx)
            dxy = extract_slot_center(candidates[best_idx])
            return (int(dxy[0]), int(dxy[1]))
        if fallback_xy is not None:
            for ci, det in enumerate(candidates):
                if ci in used_ids or det.get("is_empty", False):
                    continue
                dxy = extract_slot_center(det)
                if _valid_xy(dxy) and abs(dxy[0] - fallback_xy[0]) + abs(dxy[1] - fallback_xy[1]) <= 48:
                    used_ids.add(ci)
                    return (int(dxy[0]), int(dxy[1]))
        return fallback_xy

    field_units: List[Dict[str, Any]] = []
    field_centers: List[Optional[Tuple[int, int]]] = []
    field_slot_refs: List[Any] = []
    ledger_field = list(getattr(board_ledger, "field_slots", ()) or ()) if board_ledger is not None else []
    if ledger_field:
        used_live_field: Set[int] = set()
        occ_field = [sl for sl in ledger_field if getattr(sl, "is_occupied", False) and not getattr(sl, "is_placeholder", False)]
        for sl in occ_field[:MAX_FIELD_SLOTS]:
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
            fb_xy = (int(xy[0]), int(xy[1])) if _valid_xy(xy) else None
            field_centers.append(_match_live_center(rname, fb_xy, live_field_dets, used_live_field))
            field_slot_refs.append(sl)
    else:
        for det in live_field_dets[:MAX_FIELD_SLOTS]:
            if det.get("is_empty", False):
                continue
            rname = extract_slot_role_name(det)
            if not rname:
                continue
            items = list(det.get("equipped_items") or det.get("items") or ())
            cls_zone = "back" if det.get("class_name") == "slot_back" else "front"
            field_units.append({
                "role_name": rname,
                "star": int(det.get("star", 1) or 1),
                "cost": _resolve_ssot_cost(rname, det.get("cost", 1)),
                "zone": str(det.get("zone", cls_zone) or cls_zone),
                "items": items,
                "equipped_items": items,
            })
            xy = extract_slot_center(det)
            field_centers.append((int(xy[0]), int(xy[1])) if _valid_xy(xy) else None)
            field_slot_refs.append(None)

    bench_units: List[Dict[str, Any]] = []
    bench_centers: List[Optional[Tuple[int, int]]] = []
    ledger_bench = list(getattr(board_ledger, "bench_slots", ()) or ()) if board_ledger is not None else []
    if ledger_bench:
        used_live_bench: Set[int] = set()
        occ_bench = [sl for sl in ledger_bench if getattr(sl, "is_occupied", False) and not getattr(sl, "is_placeholder", False)]
        for sl in occ_bench[:MAX_BENCH_SLOTS]:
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
            fb_xy = (int(xy[0]), int(xy[1])) if _valid_xy(xy) else None
            bench_centers.append(_match_live_center(rname, fb_xy, live_bench_dets, used_live_bench))
    else:
        for det in live_bench_dets[:MAX_BENCH_SLOTS]:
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
            bench_centers.append((int(xy[0]), int(xy[1])) if _valid_xy(xy) else None)

    # Shop slots from live YOLO detections (only physically visible in shop_overlay)
    shop_slots: List[Dict[str, Any]] = []
    shop_centers: List[Optional[Tuple[int, int]]] = []
    shop_dets: List[Optional[Dict[str, Any]]] = []
    if ui_layer == "shop_overlay":
        raw_shop = sorted(
            ctx.get_unique_cards("slot_shop"),
            key=lambda d: (extract_slot_center(d)[0] if _valid_xy(extract_slot_center(d)) else 99999),
        )
        for i, det in enumerate(raw_shop[:MAX_SHOP_SLOTS]):
            is_empty = bool(det.get("is_empty", False))
            rname = extract_slot_role_name(det)
            if not rname and not is_empty:
                try:
                    from core.state_machine.subtasks.ocr_guards import extract_detection_ocr_text
                    ocr_r = str(extract_detection_ocr_text(det, ctx) or "").strip()
                    if ocr_r:
                        rname = ocr_r
                except Exception:
                    pass
            purchased = is_empty or (not rname)
            cost = _resolve_ssot_cost(rname, det.get("cost", 1)) if rname else 1
            shop_slots.append({"slot_idx": i, "role_name": rname, "cost": cost, "purchased": purchased})
            xy = extract_slot_center(det)
            shop_centers.append((int(xy[0]), int(xy[1])) if _valid_xy(xy) else None)
            shop_dets.append(det if isinstance(det, dict) else None)

    # Bag items from live YOLO detections (strictly right-side bag only, excluding hero-equipped slot_item icons)
    raw_bag_candidates: List[Dict[str, Any]] = []
    for det in _iter_right_bag_slot_item_dets(ctx, board_ledger=board_ledger):
        if len(raw_bag_candidates) >= max_bag_slots:
            break
        raw_iname = extract_slot_role_name(det) or str(det.get("item_name", "") or "").strip()
        if not raw_iname:
            continue
        iname = raw_iname
        if equipment_mgr is not None and callable(getattr(equipment_mgr, "resolve_equipment_name", None)):
            try:
                resolved = equipment_mgr.resolve_equipment_name(raw_iname)
                if resolved:
                    iname = resolved
            except Exception:
                pass
        is_wr = is_wrench_item(iname)
        is_eq = _is_strictly_equippable_item(iname)
        if not (is_wr or is_eq):
            continue
        xy = extract_slot_center(det)
        raw_bag_candidates.append({
            "item_name": iname,
            "center": (int(xy[0]), int(xy[1])) if _valid_xy(xy) else None,
            "is_eq": is_eq,
        })

    if equipment_mgr is not None and callable(getattr(equipment_mgr, "verify_bag_item_stability", None)):
        try:
            confirmed_bag = equipment_mgr.verify_bag_item_stability(raw_bag_candidates, require_two_frame_confirm=True)
        except Exception:
            confirmed_bag = raw_bag_candidates
    else:
        confirmed_bag = raw_bag_candidates

    bag_items: List[str] = [str(it["item_name"]) for it in confirmed_bag]
    bag_centers: List[Optional[Tuple[int, int]]] = [it["center"] for it in confirmed_bag]
    bag_equippable_flags: List[bool] = [bool(it["is_eq"]) for it in confirmed_bag]

    # Modal options when in card_modal_pick
    modal_options: List[Dict[str, Any]] = []
    modal_centers: List[Optional[Tuple[int, int]]] = []
    modal_dets: List[Optional[Dict[str, Any]]] = []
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
            modal_centers.append((int(xy[0]), int(xy[1])) if _valid_xy(xy) else None)
            modal_dets.append(det if isinstance(det, dict) else None)

    if ui_layer == "shop_overlay":
        btn_buy_exp_det, btn_refresh_det, btn_gold_det = _pick_shop_buttons(ctx)
    else:
        btn_buy_exp_det = _first_det(ctx, ("btn_buy_exp",))
        btn_refresh_det = _first_det(ctx, ("btn_refresh",))
        btn_gold_det = _first_det(ctx, ("num_gold",))

    btn_buy_exp = _det_center(btn_buy_exp_det)
    btn_refresh = _det_center(btn_refresh_det)
    btn_gold = _det_center(btn_gold_det)

    btn_battle_det = _first_det(ctx, ("btn_battle",))
    btn_confirm_det = _first_det(ctx, ("btn_confirm", "btn_battle"))
    btn_lock_det = _first_det(ctx, ("btn_lock", "btn_shop_lock"))
    btn_battle = _det_center(btn_battle_det)
    btn_confirm = _det_center(btn_confirm_det)
    btn_lock = _det_center(btn_lock_det)
    resolution = tuple(getattr(ctx, "resolution", (1920, 1080)) or (1920, 1080))
    occupied_centers = [c for c in (field_centers + bench_centers) if c is not None]
    open_front_center, open_back_center, open_bench_center = _find_open_slot_centers(
        ctx, board_ledger, resolution, occupied_centers=occupied_centers,
    )
    ui_cfg = getattr(GLOBAL_SETTINGS, "ui", None)
    sell_rx = float(getattr(ui_cfg, "sell_zone_fallback_x_ratio", 0.0475) or 0.0475)
    sell_ry = float(getattr(ui_cfg, "sell_zone_fallback_y_ratio", 0.85) or 0.85)
    sell_zone_center = (int(resolution[0] * sell_rx), int(resolution[1] * sell_ry))
    mineral_centers: List[Tuple[int, int]] = []

    wrench_idx = next((bi for bi, nm in enumerate(bag_items) if is_wrench_item(nm) and bag_centers[bi] is not None), -1)
    wrench_center = bag_centers[wrench_idx] if wrench_idx >= 0 else None
    wrench_count = sum(1 for nm in bag_items if is_wrench_item(nm))
    free_bag_slots = max(0, int(max_bag_slots) - len(bag_items))

    suppressed_actions = _extract_suppressed_actions(extra)
    drag_blocks = blocked_drag_keys or set()
    buy_blocks = blocked_buy_keys or set()
    equip_item_role_blocks = blocked_equip_item_roles or set()
    retracted_role_blocks = blocked_retracted_roles or set()
    swapped_role_blocks = blocked_swapped_roles or set()
    wrench_role_blocks = blocked_wrench_roles or set()
    if len(field_units) > 0 and (cur_pop > len(field_units) + 2 or cur_pop <= 0):
        logger.debug("UnifiedPolicyV3 sanitized anomalous cur_pop=%d -> %d (max_pop=%d)", cur_pop, len(field_units), max_pop)
        cur_pop = len(field_units)

    ov_patch = getattr(active_rules, "override_patch", None) if active_rules is not None else None
    reroll_cost_live = int(getattr(ov_patch, "reroll_cost_override", None) if getattr(ov_patch, "reroll_cost_override", None) is not None else 2)
    free_refreshes_live = int(extra.get("free_refreshes", 0) or 0)
    buy_exp_cost_live = 4
    if policy_engine is not None and callable(getattr(policy_engine, "get_effective_buy_exp_cost", None)):
        try:
            c_val = policy_engine.get_effective_buy_exp_cost()
            if c_val is not None:
                buy_exp_cost_live = max(0, int(c_val))
        except Exception:
            pass
    interest_cap_live = int(getattr(ov_patch, "interest_cap_override", None) if getattr(ov_patch, "interest_cap_override", None) is not None else 5)

    # Strict two-layer physical affordance masks
    bench_full = len(bench_units) >= MAX_BENCH_SLOTS
    field_role_names = {str(u.get("role_name") or "").strip() for u in field_units if str(u.get("role_name") or "").strip()}

    if ui_layer == "shop_overlay":
        # Shop overlay: shop-domain actions ONLY + virtual end_prep -> shop_close
        buy_slot_mask = [
            (not sl["purchased"])
            and bool(sl["role_name"])
            and (gold >= int(sl["cost"]))
            and ((not bench_full) or _can_immediate_merge(sl["role_name"], field_units, bench_units))
            and (shop_centers[i] is not None)
            and ((i, str(sl["role_name"])) not in buy_blocks)
            and (not _is_action_suppressed(suppressed_actions, f"v3_buy_slot:{i}"))
            for i, sl in enumerate(shop_slots)
        ]
        deploy_mask = [False] * len(bench_units)
        retract_mask = [False] * len(field_units)
        swap_mask = [False] * len(field_units)
        sell_field_mask = [False] * len(field_units)
        sell_bench_mask = [False] * len(bench_units)
        equip_mask = [[False] * len(field_units) for _ in range(len(bag_items))]
        wrench_detach_mask = [False] * len(field_units)
        allow_buy_exp = (btn_buy_exp is not None) and (gold >= buy_exp_cost_live) and (level < 10) and (not blocked_buy_exp) and (not _is_action_suppressed(suppressed_actions, "v3_buy_exp"))
        allow_refresh = (btn_refresh is not None) and (free_refreshes_live > 0 or gold >= reroll_cost_live) and (not _is_action_suppressed(suppressed_actions, "v3_refresh_shop"))
        allow_lock = (btn_lock is not None) and (not _is_action_suppressed(suppressed_actions, "v3_toggle_shop_lock"))
        allow_end_prep = (btn_gold is not None) or (btn_battle is not None)
    elif ui_layer == "board_prep":
        # Board prep (shop folded): board/bag/battle actions ONLY
        buy_slot_mask = [False] * len(shop_slots)
        raw_deploy_ok = [
            (cur_pop < max_pop)
            and (bench_centers[i] is not None)
            and (str(bench_units[i].get("role_name") or "").strip() not in field_role_names)
            and (f"deploy:{i}" not in drag_blocks)
            and (not _is_action_suppressed(suppressed_actions, f"v3_deploy:{i}"))
            for i in range(len(bench_units))
        ]
        has_non_retracted_deploy = any(
            raw_deploy_ok[i] and (str(bench_units[i].get("role_name") or "").strip() not in retracted_role_blocks)
            for i in range(len(bench_units))
        )
        deploy_mask = [
            raw_deploy_ok[i]
            and (not has_non_retracted_deploy or str(bench_units[i].get("role_name") or "").strip() not in retracted_role_blocks)
            for i in range(len(bench_units))
        ]
        retract_mask = [
            (len(bench_units) < MAX_BENCH_SLOTS)
            and (field_centers[i] is not None)
            and (not bool(field_units[i].get("unmovable", False)))
            and (f"retract:{i}" not in drag_blocks)
            and (not _is_action_suppressed(suppressed_actions, f"v3_retract:{i}"))
            for i in range(len(field_units))
        ]
        swap_mask = [
            (field_centers[i] is not None)
            and (not bool(field_units[i].get("unmovable", False)))
            and (str(field_units[i].get("role_name") or "").strip() not in swapped_role_blocks)
            and (f"swap_zone:{i}" not in drag_blocks)
            and (not _is_action_suppressed(suppressed_actions, f"v3_swap_zone:{i}"))
            for i in range(len(field_units))
        ]
        effective_cur_pop = cur_pop if cur_pop > 0 else len(field_units)
        over_pop_board = max_pop > 0 and (effective_cur_pop > max_pop or len(field_units) > max_pop)
        allow_live_sell_field = (len(field_units) > 1) and (over_pop_board or bench_full)
        sell_field_mask = [
            allow_live_sell_field
            and (field_centers[i] is not None)
            and (not bool(field_units[i].get("unsellable", False)))
            and (f"sell_field:{i}" not in drag_blocks)
            and (not _is_action_suppressed(suppressed_actions, f"v3_sell_field:{i}"))
            for i in range(len(field_units))
        ]
        sell_bench_mask = [
            (bench_centers[i] is not None)
            and (not bool(bench_units[i].get("unsellable", False)))
            and (f"sell_bench:{i}" not in drag_blocks)
            and (not _is_action_suppressed(suppressed_actions, f"v3_sell_bench:{i}"))
            for i in range(len(bench_units))
        ]

        def _can_equip_pair(bi: int, ui_idx: int) -> bool:
            if not bag_equippable_flags[bi]:
                return False
            if bag_centers[bi] is None or field_centers[ui_idx] is None:
                return False
            u = field_units[ui_idx]
            if bool(u.get("equipment_locked", False)):
                return False
            if len(u.get("equipped_items") or ()) >= 3:
                return False
            if f"equip:{bi}->{ui_idx}" in drag_blocks:
                return False
            if (str(bag_items[bi]), str(u.get("role_name") or "")) in equip_item_role_blocks:
                return False
            if _is_action_suppressed(suppressed_actions, f"v3_equip:{bi}->{ui_idx}"):
                return False
            if equipment_mgr is not None:
                fc_xy = field_centers[ui_idx]
                if fc_xy is not None:
                    suspect_full = getattr(equipment_mgr, "suspect_full", None) or getattr(equipment_mgr, "_suspect_full", None) or ()
                    if suspect_full:
                        grid_pt = (int(round(fc_xy[0] / 20.0)) * 20, int(round(fc_xy[1] / 20.0)) * 20)
                        if grid_pt in suspect_full:
                            return False
                slot_ref = field_slot_refs[ui_idx] if ui_idx < len(field_slot_refs) else None
                if slot_ref is not None and callable(getattr(equipment_mgr, "is_slot_full_non_basic", None)):
                    try:
                        if equipment_mgr.is_slot_full_non_basic(slot_ref):
                            return False
                    except Exception:
                        pass
            if equipment_mgr is not None and callable(getattr(equipment_mgr, "can_equip_item_on_role", None)):
                try:
                    ok = equipment_mgr.can_equip_item_on_role(
                        bag_items[bi],
                        str(u.get("role_name") or ""),
                        policy_engine=policy_engine,
                        equipped_items=u.get("equipped_items") or (),
                    )
                    if not ok:
                        return False
                except TypeError:
                    try:
                        if not equipment_mgr.can_equip_item_on_role(bag_items[bi], str(u.get("role_name") or "")):
                            return False
                    except Exception:
                        pass
                except Exception:
                    pass
            return True

        equip_mask = [
            [_can_equip_pair(bi, ui_idx) for ui_idx in range(len(field_units))]
            for bi in range(len(bag_items))
        ]
        wrench_detach_mask = [
            (wrench_center is not None)
            and (free_bag_slots >= 2)
            and (field_centers[ui_idx] is not None)
            and (not bool(field_units[ui_idx].get("equipment_locked", False)))
            and (len(field_units[ui_idx].get("equipped_items", ())) > 0)
            and (str(field_units[ui_idx].get("role_name") or "").strip() not in wrench_role_blocks)
            and (f"wrench_detach:{ui_idx}" not in drag_blocks)
            and (not _is_action_suppressed(suppressed_actions, f"v3_wrench_detach:{ui_idx}"))
            for ui_idx in range(len(field_units))
        ]
        allow_buy_exp = False
        allow_refresh = False
        allow_lock = False
        allow_end_prep = btn_battle is not None
    else:
        buy_slot_mask = [False] * len(shop_slots)
        deploy_mask = [False] * len(bench_units)
        retract_mask = [False] * len(field_units)
        swap_mask = [False] * len(field_units)
        sell_field_mask = [False] * len(field_units)
        sell_bench_mask = [False] * len(bench_units)
        equip_mask = [[False] * len(field_units) for _ in range(len(bag_items))]
        wrench_detach_mask = [False] * len(field_units)
        allow_buy_exp = False
        allow_refresh = False
        allow_lock = False
        allow_end_prep = False

    modal_pick_mask = [(modal_centers[i] is not None) for i in range(len(modal_options))]
    recent_modal_refreshes = sum(1 for h in list(action_history[-2:]) if str(h.get("type") or "") == "modal_refresh")
    allow_modal_refresh = (
        (affordance == "card_modal_pick")
        and (btn_refresh is not None)
        and any(modal_pick_mask)
        and (recent_modal_refreshes == 0)
        and (not _is_action_suppressed(suppressed_actions, "v3_modal_refresh"))
        and (not _is_action_suppressed(suppressed_actions, "modal_refresh"))
    )
    raw_mask = {
        "affordance": affordance,
        "buy_exp": allow_buy_exp,
        "refresh_shop": allow_refresh,
        "toggle_shop_lock": allow_lock,
        "modal_refresh": allow_modal_refresh,
        "end_prep": allow_end_prep,
        "buy_slot": buy_slot_mask,
        "sell_field": sell_field_mask,
        "sell_bench": sell_bench_mask,
        "deploy": deploy_mask,
        "retract": retract_mask,
        "swap_zone": swap_mask,
        "wrench_detach": wrench_detach_mask,
        "modal_pick": modal_pick_mask,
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
    bosses_raw = None
    if match_state is not None:
        bosses_raw = getattr(match_state, "match_bosses", None) or getattr(match_state, "bosses", None)
    if not bosses_raw:
        bosses_raw = extra.get("match_bosses") or extra.get("bosses")
    try:
        if bosses_raw and any(str(b or "").strip() for b in bosses_raw):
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

    raw_affixes = None
    if match_state is not None:
        raw_affixes = getattr(match_state, "enemy_affixes", None) or getattr(match_state, "affixes", None)
    if not raw_affixes:
        raw_affixes = extra.get("enemy_affixes") or extra.get("affixes") or ()
    affixes_live = [str(a).strip() for a in raw_affixes if str(a or "").strip()]
    bosses_live = [str(b).strip() for b in (bosses_raw or ()) if str(b or "").strip()]
    account_profile = _load_live_account_profile(extra)
    difficulty = str((getattr(match_state, "difficulty", None) if match_state is not None else None) or extra.get("difficulty") or "A8_20")

    obs: Dict[str, Any] = {
        "affordance": affordance,
        "ui_layer": ui_layer,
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
        "free_refreshes": free_refreshes_live,
        "reroll_cost": reroll_cost_live,
        "buy_exp_cost": buy_exp_cost_live,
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
        "ui_layer": ui_layer,
        "btn_buy_exp": btn_buy_exp,
        "btn_buy_exp_det": btn_buy_exp_det,
        "btn_refresh": btn_refresh,
        "btn_refresh_det": btn_refresh_det,
        "btn_gold": btn_gold,
        "btn_gold_det": btn_gold_det,
        "btn_battle": btn_battle,
        "btn_battle_det": btn_battle_det,
        "btn_confirm": btn_confirm,
        "btn_confirm_det": btn_confirm_det,
        "btn_lock": btn_lock,
        "btn_lock_det": btn_lock_det,
        "shop_centers": shop_centers,
        "shop_dets": shop_dets,
        "field_centers": field_centers,
        "bench_centers": bench_centers,
        "bag_centers": bag_centers,
        "modal_centers": modal_centers,
        "modal_dets": modal_dets,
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
    """Lazy-loaded ONNX inference bridge with Two-Layer UI Parity, Shadow Mode, and Safe Fallback."""

    def __init__(self, settings: Any = None, onnx_path: Optional[Path] = None) -> None:
        self._settings = settings
        self._onnx_path_override = Path(onnx_path) if onnx_path is not None else None
        self._runner: Optional[UnifiedPolicyV3OnnxRunner] = None
        self._load_attempted: bool = False
        self._action_history: List[Dict[str, Any]] = []
        self._active_round_key: str = ""
        self._mineral_batch_attempts: Dict[str, int] = {}
        self._round_drag_attempts: Dict[str, int] = {}
        self._round_buy_attempts: Dict[Tuple[int, str], int] = {}
        self._round_buy_exp_blocked: bool = False
        self._last_buy_exp_state: Optional[Tuple[str, int, int, int]] = None
        self._last_equip_attempt: Optional[Dict[str, Any]] = None
        self._round_blocked_equip_item_roles: Set[Tuple[str, str]] = set()
        self._round_retracted_roles: Set[str] = set()
        self._round_swapped_roles: Set[str] = set()
        self._round_equipped_roles: Set[str] = set()
        self._last_shop_open_ts: float = 0.0
        self._clickable_defer_count: int = 0
        self.last_shadow: Optional[Dict[str, Any]] = None

    def reset_history(self) -> None:
        self._action_history.clear()
        self._active_round_key = ""
        self._mineral_batch_attempts.clear()
        self._round_drag_attempts.clear()
        self._round_buy_attempts.clear()
        self._round_buy_exp_blocked = False
        self._last_buy_exp_state = None
        self._last_equip_attempt = None
        self._round_blocked_equip_item_roles.clear()
        self._round_retracted_roles.clear()
        self._round_swapped_roles.clear()
        self._round_equipped_roles.clear()
        self._last_shop_open_ts = 0.0
        self._clickable_defer_count = 0
        self.last_shadow = None

    def _sync_round_tracking(self, stage_id: str, round_idx: int) -> str:
        rk = f"{stage_id}:{round_idx}"
        if rk != self._active_round_key:
            self._active_round_key = rk
            self._round_drag_attempts.clear()
            self._round_buy_attempts.clear()
            self._round_buy_exp_blocked = False
            self._last_buy_exp_state = None
            self._last_equip_attempt = None
            self._round_blocked_equip_item_roles.clear()
            self._round_retracted_roles.clear()
            self._round_swapped_roles.clear()
            self._round_equipped_roles.clear()
            self._clickable_defer_count = 0
        return rk

    def _check_stagnant_feedback(
        self,
        ctx: PerceptionContext,
        state_id: StateID,
        *,
        board_ledger: Any = None,
        equipment_mgr: Any = None,
    ) -> None:
        """Detect single-frame no-op buy_exp or bounced equip drags and immediately suppress repeats."""
        extra = ctx.extra_info if isinstance(getattr(ctx, "extra_info", None), dict) else {}
        if self._last_buy_exp_state is not None and state_id == StateID.SHOP_DECISION:
            prev_rk, prev_gold, prev_lvl, prev_exp = self._last_buy_exp_state
            self._last_buy_exp_state = None
            if prev_rk == self._active_round_key:
                gold_now = int(ctx.gold if ctx.gold is not None else (getattr(board_ledger, "current_gold", 0) or 0))
                max_pop_now = int(ctx.max_pop if ctx.max_pop is not None else (getattr(board_ledger, "max_capacity", 3) or 3))
                lvl_now = max(1, min(10, int(extra.get("level", max_pop_now) or max_pop_now)))
                exp_now = int(extra.get("exp", getattr(board_ledger, "current_exp", 0) if board_ledger is not None else 0) or 0)
                if gold_now >= prev_gold and lvl_now <= prev_lvl and exp_now <= prev_exp:
                    self._round_buy_exp_blocked = True
                    logger.info(
                        "UnifiedPolicyV3 suppressed buy_exp for rest of round %s (stagnant gold=%d->%d level=%d->%d exp=%d->%d).",
                        self._active_round_key, prev_gold, gold_now, prev_lvl, lvl_now, prev_exp, exp_now,
                    )
        if self._last_equip_attempt is not None and state_id == StateID.COMBAT:
            prev_eq = self._last_equip_attempt
            self._last_equip_attempt = None
            if prev_eq.get("round_key") == self._active_round_key:
                cur_bag_names: List[str] = []
                for det in _iter_right_bag_slot_item_dets(ctx, board_ledger=board_ledger):
                    nm = extract_slot_role_name(det) or str(det.get("item_name", "") or "").strip()
                    if nm and equipment_mgr is not None and callable(getattr(equipment_mgr, "resolve_equipment_name", None)):
                        try:
                            nm = equipment_mgr.resolve_equipment_name(nm) or nm
                        except Exception:
                            pass
                    if nm and (_is_strictly_equippable_item(nm) or is_wrench_item(nm)):
                        cur_bag_names.append(nm)
                prev_item = str(prev_eq.get("item_name") or "")
                prev_role = str(prev_eq.get("role_name") or "")
                prev_bi = int(prev_eq.get("bag_idx", -1))
                prev_ui = int(prev_eq.get("unit_idx", -1))
                prev_cnt = int(prev_eq.get("bag_count", 0))
                still_present = (
                    len(cur_bag_names) >= prev_cnt
                    and prev_item
                    and (
                        (0 <= prev_bi < len(cur_bag_names) and cur_bag_names[prev_bi] == prev_item)
                        or (prev_item in cur_bag_names)
                    )
                )
                if still_present:
                    dkey = f"equip:{prev_bi}->{prev_ui}"
                    self._round_drag_attempts[dkey] = max(2, self._round_drag_attempts.get(dkey, 0) + 1)
                    if prev_item and prev_role:
                        self._round_blocked_equip_item_roles.add((prev_item, prev_role))
                    logger.info(
                        "UnifiedPolicyV3 detected bounced equip %s (item=%s role=%s); blocking repeat this round.",
                        dkey, prev_item, prev_role,
                    )

    def _get_blocked_drag_keys(self) -> Set[str]:
        return {k for k, cnt in self._round_drag_attempts.items() if cnt >= 2}

    def _get_blocked_buy_keys(self) -> Set[Tuple[int, str]]:
        return {k for k, cnt in self._round_buy_attempts.items() if cnt >= 2}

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
        equipment_mgr: Any = None,
        policy_engine: Any = None,
    ) -> Optional[Dict[str, Any]]:
        runner = self._ensure_runner()
        if runner is None:
            return None
        extra = ctx.extra_info if isinstance(getattr(ctx, "extra_info", None), dict) else {}
        stage_id = str((getattr(match_state, "stage", None) if match_state is not None else None) or extra.get("stage", "1-1") or "1-1")
        _, round_idx = _parse_stage_plane_round(stage_id)
        self._sync_round_tracking(stage_id, round_idx)

        up = self._get_up_settings()
        enforce_guards = bool(getattr(up, "enforce_hard_guardrails", True)) if up is not None else True
        obs, ui_targets = build_live_v3_observation(
            ctx,
            state_id,
            board_ledger=board_ledger,
            match_state=match_state,
            active_rules=active_rules,
            equipment_mgr=equipment_mgr,
            policy_engine=policy_engine,
            action_history=self._action_history,
            blocked_drag_keys=self._get_blocked_drag_keys(),
            blocked_buy_keys=self._get_blocked_buy_keys(),
            blocked_buy_exp=self._round_buy_exp_blocked,
            blocked_equip_item_roles=self._round_blocked_equip_item_roles,
            blocked_retracted_roles=self._round_retracted_roles,
            blocked_swapped_roles=self._round_swapped_roles,
            blocked_wrench_roles=self._round_equipped_roles,
        )
        if obs["affordance"] in ("combat_wait", "abstain_unknown"):
            return None
        if obs["affordance"] == "card_modal_pick" and not any((obs.get("affordance_mask") or {}).get("modal_pick") or ()):
            return None

        t0 = time.perf_counter()
        feed = encode_observation_to_v3_tensors(
            obs,
            objective_rule_vec=obs.get("objective_rule_features"),
            boss_feature_vec=obs.get("boss_feature_vec"),
            forbidden_roles=set(forbidden_roles or ()),
            enforce_hard_guardrails=enforce_guards,
        )
        mask_arr = feed.get("action_mask")
        if mask_arr is not None and float(np.sum(mask_arr)) <= 0.0:
            return None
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
            "ui_layer": obs.get("ui_layer"),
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
        equipment_mgr: Any = None,
        policy_engine: Any = None,
    ) -> Optional[Dict[str, Any]]:
        """Read-only shadow inference attached to ctx.extra_info['unified_v3_shadow']."""
        try:
            pred = self.infer(
                ctx,
                state_id,
                board_ledger=board_ledger,
                match_state=match_state,
                active_rules=active_rules,
                equipment_mgr=equipment_mgr,
                policy_engine=policy_engine,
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
        equipment_mgr: Any = None,
        policy_engine: Any = None,
    ) -> Optional[ActionResult]:
        """Execute V3 action on live ActionExecutor using strict two-layer UI alignment; return None to fall back safely."""
        if not is_unified_v3_active(self._settings):
            return None
        if state_id in _LIFECYCLE_PASSTHROUGH_STATES:
            return None
        if state_id == StateID.ENV_SELECT and not ctx.get_detections("card_env"):
            return None

        extra = ctx.extra_info if isinstance(getattr(ctx, "extra_info", None), dict) else {}
        suppressed = _extract_suppressed_actions(extra)
        stage_id = str((getattr(match_state, "stage", None) if match_state is not None else None) or extra.get("stage", "1-1") or "1-1")

        # Layer-specific live pre-checks before running ONNX
        if state_id == StateID.SHOP_DECISION:
            if _is_shop_overlay_special_modal(ctx, board_ledger=board_ledger, policy_engine=policy_engine):
                return None
            if board_ledger is not None:
                if hasattr(board_ledger, "mark_shop_visited"):
                    try:
                        board_ledger.mark_shop_visited(stage_id)
                    except Exception:
                        pass
                else:
                    board_ledger.round_shop_opened = True
                if hasattr(board_ledger, "sync_from_perception"):
                    try:
                        board_ledger.sync_from_perception(ctx)
                    except Exception:
                        pass
        elif state_id == StateID.COMBAT:
            if _is_live_combat_active(ctx, extra):
                return None
            dets = getattr(ctx, "detections", None) or ()
            if any(isinstance(d, dict) and d.get("class_name") == "slot_special_shop" for d in dets):
                return None
            if board_ledger is not None and hasattr(board_ledger, "sync_from_perception"):
                try:
                    board_ledger.sync_from_perception(ctx)
                except Exception:
                    pass
            _, round_idx_live = _parse_stage_plane_round(stage_id)
            self._sync_round_tracking(stage_id, round_idx_live)
            self._check_stagnant_feedback(ctx, state_id, board_ledger=board_ledger, equipment_mgr=equipment_mgr)
            gold_now = int(ctx.gold if ctx.gold is not None else (getattr(board_ledger, "current_gold", 0) or 0))
            if (
                board_ledger is not None
                and not bool(getattr(board_ledger, "round_shop_opened", False))
                and gold_now >= 2
                and int(getattr(board_ledger, "shop_open_attempts", 0) or 0) < 2
                and (time.monotonic() - self._last_shop_open_ts) >= 2.5
                and not _is_action_suppressed(suppressed, "shop_open")
                and not _is_action_suppressed(suppressed, "v3_shop_open")
            ):
                btn_gold_det = _first_det(ctx, ("num_gold",))
                if btn_gold_det is not None:
                    if _click_det(executor, btn_gold_det, ctx):
                        self._last_shop_open_ts = time.monotonic()
                        if hasattr(board_ledger, "record_shop_open_click"):
                            try:
                                board_ledger.record_shop_open_click()
                            except Exception:
                                pass
                        try:
                            board_ledger.shop_open_attempts = int(getattr(board_ledger, "shop_open_attempts", 0) or 0) + 1
                            if board_ledger.shop_open_attempts >= 2:
                                board_ledger.round_shop_opened = True
                            board_ledger.needs_recheck_before_battle = True
                        except Exception:
                            pass
                        self._action_history.append({"type": "shop_open", "valid": True, "stage": stage_id})
                        if len(self._action_history) > 24:
                            self._action_history = self._action_history[-24:]
                        logger.info("UnifiedPolicyV3 live v3_shop_open gold=%d stage=%s", gold_now, stage_id)
                        return ActionResult(
                            success=True,
                            action_type="v3_shop_open",
                            next_state=StateID.SHOP_DECISION,
                            message=f"UnifiedPolicyV3 executed v3_shop_open (gold={gold_now})",
                        )
                    return None
                logger.info("UnifiedPolicyV3 deferred COMBAT step to CombatStateNode to open shop first (num_gold missing).")
                return None

        if state_id != StateID.COMBAT:
            _, round_idx_live = _parse_stage_plane_round(stage_id)
            self._sync_round_tracking(stage_id, round_idx_live)
            self._check_stagnant_feedback(ctx, state_id, board_ledger=board_ledger, equipment_mgr=equipment_mgr)

        pred = self.infer(
            ctx,
            state_id,
            board_ledger=board_ledger,
            match_state=match_state,
            active_rules=active_rules,
            forbidden_roles=forbidden_roles,
            equipment_mgr=equipment_mgr,
            policy_engine=policy_engine,
        )
        if pred is None:
            return None

        up = self._get_up_settings()
        min_conf = float(getattr(up, "min_confidence", 0.15) or 0.15)
        summary = {k: v for k, v in pred.items() if k not in ("obs", "ui_targets")}
        self.last_shadow = summary
        if isinstance(extra, dict):
            extra["unified_v3_shadow"] = summary

        if float(pred["confidence"]) < min_conf:
            logger.info("UnifiedPolicyV3 confidence %.3f < %.3f; falling back to legacy node.", pred["confidence"], min_conf)
            return None

        act = pred["action"]
        atype = str(act.get("type") or "")
        ui = pred["ui_targets"]
        obs = pred["obs"]
        ui_layer = str(obs.get("ui_layer") or "")
        res_wh = tuple(ui.get("resolution") or (1920, 1080))
        executed = False
        desc = atype

        def _mark_recheck() -> None:
            if board_ledger is not None:
                try:
                    board_ledger.needs_recheck_before_battle = True
                except Exception:
                    pass

        def _try_click_battle() -> Optional[ActionResult]:
            battle_target = ui.get("btn_battle_det") or ui.get("btn_battle")
            if battle_target is None:
                return None
            battle_det = battle_target if isinstance(battle_target, Mapping) else {"center": battle_target}
            try:
                from core.state_machine.subtasks.ocr_guards import extract_detection_ocr_text, is_btn_battle_in_action
                if is_btn_battle_in_action(dict(battle_det), ctx):
                    return ActionResult(
                        success=True,
                        action_type="combat_in_progress",
                        next_state=state_id,
                        message="UnifiedPolicyV3 detected btn_battle in action; waiting",
                    )
                btn_ocr_txt = "".join(str(extract_detection_ocr_text(dict(battle_det), ctx) or "").split())
            except Exception:
                btn_ocr_txt = ""
            if not _click_det(executor, battle_det, ctx):
                return None
            try:
                from core.season.repository import get_data_repository
                combat_kw = get_data_repository().get_ui_keywords("combat") or {}
                protag_kws = combat_kw.get("protagonist_entry_keywords") or ()
                if btn_ocr_txt and any(kw and kw in btn_ocr_txt for kw in protag_kws):
                    return ActionResult(
                        success=True,
                        next_state=StateID.PROTAGONIST_SELECT,
                        action_type="enter_protagonist_select",
                        message="UnifiedPolicyV3 clicked protagonist select entry; keeping round unchanged",
                    )
            except Exception:
                pass
            if board_ledger is not None:
                cur_stg = str(obs.get("stage_id") or "").strip()
                if hasattr(board_ledger, "record_combat_started"):
                    try:
                        board_ledger.record_combat_started(cur_stg)
                    except Exception:
                        pass
                if hasattr(board_ledger, "advance_round_on_combat"):
                    try:
                        board_ledger.advance_round_on_combat()
                    except Exception:
                        pass
            if match_state is not None and str(getattr(match_state, "stage", "") or "").strip() == "3-7":
                if hasattr(match_state, "mark_match_ended"):
                    try:
                        match_state.mark_match_ended("stage_3_7_final_battle")
                    except Exception:
                        pass
            return ActionResult(
                success=True,
                action_type="v3_end_prep",
                next_state=state_id,
                message=f"UnifiedPolicyV3 executed v3_end_prep (conf={pred['confidence']:.3f}, {pred['latency_ms']:.2f}ms)",
            )

        try:
            if _is_action_suppressed(suppressed, f"v3_{atype}") or _is_action_suppressed(suppressed, atype):
                logger.info("UnifiedPolicyV3 action %s suppressed by ProgressWatchdog; falling back to legacy node.", atype)
                return None

            if atype == "buy_slot" and ui_layer == "shop_overlay":
                idx = int(act.get("slot_idx", -1))
                centers = ui["shop_centers"]
                shop_dets = ui.get("shop_dets") or ()
                slots = obs.get("shop_slots") or ()
                if 0 <= idx < len(centers) and centers[idx] is not None and idx < len(slots):
                    rname = str(slots[idx].get("role_name") or "")
                    cost_c = int(slots[idx].get("cost", 1) or 1)
                    allow_merge = _can_immediate_merge(rname, obs.get("field_units") or (), obs.get("bench_units") or ())
                    target_det = shop_dets[idx] if idx < len(shop_dets) and shop_dets[idx] is not None else centers[idx]
                    if _click_det(executor, target_det, ctx):
                        bkey = (idx, rname)
                        self._round_buy_attempts[bkey] = self._round_buy_attempts.get(bkey, 0) + 1
                        if board_ledger is not None:
                            if hasattr(board_ledger, "record_shop_buy"):
                                try:
                                    board_ledger.record_shop_buy(rname, cost=cost_c, allow_merge=allow_merge)
                                except TypeError:
                                    try:
                                        board_ledger.record_shop_buy(rname, cost=cost_c)
                                    except Exception:
                                        pass
                                except Exception:
                                    pass
                            else:
                                try:
                                    board_ledger.current_gold = max(0, int(getattr(board_ledger, "current_gold", 0) or 0) - cost_c)
                                except Exception:
                                    pass
                        executed, desc = True, f"v3_buy_slot:{idx}"
            elif atype == "buy_exp" and ui_layer == "shop_overlay" and (ui.get("btn_buy_exp_det") is not None or ui.get("btn_buy_exp") is not None):
                if _click_det(executor, ui.get("btn_buy_exp_det") or ui.get("btn_buy_exp"), ctx):
                    self._last_buy_exp_state = (
                        self._active_round_key,
                        int(obs.get("gold", 0) or 0),
                        int(obs.get("level", 1) or 1),
                        int(obs.get("exp", 0) or 0),
                    )
                    if board_ledger is not None:
                        try:
                            exp_cost = int(obs.get("buy_exp_cost", 4) or 4)
                            board_ledger.current_gold = max(0, int(getattr(board_ledger, "current_gold", 0) or 0) - exp_cost)
                        except Exception:
                            pass
                    executed, desc = True, "v3_buy_exp"
            elif atype == "refresh_shop" and ui_layer == "shop_overlay" and (ui.get("btn_refresh_det") is not None or ui.get("btn_refresh") is not None):
                if _click_det(executor, ui.get("btn_refresh_det") or ui.get("btn_refresh"), ctx):
                    self._round_buy_attempts.clear()
                    if board_ledger is not None and int(obs.get("free_refreshes", 0) or 0) <= 0:
                        try:
                            rcost = int(obs.get("reroll_cost", 2) or 2)
                            board_ledger.current_gold = max(0, int(getattr(board_ledger, "current_gold", 0) or 0) - rcost)
                        except Exception:
                            pass
                    executed, desc = True, "v3_refresh_shop"
            elif atype == "toggle_shop_lock" and ui_layer == "shop_overlay" and (ui.get("btn_lock_det") is not None or ui.get("btn_lock") is not None):
                if _click_det(executor, ui.get("btn_lock_det") or ui.get("btn_lock"), ctx):
                    executed, desc = True, "v3_toggle_shop_lock"
            elif atype == "deploy" and ui_layer == "board_prep":
                idx = int(act.get("index", -1))
                bc = ui["bench_centers"]
                b_units = obs.get("bench_units") or ()
                if 0 <= idx < len(bc) and bc[idx] is not None:
                    rname = str(b_units[idx].get("role_name") or "") if idx < len(b_units) else ""
                    prow = _resolve_preferred_row(rname)
                    target_xy = ui["open_back_center"] if prow == "back" else ui["open_front_center"]
                    if _safe_drag(executor, bc[idx], target_xy, res_wh):
                        dkey = f"deploy:{idx}"
                        self._round_drag_attempts[dkey] = self._round_drag_attempts.get(dkey, 0) + 1
                        if board_ledger is not None and hasattr(board_ledger, "record_deploy"):
                            try:
                                board_ledger.record_deploy(rname, bc[idx], target_xy, is_replacement=False)
                            except Exception:
                                pass
                        _mark_recheck()
                        executed, desc = True, f"v3_deploy:{idx}"
            elif atype == "retract" and ui_layer == "board_prep":
                idx = int(act.get("index", -1))
                fc = ui["field_centers"]
                f_units = obs.get("field_units") or ()
                if 0 <= idx < len(fc) and fc[idx] is not None and not (idx < len(f_units) and f_units[idx].get("unmovable")):
                    target_xy = ui["open_bench_center"]
                    if _safe_drag(executor, fc[idx], target_xy, res_wh):
                        dkey = f"retract:{idx}"
                        self._round_drag_attempts[dkey] = self._round_drag_attempts.get(dkey, 0) + 1
                        rname = str(f_units[idx].get("role_name") or "").strip() if idx < len(f_units) else ""
                        if rname:
                            self._round_retracted_roles.add(rname)
                        if board_ledger is not None and hasattr(board_ledger, "record_retract"):
                            try:
                                board_ledger.record_retract(rname, from_pos=fc[idx], to_pos=target_xy)
                            except Exception:
                                pass
                        _mark_recheck()
                        executed, desc = True, f"v3_retract:{idx}"
            elif atype == "swap_zone" and ui_layer == "board_prep":
                idx = int(act.get("index", -1))
                fc = ui["field_centers"]
                f_units = obs.get("field_units") or ()
                if 0 <= idx < len(fc) and fc[idx] is not None and not (idx < len(f_units) and f_units[idx].get("unmovable")):
                    cur_zone = str(f_units[idx].get("zone", "front") or "front").lower() if idx < len(f_units) else "front"
                    rname = str(f_units[idx].get("role_name") or "") if idx < len(f_units) else ""
                    target_xy = ui["open_back_center"] if cur_zone == "front" else ui["open_front_center"]
                    if _safe_drag(executor, fc[idx], target_xy, res_wh):
                        dkey = f"swap_zone:{idx}"
                        self._round_drag_attempts[dkey] = self._round_drag_attempts.get(dkey, 0) + 1
                        if rname:
                            self._round_swapped_roles.add(rname)
                        if board_ledger is not None and hasattr(board_ledger, "record_field_swap"):
                            try:
                                board_ledger.record_field_swap(fc[idx], target_xy, role_name=rname)
                            except Exception:
                                pass
                        _mark_recheck()
                        executed, desc = True, f"v3_swap_zone:{idx}"
            elif atype == "sell_field" and ui_layer == "board_prep":
                idx = int(act.get("index", -1))
                fc = ui["field_centers"]
                f_units = obs.get("field_units") or ()
                if 0 <= idx < len(fc) and fc[idx] is not None and not (idx < len(f_units) and f_units[idx].get("unsellable")):
                    sz = ui["sell_zone_center"]
                    if _safe_drag(executor, fc[idx], sz, res_wh):
                        dkey = f"sell_field:{idx}"
                        self._round_drag_attempts[dkey] = self._round_drag_attempts.get(dkey, 0) + 1
                        if board_ledger is not None and hasattr(board_ledger, "record_shop_sell"):
                            try:
                                rname = str(f_units[idx].get("role_name") or "") if idx < len(f_units) else ""
                                board_ledger.record_shop_sell(rname, from_pos=fc[idx])
                            except Exception:
                                pass
                        _mark_recheck()
                        executed, desc = True, f"v3_sell_field:{idx}"
            elif atype == "sell_bench" and ui_layer == "board_prep":
                idx = int(act.get("index", -1))
                bc = ui["bench_centers"]
                b_units = obs.get("bench_units") or ()
                if 0 <= idx < len(bc) and bc[idx] is not None and not (idx < len(b_units) and b_units[idx].get("unsellable")):
                    sz = ui["sell_zone_center"]
                    if _safe_drag(executor, bc[idx], sz, res_wh):
                        dkey = f"sell_bench:{idx}"
                        self._round_drag_attempts[dkey] = self._round_drag_attempts.get(dkey, 0) + 1
                        if board_ledger is not None and hasattr(board_ledger, "record_shop_sell"):
                            try:
                                rname = str(b_units[idx].get("role_name") or "") if idx < len(b_units) else ""
                                board_ledger.record_shop_sell(rname, from_pos=bc[idx])
                            except Exception:
                                pass
                        _mark_recheck()
                        executed, desc = True, f"v3_sell_bench:{idx}"
            elif atype == "wrench_detach" and ui_layer == "board_prep":
                ui_idx = int(act.get("unit_idx", -1))
                fc = ui["field_centers"]
                wc = ui.get("wrench_center")
                f_units = obs.get("field_units") or ()
                if wc is not None and 0 <= ui_idx < len(fc) and fc[ui_idx] is not None and not (ui_idx < len(f_units) and f_units[ui_idx].get("equipment_locked")):
                    if _safe_drag(executor, wc, fc[ui_idx], res_wh):
                        dkey = f"wrench_detach:{ui_idx}"
                        self._round_drag_attempts[dkey] = self._round_drag_attempts.get(dkey, 0) + 1
                        if equipment_mgr is not None and hasattr(equipment_mgr, "clear_role_equipment_memory"):
                            try:
                                rname = str(f_units[ui_idx].get("role_name") or "") if ui_idx < len(f_units) else ""
                                equipment_mgr.clear_role_equipment_memory(rname, center=fc[ui_idx], policy=policy_engine)
                            except Exception:
                                pass
                        _mark_recheck()
                        executed, desc = True, f"v3_wrench_detach:{ui_idx}"
            elif atype == "end_prep":
                if ui_layer == "shop_overlay":
                    # In shop overlay, end_prep means "done shopping -> fold shop back to board_prep"
                    if ui.get("btn_gold_det") is not None or ui.get("btn_gold") is not None:
                        if _click_det(executor, ui.get("btn_gold_det") or ui.get("btn_gold"), ctx):
                            if board_ledger is not None:
                                try:
                                    board_ledger.last_shop_exit_gold = int(getattr(board_ledger, "current_gold", 0) or 0)
                                except Exception:
                                    pass
                            executed, desc = True, "v3_shop_close"
                    elif ui.get("btn_battle_det") is not None or ui.get("btn_battle") is not None:
                        battle_res = _try_click_battle()
                        if battle_res is None:
                            return None
                        if battle_res.action_type in ("combat_in_progress", "enter_protagonist_select"):
                            return battle_res
                        executed, desc = True, battle_res.action_type
                elif ui_layer == "board_prep" and (ui.get("btn_battle_det") is not None or ui.get("btn_battle") is not None):
                    # Clickable boxes (armament/treasure boxes) should be opened before battle
                    if (
                        _has_clickable_special_item(ctx, board_ledger=board_ledger)
                        and self._clickable_defer_count < 2
                        and not _is_action_suppressed(suppressed, "click_item")
                    ):
                        self._clickable_defer_count += 1
                        logger.info("UnifiedPolicyV3 deferred end_prep to CombatStateNode to open clickable special item.")
                        return None
                    # Defer end_prep to CombatStateNode when dropped minerals exist (bounded per round)
                    if (
                        _extract_mineral_centers(ctx)
                        and self._mineral_batch_attempts.get(self._active_round_key, 0) < 2
                        and not _is_action_suppressed(suppressed, "mineral_pickup")
                    ):
                        self._mineral_batch_attempts[self._active_round_key] = self._mineral_batch_attempts.get(self._active_round_key, 0) + 1
                        logger.info("UnifiedPolicyV3 deferred end_prep to CombatStateNode to pick dropped minerals.")
                        return None
                    # Never end prep prematurely when legal non-blacklisted deployable bench units remain
                    legal_deploy = any(bool(x) for x in ((obs.get("affordance_mask") or {}).get("deploy") or ()))
                    if int(obs.get("current_pop", 0) or 0) < int(obs.get("max_pop", 0) or 0) and legal_deploy:
                        logger.info("UnifiedPolicyV3 deferred end_prep to legacy deploy node (open pop slot with legal bench unit).")
                        return None
                    battle_res = _try_click_battle()
                    if battle_res is None:
                        return None
                    if battle_res.action_type in ("combat_in_progress", "enter_protagonist_select"):
                        return battle_res
                    executed, desc = True, battle_res.action_type
            elif atype == "modal_pick":
                idx = int(act.get("index", -1))
                centers = ui["modal_centers"]
                modal_dets = ui.get("modal_dets") or ()
                if 0 <= idx < len(centers) and centers[idx] is not None:
                    cx, cy = centers[idx]
                    modal_target = modal_dets[idx] if idx < len(modal_dets) and modal_dets[idx] is not None else (cx, cy)
                    if _click_det(executor, modal_target, ctx):
                        cbtn = ui.get("btn_confirm")
                        cbtn_target = ui.get("btn_confirm_det") or cbtn
                        if cbtn is not None and (abs(cbtn[0] - cx) + abs(cbtn[1] - cy) > 20):
                            _click_det(executor, cbtn_target, ctx)
                        executed, desc = True, f"v3_modal_pick:{idx}"
            elif atype == "modal_refresh" and (ui.get("btn_refresh_det") is not None or ui.get("btn_refresh") is not None):
                if _click_det(executor, ui.get("btn_refresh_det") or ui.get("btn_refresh"), ctx):
                    executed, desc = True, "v3_modal_refresh"
            elif atype == "confirm_advance" and (ui.get("btn_confirm_det") is not None or ui.get("btn_confirm") is not None):
                if _click_det(executor, ui.get("btn_confirm_det") or ui.get("btn_confirm"), ctx):
                    executed, desc = True, "v3_confirm_advance"
            elif atype == "equip" and ui_layer == "board_prep":
                bi = int(act.get("bag_idx", -1))
                ui_idx = int(act.get("unit_idx", -1))
                bc, fc = ui["bag_centers"], ui["field_centers"]
                f_units = obs.get("field_units") or ()
                b_items = obs.get("bag_items") or ()
                if (
                    0 <= bi < len(bc) and 0 <= ui_idx < len(fc)
                    and bc[bi] is not None and fc[ui_idx] is not None
                    and not (ui_idx < len(f_units) and f_units[ui_idx].get("equipment_locked"))
                ):
                    if _safe_drag(executor, bc[bi], fc[ui_idx], res_wh):
                        dkey = f"equip:{bi}->{ui_idx}"
                        self._round_drag_attempts[dkey] = self._round_drag_attempts.get(dkey, 0) + 1
                        iname = str(b_items[bi] or "") if bi < len(b_items) else ""
                        rname = str(f_units[ui_idx].get("role_name") or "").strip() if ui_idx < len(f_units) else ""
                        if rname:
                            self._round_equipped_roles.add(rname)
                        self._last_equip_attempt = {
                            "round_key": self._active_round_key,
                            "bag_idx": bi,
                            "unit_idx": ui_idx,
                            "item_name": iname,
                            "role_name": rname,
                            "bag_count": len(b_items),
                        }
                        if equipment_mgr is not None and callable(getattr(equipment_mgr, "record_recent_equip", None)) and rname and iname:
                            try:
                                equipment_mgr.record_recent_equip(rname, iname)
                            except Exception:
                                pass
                        _mark_recheck()
                        executed, desc = True, f"v3_equip:{bi}->{ui_idx}"
        except Exception as exc:
            logger.warning("UnifiedPolicyV3 live execution failed (%s), falling back to legacy node: %s", atype, exc)
            return None

        if not executed:
            return None

        self._action_history.append({
            "type": atype,
            "desc": desc,
            "ui_layer": ui_layer,
            "valid": True,
            "gold": int(obs.get("gold", 0) or 0),
            "hp": int(obs.get("hp", 100) or 100),
            "level": int(obs.get("level", 1) or 1),
        })
        if len(self._action_history) > 24:
            self._action_history = self._action_history[-24:]

        target_detail = ""
        if atype == "buy_slot":
            s_i = int(act.get("slot_idx", -1))
            s_slots = obs.get("shop_slots") or ()
            if 0 <= s_i < len(s_slots):
                target_detail = str(s_slots[s_i].get("role_name") or "")
        elif atype in ("deploy", "sell_bench"):
            b_i = int(act.get("index", -1))
            b_u = obs.get("bench_units") or ()
            if 0 <= b_i < len(b_u):
                target_detail = str(b_u[b_i].get("role_name") or "")
        elif atype in ("retract", "swap_zone", "sell_field", "wrench_detach"):
            f_i = int(act.get("unit_idx", act.get("index", -1)))
            f_u = obs.get("field_units") or ()
            if 0 <= f_i < len(f_u):
                target_detail = str(f_u[f_i].get("role_name") or "")
        elif atype == "equip":
            b_i = int(act.get("bag_idx", -1))
            f_i = int(act.get("unit_idx", -1))
            b_it = obs.get("bag_items") or ()
            f_u = obs.get("field_units") or ()
            it_s = str(b_it[b_i]) if 0 <= b_i < len(b_it) else "?"
            r_s = str(f_u[f_i].get("role_name") or "") if 0 <= f_i < len(f_u) else "?"
            target_detail = f"{it_s}->{r_s}"
        logger.info(
            "UnifiedPolicyV3 live %s target=%s gold=%d pop=%d/%d conf=%.3f %.2fms",
            desc,
            target_detail or "-",
            int(obs.get("gold", 0) or 0),
            int(obs.get("current_pop", 0) or 0),
            int(obs.get("max_pop", 0) or 0),
            pred["confidence"],
            pred["latency_ms"],
        )

        return ActionResult(
            success=True,
            action_type=desc,
            next_state=state_id,
            message=f"UnifiedPolicyV3 executed {desc} (conf={pred['confidence']:.3f}, {pred['latency_ms']:.2f}ms)",
        )


__all__ = ["build_live_v3_observation", "UnifiedPolicyV3LiveBridge"]
