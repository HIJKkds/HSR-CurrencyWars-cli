# -*- coding: utf-8 -*-
"""Stateless UI geometry, OCR extraction, and slot-ownership helpers (zero strategy rules)."""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from core.infra.geometry import UILayoutAnchors
from core.season.fuzzy_matcher import best_window_ratio
from core.season.repository import get_data_repository
from core.settings import GLOBAL_SETTINGS
from core.state_machine._scorer.types import is_boss_preview_card
from core.state_machine.subtasks.interaction import get_ctx_resolution
from core.state_machine.subtasks.ocr_guards import (
    extract_detection_ocr_text,
    extract_slots_ocr_if_needed,
)

SHOP_SURFACE_REGULAR = "regular_shop"
SHOP_SURFACE_TRAIN = "train_shop"

_RE_INT = re.compile(r"\d+")
_NORM_BOSS_RE = re.compile(r"[\s\u00b7\u2022\u30fb\.\-_:：,，!！\?？\[\]【】()（）「」『』]+")


def det_center(det: Any) -> Tuple[float, float]:
    if not isinstance(det, dict):
        return (0.0, 0.0)
    center = det.get("center")
    if isinstance(center, (list, tuple)) and len(center) >= 2 and (center[0] or center[1]):
        return (float(center[0]), float(center[1]))
    box = det.get("box")
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        return ((float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5)
    return (0.0, 0.0)


def resolve_sell_anchor(ctx_obj: Any, settings: Any = None) -> Tuple[int, int]:
    cfg = settings or GLOBAL_SETTINGS
    res = getattr(ctx_obj, "resolution", (1920, 1080)) if ctx_obj else (1920, 1080)
    ok = isinstance(res, (tuple, list)) and len(res) >= 2
    screen_w = int(res[0]) if ok and res[0] > 0 else 1920
    screen_h = int(res[1]) if ok and res[1] > 0 else 1080
    sell_pos = UILayoutAnchors.get_anchor_pos(cfg.ui.bench_zone_sell_left, screen_w, screen_h)
    if sell_pos == (0, 0):
        return (
            int(cfg.ui.sell_zone_fallback_x_ratio * screen_w),
            int(cfg.ui.sell_zone_fallback_y_ratio * screen_h),
        )
    return sell_pos


def _obj_attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _slot_center_and_half_w(slot: Any) -> Tuple[float, float, float]:
    box = _obj_attr(slot, "box", None)
    center = _obj_attr(slot, "center", None)
    half_w = 0.0
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        half_w = abs(x2 - x1) * 0.5
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    elif isinstance(center, (list, tuple)) and len(center) >= 2:
        cx, cy = float(center[0]), float(center[1])
    else:
        return (0.0, 0.0, 0.0)
    return (cx, cy, half_w)


def resolve_item_owner_slot(
    item_det: Any,
    slots: Any,
    *,
    screen_w: int = 1920,
    screen_h: int = 1080,
) -> Optional[Any]:
    """Pure geometric association: map a slot_item detection to the nearest occupied unit slot."""
    if not isinstance(item_det, dict) or not slots:
        return None
    ix, iy = det_center(item_det)
    if ix == 0.0 and iy == 0.0:
        return None
    p_cfg = GLOBAL_SETTINGS.placement
    scale = max(0.25, float(screen_h or 1080) / 1080.0)
    y_min = float(p_cfg.equip_association_y_min) * scale
    y_max = float(p_cfg.equip_association_y_max) * scale
    hw_min = float(p_cfg.equip_half_width_min) * scale
    hw_margin = float(p_cfg.equip_half_width_margin) * scale

    best_owner: Optional[Any] = None
    best_dist_sq = float("inf")
    for slot in slots:
        if not bool(_obj_attr(slot, "is_occupied", False)):
            continue
        sx, sy, half_w = _slot_center_and_half_w(slot)
        if sx == 0.0 and sy == 0.0:
            continue
        dx = abs(ix - sx)
        dy = iy - sy
        allowed_x = max(hw_min, half_w + hw_margin)
        if dx <= allowed_x and y_min <= dy <= y_max:
            dist_sq = dx * dx + dy * dy
            if dist_sq < best_dist_sq:
                best_dist_sq = dist_sq
                best_owner = slot
    return best_owner


def resolve_card_option_text(card: Dict[str, Any], ctx: Any) -> str:
    if not isinstance(card, dict):
        return ""
    for key in ("ocr_text", "text", "raw_text"):
        val = card.get(key)
        if val and str(val).strip():
            return str(val).strip()
    ocr_val = card.get("ocr")
    if isinstance(ocr_val, dict):
        txt = str(ocr_val.get("raw_text") or ocr_val.get("text") or "").strip()
        if txt:
            return txt
    elif ocr_val and str(ocr_val).strip():
        return str(ocr_val).strip()
    return extract_detection_ocr_text(card, ctx) or ""


def find_modal_confirm_button(ctx: Any) -> Optional[Dict[str, Any]]:
    dets = getattr(ctx, "detections", None) or []
    btns = [d for d in dets if isinstance(d, dict) and d.get("class_name") in ("btn_confirm", "btn_battle")]
    if not btns:
        return None
    for b in btns:
        if b.get("class_name") == "btn_confirm":
            return b
    if len(btns) >= 2:
        rightmost = max(btns, key=lambda b: (det_center(b)[0], det_center(b)[1]))
        others = [b for b in btns if b is not rightmost]
        if others:
            return others[0]
    return btns[0]


def read_trailblaze_power(ctx: Any, fallback_global: bool = False) -> Optional[int]:
    extra = getattr(ctx, "extra_info", None)
    if isinstance(extra, dict):
        for k in ("trailblaze_power", "tp_power"):
            v = extra.get(k)
            if isinstance(v, (int, float)) and int(v) >= 0:
                return int(v)
    return None


def classify_shop_surface(
    ctx: Any,
    *,
    extra: Any = None,
    shop_cards: Optional[Sequence[Dict[str, Any]]] = None,
    board_ledger: Any = None,
) -> str:
    src = extra if isinstance(extra, dict) else getattr(ctx, "extra_info", None)
    if isinstance(src, dict) and src.get("shop_surface") == SHOP_SURFACE_TRAIN:
        return SHOP_SURFACE_TRAIN
    return SHOP_SURFACE_REGULAR


def _extract_slot_ocr_if_needed(
    slots: Sequence[Dict[str, Any]],
    ctx: Any,
    *,
    force_full_det: bool = False,
) -> None:
    try:
        extract_slots_ocr_if_needed(slots, ctx, force_full_det=force_full_det)
    except TypeError:
        extract_slots_ocr_if_needed(slots, ctx)


def _normalize_text(text: str) -> str:
    return _NORM_BOSS_RE.sub("", str(text or "")).strip().lower()


def _resolve_boss_name(raw_text: str, competitors: Sequence[Dict[str, Any]]) -> Optional[str]:
    cleaned = " ".join(str(raw_text or "").split()).strip()
    if not cleaned:
        return None
    norm_ocr = _normalize_text(cleaned)
    if not norm_ocr:
        return None
    for comp in competitors:
        if not isinstance(comp, dict):
            continue
        for bname in comp.get("boss_names") or ():
            bs = str(bname or "").strip()
            nb = _normalize_text(bs)
            if nb and nb in norm_ocr:
                return bs
    best_boss: Optional[str] = None
    best_score = 0.0
    for comp in competitors:
        if not isinstance(comp, dict):
            continue
        for bname in comp.get("boss_names") or ():
            bs = str(bname or "").strip()
            nb = _normalize_text(bs)
            if len(nb) >= 2:
                ratio = best_window_ratio(nb, norm_ocr, short_margin=4)
                if ratio >= 0.66 and ratio > best_score:
                    best_score = ratio
                    best_boss = bs
    return best_boss or cleaned


def extract_match_bosses_from_ctx(ctx: Any) -> List[Optional[str]]:
    if ctx is None:
        return []
    dets = getattr(ctx, "detections", None) or []
    if not dets:
        return []
    cap_w, cap_h = get_ctx_resolution(ctx)
    eff_w, eff_h = float(cap_w or 1920), float(cap_h or 1080)
    raw_cards = [d for d in dets if is_boss_preview_card(d, eff_w, eff_h)]
    if not raw_cards:
        return []
    sorted_cards = sorted(raw_cards, key=lambda c: det_center(c)[0])
    unique: List[Dict[str, Any]] = []
    for c in sorted_cards:
        cx = det_center(c)[0]
        if any(abs(cx - det_center(u)[0]) < 40.0 for u in unique):
            continue
        unique.append(c)
    unique = unique[:3]
    _extract_slot_ocr_if_needed(unique, ctx, force_full_det=True)
    boss_db = get_data_repository().get_json("bwiki_bosses.json", default={})
    competitors = boss_db.get("competitors", []) if isinstance(boss_db, dict) else []
    return [_resolve_boss_name(resolve_card_option_text(card, ctx), competitors) for card in unique]


def extract_enemy_affixes_from_ctx(ctx: Any) -> List[str]:
    if ctx is None:
        return []
    extra = getattr(ctx, "extra_info", None)
    if isinstance(extra, dict):
        raw_aff = extra.get("enemy_affixes") or extra.get("affixes")
        if isinstance(raw_aff, list) and raw_aff:
            return [str(a).strip() for a in raw_aff if str(a).strip()]
    return []


__all__ = [
    "SHOP_SURFACE_REGULAR",
    "SHOP_SURFACE_TRAIN",
    "classify_shop_surface",
    "det_center",
    "extract_enemy_affixes_from_ctx",
    "extract_match_bosses_from_ctx",
    "find_modal_confirm_button",
    "read_trailblaze_power",
    "resolve_card_option_text",
    "resolve_item_owner_slot",
    "resolve_sell_anchor",
    "_extract_slot_ocr_if_needed",
]
