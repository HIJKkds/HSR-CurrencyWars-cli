from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.season.fuzzy_matcher import extract_stage_code
from core.season.repository import get_data_repository
from core.state_machine._scorer.types import (
    ALL_TARGET_CLASSES,
    _extract_card_text,
    is_boss_preview_card,
    is_large_left_partner,
)
from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext

SCENE_FEATURE_SCHEMA_VERSION = "1.0"

STATE_LABELS: Tuple[str, ...] = (
    StateID.LOBBY.value,
    StateID.BOSS_PREVIEW.value,
    StateID.ENV_SELECT.value,
    StateID.STRATEGY_SELECT.value,
    StateID.SUPPLY.value,
    StateID.ENCOUNTER.value,
    StateID.PROTAGONIST_SELECT.value,
    StateID.ARMAMENT_BOX.value,
    StateID.COMBAT.value,
    StateID.SETTLEMENT.value,
    StateID.TEA_BREAK.value,
    StateID.SHOP_DECISION.value,
    StateID.SPECIAL_MULTI_SELECT.value,
    StateID.UNKNOWN.value,
)
STATE_TO_INDEX: Dict[str, int] = {name: i for i, name in enumerate(STATE_LABELS)}

AFFORDANCE_LABELS: Tuple[str, ...] = (
    "board_prep",
    "combat_wait",
    "card_modal_pick",
    "confirm_advance",
    "abstain_unknown",
)
AFFORDANCE_TO_INDEX: Dict[str, int] = {name: i for i, name in enumerate(AFFORDANCE_LABELS)}

_STATE_TO_AFFORDANCE: Dict[str, str] = {
    StateID.COMBAT.value: "board_prep",
    StateID.SHOP_DECISION.value: "board_prep",
    StateID.ARMAMENT_BOX.value: "card_modal_pick",
    StateID.ENV_SELECT.value: "card_modal_pick",
    StateID.STRATEGY_SELECT.value: "card_modal_pick",
    StateID.PROTAGONIST_SELECT.value: "card_modal_pick",
    StateID.ENCOUNTER.value: "card_modal_pick",
    StateID.SUPPLY.value: "card_modal_pick",
    StateID.SPECIAL_MULTI_SELECT.value: "card_modal_pick",
    StateID.LOBBY.value: "confirm_advance",
    StateID.BOSS_PREVIEW.value: "confirm_advance",
    StateID.TEA_BREAK.value: "confirm_advance",
    StateID.SETTLEMENT.value: "confirm_advance",
    StateID.UNKNOWN.value: "abstain_unknown",
}

_POP_RATIO_RE = re.compile(r"\b\d{1,2}\s*/\s*\d{1,2}\b")
_STAGE_CODE_RE = re.compile(r"\b[1-4]\s*[-~]\s*[1-9]\b")

_YOLO_STAT_NAMES: Tuple[str, ...] = (
    "count_norm",
    "max_conf",
    "mean_cx",
    "mean_cy",
    "mean_area",
    "spread_x",
)

_STRUCTURAL_NAMES: Tuple[str, ...] = (
    "total_dets_norm",
    "non_boss_shop_count_norm",
    "boss_preview_card_count_norm",
    "large_left_partner_present",
    "has_board_structure",
    "has_prep_full_hud",
    "shop_cards_in_mid_band",
    "shop_cards_in_bottom_band",
    "shop_has_valid_content_ratio",
    "btn_battle_in_bottom_right",
    "btn_battle_aspect_wide",
    "non_empty_board_ratio",
    "stage_plane_norm",
    "stage_round_norm",
)

_OCR_CUE_NAMES: Tuple[str, ...] = (
    "has_any_ocr",
    "ocr_token_count_norm",
    "kw_lobby_start",
    "kw_battle_start",
    "kw_battle_in_action",
    "kw_protagonist_entry",
    "kw_env_title",
    "kw_strategy_title",
    "kw_modal_confirm",
    "kw_modal_forbidden",
    "kw_encounter_feature",
    "kw_encounter_high_risk",
    "kw_encounter_low_risk",
    "kw_settlement_advance",
    "kw_settlement_end",
    "kw_tea_break_title",
    "kw_tea_break_return",
    "kw_special_modal_any",
    "kw_confirm_danger",
    "known_equip_hit_count_norm",
    "has_stage_code_regex",
    "has_pop_ratio_regex",
)

_VISUAL_NAMES: Tuple[str, ...] = tuple(
    [f"grid_{r}_{c}_luma" for r in range(3) for c in range(3)]
    + [f"grid_{r}_{c}_std" for r in range(3) for c in range(3)]
    + [
        "global_brightness_norm",
        "global_saturation_norm",
        "center_vs_border_luma",
        "is_extreme_flash",
    ]
)

SCENE_FEATURE_NAMES: Tuple[str, ...] = tuple(
    [f"yolo_{cls}_{stat}" for cls in ALL_TARGET_CLASSES for stat in _YOLO_STAT_NAMES]
    + list(_STRUCTURAL_NAMES)
    + list(_OCR_CUE_NAMES)
    + list(_VISUAL_NAMES)
)

YOLO_BLOCK_SLICE = slice(0, len(ALL_TARGET_CLASSES) * len(_YOLO_STAT_NAMES))
STRUCTURAL_BLOCK_SLICE = slice(YOLO_BLOCK_SLICE.stop, YOLO_BLOCK_SLICE.stop + len(_STRUCTURAL_NAMES))
OCR_BLOCK_SLICE = slice(STRUCTURAL_BLOCK_SLICE.stop, STRUCTURAL_BLOCK_SLICE.stop + len(_OCR_CUE_NAMES))
VISUAL_BLOCK_SLICE = slice(OCR_BLOCK_SLICE.stop, OCR_BLOCK_SLICE.stop + len(_VISUAL_NAMES))
SCENE_FEATURE_DIM: int = len(SCENE_FEATURE_NAMES)


def state_to_affordance(state_id: str | StateID, *, in_action: bool = False) -> str:
    """Map a StateID (or string) to its universal interaction affordance."""
    val = state_id.value if isinstance(state_id, StateID) else str(state_id or "").strip().lower()
    if in_action and val == StateID.COMBAT.value:
        return "combat_wait"
    return _STATE_TO_AFFORDANCE.get(val, "abstain_unknown")


def infer_affordance_from_agent_action(
    action: str,
    params: Optional[Dict[str, Any]] = None,
    *,
    rule_state: str = "",
) -> Optional[str]:
    """Infer universal screen affordance from an executed Agent action (aligned with AgentBridge.HANDLERS)."""
    act = str(action or "").strip().lower().replace("-", "_")
    st = str(rule_state or "").strip().lower()
    p = params if isinstance(params, dict) else {}
    if act == "battle" and st in ("lobby", "settlement", "boss_preview"):
        return "confirm_advance"
    if act == "confirm" and st in (
        "env_select", "strategy_select", "supply", "encounter", "protagonist_select", "armament_box", "special_multi_select",
    ):
        return "card_modal_pick"
    if act in (
        "buy", "refresh", "buy_exp", "toggle_shop", "deploy", "move", "swap", "bench", "retract",
        "sell", "equip", "unequip", "open_shop", "close_shop", "open_bag", "click_item",
        "pickup_mineral", "pickup_all_minerals", "roll_and_buy", "roll_until",
        "open_train_shop", "open_box", "battle", "toggle_auto",
    ):
        return "board_prep"
    if act in ("pick_card", "select_card", "refresh_card", "set_protagonist"):
        return "card_modal_pick"
    if act in ("confirm", "advance", "start_game", "next_page"):
        return "confirm_advance"
    if act == "click":
        target = str(p.get("target") or "").strip().lower()
        if target.startswith("card:"):
            return "card_modal_pick"
        if target.startswith(("shop:", "front:", "back:", "bench:", "bag:", "mineral:")):
            return "board_prep"
        if target in ("btn:confirm", "btn:extra:0"):
            return "confirm_advance"
    if act == "wait_until":
        if st and st not in ("combat", "unknown"):
            return None
        until = str(p.get("until") or "").strip().lower()
        if until in ("combat_end", "ready", "modal"):
            return "combat_wait"
    return None


def _flatten_strings(obj: Any) -> List[str]:
    out: List[str] = []
    if isinstance(obj, str):
        s = obj.strip()
        if s and not s.startswith("TODO_"):
            out.append(s)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            out.extend(_flatten_strings(item))
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_flatten_strings(v))
    return out


@lru_cache(maxsize=1)
def _load_ocr_keyword_groups() -> Dict[str, Tuple[str, ...]]:
    """Load OCR cue vocabularies strictly from SSOT ui_keywords.yaml (zero CJK literals in code)."""
    try:
        repo = get_data_repository()
    except Exception:
        return {}

    def _get(sec: str, key: Optional[str] = None) -> Tuple[str, ...]:
        try:
            d = repo.get_ui_keywords(sec) or {}
            raw = d.get(key) if key is not None else d
            return tuple(dict.fromkeys(_flatten_strings(raw)))
        except Exception:
            return ()

    special_sec = {}
    try:
        special_sec = repo.get_ui_keywords("special_multi_select") or {}
    except Exception:
        special_sec = {}
    special_any: List[str] = []
    for k in (
        "affix_ban_modal_keywords",
        "ocr_modal_fallback_keywords",
        "train_shop",
        "dreamweave",
        "galaxy_ranger",
        "danheng_bond_select",
        "chimera_garden",
    ):
        if k in special_sec:
            special_any.extend(_flatten_strings(special_sec.get(k)))

    return {
        "lobby_start": _get("lobby", "start_game_keywords"),
        "battle_start": _get("combat", "battle_start_keywords"),
        "battle_in_action": _get("combat", "battle_in_action_keywords"),
        "protagonist_entry": _get("combat", "protagonist_entry_keywords"),
        "env_title": _get("three_card_and_modal", "env_title_keywords"),
        "strategy_title": _get("three_card_and_modal", "strategy_title_keywords"),
        "modal_confirm": tuple(
            dict.fromkeys(
                list(_get("three_card_and_modal", "modal_confirm_keywords"))
                + list(_get("special_multi_select", "modal_confirm_keywords"))
            )
        ),
        "modal_forbidden": _get("three_card_and_modal", "modal_forbidden_keywords"),
        "encounter_feature": _get("encounter", "feature_keywords"),
        "encounter_high_risk": _get("encounter", "high_risk_keywords"),
        "encounter_low_risk": _get("encounter", "low_risk_keywords"),
        "settlement_advance": _get("settlement", "advance_keywords"),
        "settlement_end": tuple(
            dict.fromkeys(
                list(_get("settlement", "full_match_end_keywords"))
                + list(_get("settlement", "telemetry_keywords"))
            )
        ),
        "tea_break_title": tuple(
            dict.fromkeys(
                list(_get("tea_break", "title_keywords"))
                + list(_get("tea_break", "partner_fallback_keywords"))
            )
        ),
        "tea_break_return": tuple(
            dict.fromkeys(
                list(_get("tea_break", "prep_return_keywords"))
                + list(_get("tea_break", "return_keywords"))
            )
        ),
        "special_modal_any": tuple(dict.fromkeys(special_any)),
        "confirm_danger": _get("special_multi_select", "confirm_dialog_danger_keywords"),
    }


def _match_kw_ratio(merged_text: str, keywords: Sequence[str]) -> float:
    if not merged_text or not keywords:
        return 0.0
    hits = sum(1 for kw in keywords if kw and kw in merged_text)
    if hits <= 0:
        return 0.0
    return min(1.0, hits / 2.0)


def _count_known_equipment_hits(ctx: PerceptionContext) -> int:
    try:
        from core.decision.mechanics.equipment_catalog import EquipmentCatalog
    except Exception:
        return 0
    matched: set[str] = set()
    for tok in getattr(ctx, "ocr_tokens", None) or ():
        if not isinstance(tok, dict):
            continue
        raw = str(tok.get("text") or "").strip()
        if len(raw) < 2:
            continue
        hit = EquipmentCatalog.match_known_equipment(raw)
        if hit:
            matched.add(hit)
    for d in getattr(ctx, "detections", None) or ():
        if d.get("class_name") != "slot_shop":
            continue
        txt = _extract_card_text(d, ctx)
        if len(txt) >= 2:
            hit = EquipmentCatalog.match_known_equipment(txt)
            if hit:
                matched.add(hit)
    return len(matched)


def _extract_visual_block(frame: Optional[np.ndarray]) -> np.ndarray:
    out = np.zeros(len(_VISUAL_NAMES), dtype=np.float32)
    if frame is None or not hasattr(frame, "shape") or getattr(frame, "size", 0) <= 0:
        return out
    try:
        h, w = int(frame.shape[0]), int(frame.shape[1])
        if h < 6 or w < 6:
            return out
        step_y = max(1, h // 36)
        step_x = max(1, w // 64)
        small = frame[::step_y, ::step_x]
        if small.ndim == 3 and small.shape[2] >= 3:
            bgr = small[:, :, :3].astype(np.float32)
            gray = 0.114 * bgr[:, :, 0] + 0.587 * bgr[:, :, 1] + 0.299 * bgr[:, :, 2]
            cmax = np.max(bgr, axis=2)
            cmin = np.min(bgr, axis=2)
            sat = np.mean((cmax - cmin) / np.maximum(cmax, 1.0))
        else:
            gray = small.astype(np.float32)
            sat = 0.0

        gh, gw = gray.shape[0], gray.shape[1]
        ys = (0, max(1, gh // 3), max(2, (2 * gh) // 3), gh)
        xs = (0, max(1, gw // 3), max(2, (2 * gw) // 3), gw)
        means = np.zeros((3, 3), dtype=np.float32)
        stds = np.zeros((3, 3), dtype=np.float32)
        for r in range(3):
            for c in range(3):
                patch = gray[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
                if patch.size > 0:
                    means[r, c] = float(np.mean(patch))
                    stds[r, c] = float(np.std(patch))

        out[0:9] = np.clip(means.reshape(-1) / 255.0, 0.0, 1.0)
        out[9:18] = np.clip(stds.reshape(-1) / 128.0, 0.0, 1.0)
        global_mean = float(np.mean(gray))
        out[18] = float(np.clip(global_mean / 255.0, 0.0, 1.0))
        out[19] = float(np.clip(sat, 0.0, 1.0))
        center_luma = float(means[1, 1])
        border_luma = float((np.sum(means) - center_luma) / 8.0)
        diff_norm = max(-1.0, min(1.0, (center_luma - border_luma) / 128.0))
        out[20] = float(0.5 + 0.5 * diff_norm)
        out[21] = 1.0 if (global_mean < 14.0 or global_mean > 235.0) else 0.0
    except Exception:
        return np.zeros(len(_VISUAL_NAMES), dtype=np.float32)
    return out


def _box_xyxy(det: Dict[str, Any]) -> Tuple[float, float, float, float]:
    b = det.get("box")
    if isinstance(b, (list, tuple, np.ndarray)) and len(b) >= 4:
        return float(b[0]), float(b[1]), float(b[2]), float(b[3])
    c = det.get("center")
    if isinstance(c, (list, tuple, np.ndarray)) and len(c) >= 2:
        cx, cy = float(c[0]), float(c[1])
        return cx, cy, cx, cy
    return 0.0, 0.0, 0.0, 0.0


def extract_scene_features(
    ctx: PerceptionContext,
    *,
    include_visual: bool = True,
) -> np.ndarray:
    """Extract a deterministic 148-dim float32 scene feature vector from PerceptionContext."""
    vec = np.zeros(SCENE_FEATURE_DIM, dtype=np.float32)
    if ctx is None:
        return vec

    res = getattr(ctx, "resolution", (1920, 1080))
    sw = float(res[0]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[0] > 0 else 1920.0
    sh = float(res[1]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[1] > 0 else 1080.0
    area_denom = max(1.0, sw * sh)

    dets = list(getattr(ctx, "detections", None) or ())
    by_cls: Dict[str, List[Dict[str, Any]]] = {c: [] for c in ALL_TARGET_CLASSES}
    for d in dets:
        if not isinstance(d, dict):
            continue
        cname = str(d.get("class_name") or "")
        if cname in by_cls:
            by_cls[cname].append(d)

    # Block A: YOLO 15-class spatial layout (90 dims)
    offset = 0
    for cname in ALL_TARGET_CLASSES:
        items = by_cls[cname]
        if items:
            cxs: List[float] = []
            cys: List[float] = []
            areas: List[float] = []
            max_conf = 0.0
            for d in items:
                x1, y1, x2, y2 = _box_xyxy(d)
                bw = max(0.0, x2 - x1)
                bh = max(0.0, y2 - y1)
                cxs.append(min(1.0, max(0.0, ((x1 + x2) * 0.5) / sw)))
                cys.append(min(1.0, max(0.0, ((y1 + y2) * 0.5) / sh)))
                areas.append(min(1.0, (bw * bh) / area_denom))
                raw_c = d.get("conf", d.get("confidence", 0.85))
                try:
                    cf = float(raw_c)
                except (TypeError, ValueError):
                    cf = 0.85
                if cf > max_conf:
                    max_conf = min(1.0, max(0.0, cf))
            mean_cx = sum(cxs) / len(cxs)
            mean_cy = sum(cys) / len(cys)
            mean_area = sum(areas) / len(areas)
            if len(cxs) > 1:
                var_x = sum((x - mean_cx) ** 2 for x in cxs) / len(cxs)
                spread_x = min(1.0, math.sqrt(var_x) * 2.5)
            else:
                spread_x = 0.0
            vec[offset] = min(1.0, len(items) / 10.0)
            vec[offset + 1] = max_conf
            vec[offset + 2] = mean_cx
            vec[offset + 3] = mean_cy
            vec[offset + 4] = mean_area
            vec[offset + 5] = spread_x
        offset += len(_YOLO_STAT_NAMES)

    # Block B: Global structural & geometry priors (14 dims)
    b0 = STRUCTURAL_BLOCK_SLICE.start
    shop_dets = by_cls["slot_shop"]
    boss_cards = [d for d in dets if is_boss_preview_card(d, sw, sh)]
    non_boss_shops = [d for d in shop_dets if not is_boss_preview_card(d, sw, sh)]
    large_partner = any(is_large_left_partner(d, sw, sh) for d in by_cls["slot_partner"])

    n_front = len(by_cls["slot_front"])
    n_bench = len(by_cls["slot_bench"])
    n_battle = len(by_cls["btn_battle"])

    mid_band = 0
    bot_band = 0
    valid_shop = 0
    for d in non_boss_shops:
        x1, y1, x2, y2 = _box_xyxy(d)
        cy_n = ((y1 + y2) * 0.5) / sh
        if 0.20 <= cy_n <= 0.72:
            mid_band += 1
        elif cy_n > 0.72:
            bot_band += 1
        txt = _extract_card_text(d, ctx)
        sim = d.get("similarity")
        if sim is None and isinstance(d.get("match"), dict):
            sim = d["match"].get("similarity")
        sim_f = float(sim or 0.0)
        if sim_f > 1.0:
            sim_f /= 100.0
        if (len(txt) >= 2) or (not d.get("is_empty", False) and sim_f >= 0.40):
            valid_shop += 1

    btn_br = 0.0
    btn_wide = 0.0
    for d in by_cls["btn_battle"]:
        x1, y1, x2, y2 = _box_xyxy(d)
        cx_n = ((x1 + x2) * 0.5) / sw
        cy_n = ((y1 + y2) * 0.5) / sh
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        if cx_n >= 0.70 and cy_n >= 0.65:
            btn_br = 1.0
        if (bw / bh) >= 1.5:
            btn_wide = 1.0

    board_slots = by_cls["slot_front"] + by_cls["slot_bench"]
    occ_board = sum(1 for d in board_slots if not d.get("is_empty", False))
    non_empty_ratio = (occ_board / len(board_slots)) if board_slots else 0.0

    stage_code = ""
    for d in by_cls["num_stage"]:
        parsed = extract_stage_code(_extract_card_text(d, ctx))
        if parsed:
            stage_code = parsed
            break
    if not stage_code:
        extra = getattr(ctx, "extra_info", None)
        if isinstance(extra, dict) and extra.get("stage_code"):
            stage_code = extract_stage_code(str(extra["stage_code"])) or ""
    if not stage_code:
        stage_code = extract_stage_code(str(getattr(ctx, "all_ocr_text", "") or "")) or ""
    plane_n = 0.0
    round_n = 0.0
    if stage_code and "-" in stage_code:
        parts = stage_code.split("-", 1)
        try:
            plane_n = min(1.0, max(0.0, int(parts[0]) / 3.0))
            round_n = min(1.0, max(0.0, int(parts[1]) / 9.0))
        except ValueError:
            pass

    vec[b0 + 0] = min(1.0, len(dets) / 30.0)
    vec[b0 + 1] = min(1.0, len(non_boss_shops) / 5.0)
    vec[b0 + 2] = min(1.0, len(boss_cards) / 3.0)
    vec[b0 + 3] = 1.0 if large_partner else 0.0
    vec[b0 + 4] = 1.0 if (n_front >= 2 and n_bench >= 2) else 0.0
    vec[b0 + 5] = 1.0 if (n_front >= 4 and n_bench >= 4 and n_battle >= 1) else 0.0
    vec[b0 + 6] = (mid_band / len(non_boss_shops)) if non_boss_shops else 0.0
    vec[b0 + 7] = (bot_band / len(non_boss_shops)) if non_boss_shops else 0.0
    vec[b0 + 8] = (valid_shop / len(non_boss_shops)) if non_boss_shops else 0.0
    vec[b0 + 9] = btn_br
    vec[b0 + 10] = btn_wide
    vec[b0 + 11] = float(non_empty_ratio)
    vec[b0 + 12] = plane_n
    vec[b0 + 13] = round_n

    # Block C: Semantic OCR cue signals (22 dims)
    c0 = OCR_BLOCK_SLICE.start
    ocr_tokens = list(getattr(ctx, "ocr_tokens", None) or ())
    text_parts: List[str] = []
    for d in dets:
        t = _extract_card_text(d, ctx)
        if t:
            text_parts.append(t)
    for tok in ocr_tokens:
        if isinstance(tok, dict) and tok.get("text"):
            text_parts.append(str(tok["text"]))
    raw_all = str(getattr(ctx, "all_ocr_text", "") or "").strip()
    if raw_all:
        text_parts.append(raw_all)
    joined_spaced = " ".join(text_parts)
    merged = "".join(joined_spaced.split())

    kw_groups = _load_ocr_keyword_groups()
    vec[c0 + 0] = 1.0 if merged else 0.0
    vec[c0 + 1] = min(1.0, len(ocr_tokens) / 40.0)
    vec[c0 + 2] = _match_kw_ratio(merged, kw_groups.get("lobby_start", ()))
    vec[c0 + 3] = _match_kw_ratio(merged, kw_groups.get("battle_start", ()))
    vec[c0 + 4] = _match_kw_ratio(merged, kw_groups.get("battle_in_action", ()))
    vec[c0 + 5] = _match_kw_ratio(merged, kw_groups.get("protagonist_entry", ()))
    vec[c0 + 6] = _match_kw_ratio(merged, kw_groups.get("env_title", ()))
    vec[c0 + 7] = _match_kw_ratio(merged, kw_groups.get("strategy_title", ()))
    vec[c0 + 8] = _match_kw_ratio(merged, kw_groups.get("modal_confirm", ()))
    vec[c0 + 9] = _match_kw_ratio(merged, kw_groups.get("modal_forbidden", ()))
    vec[c0 + 10] = _match_kw_ratio(merged, kw_groups.get("encounter_feature", ()))
    vec[c0 + 11] = _match_kw_ratio(merged, kw_groups.get("encounter_high_risk", ()))
    vec[c0 + 12] = _match_kw_ratio(merged, kw_groups.get("encounter_low_risk", ()))
    vec[c0 + 13] = _match_kw_ratio(merged, kw_groups.get("settlement_advance", ()))
    vec[c0 + 14] = _match_kw_ratio(merged, kw_groups.get("settlement_end", ()))
    vec[c0 + 15] = _match_kw_ratio(merged, kw_groups.get("tea_break_title", ()))
    vec[c0 + 16] = _match_kw_ratio(merged, kw_groups.get("tea_break_return", ()))
    vec[c0 + 17] = _match_kw_ratio(merged, kw_groups.get("special_modal_any", ()))
    vec[c0 + 18] = _match_kw_ratio(merged, kw_groups.get("confirm_danger", ()))
    vec[c0 + 19] = min(1.0, _count_known_equipment_hits(ctx) / 4.0)
    vec[c0 + 20] = 1.0 if (stage_code or _STAGE_CODE_RE.search(joined_spaced)) else 0.0
    vec[c0 + 21] = 1.0 if _POP_RATIO_RE.search(joined_spaced) else 0.0

    # Block D: Whole-frame visual summary (22 dims)
    if include_visual and getattr(ctx, "frame", None) is not None:
        vec[VISUAL_BLOCK_SLICE] = _extract_visual_block(ctx.frame)

    return np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32, copy=False)


__all__ = [
    "SCENE_FEATURE_SCHEMA_VERSION",
    "SCENE_FEATURE_NAMES",
    "SCENE_FEATURE_DIM",
    "YOLO_BLOCK_SLICE",
    "STRUCTURAL_BLOCK_SLICE",
    "OCR_BLOCK_SLICE",
    "VISUAL_BLOCK_SLICE",
    "STATE_LABELS",
    "STATE_TO_INDEX",
    "AFFORDANCE_LABELS",
    "AFFORDANCE_TO_INDEX",
    "state_to_affordance",
    "infer_affordance_from_agent_action",
    "extract_scene_features",
]
