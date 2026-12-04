from __future__ import annotations
import difflib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Set, Tuple, runtime_checkable
from core.decision.equipment_engine import is_functional_item
from core.infra.action import ActionExecutor
from core.infra.geometry import get_anchor_pos
from core.season.repository import get_data_repository
from core.settings import GLOBAL_SETTINGS
from core.state_machine.base import ActionResult
from core.state_machine.context import PerceptionContext
from core.state_machine.flows import PickTopKAndConfirmFlow
from core.state_machine.subtasks import (click_target, extract_detection_ocr_text, get_ctx_resolution,)
logger = logging.getLogger("StateNodes.SpecialModals"); _FALLBACK_BG_EXCLUDE_KWS: Tuple[str, ...] = ("出战", "主角选择", "选择主角", "返回备战界面", "幕间茶歇", "幕后茶歇", "行动中",)
_STRONG_MODAL_CONFIRM_KWS: Tuple[str, ...] = ("确认选择", "选择禁用", "确认", "确定", "领取", "认选择"); _FALLBACK_CONFIRM_KWS: Tuple[str, ...] = ("确认选择", "选择禁用", "确认", "确定", "选择", "领取", "认选择")
_GENERIC_CONFIRM_KWS: Tuple[str, ...] = tuple(kw for kw in _FALLBACK_CONFIRM_KWS if kw not in _STRONG_MODAL_CONFIRM_KWS); _CONFIRM_BTN_CLASSES: Tuple[str, ...] = ("btn_battle", "btn_confirm")
_LEFT_PANEL_MAX_X_RATIO = 0.30; _MAX_CARD_TEXT_CHARS = 64
_DROP_TEXT_CHARS: Set[str] = set(".%+-—~:/\\|"); _EQ_NAME_ATTRS: Tuple[str, ...] = ("_equipment_weights", "_basic_items", "_advanced_items", "_advanced_to_components", "equipment_weights", "advanced_items", "basic_items",)
def norm_text(text: Any) -> str: return "".join(str(text or "").split())
def iter_modal_buttons(ctx: Any, class_names: Sequence[str] = _CONFIRM_BTN_CLASSES,) -> List[Dict[str, Any]]: return [d for d in (getattr(ctx, "detections", ()) or ()) if isinstance(d, dict) and d.get("class_name") in class_names]
def split_modal_buttons(ctx: Any, exclude_kws: Sequence[str] = (), class_names: Sequence[str] = _CONFIRM_BTN_CLASSES,) -> Tuple[List[Tuple[Dict[str, Any], str]], List[Dict[str, Any]]]:
    kept: List[Tuple[Dict[str, Any], str]] = []; blank: List[Dict[str, Any]] = []
    for det in iter_modal_buttons(ctx, class_names):
        txt = norm_text(extract_detection_ocr_text(det, ctx))
        if txt and any(kw in txt for kw in exclude_kws if kw): continue
        if txt: kept.append((det, txt))
        else: blank.append(det)
    return kept, blank
def token_center(tok: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    center = tok.get("center")
    if isinstance(center, (list, tuple)) and len(center) >= 2: return float(center[0]), float(center[1])
    box = tok.get("box")
    if not (isinstance(box, (list, tuple)) and len(box) >= 4): return None
    try: return (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5
    except (TypeError, ValueError): return None
def det_xy(det: Dict[str, Any]) -> Tuple[float, float]:
    center = det.get("center")
    if isinstance(center, (list, tuple)) and len(center) >= 2: return float(center[0]), float(center[1])
    box = det.get("box")
    if isinstance(box, (list, tuple)) and len(box) >= 4: return (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5
    return 0.0, 0.0
def get_special_modal_ui_keywords() -> Dict[str, Any]:
    try: kw = get_data_repository().get_ui_keywords("special_multi_select"); return kw if isinstance(kw, dict) else {}
    except Exception: return {}
def load_modal_config(db_path: Optional[Path], weight_key: str) -> Dict[str, Any]:
    try:
        if db_path is not None: p = Path(db_path); data = get_data_repository(p.parent).get_json(p.name, default = {})
        else: data = get_data_repository().get_weights(weight_key)
        return data if isinstance(data, dict) else {}
    except Exception as exc: logger.debug("通过 DataRepository 加载弹窗配置失败 (%s): %s", weight_key, exc); return {}
def fuzzy_match_score(keyword: str, text: str) -> float:
    kw = norm_text(keyword); txt = norm_text(text)
    if not kw or not txt: return 0.0
    if kw in txt: return 1.0
    klen = len(kw)
    if klen <= 1: return 0.0
    best = difflib.SequenceMatcher(None, kw, txt).ratio()
    if len(txt) > klen:
        for i in range(0, len(txt) - klen + 1):
            r = difflib.SequenceMatcher(None, kw, txt[i: i + klen]).ratio()
            if r > best:
                best = r
                if best >= 0.99: break
    return best
def _get_frame_shape(ctx: Any) -> Tuple[int, int]:
    frame = getattr(ctx, "frame", None)
    if frame is None or getattr(frame, "size", 0) == 0: return (0, 0)
    try: h, w = frame.shape[: 2]; return (int(w), int(h))
    except Exception: return (0, 0)
def _card_box(card: Dict[str, Any]) -> Optional[List[float]]:
    box = card.get("box") if isinstance(card, dict) else None
    if not isinstance(box, (list, tuple)) or len(box) < 4: return None
    try: x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    except (TypeError, ValueError): return None
    if x2 <= x1 or y2 <= y1: return None
    return [x1, y1, x2, y2]
def extract_card_internal_text(card: Dict[str, Any], ctx: Any, *, inset_ratio: float = 0.04, exclude_left_panel: bool = True,) -> str:
    box = _card_box(card); tokens = getattr(ctx, "ocr_tokens", None) or []
    if box is None or not tokens: return ""
    fw, _fh = _get_frame_shape(ctx); x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1; ix1, iy1 = x1 + bw * inset_ratio, y1 + bh * inset_ratio
    ix2, iy2 = x2 - bw * inset_ratio, y2 - bh * inset_ratio
    if ix2 <= ix1 or iy2 <= iy1: ix1, iy1, ix2, iy2 = x1, y1, x2, y2
    panel_x = fw * _LEFT_PANEL_MAX_X_RATIO if (fw > 0 and exclude_left_panel) else - 1.0; picked: List[Tuple[float, float, str]] = []
    for tok in tokens:
        if not isinstance(tok, dict): continue
        text = str(tok.get("text") or "").strip(); xy = token_center(tok)
        if not text or xy is None: continue
        cx, cy = xy
        if not (ix1 <= cx <= ix2 and iy1 <= cy <= iy2): continue
        if panel_x > 0.0 and cx < panel_x and x1 < panel_x: continue
        picked.append((cy, cx, text))
    if not picked: return ""
    picked.sort(key = lambda t: (round(t[0], 1), t[1])); return " ".join(t[2] for t in picked)[: _MAX_CARD_TEXT_CHARS]
def resolve_card_option_text(card: Dict[str, Any], ctx: Any) -> str:
    internal = extract_card_internal_text(card, ctx)
    if internal: return internal
    if not isinstance(card, dict): return ""
    for key in ("ocr_text", "text", "raw_text"):
        val = card.get(key)
        if val and str(val).strip(): return str(val).strip()
    ocr_val = card.get("ocr")
    if isinstance(ocr_val, dict): return str(ocr_val.get("raw_text") or ocr_val.get("text") or "").strip()
    return str(ocr_val).strip() if ocr_val else ""
def clean_option_text(text: str) -> str: return "".join(ch for ch in str(text or "") if not (ch.isdigit() or ch.isspace() or ch in _DROP_TEXT_CHARS))
def det_center(det: Dict[str, Any]) -> Tuple[int, int]:
    c = det.get("center")
    if isinstance(c, (list, tuple)) and len(c) >= 2 and (c[0] or c[1]): return int(c[0]), int(c[1])
    b = det.get("box")
    if isinstance(b, (list, tuple)) and len(b) >= 4 and float(b[2]) > float(b[0]): return (int(round((float(b[0]) + float(b[2])) * 0.5)), int(round((float(b[1]) + float(b[3])) * 0.5)),)
    return (0, 0)
def _find_modal_confirm_in_ocr_tokens(ctx: PerceptionContext, exclude_kws: Sequence[str], strong_kws: Sequence[str],) -> Optional[Dict[str, Any]]:
    tokens = list(getattr(ctx, "ocr_tokens", None) or ())
    if not tokens: tokens = list(getattr(ctx, "ocr_results", None) or ())
    if not tokens: return None
    matched: List[Tuple[int, Dict[str, Any]]] = []
    for tok in tokens:
        if not isinstance(tok, dict): continue
        txt = norm_text(tok.get("text") or tok.get("raw_text") or "")
        if not txt or len(txt) > 8: continue
        if any(kw in txt for kw in exclude_kws if kw): continue
        hit_idx = next((idx for idx, kw in enumerate(strong_kws) if kw and kw in txt), - 1)
        if hit_idx < 0: continue
        cx, cy = det_center(tok)
        if cx <= 0 and cy <= 0: continue
        box = tok.get("box")
        if not (isinstance(box, (list, tuple)) and len(box) >= 4): box = [cx - 40, cy - 18, cx + 40, cy + 18]
        matched.append((hit_idx, {"class_name": "btn_confirm", "box": list(box[: 4]), "center": (cx, cy), "ocr_text": txt},))
    if not matched: return None
    matched.sort(key = lambda item: item[0]); return matched[0][1]
def resolve_modal_confirm_keywords(ui_kw: Dict[str, Any],) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    yaml_exclude = tuple(str(kw).strip() for kw in (ui_kw.get("bg_battle_exclude_keywords") or ()) if str(kw).strip()); yaml_confirm = tuple(str(kw).strip() for kw in (ui_kw.get("modal_confirm_keywords") or ()) if str(kw).strip())
    exclude_kws = yaml_exclude if yaml_exclude else _FALLBACK_BG_EXCLUDE_KWS; confirm_kws = yaml_confirm if yaml_confirm else _FALLBACK_CONFIRM_KWS
    if yaml_confirm: strong_kws = tuple(kw for kw in confirm_kws if kw not in _GENERIC_CONFIRM_KWS) or _STRONG_MODAL_CONFIRM_KWS
    else: strong_kws = tuple(dict.fromkeys((* (kw for kw in confirm_kws if kw and kw not in _GENERIC_CONFIRM_KWS), * _STRONG_MODAL_CONFIRM_KWS,)))
    return exclude_kws, confirm_kws, strong_kws
def find_modal_confirm_button(ctx: PerceptionContext) -> Optional[Dict[str, Any]]:
    exclude_kws, confirm_kws, strong_kws = resolve_modal_confirm_keywords(get_special_modal_ui_keywords()); non_bg_btns, no_ocr_btns = split_modal_buttons(ctx, exclude_kws)
    if non_bg_btns:
        for kw in strong_kws:
            for btn, txt in non_bg_btns:
                if kw and kw in txt: return btn
        tok_btn = _find_modal_confirm_in_ocr_tokens(ctx, exclude_kws, strong_kws)
        if tok_btn is not None: return tok_btn
        for kw in confirm_kws:
            for btn, txt in non_bg_btns:
                if kw and kw in txt: return btn
        return None
    tok_btn = _find_modal_confirm_in_ocr_tokens(ctx, exclude_kws, strong_kws)
    if tok_btn is not None: return tok_btn
    battle_btns = iter_modal_buttons(ctx)
    if len(battle_btns) >= 2 and no_ocr_btns:
        rightmost = max(battle_btns, key = lambda b: (det_center(b)[0], det_center(b)[1])); candidates = [b for b in no_ocr_btns if b is not rightmost]
        if candidates: return candidates[0]
    return None
def click_safe_exit(executor: ActionExecutor, ctx: PerceptionContext) -> bool:
    cap_w, cap_h = get_ctx_resolution(ctx); eff_w = int(cap_w or 1920)
    eff_h = int(cap_h or 1080); rx, ry = getattr(GLOBAL_SETTINGS.ui, "bench_zone_sell_left", (0.0475, 0.85))
    ax, ay = get_anchor_pos((float(rx), float(ry)), eff_w, eff_h); px = max(4, int(ax))
    py = max(4, int(ay)); d = 16
    safe_target = {"center": (px, py), "box": [max(0, px - d), max(0, py - d), min(eff_w, px + d), min(eff_h, py + d)],}; return bool(click_target(executor, safe_target, ctx = ctx))
def resolve_role_name(policy_engine: Any, raw_name: str) -> str:
    clean = str(raw_name or "").strip()
    if not clean: return ""
    if policy_engine is not None and hasattr(policy_engine, "resolve_role_name"):
        try:
            r = policy_engine.resolve_role_name(clean)
            if r: return str(r).strip()
        except Exception: pass
    return clean
def extract_role_from_ocr(text: str, candidate_pool: Sequence[str]) -> Optional[str]:
    clean = norm_text(text)
    if not clean: return None
    for role in sorted(set(candidate_pool), key = len, reverse = True):
        if role and role in clean: return role
    return None
def _collect_known_equipment_names(eq_overrides: Dict[str, Any], equipment_mgr: Any) -> Set[str]:
    known: Set[str] = set()
    if eq_overrides: known.update(str(k).strip() for k in eq_overrides.keys() if str(k).strip())
    if equipment_mgr is None: return known
    for attr in _EQ_NAME_ATTRS:
        col = getattr(equipment_mgr, attr, None)
        if isinstance(col, dict): known.update(str(k).strip() for k in col.keys() if str(k).strip())
        elif isinstance(col, (set, list, tuple)): known.update(str(k).strip() for k in col if str(k).strip())
    try:
        from core.season.manager import get_season_manager
        mgr = get_season_manager()
        if mgr and getattr(mgr, "equipment", None): known.update(str(k).strip() for k in mgr.equipment.keys() if str(k).strip())
    except Exception: pass
    return known
def extract_equipment_from_ocr(text: str, eq_overrides: Dict[str, Any], equipment_mgr: Any = None,) -> Optional[str]:
    clean = norm_text(text)
    if not clean: return None
    known_names = _collect_known_equipment_names(eq_overrides, equipment_mgr)
    for eq_name in sorted((n for n in known_names if len(n) >= 2), key = len, reverse = True):
        if eq_name in clean:
            if equipment_mgr is not None and hasattr(equipment_mgr, "resolve_equipment_name"): return equipment_mgr.resolve_equipment_name(eq_name) or eq_name
            return eq_name
    return None
def score_equipment_option(std_name: str, eq_overrides: Dict[str, Any], policy_engine: Any = None, board_ledger: Any = None, equipment_mgr: Any = None,) -> float:
    score = 0.0
    if std_name in eq_overrides: ov = eq_overrides[std_name]; score = float(ov.get("weight", 0.0) if isinstance(ov, dict) else ov)
    elif equipment_mgr is not None and hasattr(equipment_mgr, "calculate_item_score"):
        try: score = float(equipment_mgr.calculate_item_score(std_name))
        except Exception: score = 0.0
    if not std_name or is_functional_item(std_name) or equipment_mgr is None: return score
    three_kw = get_data_repository().get_ui_keywords("three_card_and_modal"); emblem_suffix = str(three_kw.get("emblem_suffix") or "星徽")
    main_bond = getattr(policy_engine, "main_bond", None) if policy_engine else None
    if main_bond and f"{main_bond}{emblem_suffix}" == std_name: return score + 65.0
    field_slots = list(getattr(board_ledger, "field_slots", []) or []) if board_ledger else []; field_roles: List[Tuple[float, str]] = []
    seen: Set[str] = set()
    for f in field_slots:
        if not getattr(f, "is_occupied", False): continue
        rn = resolve_role_name(policy_engine, getattr(f, "role_name", ""))
        if not rn or rn in seen: continue
        seen.add(rn); r_sc = float(policy_engine.calculate_role_score(rn)) if policy_engine else 100.0
        field_roles.append((r_sc, rn))
    field_roles.sort(key = lambda x: x[0], reverse = True)
    for carry_idx, (_sc, rn) in enumerate(field_roles):
        opts = equipment_mgr.get_character_optimal_equipments(rn)
        if not opts: continue
        carry_decay = max(0.4, 1.0 - carry_idx * 0.2)
        if std_name in opts: return score + (50.0 + (6 - opts.index(std_name)) * 5.0) * carry_decay
        for rank, adv in enumerate(opts):
            comps = equipment_mgr.get_advanced_item_components(adv)
            if comps and (std_name == comps[0] or std_name == comps[1]): return score + (15.0 + (6 - rank) * 1.5) * carry_decay
    return score
def rank_pairs_by_score(pairs: Sequence[Tuple[Dict[str, Any], str]], score_of: Any,) -> List[Tuple[Dict[str, Any], str]]: return sorted(pairs, key = lambda pair: (score_of(pair[1]), - det_center(pair[0])[0]), reverse = True)
def run_pick_and_confirm(modal_ctx: "SpecialModalContext", executor: ActionExecutor, *, cards: Sequence[Dict[str, Any]], scorer: Any, picked_action_type: str, failed_action_type: str, top_k: int = 1, confirm_locator: Any = None, on_complete: Any = None, idle_action_type: str = "pick_idle",) -> Any:
    locator = confirm_locator or (lambda _c: modal_ctx.modal_confirm_btn); flow = PickTopKAndConfirmFlow(scanner = lambda _c: list(cards), scorer = scorer, top_k = top_k, confirm_locator = locator, on_complete = on_complete, click_delay_s = 0.15, dedup_same_button = False, idle_action_type = idle_action_type, picked_action_type = picked_action_type, failed_action_type = failed_action_type,)
    return flow.run_detailed(modal_ctx.ctx, executor)
@dataclass
class SpecialModalContext:
    node: Any; ctx: PerceptionContext
    shop_cards: List[Dict[str, Any]]; cards_with_ocr: List[Tuple[Dict[str, Any], str]]
    all_card_text: str; full_ocr_text: str
    modal_confirm_btn: Optional[Dict[str, Any]]; special_cfg: Dict[str, Any] = field(default_factory = dict)
    dreamweave_cfg: Dict[str, Any] = field(default_factory = dict); chimera_cfg: Dict[str, Any] = field(default_factory = dict)
    ui_keywords: Dict[str, Any] = field(default_factory = dict); special_prefs: Dict[str, Any] = field(default_factory = dict)
    @property
    def policy_engine(self) -> Any: return getattr(self.node, "policy_engine", None)
    @property
    def board_ledger(self) -> Any: return getattr(self.node, "board_ledger", None)
    @property
    def equipment_mgr(self) -> Any: return getattr(self.node, "equipment_mgr", None)
@runtime_checkable
class SpecialModalHandler(Protocol):
    name: str; priority: int
    def match (self, modal_ctx: SpecialModalContext) -> Optional[Any]: ...
    def execute(self, modal_ctx: SpecialModalContext, matched: Any, executor: ActionExecutor,) -> ActionResult: ...
class SpecialModalRegistry:
    def __init__(self) -> None: self._entries: List[Tuple[int, int, SpecialModalHandler]] = []; self._seq: int = 0
    def register(self, handler: SpecialModalHandler) -> None:
        self._entries = [e for e in self._entries if e[2].name != handler.name]; self._seq += 1
        self._entries.append((int(handler.priority), self._seq, handler)); self._entries.sort(key = lambda item: (item[0], item[1]))
    def unregister(self, name: str) -> None: self._entries = [e for e in self._entries if e[2].name != name]
    @property
    def handlers(self) -> Tuple[SpecialModalHandler, ...]: return tuple(item[2] for item in self._entries)
    def dispatch(self, modal_ctx: SpecialModalContext, executor: ActionExecutor, *, skip_names: Sequence[str] = (),) -> Optional[ActionResult]:
        skipped = frozenset(str(n) for n in skip_names if n)
        for handler in self.handlers:
            if handler.name in skipped: continue
            matched = handler.match (modal_ctx)
            if matched is not None: return handler.execute(modal_ctx, matched, executor)
        return None
__all__ = ["SpecialModalContext", "SpecialModalHandler", "SpecialModalRegistry", "clean_option_text", "click_safe_exit", "det_center", "extract_card_internal_text", "resolve_card_option_text", "extract_equipment_from_ocr", "extract_role_from_ocr", "find_modal_confirm_button", "fuzzy_match_score", "get_special_modal_ui_keywords", "load_modal_config", "resolve_role_name", "score_equipment_option",]
