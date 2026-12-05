from __future__ import annotations
import difflib
import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
from core.infra.action import ActionExecutor
from core.season.fuzzy_matcher import best_window_ratio
from core.season.repository import get_data_repository
from core.state_machine._scorer.types import is_boss_preview_card
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.combat_node import reset_match_pipeline
from core.state_machine.nodes.shared_helpers import (_card_left_axis, _extract_slot_ocr_if_needed, _get_card_ocr_text,)
from core.state_machine.subtasks import (click_target, extract_detection_ocr_text, find_confirm_target, get_ctx_resolution, is_btn_battle_in_action,)
logger = logging.getLogger("StateNodes.BossPreview"); _NORM_BOSS_RE = re.compile(r"[\s·•・\.\-_:：,，!！\?？\[\]【】()（）「」『』]+")
_RE_CJK = re.compile(r"[\u4e00-\u9fff]"); _RE_POP_FRAC = re.compile(r"^\s*\d{1,2}\s*[/\\／|]\s*\d{1,2}\s*$")
_RE_LEADING_NOISE = re.compile(r"^[\dA-Za-z\s·•・\.\-_:：,，!！\?？\[\]【】()（）「」『』|/\\]+"); _RE_TRAILING_NOISE = re.compile(r"[\dA-Za-z\s·•・\.\-_:：,，!！\?？\[\]【】()（）「」『』|/\\]+$")
_DEFAULT_START_KEYWORDS = ("开始货币战争", "开始博弈", "进入货币战争", "标准博弈", "超频博弈", "开始游戏", "开启对局", "进入对局",); _DEFAULT_ADVANCE_KEYWORDS = ("下一步", "继续", "确认", "确定", "进入",)
_EXTRA_FACTION_BOSS_MAP: Dict[str, str] = {"赤月狩猎集团": "步离战首•呼雷",}
def _normalize_boss_text(text: str) -> str: return _NORM_BOSS_RE.sub("", str(text or "")).strip().lower()
def _resolve_boss_name(raw_text: str, competitors: Sequence[Dict[str, Any]]) -> Optional[str]:
    cleaned_display = " ".join(str(raw_text or "").split()).strip()
    if not cleaned_display: return None
    norm_ocr = _normalize_boss_text(cleaned_display)
    if not norm_ocr: return None
    for comp in competitors:
        if not isinstance(comp, dict): continue
        for bname in comp.get("boss_names") or ():
            bs = str(bname or "").strip(); nb = _normalize_boss_text(bs)
            if nb and nb in norm_ocr: return bs
    for comp in competitors:
        if not isinstance(comp, dict): continue
        for bname in comp.get("boss_names") or ():
            bs = str(bname or "").strip(); parts = re.split(r"[•·」』\s]+", bs)
            short = parts[- 1].strip() if parts else ""; ns = _normalize_boss_text(short)
            if len(ns) >= 2 and ns in norm_ocr: return bs
    for extra_g, extra_b in _EXTRA_FACTION_BOSS_MAP.items():
        if _normalize_boss_text(extra_g) in norm_ocr: return extra_b
    for comp in competitors:
        if not isinstance(comp, dict): continue
        gname = str(comp.get("group_name") or "").strip(); ng = _normalize_boss_text(gname)
        if ng and ng in norm_ocr: bnames = [str(x).strip() for x in (comp.get("boss_names") or ()) if str(x).strip()]; return bnames[0] if bnames else gname
    best_fuzzy_boss: Optional[str] = None; best_fuzzy_score: float = 0.0
    segments = [s for s in re.split(r"[\r\n\t /|]+", cleaned_display) if s.strip()]; norm_segments = [_normalize_boss_text(seg) for seg in segments if _normalize_boss_text(seg)]
    if norm_ocr not in norm_segments: norm_segments.append(norm_ocr)
    for comp in competitors:
        if not isinstance(comp, dict): continue
        bnames = [str(x).strip() for x in (comp.get("boss_names") or ()) if str(x).strip()]; primary_boss = bnames[0] if bnames else str(comp.get("group_name") or "").strip()
        if not primary_boss: continue
        cand_keys: List[Tuple[str, str]] = []
        for bs in bnames:
            nb = _normalize_boss_text(bs)
            if len(nb) >= 2: cand_keys.append((nb, bs))
            parts = re.split(r"[•·」』\s]+", bs); short = parts[- 1].strip() if parts else ""
            ns = _normalize_boss_text(short)
            if len(ns) >= 2 and ns != nb: cand_keys.append((ns, bs))
        gname = str(comp.get("group_name") or "").strip(); ng = _normalize_boss_text(gname)
        if len(ng) >= 2: cand_keys.append((ng, primary_boss))
        for key_norm, canonical_boss in cand_keys:
            for seg in norm_segments:
                if not seg: continue
                ratio = best_window_ratio(key_norm, seg, short_margin = 4)
                if ratio >= 0.66 and ratio > best_fuzzy_score: best_fuzzy_score = ratio; best_fuzzy_boss = canonical_boss
    if best_fuzzy_boss: return best_fuzzy_boss
    return cleaned_display
def extract_match_bosses_from_ctx(ctx: Any) -> List[Optional[str]]:
    if ctx is None: return []
    dets = getattr(ctx, "detections", None) or []
    if not dets: return []
    cap_w, cap_h = get_ctx_resolution(ctx); eff_w = float(cap_w or 1920)
    eff_h = float(cap_h or 1080); raw_boss_cards = [d for d in dets if is_boss_preview_card(d, eff_w, eff_h)]
    if not raw_boss_cards: return []
    boss_cards = _dedup_boss_cards(raw_boss_cards)[: 3]
    try: _extract_slot_ocr_if_needed(boss_cards, ctx, force_full_det = True)
    except TypeError: _extract_slot_ocr_if_needed(boss_cards, ctx)
    repo = get_data_repository(); boss_db = repo.get_json("bwiki_bosses.json", default = {})
    competitors = boss_db.get("competitors", []) if isinstance(boss_db, dict) else []; resolved: List[Optional[str]] = []
    for card in boss_cards: raw_txt = _get_card_ocr_text(card, ctx); resolved.append(_resolve_boss_name(raw_txt, competitors))
    return resolved
def _dedup_boss_cards(cards: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    sorted_cards = sorted(cards, key = _card_left_axis); unique: List[Dict[str, Any]] = []
    for c in sorted_cards:
        cx = _card_left_axis(c)
        if any(abs(cx - _card_left_axis(u)) < 40.0 for u in unique): continue
        unique.append(c)
    return unique
def _det_center_xy(det: Dict[str, Any]) -> Tuple[float, float]:
    box = det.get("box")
    if isinstance(box, (list, tuple)) and len(box) >= 4: return (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5
    center = det.get("center")
    if isinstance(center, (list, tuple)) and len(center) >= 2: return float(center[0]), float(center[1])
    return 0.0, 0.0
def _dedup_affix_boxes(boxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    sorted_boxes = sorted(boxes, key = lambda d: (_det_center_xy(d)[0], _det_center_xy(d)[1])); unique: List[Dict[str, Any]] = []
    for det in sorted_boxes:
        cx, cy = _det_center_xy(det)
        if any(abs(cx - _det_center_xy(u)[0]) < 30.0 and abs(cy - _det_center_xy(u)[1]) < 25.0 for u in unique): continue
        unique.append(det)
    return unique
def _affix_fuzzy_score(na: str, norm_ocr: str) -> Tuple[float, float]:
    full_r = difflib.SequenceMatcher(None, na, norm_ocr).ratio()
    if len(norm_ocr) <= len(na): return full_r, full_r
    best_r = max(full_r, best_window_ratio(na, norm_ocr, short_margin = 0)); win_plus = len(na) + 1
    if len(norm_ocr) >= win_plus:
        sm_cls = difflib.SequenceMatcher
        for i in range(0, len(norm_ocr) - win_plus + 1):
            r = sm_cls(None, na, norm_ocr[i: i + win_plus]).ratio()
            if r > best_r: best_r = r
    return best_r, full_r
def _resolve_enemy_affix_name(raw_text: str, affixes: Sequence[Dict[str, Any]]) -> Optional[str]:
    cleaned_display = " ".join(str(raw_text or "").split()).strip()
    if not cleaned_display or _RE_POP_FRAC.match (cleaned_display): return None
    norm_ocr = _normalize_boss_text(cleaned_display)
    if not norm_ocr: return None
    catalog: List[Tuple[str, str]] = []
    for item in affixes or ():
        if not isinstance(item, dict): continue
        aname = str(item.get("name") or "").strip(); na = _normalize_boss_text(aname)
        if aname and na: catalog.append((na, aname))
    catalog.sort(key = lambda pair: len(pair[0]), reverse = True)
    for na, canonical in catalog:
        if na == norm_ocr: return canonical
    for na, canonical in catalog:
        if na in norm_ocr:
            if len(norm_ocr) > len(na):
                sub_full_r = difflib.SequenceMatcher(None, na, norm_ocr).ratio(); better_long: Optional[str] = None
                better_long_r: float = sub_full_r
                for lna, lcan in catalog:
                    if len(lna) <= len(na): break
                    lr = difflib.SequenceMatcher(None, lna, norm_ocr).ratio()
                    if lr >= 0.82 and lr > better_long_r: better_long_r = lr; better_long = lcan
                if better_long is not None: return better_long
            return canonical
    best_affix: Optional[str] = None; best_rank: Tuple[float, float, int, int] = (0.0, 0.0, - 999, 0)
    for na, canonical in catalog:
        if len(na) < 2: continue
        score, full_r = _affix_fuzzy_score(na, norm_ocr); len_diff = abs(len(na) - len(norm_ocr))
        if score >= 0.72:
            rank = (score, full_r, - len_diff, len(na))
            if rank > best_rank: best_rank = rank; best_affix = canonical
    if best_affix: return best_affix
    stripped = _RE_TRAILING_NOISE.sub("", _RE_LEADING_NOISE.sub("", cleaned_display)).strip()
    if len(_RE_CJK.findall(stripped)) >= 2: return stripped
    return None
def _ocr_affix_det_if_needed(det: Dict[str, Any], ctx: Any) -> str:
    existing = str(extract_detection_ocr_text(det, ctx) or "").strip()
    if existing: return existing
    frame = getattr(ctx, "frame", None); box = det.get("box")
    if frame is None or not isinstance(box, (list, tuple)) or len(box) < 4: return ""
    try:
        from core.perception.ocr_engine import get_shared_ocr_engine
        ocr = get_shared_ocr_engine()
        if ocr is None: return ""
        box_i = [int(round(float(v))) for v in box[: 4]]; txt, score = ocr.recognize_roi(frame, box = box_i, skip_detection = True, use_cache = False)
        clean_txt = str(txt or "").strip()
        if not clean_txt:
            txt_fb, score_fb = ocr.recognize_roi(frame, box = box_i, skip_detection = False, use_cache = False); clean_txt = str(txt_fb or "").strip()
            score = score_fb
        if clean_txt:
            det["text"] = clean_txt; det["ocr_text"] = clean_txt
            det["text_score"] = float(score or 0.0); det.setdefault("ocr", {})["raw_text"] = clean_txt
        return clean_txt
    except Exception: return ""
def extract_enemy_affixes_from_ctx(ctx: Any) -> List[str]:
    if ctx is None: return []
    dets = getattr(ctx, "detections", None) or []
    if not dets: return []
    cap_w, cap_h = get_ctx_resolution(ctx); eff_w = float(cap_w or 1920)
    eff_h = float(cap_h or 1080); has_boss_cards = any(is_boss_preview_card(d, eff_w, eff_h) for d in dets)
    has_prep_board = any(d.get("class_name") in ("slot_bench", "slot_front", "btn_refresh", "btn_buy_exp") for d in dets)
    if has_prep_board and not has_boss_cards: return []
    raw_pops = [d for d in dets if d.get("class_name") == "num_pop"]
    if not raw_pops: return []
    if has_boss_cards: lower_pops = [d for d in raw_pops if not (isinstance(d.get("box"), (list, tuple)) and len(d["box"]) >= 4) or _det_center_xy(d)[1] >= eff_h * 0.65]; candidate_pops = lower_pops or raw_pops
    else:
        lower_pops = [d for d in raw_pops if (isinstance(d.get("box"), (list, tuple)) and len(d["box"]) >= 4 and _det_center_xy(d)[1] >= eff_h * 0.72) or bool(_RE_CJK.search(str(extract_detection_ocr_text(d, ctx) or "")))]
        if len(lower_pops) < 2 and not any(_RE_CJK.search(str(extract_detection_ocr_text(d, ctx) or "")) for d in lower_pops): return []
        candidate_pops = lower_pops
    affix_dets = _dedup_affix_boxes(candidate_pops); repo = get_data_repository()
    affix_db = repo.get_json("bwiki_affixes.json", default = {}); affix_entries = affix_db.get("affixes", []) if isinstance(affix_db, dict) else []
    resolved: List[str] = []; seen = set()
    for det in affix_dets:
        raw_txt = _ocr_affix_det_if_needed(det, ctx); name = _resolve_enemy_affix_name(raw_txt, affix_entries)
        if name and name not in seen: seen.add(name); resolved.append(name)
    return resolved
class BossPreviewStateNode(BaseStateNode):
    state_id = StateID.BOSS_PREVIEW
    def __init__(self, policy_engine: Optional[Any] = None, board_ledger: Optional[Any] = None, equipment_mgr: Optional[Any] = None, refresh_tracker: Optional[Any] = None, supply_node: Optional[Any] = None, state_machine: Optional[Any] = None, * args: Any, ** kwargs: Any,) -> None:
        super().__init__(* args, ** kwargs); self.policy_engine = policy_engine
        self.board_ledger = board_ledger; self.equipment_mgr = equipment_mgr
        self.refresh_tracker = refresh_tracker; self.supply_node = supply_node
        self.state_machine = state_machine; self._entry_reset_done: bool = False; self._last_reset_match_id: Optional[str] = None
    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        dets = getattr(ctx, "detections", []) or []; extra = getattr(ctx, "extra_info", None) or {}
        cap_w, cap_h = get_ctx_resolution(ctx); eff_w = float(cap_w or 1920)
        eff_h = float(cap_h or 1080); repo = get_data_repository()
        lobby_kw = repo.get_ui_keywords("lobby"); start_kws = tuple(lobby_kw.get("start_game_keywords") or _DEFAULT_START_KEYWORDS)
        battle_btns = [d for d in dets if d.get("class_name") == "btn_battle"]; matched_start_btn: Optional[Dict[str, Any]] = None
        matched_advance_btn: Optional[Dict[str, Any]] = None
        for btn in battle_btns:
            btxt = re.sub(r"[\s「」『』“”\"'《》【】\[\]()（）:：·•・,，。!！\?？]+", "", str(extract_detection_ocr_text(btn, ctx) or ""),)
            if btxt and any(kw and kw in btxt for kw in start_kws): matched_start_btn = btn; break
            if btxt and matched_advance_btn is None and any(kw and kw in btxt for kw in _DEFAULT_ADVANCE_KEYWORDS): matched_advance_btn = btn
        from core.state_machine.match_state import GLOBAL_MATCH_STATE
        cur_match_id = getattr(GLOBAL_MATCH_STATE, "match_id", None)
        if getattr(GLOBAL_MATCH_STATE, "is_match_ended", False) or (self._last_reset_match_id is not None and cur_match_id != self._last_reset_match_id):
            self._entry_reset_done = False
        should_reset = bool(getattr(GLOBAL_MATCH_STATE, "is_match_ended", False) or matched_start_btn is not None or extra.get("is_lobby_screen") or extra.get("is_match_start_screen"))
        if should_reset:
            if not self._entry_reset_done:
                reset_match_pipeline("boss_preview_start" if matched_start_btn is not None else "boss_preview_new_match", board_ledger = self.board_ledger, policy_engine = self.policy_engine, equipment_mgr = self.equipment_mgr, supply_node = self.supply_node, refresh_tracker = self.refresh_tracker, state_machine = self.state_machine,); self._entry_reset_done = True; self._last_reset_match_id = getattr(GLOBAL_MATCH_STATE, "match_id", None)
        else: self._entry_reset_done = False; self._last_reset_match_id = None
        raw_boss_cards = [d for d in dets if is_boss_preview_card(d, eff_w, eff_h)]; boss_cards = _dedup_boss_cards(raw_boss_cards)[: 3]
        if boss_cards:
            try: _extract_slot_ocr_if_needed(boss_cards, ctx, force_full_det = True)
            except TypeError: _extract_slot_ocr_if_needed(boss_cards, ctx)
        partner_label = ""
        for pdet in dets:
            if pdet.get("class_name") == "slot_partner":
                ptxt = str(extract_detection_ocr_text(pdet, ctx) or "").strip()
                if ptxt and hasattr(GLOBAL_MATCH_STATE, "resolve_and_set_partner_from_text"):
                    try:
                        rec = GLOBAL_MATCH_STATE.resolve_and_set_partner_from_text(ptxt)
                        if rec is not None: partner_label = str(getattr(rec, "display_label", "") or getattr(rec, "name", "") or "").strip()
                    except Exception: pass
                break
        if not partner_label:
            cur_p = getattr(GLOBAL_MATCH_STATE, "partner", None)
            if cur_p is not None: partner_label = str(getattr(cur_p, "display_label", "") or getattr(cur_p, "name", "") or "").strip()
        boss_db = repo.get_json("bwiki_bosses.json", default = {}); competitors = boss_db.get("competitors", []) if isinstance(boss_db, dict) else []
        resolved_bosses: List[Optional[str]] = []
        for card in boss_cards: raw_txt = _get_card_ocr_text(card, ctx); resolved_bosses.append(_resolve_boss_name(raw_txt, competitors))
        if hasattr(GLOBAL_MATCH_STATE, "set_match_bosses"): GLOBAL_MATCH_STATE.set_match_bosses(resolved_bosses)
        else:
            padded = tuple((list(resolved_bosses) + [None, None, None])[: 3])
            try: GLOBAL_MATCH_STATE.match_bosses = padded
            except Exception: pass
        resolved_affixes = extract_enemy_affixes_from_ctx(ctx)
        if resolved_affixes and hasattr(GLOBAL_MATCH_STATE, "set_enemy_affixes"):
            try: GLOBAL_MATCH_STATE.set_enemy_affixes(resolved_affixes)
            except Exception: pass
        detail_parts: List[str] = [f"位面首领 [{(' / '.join(b or '未知首领' for b in resolved_bosses) or '无')}]"]
        if partner_label: detail_parts.append(f"奇遇伙伴 [{partner_label}]")
        if resolved_affixes: detail_parts.append(f"敌方词缀 [{' / '.join(resolved_affixes)}]")
        detail_summary = "、".join(detail_parts); target_btn = matched_start_btn or matched_advance_btn or find_confirm_target(ctx) or (battle_btns[0] if battle_btns else None)
        if target_btn is not None:
            if is_btn_battle_in_action(target_btn, ctx): return ActionResult(success = True, action_type = "boss_preview_idle", message = "首领预览界面按钮处于行动中，保持等待",)
            if not click_target(executor, target_btn, ctx = ctx): return ActionResult(success = False, action_type = "boss_preview_click_failed", message = "首领预览推进按钮坐标无效或点击失败",)
            return ActionResult(success = True, action_type = "boss_preview_confirmed", message = f"已记录{detail_summary}并点击推进",)
        from core.infra.geometry import get_anchor_pos, normalized_box_to_pixels
        cx, cy = get_anchor_pos((0.5, 0.88), eff_w, eff_h); bx1, by1, bx2, by2 = normalized_box_to_pixels((0.45, 0.85, 0.55, 0.91), eff_w, eff_h)
        fallback_target = {"center": (cx, cy), "box": [bx1, by1, bx2, by2],}
        if not click_target(executor, fallback_target, ctx = ctx): return ActionResult(success = False, action_type = "boss_preview_click_failed", message = "首领预览底部兜底坐标点击失败",)
        return ActionResult(success = True, action_type = "boss_preview_confirmed", message = f"已记录{detail_summary}并点击底部居中继续",)
__all__ = ["is_boss_preview_card", "extract_match_bosses_from_ctx", "extract_enemy_affixes_from_ctx", "_resolve_boss_name", "_resolve_enemy_affix_name", "BossPreviewStateNode",]
