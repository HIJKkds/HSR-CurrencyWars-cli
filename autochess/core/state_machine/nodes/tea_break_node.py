from __future__ import annotations
import logging
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from core.infra.action import ActionExecutor
from core.season.repository import get_data_repository
from core.state_machine._scorer.types import is_large_left_partner
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.shared_helpers import _reset_three_card_refresh_state
from core.state_machine.subtasks import (click_target, extract_detection_ocr_text, extract_slots_ocr_if_needed, get_ctx_resolution,)
def _box_overlap_ratio(a: Sequence[float], b: Sequence[float],) -> float:
    if len(a) < 4 or len(b) < 4: return 0.0
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1])); ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    if iw <= 0.0 or ih <= 0.0: return 0.0
    inter = iw * ih; area_a = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    area_b = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1]))); return inter / min(area_a, area_b)
logger = logging.getLogger("StateNodes.TeaBreak"); _DEFAULT_RETURN_KEYWORDS: Tuple[str, ...] = ("返回", "离开", "不了", "算了", "跳过")
_DEFAULT_CONFIRM_KEYWORDS: Tuple[str, ...] = ("确定", "确认"); _DEFAULT_ADVANCE_KEYWORDS: Tuple[str, ...] = ("点击空白处继续", "点击继续", "空白处继续", "继续")
_PENDING_TTL_SEC: float = 10.0; ZERO_BTN_BLIND_HARD_CAP = 6
RETURN_INTERCEPT_HARD_CAP = 3; _DEFAULT_CONFIRM_ANCHOR_RATIOS: Tuple[Tuple[float, float], ...] = ((0.845, 0.905), (0.500, 0.955),)
_CONFIRM_MAX_TEXT_CHARS: int = 8
def _as_int(value: Any) -> Optional[int]:
    try: return int(value)
    except (TypeError, ValueError): return None
def _collect_bonds(active: set[str], source: Any) -> None:
    for raw in [getattr(source, "main_bond", "")] + list(getattr(source, "secondary_bonds", ()) or ()):
        bond = str(raw or "").strip()
        if bond: active.add(bond)
def load_tea_break_config() -> Dict[str, Any]:
    repo = get_data_repository(); cfg = repo.get_weights("tea_break") or {}; kw_sec = repo.get_ui_keywords("tea_break")
    cfg = cfg if isinstance(cfg, dict) else {}; kw_sec = kw_sec if isinstance(kw_sec, dict) else {}
    return_kws = tuple(str(k).strip() for k in (cfg.get("return_keywords") or kw_sec.get("return_keywords") or _DEFAULT_RETURN_KEYWORDS) if str(k).strip()); confirm_kws = tuple(str(k).strip() for k in (cfg.get("confirm_keywords") or kw_sec.get("confirm_keywords") or _DEFAULT_CONFIRM_KEYWORDS) if str(k).strip())
    advance_kws = tuple(str(k).strip() for k in (cfg.get("advance_keywords") or kw_sec.get("advance_keywords") or _DEFAULT_ADVANCE_KEYWORDS) if str(k).strip()); confirm_x_ratio = float(cfg.get("confirm_x_ratio", 0.85) or 0.85)
    confirm_x_ratio = max(0.55, min(0.96, confirm_x_ratio)); zero_btn_fallback = max(1, int(cfg.get("zero_btn_fallback_frames", 3) or 3))
    anchors: List[Tuple[float, float]] = []; raw_anchors = cfg.get("confirm_anchor_ratios") or kw_sec.get("confirm_anchor_ratios")
    if isinstance(raw_anchors, (list, tuple)):
        for pair in raw_anchors:
            if not isinstance(pair, (list, tuple)) or len(pair) < 2: continue
            try: ax, ay = float(pair[0]), float(pair[1])
            except (TypeError, ValueError): continue
            anchors.append((max(0.05, min(0.98, ax)), max(0.05, min(0.98, ay))))
    if not anchors: anchors = list(_DEFAULT_CONFIRM_ANCHOR_RATIOS)
    return {"confirm_x_ratio": confirm_x_ratio, "confirm_anchor_ratios": anchors, "zero_btn_fallback_frames": zero_btn_fallback, "return_base_weight": float(cfg.get("return_base_weight", 10.0)), "default_option_weight": float(cfg.get("default_option_weight", 50.0)), "return_keywords": return_kws, "confirm_keywords": confirm_kws, "advance_keywords": advance_kws, "by_option": cfg.get("by_option") if isinstance(cfg.get("by_option"), dict) else {},}
def _resolve_match_snapshot(match_state: Optional[Any], board_ledger: Optional[Any], policy_engine: Optional[Any] = None,) -> Dict[str, Any]:
    hp: Optional[int] = None; gold: Optional[int] = None; stage: str = ""; partner_name: str = ""; active_bonds: set[str] = set()
    if match_state is not None:
        hp = _as_int(getattr(match_state, "hp", None)); gold = _as_int(getattr(match_state, "gold", None))
        stage = str(getattr(match_state, "stage", "") or "").strip(); partner_obj = getattr(match_state, "partner", None)
        if partner_obj is not None: partner_name = str(getattr(partner_obj, "name", None) or getattr(partner_obj, "partner_name", None) or (partner_obj.get("name") or partner_obj.get("partner_name") if isinstance(partner_obj, dict) else "") or "").strip()
        _collect_bonds(active_bonds, match_state)
        syn_map = getattr(match_state, "active_synergies", None)
        if isinstance(syn_map, dict):
            for bn, cnt in syn_map.items():
                if bn and (cnt is None or (isinstance(cnt, (int, float)) and cnt > 0)): active_bonds.add(str(bn).strip())
    if board_ledger is not None:
        if gold is None: gold = _as_int(getattr(board_ledger, "current_gold", None))
        if hp is None: hp = _as_int(getattr(board_ledger, "current_hp", getattr(board_ledger, "player_hp", None)))
    if policy_engine is not None: _collect_bonds(active_bonds, policy_engine)
    return {"hp": hp, "gold": gold, "stage": stage, "partner_name": partner_name, "active_bonds": active_bonds,}
def score_tea_break_option(raw_text: str, config: Dict[str, Any], match_state: Optional[Any] = None, board_ledger: Optional[Any] = None, policy_engine: Optional[Any] = None,) -> Tuple[float, str, bool, List[str]]:
    clean = "".join(str(raw_text or "").split()); return_kws = config.get("return_keywords") or _DEFAULT_RETURN_KEYWORDS
    return_base = float(config.get("return_base_weight", 10.0)); default_opt = float(config.get("default_option_weight", 50.0))
    if clean and any(kw in clean for kw in return_kws if kw):
        if len(clean) <= 8 or any(clean == kw or clean.startswith(kw) for kw in return_kws if kw): return return_base, "返回", True, ["返回选项"]
    snap = _resolve_match_snapshot(match_state, board_ledger, policy_engine); stage = snap["stage"]
    plane_prefix = f"{stage.split('-')[0]}-" if "-" in stage else ""; cur_partner = snap["partner_name"]
    hp = snap["hp"]; gold = snap["gold"]; active_bonds = snap["active_bonds"]; by_option = config.get("by_option") or {}
    best_match: Optional[Tuple[int, str, Dict[str, Any]]] = None
    if clean and isinstance(by_option, dict):
        for title, entry in by_option.items():
            t = str(title or "").strip()
            if not t or t.startswith("TODO_") or not isinstance(entry, dict): continue
            req_partner = str(entry.get("partner") or "").strip()
            if req_partner and cur_partner and req_partner != cur_partner: continue
            aliases = [str(a).strip() for a in (entry.get("aliases") or []) if str(a).strip()]; cands = [t] + aliases
            hit_len = 0
            for c in cands:
                cc = "".join(c.split())
                if not cc: continue
                if cc == clean: hit_len = max(hit_len, len(cc) + 100)
                elif cc in clean: hit_len = max(hit_len, len(cc))
                elif len(clean) >= 2 and clean in cc: hit_len = max(hit_len, len(clean))
            if hit_len > 0:
                if req_partner and cur_partner and req_partner == cur_partner: hit_len += 20
                if best_match is None or hit_len > best_match[0]: best_match = (hit_len, t, entry)
    if best_match is None: return default_opt, (clean or "未录入增益选项"), False, ["默认增益分"]
    _hit, matched_title, entry = best_match; reasons: List[str] = [f"命中配置:{matched_title}"]
    score = float(entry.get("weight", default_opt)); stage_weights = entry.get("stage_weights")
    if isinstance(stage_weights, dict):
        if stage and stage in stage_weights: score = float(stage_weights[stage]); reasons.append(f"阶段({stage})={score:.1f}")
        elif plane_prefix and plane_prefix in stage_weights: score = float(stage_weights[plane_prefix]); reasons.append(f"位面({plane_prefix})={score:.1f}")
    rules = entry.get("state_rules")
    if isinstance(rules, dict):
        low_hp_th = int(rules.get("low_hp_threshold", 0) or 0); low_hp_bonus = float(rules.get("low_hp_bonus", 0.0) or 0.0)
        if hp is not None and low_hp_th > 0 and low_hp_bonus != 0.0 and hp <= low_hp_th: score += low_hp_bonus; reasons.append(f"低血({hp}<={low_hp_th}){low_hp_bonus:+.1f}")
        high_gold_th = int(rules.get("high_gold_threshold", 0) or 0); high_gold_bonus = float(rules.get("high_gold_bonus", 0.0) or 0.0)
        if gold is not None and high_gold_th > 0 and high_gold_bonus != 0.0 and gold >= high_gold_th: score += high_gold_bonus; reasons.append(f"高金({gold}>={high_gold_th}){high_gold_bonus:+.1f}")
        low_gold_th = int(rules.get("low_gold_threshold", 0) or 0); low_gold_bonus = float(rules.get("low_gold_bonus", 0.0) or 0.0)
        if gold is not None and low_gold_th > 0 and low_gold_bonus != 0.0 and gold <= low_gold_th: score += low_gold_bonus; reasons.append(f"低金({gold}<={low_gold_th}){low_gold_bonus:+.1f}")
        pref_bonds = [str(b).strip() for b in (rules.get("preferred_bonds") or []) if str(b).strip()]; pref_bonus = float(rules.get("preferred_bond_bonus", 0.0) or 0.0)
        if pref_bonds and pref_bonus != 0.0 and active_bonds:
            hit_bonds = [b for b in pref_bonds if b in active_bonds]
            if hit_bonds: score += pref_bonus; reasons.append(f"羁绊({','.join(hit_bonds)}){pref_bonus:+.1f}")
    return round(score, 2), matched_title, False, reasons
def _box_geometry(det: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
    box = det.get("box")
    if isinstance(box, (list, tuple)) and len(box) >= 4: x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3]); return x1, y1, x2, y2, (x1 + x2) * 0.5, (y1 + y2) * 0.5
    c = det.get("center") or (0.0, 0.0); cx = float(c[0]) if isinstance(c, (list, tuple)) and len(c) >= 1 else 0.0
    cy = float(c[1]) if isinstance(c, (list, tuple)) and len(c) >= 2 else 0.0; return cx, cy, cx, cy, cx, cy
class TeaBreakStateNode(BaseStateNode):
    state_id = StateID.TEA_BREAK
    def __init__(self, policy_engine: Optional[Any] = None, board_ledger: Optional[Any] = None, * args: Any, ** kwargs: Any,) -> None:
        super().__init__(* args, ** kwargs); self.policy_engine = policy_engine; self.board_ledger = board_ledger
        self.reset_runtime_state()
    def reset_runtime_state(self) -> None:
        self._pending_option: Optional[Dict[str, Any]] = None; self._last_confirmed_option: Optional[Dict[str, Any]] = None
        self._zero_btn_streak: int = 0; self._zero_btn_blind_count: int = 0
        self._return_intercept_count: int = 0; self._confirm_anchor_idx: int = 0
    def _click_option_right_confirm(self, executor: ActionExecutor, det: Dict[str, Any], confirm_x_ratio: float, cap_w: Optional[int] = None, cap_h: Optional[int] = None, confirm_y_ratio: float = 0.50,) -> bool:
        x1, y1, x2, y2, cx, cy = _box_geometry(det); bw = x2 - x1; bh = y2 - y1
        if bw > 4.0: tx = int(round(x1 + bw * confirm_x_ratio)); ty = int(round(y1 + bh * confirm_y_ratio)) if bh > 4.0 else int(round(cy))
        else: tx, ty = int(round(cx)), int(round(cy))
        if tx <= 0 and ty <= 0: return False
        try: res = executor.click(tx, ty, is_capture_coords = True, cap_w = cap_w, cap_h = cap_h)
        except TypeError: res = executor.click(tx, ty)
        if isinstance(res, dict) and res.get("skipped"): return False
        return True
    def _find_confirm_in_ocr_tokens(self, ctx: PerceptionContext, confirm_keywords: Sequence[str], sw: float, sh: float, *, pending: Optional[Dict[str, Any]] = None, within_box: Optional[Sequence[float]] = None,) -> Optional[Dict[str, Any]]:
        tokens = list(getattr(ctx, "ocr_tokens", None) or getattr(ctx, "ocr_results", None) or ())
        if not tokens: return None
        p_ref_x, p_ref_y = sw * 0.85, sh * 0.85
        if isinstance(pending, dict):
            px1, py1, px2, py2 = pending.get("box", (0.0, 0.0, 0.0, 0.0)); pc = pending.get("center", (0.0, 0.0))
            if px2 > px1 and py2 > py1: p_ref_x = float(px2); p_ref_y = (float(py1) + float(py2)) * 0.5
            elif pc and (pc[0] or pc[1]): p_ref_x, p_ref_y = float(pc[0]), float(pc[1])
        wb = tuple(float(v) for v in within_box[: 4]) if (within_box and len(within_box) >= 4) else None; cands: List[Tuple[int, float, Dict[str, Any]]] = []
        for tok in tokens:
            if not isinstance(tok, dict): continue
            raw_txt = str(tok.get("text") or tok.get("raw_text") or ""); txt = "".join(raw_txt.split())
            if not txt or len(txt) > _CONFIRM_MAX_TEXT_CHARS: continue
            if not any(kw and kw in txt for kw in confirm_keywords): continue
            x1, y1, x2, y2, cx, cy = _box_geometry(tok)
            if cx <= 0.0 and cy <= 0.0: continue
            if wb is not None:
                if not (wb[0] - 12.0 <= cx <= wb[2] + 12.0 and wb[1] - 12.0 <= cy <= wb[3] + 12.0): continue
            else:
                if cx < float(sw) * 0.40 and cy < float(sh) * 0.45: continue
            exact_prio = 0 if txt in ("确定", "确认", "确认选择") else 1; dist = math.hypot(cx - p_ref_x, cy - p_ref_y)
            target_det = {"box": [x1, y1, x2, y2] if (x2 > x1 and y2 > y1) else [cx - 24, cy - 16, cx + 24, cy + 16], "center": (int(round(cx)), int(round(cy))), "ocr_text": txt,}; cands.append((exact_prio, dist, target_det))
        if not cands: return None
        cands.sort(key = lambda item: (item[0], item[1])); return cands[0][2]
    @staticmethod
    def _is_standalone_confirm_btn(btn: Dict[str, Any], confirm_keywords: Sequence[str], return_keywords: Sequence[str], sw: float,) -> bool:
        txt = "".join(str(extract_detection_ocr_text(btn) or "").split())
        if not txt or len(txt) > _CONFIRM_MAX_TEXT_CHARS: return False
        if any(kw and kw in txt for kw in return_keywords): return False
        if not any(kw and kw in txt for kw in confirm_keywords): return False
        x1, _y1, x2, _y2, _cx, _cy = _box_geometry(btn); bw = x2 - x1
        if txt in ("确定", "确认", "确认选择"): return True
        return bw <= 0.0 or bw < float(sw) * 0.25
    def _click_confirm_anchor(self, executor: ActionExecutor, cfg: Dict[str, Any], sw: float, sh: float,) -> bool:
        anchors = cfg.get("confirm_anchor_ratios") or _DEFAULT_CONFIRM_ANCHOR_RATIOS
        if not anchors: return False
        idx = int(getattr(self, "_confirm_anchor_idx", 0) or 0) % len(anchors); ax, ay = anchors[idx]
        self._confirm_anchor_idx = idx + 1; tx = int(round(float(sw) * float(ax))); ty = int(round(float(sh) * float(ay)))
        if tx <= 0 or ty <= 0: return False
        try: res = executor.click(tx, ty, is_capture_coords = True, cap_w = int(sw), cap_h = int(sh))
        except TypeError: res = executor.click(tx, ty)
        if isinstance(res, dict) and res.get("skipped"): return False
        logger.info("【幕间茶歇】按确认锚点(%d, %d)兜底点击确定按钮", tx, ty); return True
    def _find_confirm_by_text_fallback(self, dets: Sequence[Dict[str, Any]], btns: Sequence[Dict[str, Any]], pending: Dict[str, Any], confirm_keywords: Sequence[str], sw: float, sh: float,) -> List[Tuple[float, Dict[str, Any]]]:
        btn_ids = {id(b) for b in btns}; p_cx, p_cy = pending.get("center", (0.0, 0.0))
        max_dist = max(160.0, float(sh) * 0.18); found: List[Tuple[float, Dict[str, Any]]] = []
        for d in dets:
            if not isinstance(d, dict) or id(d) in btn_ids: continue
            txt = "".join(str(extract_detection_ocr_text(d) or "").split())
            if not txt or len(txt) > _CONFIRM_MAX_TEXT_CHARS: continue
            if not any(kw and kw in txt for kw in confirm_keywords): continue
            x1, y1, x2, y2, cx, cy = _box_geometry(d)
            if (x2 - x1) <= 0 or (y2 - y1) <= 0: continue
            if cy < float(sh) * 0.45: continue
            in_bottom_right_confirm_zone = (cx >= float(sw) * 0.55 and cy >= float(sh) * 0.50); dist = math.hypot(cx - p_cx, cy - p_cy)
            if (not in_bottom_right_confirm_zone) and dist > max_dist: continue
            found.append((dist, d))
        found.sort(key = lambda pair: pair[0]); return found
    def _finish_confirm(self, ok: bool, executor: ActionExecutor, cfg: Dict[str, Any], sw: float, sh: float, now: float, pending: Optional[Dict[str, Any]], message: str,) -> ActionResult:
        if not ok: ok = self._click_confirm_anchor(executor, cfg, sw, sh)
        self._last_confirmed_option = {** pending, "retry_count": 1, "ts": now} if pending is not None else None
        self._pending_option = None; self._confirm_anchor_idx = 0
        return ActionResult(success = ok, action_type = "tea_break_confirm_option", message = message)
    def _find_matching_pending_box(self, btns: Sequence[Dict[str, Any]], pending: Dict[str, Any], sh: float, confirm_keywords: Sequence[str] = (),) -> Optional[Dict[str, Any]]:
        p_cx, p_cy = pending.get("center", (0.0, 0.0)); p_title = str(pending.get("matched_title") or ""); p_clean = str(pending.get("clean_text") or "")
        p_box = tuple(pending.get("box", (0.0, 0.0, 0.0, 0.0))); p_w = max(1.0, float(p_box[2]) - float(p_box[0])); max_dist = max(90.0, sh * 0.10)
        best: Optional[Tuple[float, Dict[str, Any]]] = None
        for b in btns:
            btxt = "".join(extract_detection_ocr_text(b).split())
            if btxt and any(kw and kw in btxt for kw in confirm_keywords): continue
            x1, y1, x2, y2, cx, cy = _box_geometry(b); txt_hit = bool((p_clean and p_clean in btxt) or (p_title and p_title in btxt))
            overlap = _box_overlap_ratio(p_box, (x1, y1, x2, y2)); same_col = abs(cx - p_cx) <= max(60.0, p_w * 0.35)
            vert_overlap = min(float(y2), float(p_box[3])) - max(float(y1), float(p_box[1])); same_band = vert_overlap >= 0.40 * max(1.0, min(float(y2) - float(y1), p_w * 1.2))
            dist_ok = math.hypot(cx - p_cx, cy - p_cy) <= max_dist
            if not (overlap >= 0.30 or txt_hit or (same_col and same_band and dist_ok)): continue
            score = (2.0 if txt_hit else 0.0) + overlap
            if best is None or score > best[0]: best = (score, b)
        return best[1] if best is not None else None
    def _synthesize_option_btns_from_ocr(self, ctx: PerceptionContext, cfg: Dict[str, Any], sw: float, sh: float) -> List[Dict[str, Any]]:
        """When YOLO misses option boxes on TEA_BREAK, cluster right-column OCR tokens into clickable option cards."""
        tokens = list(getattr(ctx, "ocr_tokens", None) or ())
        if not tokens:
            return []
        return_kws = cfg.get("return_keywords") or _DEFAULT_RETURN_KEYWORDS
        confirm_kws = cfg.get("confirm_keywords") or _DEFAULT_CONFIRM_KEYWORDS
        right_tokens: List[Tuple[float, float, float, float, str]] = []
        for tok in tokens:
            if not isinstance(tok, dict):
                continue
            txt = str(tok.get("text") or tok.get("raw_text") or "").strip()
            if not txt:
                continue
            x1, y1, x2, y2, cx, cy = _box_geometry(tok)
            if x2 <= x1 or y2 <= y1:
                continue
            # Exclude top bar (stage / hp / 返回备战界面) and left-side partner portrait
            if y1 < sh * 0.22 or cy > sh * 0.93 or x1 < sw * 0.48:
                continue
            right_tokens.append((x1, y1, x2, y2, txt))
        if not right_tokens:
            return []
        # If there is a standalone return button token in the lower right column, use its x1 as option-column anchor
        ret_x1s = [
            x1 for x1, _y1, _x2, y2, txt in right_tokens
            if y2 >= sh * 0.55 and len("".join(txt.split())) <= 6 and any(kw and kw in "".join(txt.split()) for kw in return_kws)
        ]
        if ret_x1s:
            anchor_x1 = min(ret_x1s)
            aligned = [t for t in right_tokens if abs(t[0] - anchor_x1) <= sw * 0.06]
            if aligned:
                right_tokens = aligned
        right_tokens.sort(key=lambda t: (t[1], t[0]))
        clusters: List[List[Tuple[float, float, float, float, str]]] = []
        gap_thresh = max(36.0, sh * 0.042)
        for item in right_tokens:
            if not clusters:
                clusters.append([item])
                continue
            prev_cluster = clusters[-1]
            prev_max_y2 = max(t[3] for t in prev_cluster)
            if (item[1] - prev_max_y2) <= gap_thresh:
                prev_cluster.append(item)
            else:
                clusters.append([item])
        synth: List[Dict[str, Any]] = []
        for cl in clusters:
            x1 = min(t[0] for t in cl)
            y1 = min(t[1] for t in cl)
            x2 = max(t[2] for t in cl)
            y2 = max(t[3] for t in cl)
            joined = " ".join(t[4] for t in cl).strip()
            clean = "".join(joined.split())
            if not clean:
                continue
            is_ret_or_conf = any(kw and kw in clean for kw in return_kws) or any(kw and kw in clean for kw in confirm_kws)
            # Expand narrow button text box rightward to approximate clickable option card width
            card_x2 = max(x2, min(sw * 0.94, x1 + sw * 0.34))
            card_y2 = max(y2, min(sh * 0.94, y1 + max(48.0, (y2 - y1) + 12.0)))
            if len(clean) < 2 and not is_ret_or_conf:
                continue
            synth.append({
                "class_name": "btn_battle",
                "box": [x1, y1, card_x2, card_y2],
                "center": (int(round((x1 + card_x2) * 0.5)), int(round((y1 + card_y2) * 0.5))),
                "ocr_text": joined,
                "text": joined,
                "_ocr_synthesized": True,
            })
        return synth

    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        _reset_three_card_refresh_state(self); cfg = load_tea_break_config()
        sw, sh = get_ctx_resolution(ctx)
        try: from core.state_machine.match_state import GLOBAL_MATCH_STATE
        except Exception: GLOBAL_MATCH_STATE = None
        if GLOBAL_MATCH_STATE is not None:
            extra = getattr(ctx, "extra_info", None); already_updated = isinstance(extra, dict) and extra.get("_ms_updated_frame_id") == id(ctx)
            if not already_updated:
                try:
                    GLOBAL_MATCH_STATE.update_from_perception(ctx)
                    if isinstance(extra, dict): extra["_ms_updated_frame_id"] = id(ctx)
                except Exception: pass
        dets = getattr(ctx, "detections", []) or []; btns = [d for d in dets if d.get("class_name") in ("btn_battle", "btn_confirm")]
        if len(btns) < 2:
            ocr_btns = self._synthesize_option_btns_from_ocr(ctx, cfg, sw, sh)
            if len(ocr_btns) > len(btns):
                btns = ocr_btns
        btns.sort(key = lambda d: (_box_geometry(d)[5], _box_geometry(d)[4]))
        if not btns:
            self._zero_btn_streak += 1; threshold = int(cfg.get("zero_btn_fallback_frames", 3))
            if self._zero_btn_streak >= threshold and self._zero_btn_blind_count >= ZERO_BTN_BLIND_HARD_CAP:
                self._zero_btn_streak = 0; logger.warning("TeaBreak zero-button blind click hard cap (%d) reached; waiting instead of clicking again", ZERO_BTN_BLIND_HARD_CAP,)
                return ActionResult(success = False, action_type = "tea_break_blind_cap_reached", message = f"TeaBreak zero-button blind click hard cap {ZERO_BTN_BLIND_HARD_CAP} reached, waiting",)
            if self._zero_btn_streak >= threshold:
                self._zero_btn_streak = 0; self._zero_btn_blind_count += 1
                if self._pending_option is not None:
                    ok = self._click_confirm_anchor(executor, cfg, sw, sh); logger.info("【幕间茶歇】已点选选项但连续 %d 帧无按钮，按确定锚点兜底点击", threshold)
                    return ActionResult(success = ok, action_type = "tea_break_confirm_option", message = f"已选选项【{self._pending_option.get('matched_title', '')}】无按钮帧，按确定锚点兜底确认",)
                fx, fy = int(round(sw * 0.85)), int(round(sh * 0.88))
                try: executor.click(fx, fy, is_capture_coords = True, cap_w = sw, cap_h = sh)
                except TypeError: executor.click(fx, fy)
                logger.info("【幕间茶歇】连续 %d 帧无按钮，兜底轻点右下角空白处 (%d, %d) 推进对话", threshold, fx, fy); return ActionResult(success = True, action_type = "tea_break_fallback_advance", message = f"连续{threshold}帧无按钮，轻点右下角空白处推进",)
            return ActionResult(success = True, action_type = "tea_break_wait", message = f"幕间茶歇等待按钮出现 ({self._zero_btn_streak}/{threshold})",)
        self._zero_btn_streak = 0; extract_slots_ocr_if_needed(btns, ctx)
        confirm_kws = cfg.get("confirm_keywords") or _DEFAULT_CONFIRM_KEYWORDS; return_kws = cfg.get("return_keywords") or _DEFAULT_RETURN_KEYWORDS
        confirm_x_ratio = float(cfg.get("confirm_x_ratio", 0.85)); now = time.monotonic()
        for attr in ("_pending_option", "_last_confirmed_option"):
            opt = getattr(self, attr)
            if opt is not None and (now - float(opt.get("ts", 0.0))) > _PENDING_TTL_SEC: setattr(self, attr, None)
        if self._pending_option is not None:
            pending = self._pending_option; p_cx, p_cy = pending.get("center", (0.0, 0.0))
            p_x1, _p_y1, p_x2, _p_y2 = pending.get("box", (0.0, 0.0, 0.0, 0.0)); p_w = max(1.0, p_x2 - p_x1); confirm_cands: List[Tuple[int, float, Dict[str, Any]]] = []
            for b in btns:
                b_txt = "".join(extract_detection_ocr_text(b).split())
                if b_txt and any(kw in b_txt for kw in confirm_kws if kw):
                    bx1, by1, bx2, by2, bcx, bcy = _box_geometry(b); bw = bx2 - bx1
                    is_wide_card = bool(bw > 0 and bw >= p_w * 0.65 and bw >= sw * 0.20); dist = math.hypot(bcx - p_cx, bcy - p_cy)
                    confirm_cands.append((1 if is_wide_card else 0, dist, b))
            if not confirm_cands: fb_cands = self._find_confirm_by_text_fallback(dets, btns, pending, confirm_kws, sw, sh); confirm_cands = [(0, dist, d) for dist, d in fb_cands]
            if confirm_cands:
                confirm_cands.sort(key = lambda item: (item[0], item[1])); is_wide_card, _dist, c_btn = confirm_cands[0]
                if is_wide_card:
                    tok_target = self._find_confirm_in_ocr_tokens(ctx, confirm_kws, sw, sh, pending = pending, within_box = c_btn.get("box")) or self._find_confirm_in_ocr_tokens(ctx, confirm_kws, sw, sh, pending = pending)
                    if tok_target is not None: ok = click_target(executor, tok_target, ctx = ctx)
                    else: ok = self._click_option_right_confirm(executor, c_btn, confirm_x_ratio, cap_w = sw, cap_h = sh)
                else: ok = click_target(executor, c_btn, ctx = ctx)
                return self._finish_confirm(ok, executor, cfg, sw, sh, now, pending, f"幕间茶歇二次确认选项【{pending.get('matched_title', '')}】")
            tok_confirm = self._find_confirm_in_ocr_tokens(ctx, confirm_kws, sw, sh, pending = pending)
            if tok_confirm is not None:
                return self._finish_confirm(click_target(executor, tok_confirm, ctx = ctx), executor, cfg, sw, sh, now, pending, f"幕间茶歇按 OCR 定位确认选项【{pending.get('matched_title', '')}】")
            target_box: Optional[Dict[str, Any]] = self._find_matching_pending_box(btns, pending, sh, confirm_kws)
            if target_box is None and len(btns) >= 2 and (p_x2 > 0.0 or p_x1 > 0.0) and (p_x2 >= p_x1): target_box = pending
            if target_box is not None:
                return self._finish_confirm(self._click_option_right_confirm(executor, target_box, confirm_x_ratio, cap_w = sw, cap_h = sh), executor, cfg, sw, sh, now, pending, f"幕间茶歇按右侧坐标兜底确认【{pending.get('matched_title', '')}】")
            self._pending_option = None; self._last_confirmed_option = None
        if len(btns) == 1:
            self._last_confirmed_option = None; target = btns[0]
            txt = "".join(extract_detection_ocr_text(target).split()); advance_kws = cfg.get("advance_keywords") or _DEFAULT_ADVANCE_KEYWORDS
            single_return_kws = cfg.get("return_keywords") or _DEFAULT_RETURN_KEYWORDS; hits_advance = any(kw and kw in txt for kw in advance_kws); hits_return = any(kw and kw in txt for kw in single_return_kws)
            if hits_return and not hits_advance and self._return_intercept_count < RETURN_INTERCEPT_HARD_CAP:
                self._return_intercept_count += 1; fx, fy = int(round(sw * 0.85)), int(round(sh * 0.88))
                try: res = executor.click(fx, fy, is_capture_coords = True, cap_w = sw, cap_h = sh)
                except TypeError: res = executor.click(fx, fy)
                ok = not (isinstance(res, dict) and res.get("skipped")); logger.info("TeaBreak single-button return/skip option intercepted (%d/%d): %s", self._return_intercept_count, RETURN_INTERCEPT_HARD_CAP, txt or "-",)
                return ActionResult(success = ok, action_type = "tea_break_return_intercepted", message = f"TeaBreak single-button return/skip intercepted, tapping blank area instead ({txt})",)
            ok = click_target(executor, target, ctx = ctx); self._return_intercept_count = 0
            return ActionResult(success = ok, action_type = "tea_break_advance", message = f"幕间茶歇推进对话（{txt or '点击空白处继续'}）",)
        standalone_confirms = [b for b in btns if self._is_standalone_confirm_btn(b, confirm_kws, return_kws, sw)]
        if standalone_confirms:
            c_btn = standalone_confirms[- 1]; c_txt = "".join(extract_detection_ocr_text(c_btn).split())
            return self._finish_confirm(click_target(executor, c_btn, ctx = ctx), executor, cfg, sw, sh, now, None, f"幕间茶歇检测到独立确认按钮【{c_txt or '确认'}】，直接点击确认")
        if self._last_confirmed_option is not None:
            last_opt = self._last_confirmed_option; still_same = self._find_matching_pending_box(btns, last_opt, sh, confirm_kws)
            if still_same is not None:
                tok_confirm = self._find_confirm_in_ocr_tokens(ctx, confirm_kws, sw, sh, pending = last_opt)
                if tok_confirm is not None:
                    ok = click_target(executor, tok_confirm, ctx = ctx); self._last_confirmed_option = None
                    return ActionResult(success = ok, action_type = "tea_break_confirm_option", message = f"幕间茶歇复核命中 OCR 确认按钮，确认选项【{last_opt.get('matched_title', '')}】",)
                retry_cnt = int(last_opt.get("retry_count", 1) or 1)
                if retry_cnt == 1:
                    ok = self._click_option_right_confirm(executor, still_same, min(0.94, max(confirm_x_ratio + 0.06, 0.91)), cap_w = sw, cap_h = sh, confirm_y_ratio = 0.62,); last_opt["retry_count"] = 2
                    last_opt["ts"] = now; return ActionResult(success = ok, action_type = "tea_break_confirm_option", message = f"幕间茶歇二次确认未生效，尝试选项最右侧确认【{last_opt.get('matched_title', '')}】",)
                if retry_cnt in (2, 3):
                    ok = self._click_confirm_anchor(executor, cfg, sw, sh)
                    if retry_cnt >= 3: self._last_confirmed_option = None
                    else: last_opt["retry_count"] = retry_cnt + 1; last_opt["ts"] = now
                    return ActionResult(success = ok, action_type = "tea_break_confirm_option", message = f"幕间茶歇按确认锚点阶梯兜底确认【{last_opt.get('matched_title', '')}】(重试#{retry_cnt})",)
            self._last_confirmed_option = None
        scored_options: List[Tuple[int, float, float, Dict[str, Any], str, bool, List[str], str]] = []
        for idx, b in enumerate(btns):
            raw_txt = extract_detection_ocr_text(b); clean_txt = "".join(raw_txt.split())
            score, matched_title, is_ret, reasons = score_tea_break_option(raw_txt, cfg, match_state = GLOBAL_MATCH_STATE, board_ledger = self.board_ledger, policy_engine = self.policy_engine,); _x1, _y1, _x2, _y2, _cx, cy = _box_geometry(b)
            scored_options.append((0 if is_ret else 1, score, - cy, b, matched_title, is_ret, reasons, clean_txt))
        scored_options.sort(key = lambda item: (item[0], item[1], item[2]), reverse = True); _non_ret, best_score, _neg_cy, best_btn, best_title, best_is_ret, best_reasons, best_clean = scored_options[0]
        ok = click_target(executor, best_btn, ctx = ctx)
        if ok:
            self._confirm_anchor_idx = 0; bx1, by1, bx2, by2, bcx, bcy = _box_geometry(best_btn)
            self._pending_option = {"box": (bx1, by1, bx2, by2), "center": (bcx, bcy), "matched_title": best_title, "clean_text": best_clean, "is_return": best_is_ret, "ts": now,}; logger.info("【幕间茶歇】第1步选中选项【%s】(score=%.1f, %s)，待下帧点击框内右侧确认", best_title, best_score, ", ".join(best_reasons),)
        return ActionResult(success = ok, action_type = "tea_break_select_option", message = f"幕间茶歇选中选项【{best_title}】(分={best_score:.1f})，等待下帧确认",)
__all__ = ["TeaBreakStateNode", "is_large_left_partner", "load_tea_break_config", "score_tea_break_option",]
