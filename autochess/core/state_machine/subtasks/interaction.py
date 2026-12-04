from __future__ import annotations
import logging
import math
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from core.infra.action import ActionExecutor
from core.settings import GLOBAL_SETTINGS
from core.state_machine.context import PerceptionContext
from core.state_machine.subtasks.ocr_guards import is_btn_battle_in_action
logger = logging.getLogger("SubTasks.Interaction"); _INTERACTION_LOCK = threading.RLock()
def get_ctx_resolution(ctx: Optional[Any]) -> Tuple[Optional[int], Optional[int]]:
    res = getattr(ctx, "resolution", None)
    if isinstance(res, (tuple, list)) and len(res) >= 2 and res[0] > 0 and res[1] > 0: return int(res[0]), int(res[1])
    return None, None
def _finite(vals: Any) -> Optional[Tuple[float, ...]]:
    try: out = tuple(float(v) for v in vals)
    except (TypeError, ValueError): return None
    return out if all(math.isfinite(v) for v in out) else None
def _is_valid_box(box: Any, cap_w: Optional[int] = None, cap_h: Optional[int] = None) -> bool:
    if not isinstance(box, (list, tuple)) or len(box) < 4: return False
    vals = _finite(box[: 4])
    if vals is None: return False
    x1, y1, x2, y2 = vals
    if x1 < 0.0 or y1 < 0.0 or x2 <= x1 or y2 <= y1: return False
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    if cap_w is not None and cap_w > 0 and (x1 >= cap_w or cx >= cap_w): return False
    if cap_h is not None and cap_h > 0 and (y1 >= cap_h or cy >= cap_h): return False
    return True
def _is_valid_center(center: Any, cap_w: Optional[int] = None, cap_h: Optional[int] = None) -> bool:
    if not isinstance(center, (list, tuple)) or len(center) != 2 or None in (center[0], center[1]): return False
    vals = _finite(center)
    if vals is None: return False
    cx, cy = vals
    if (cx == 0.0 and cy == 0.0) or cx < 0.0 or cy < 0.0: return False
    if cap_w is not None and cap_w > 0 and cx >= cap_w: return False
    if cap_h is not None and cap_h > 0 and cy >= cap_h: return False
    return True
def _call_click_fallback(executor: Any, x: int, y: int, cap_w: Optional[int], cap_h: Optional[int]) -> Any:
    try: return executor.click(x, y, is_capture_coords = True, cap_w = cap_w, cap_h = cap_h)
    except TypeError: return executor.click(x, y)
def click_target(executor: Optional[ActionExecutor], target: Optional[Dict[str, Any]], ctx: Optional[Any] = None,) -> bool:
    if not target or not executor: return False
    if target.get("class_name") in GLOBAL_SETTINGS.ocr.confirm_class_names:
        if is_btn_battle_in_action(target, ctx): logger.info("检测到 btn_battle 处于行动中状态（%s），拦截点击", target.get("ocr_text", "行动中")); return False
    cap_w, cap_h = get_ctx_resolution(ctx); box = target.get("box")
    center = target.get("center"); rect: Any = None
    point: Optional[Tuple[int, int]] = None; gaussian_jitter = True
    if _is_valid_box(box, cap_w = cap_w, cap_h = cap_h): rect = box; point = (int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2))
    elif _is_valid_center(center, cap_w = cap_w, cap_h = cap_h):
        cx, cy = int(center[0]), int(center[1]); rect = [max(0, cx - 4), max(0, cy - 4), min(cap_w, cx + 4) if (cap_w is not None and cap_w > 0) else (cx + 4), min(cap_h, cy + 4) if (cap_h is not None and cap_h > 0) else (cy + 4),]
        point = (cx, cy); gaussian_jitter = False
    else: return False
    if hasattr(executor, "click_box"):
        if gaussian_jitter: res = executor.click_box(rect, cap_w = cap_w, cap_h = cap_h)
        else: res = executor.click_box(rect, use_gaussian_jitter = False, cap_w = cap_w, cap_h = cap_h)
    elif hasattr(executor, "click"): res = _call_click_fallback(executor, point[0], point[1], cap_w, cap_h)
    else: return False
    if isinstance(res, dict) and res.get("skipped"): return False
    return True if res is None else bool(res)
def _click_card_and_confirm(executor: Optional[ActionExecutor], card: Optional[Dict[str, Any]], confirm_btn: Optional[Dict[str, Any]], ctx: Optional[PerceptionContext] = None, delay_s: Optional[float] = None, refresh_state: Optional[Dict[str, Any]] = None,) -> bool:
    eff_delay = float(delay_s if delay_s is not None else GLOBAL_SETTINGS.timing.modal_card_to_confirm_delay_s); card_center = card.get("center") if isinstance(card, dict) else None
    state = refresh_state
    if state is None:
        try:
            from core.state_machine.nodes.shared_helpers import _three_card_refresh_state
            state = _three_card_refresh_state
        except Exception: state = {}
    now = time.time(); skip_card_click = False
    if confirm_btn is not None and card_center and isinstance(state, dict):
        with _INTERACTION_LOCK: last_center = state.get("last_clicked_card_center"); last_ts = float(state.get("last_clicked_card_ts", 0.0))
        if last_center: dist = ((card_center[0] - last_center[0]) ** 2 + (card_center[1] - last_center[1]) ** 2) ** 0.5; skip_card_click = dist <= 30 and (now - last_ts) < 1.5
    clicked = False
    if card and not skip_card_click:
        clicked = click_target(executor, card, ctx = ctx) or clicked
        if card_center and isinstance(state, dict):
            with _INTERACTION_LOCK: state["last_clicked_card_center"] = card_center; state["last_clicked_card_ts"] = now
    if confirm_btn:
        if card and not skip_card_click and executor and not getattr(executor, "dry_run", False) and eff_delay > 0: time.sleep(eff_delay)
        return bool(click_target(executor, confirm_btn, ctx = ctx))
    return bool(clicked)
def card_left_axis(det: Dict[str, Any]) -> float:
    if not isinstance(det, dict): return 0.0
    for candidate, min_len in ((det.get("box"), 4), (det.get("center"), 2)):
        if isinstance(candidate, (list, tuple)) and len(candidate) >= min_len:
            try: return float(candidate[0])
            except (TypeError, ValueError): pass
    return 0.0
def is_same_button(btn_a: Optional[Dict[str, Any]], btn_b: Optional[Dict[str, Any]], tol_px: float = 24.0) -> bool:
    if not isinstance(btn_a, dict) or not isinstance(btn_b, dict): return False
    ca, cb = btn_a.get("center"), btn_b.get("center")
    if not (isinstance(ca, (list, tuple)) and len(ca) >= 2 and isinstance(cb, (list, tuple)) and len(cb) >= 2): return False
    try: dx, dy = float(ca[0]) - float(cb[0]), float(ca[1]) - float(cb[1])
    except (TypeError, ValueError): return False
    return (dx * dx + dy * dy) <= float(tol_px) * float(tol_px)
def _resolve_roi_bounds(box_or_pt: Any, frame_w: int, frame_h: int, patch_radius: int = 32) -> Optional[Tuple[int, int, int, int]]:
    if box_or_pt is None or frame_w <= 0 or frame_h <= 0: return None
    target = (box_or_pt.get("box") or box_or_pt.get("center")) if isinstance(box_or_pt, dict) else box_or_pt
    if not isinstance(target, (list, tuple)): return None
    try:
        if len(target) >= 4: x1, y1, x2, y2 = (int(round(float(v))) for v in target[: 4])
        elif len(target) >= 2:
            cx, cy = int(round(float(target[0]))), int(round(float(target[1]))); r = max(8, int(patch_radius))
            x1, y1, x2, y2 = cx - r, cy - r, cx + r, cy + r
        else: return None
    except (TypeError, ValueError): return None
    x1, y1 = max(0, min(frame_w - 1, x1)), max(0, min(frame_h - 1, y1)); x2, y2 = max(x1 + 1, min(frame_w, x2)), max(y1 + 1, min(frame_h, y2))
    if x2 <= x1 or y2 <= y1: return None
    return x1, y1, x2, y2
def verify_local_slot_roi_changed(pre_frame: Any, post_frame: Any, src_box_or_pt: Any, dst_box_or_pt: Any = None, *, mad_threshold: float = 2.0, patch_radius: int = 32,) -> bool:
    if pre_frame is None or post_frame is None: return True
    try:
        import numpy as np
        pre_arr, post_arr = np.asarray(pre_frame), np.asarray(post_frame)
    except Exception: return True
    if pre_arr.size == 0 or post_arr.size == 0 or pre_arr.shape != post_arr.shape: return True
    if not bool(np.any(pre_arr)) and not bool(np.any(post_arr)): return True
    fh, fw = int(pre_arr.shape[0]), int(pre_arr.shape[1]); checked = False
    for target in (src_box_or_pt, dst_box_or_pt):
        bounds = _resolve_roi_bounds(target, fw, fh, patch_radius = patch_radius)
        if bounds is None: continue
        x1, y1, x2, y2 = bounds; pre_crop = pre_arr[y1: y2, x1: x2].astype(np.float32)
        if pre_crop.size == 0: continue
        checked = True
        if float(np.mean(np.abs(pre_crop - post_arr[y1: y2, x1: x2].astype(np.float32)))) >= float(mad_threshold): return True
    return not checked
def drag_safe(executor: Optional[ActionExecutor], from_pt: Any, to_pt: Any, cap_w: Optional[int] = None, cap_h: Optional[int] = None, *, verify_fn: Optional[Callable[[], bool]] = None, verify_delay_s: float = 0.0, result_out: Optional[Dict[str, Any]] = None,) -> bool:
    def _set_result(ok_val: bool, reason_val: str = "") -> None:
        if isinstance(result_out, dict): result_out["ok"], result_out["reason"] = bool(ok_val), str(reason_val or "")
    if not executor or not _is_valid_center(from_pt, cap_w = cap_w, cap_h = cap_h) or not _is_valid_center(to_pt, cap_w = cap_w, cap_h = cap_h): _set_result(False, "invalid_drag_coords"); return False
    sx, sy, ex, ey = int(from_pt[0]), int(from_pt[1]), int(to_pt[0]), int(to_pt[1])
    if not hasattr(executor, "drag"): _set_result(False, "executor_no_drag"); return False
    try: res = executor.drag(sx, sy, ex, ey, cap_w = cap_w, cap_h = cap_h)
    except TypeError: res = executor.drag(sx, sy, ex, ey)
    if isinstance(res, dict) and res.get("skipped"): _set_result(False, str(res.get("reason") or "drag_skipped")); return False
    if not (True if res is None else bool(res)): _set_result(False, str(res.get("reason") if isinstance(res, dict) else "") or "drag_failed"); return False
    if not bool(getattr(executor, "dry_run", False)) and verify_fn is not None:
        if verify_delay_s > 0.0: time.sleep(float(verify_delay_s))
        try: landed = bool(verify_fn())
        except Exception as exc: logger.warning("拖拽落点回读异常，按未落地处理: %s", exc); landed = False
        if not landed:
            logger.warning("检测到拖拽未落地（源/目标槽位未发生预期迁移），拒绝提交脏台账: (%d,%d)->(%d,%d)", sx, sy, ex, ey); _set_result(False, "drag_no_drop")
            return False
    _set_result(True, ""); return True
def drag_with_readback(executor: Optional[ActionExecutor], from_pt: Any, to_pt: Any, cap_w: Optional[int] = None, cap_h: Optional[int] = None, *, verify_fn: Optional[Callable[[], bool]] = None, verify_delay_s: float = 0.0,) -> Dict[str, Any]:
    meta: Dict[str, Any] = {"ok": False, "reason": ""}; ok = drag_safe(executor, from_pt, to_pt, cap_w = cap_w, cap_h = cap_h, verify_fn = verify_fn, verify_delay_s = verify_delay_s, result_out = meta,)
    return {"ok": bool(ok), "reason": str(meta.get("reason") or ("" if ok else "drag_failed"))}
__all__ = ["get_ctx_resolution", "_is_valid_box", "_is_valid_center", "click_target", "_click_card_and_confirm", "card_left_axis", "is_same_button", "verify_local_slot_roi_changed", "drag_safe", "drag_with_readback",]
