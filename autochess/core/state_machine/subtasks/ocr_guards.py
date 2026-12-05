from __future__ import annotations
import hashlib
import logging
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple
from core.settings import GLOBAL_SETTINGS
from core.state_machine.context import PerceptionContext
logger = logging.getLogger("SubTasks.OCRGuards"); _subtask_ocr_lock = threading.Lock()
_subtask_ocr_engine_instance = None; _OCR_MEMO_LOCK = threading.RLock()
_OCR_CONTENT_MEMO: "OrderedDict[Tuple[Any, ...], str]" = OrderedDict(); _OCR_MEMO_MAX_SIZE = 512
_SETTINGS_KEYWORDS = {"CONFIRM_CLASS_NAMES": "confirm_class_names", "CONFIRM_KEYWORDS": "confirm_general_keywords", "SETTLEMENT_KEYWORDS": "settlement_keywords", "ACTION_IN_PROGRESS_KEYWORDS": "action_in_progress_keywords",}
def __getattr__(name: str) -> List[str]:
    attr = _SETTINGS_KEYWORDS.get(name)
    if attr is None: raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return list(getattr(GLOBAL_SETTINGS.ocr, attr))
def _memo_put(key: Optional[Tuple[Any, ...]], text: str) -> None:
    if key is None or not text: return
    with _OCR_MEMO_LOCK:
        _OCR_CONTENT_MEMO[key] = text; _OCR_CONTENT_MEMO.move_to_end(key)
        while len(_OCR_CONTENT_MEMO) > _OCR_MEMO_MAX_SIZE: _OCR_CONTENT_MEMO.popitem(last = False)
def _get_subtask_ocr_engine() -> Any:
    global _subtask_ocr_engine_instance
    with _subtask_ocr_lock:
        try:
            from core.perception.ocr_engine import get_shared_ocr_engine
            shared = get_shared_ocr_engine()
            if shared is not None and getattr(shared, "ocr", None) is not None:
                _subtask_ocr_engine_instance = shared
                return shared
        except Exception:
            pass
        if _subtask_ocr_engine_instance is None or getattr(_subtask_ocr_engine_instance, "ocr", None) is None:
            try:
                from core.perception.ocr_engine import RapidOCREngine
                _subtask_ocr_engine_instance = RapidOCREngine() if RapidOCREngine is not None else None
            except Exception as exc:
                logger.debug(f"Subtask 局部 OCR 引擎加载失败: {exc}")
                _subtask_ocr_engine_instance = None
        return _subtask_ocr_engine_instance
def _crop_digest(frame: Any, box: Sequence[float]) -> Optional[Tuple[int, int, int, int, bytes]]:
    if frame is None or not hasattr(frame, "shape") or getattr(frame, "size", 0) == 0: return None
    h, w = frame.shape[: 2]; x1 = max(0, min(w - 1, int(round(float(box[0])))))
    y1 = max(0, min(h - 1, int(round(float(box[1]))))); x2 = max(x1 + 1, min(w, int(round(float(box[2])))))
    y2 = max(y1 + 1, min(h, int(round(float(box[3]))))); roi = frame[y1: y2, x1: x2]
    if getattr(roi, "size", 0) == 0: return None
    try: digest = hashlib.blake2b(roi[:: 2,:: 2].tobytes(), digest_size = 8).digest()
    except Exception: return None
    return (x1, y1, x2, y2, digest)
def extract_slots_ocr_if_needed(slots: Sequence[Dict[str, Any]], ctx: Optional[Any] = None) -> None:
    if not slots: return
    frame = getattr(ctx, "frame", None) if ctx is not None else None
    for slot in slots:
        if not isinstance(slot, dict): continue
        if any(slot.get(k) for k in ("ocr_text", "text", "raw_text")): continue
        box = slot.get("box")
        if not box or len(box) < 4: continue
        digest_key = _crop_digest(frame, box) if frame is not None else None
        if digest_key is not None:
            with _OCR_MEMO_LOCK:
                cached = _OCR_CONTENT_MEMO.get(digest_key)
                if cached is not None:
                    _OCR_CONTENT_MEMO.move_to_end(digest_key); slot["ocr_text"] = cached
                    continue
        txt = extract_detection_ocr_text(slot, ctx)
        if txt: _memo_put(digest_key, txt)
def extract_detection_ocr_text(det: Dict[str, Any], ctx: Optional[Any] = None) -> str:
    if not isinstance(det, dict): return ""
    for key in ("ocr_text", "text", "raw_text"):
        val = det.get(key)
        if val and str(val).strip(): return str(val).strip()
    ocr_val = det.get("ocr")
    if isinstance(ocr_val, dict):
        raw = ocr_val.get("raw_text") or ocr_val.get("text")
        if raw and str(raw).strip(): return str(raw).strip()
    elif isinstance(ocr_val, str) and ocr_val.strip(): return ocr_val.strip()
    box = det.get("box", [])
    if not box or len(box) < 4: return ""
    if ctx is not None and hasattr(ctx, "get_text_in_box"):
        t = ctx.get_text_in_box(box)
        if t and t.strip(): det["ocr_text"] = t.strip(); return t.strip()
    frame = getattr(ctx, "frame", None) if ctx else None
    if frame is None: return ""
    ocr_eng = _get_subtask_ocr_engine()
    if not ocr_eng or not hasattr(ocr_eng, "recognize_roi"): return ""
    try:
        t, _ = ocr_eng.recognize_roi(frame, box = [int(v) for v in box[: 4]])
        if t and t.strip(): det["ocr_text"] = t.strip(); return t.strip()
    except Exception as e: logger.debug(f"局部 OCR 提取异常: {e}")
    return ""
def is_btn_battle_in_action(btn: Optional[Dict[str, Any]], ctx: Optional[Any] = None) -> bool:
    if not btn or not isinstance(btn, dict): return False
    txt = extract_detection_ocr_text(btn, ctx)
    if not txt: return False
    txt_clean = "".join(str(txt).split()); return any(kw in txt_clean for kw in GLOBAL_SETTINGS.ocr.action_in_progress_keywords)
def find_confirm_target(ctx: Optional[PerceptionContext]) -> Optional[Dict[str, Any]]:
    if not ctx or not getattr(ctx, "detections", None): return None
    confirm_classes = GLOBAL_SETTINGS.ocr.confirm_class_names
    for d in ctx.detections:
        if d.get("class_name") in confirm_classes and not is_btn_battle_in_action(d, ctx): return d
    return None
def find_confirm_button_by_ocr(ctx: Optional[PerceptionContext], required_keywords: Optional[List[str]] = None, forbidden_keywords: Optional[List[str]] = None,) -> Optional[Dict[str, Any]]:
    if not ctx or not getattr(ctx, "detections", None): return None
    req_kws = list(GLOBAL_SETTINGS.ocr.confirm_required_keywords if required_keywords is None else required_keywords); forb_kws = list(GLOBAL_SETTINGS.ocr.confirm_forbidden_keywords if forbidden_keywords is None else forbidden_keywords)
    confirm_classes = GLOBAL_SETTINGS.ocr.confirm_class_names
    for d in ctx.detections:
        if d.get("class_name") not in confirm_classes: continue
        txt = extract_detection_ocr_text(d, ctx); d["ocr_text"] = txt
        txt_clean = "".join(str(txt).split())
        if any(kw in txt_clean for kw in req_kws) and not any(kw in txt_clean for kw in forb_kws): return d
    return None
def find_keyword_target(ctx: Optional[PerceptionContext], keywords: List[str]) -> Optional[Dict[str, Any]]:
    if not ctx: return None
    ocr_list = getattr(ctx, "ocr_tokens", []) or getattr(ctx, "ocr_results", [])
    for item in ocr_list:
        text = item.get("text", "") or item.get("raw_text", "")
        if any(kw in text for kw in keywords): return item
    return None
__all__ = ["CONFIRM_CLASS_NAMES", "CONFIRM_KEYWORDS", "SETTLEMENT_KEYWORDS", "ACTION_IN_PROGRESS_KEYWORDS", "extract_detection_ocr_text", "extract_slots_ocr_if_needed", "is_btn_battle_in_action", "find_confirm_target", "find_confirm_button_by_ocr", "find_keyword_target",]
