# -*- coding: utf-8 -*-
"""
core/state_machine/subtasks/ocr_guards.py - 状态机交互与出战安全 OCR 校验门禁
"""
from __future__ import annotations

import hashlib
import logging
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.settings import GLOBAL_SETTINGS
from core.state_machine.context import PerceptionContext

logger = logging.getLogger("SubTasks.OCRGuards")

_subtask_ocr_lock = threading.Lock()
_subtask_ocr_engine_instance = None
_OCR_MEMO_LOCK = threading.RLock()
_OCR_CONTENT_MEMO: "OrderedDict[Tuple[Any, ...], str]" = OrderedDict()
_OCR_MEMO_MAX_SIZE = 512


def __getattr__(name: str) -> List[str]:
    """按需动态读取 GLOBAL_SETTINGS.ocr 词表，避免模块导入期冻结配置"""
    if name == "CONFIRM_CLASS_NAMES":
        return list(GLOBAL_SETTINGS.ocr.confirm_class_names)
    if name == "CONFIRM_KEYWORDS":
        return list(GLOBAL_SETTINGS.ocr.confirm_general_keywords)
    if name == "SETTLEMENT_KEYWORDS":
        return list(GLOBAL_SETTINGS.ocr.settlement_keywords)
    if name == "ACTION_IN_PROGRESS_KEYWORDS":
        return list(GLOBAL_SETTINGS.ocr.action_in_progress_keywords)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _get_subtask_ocr_engine() -> Any:
    global _subtask_ocr_engine_instance
    with _subtask_ocr_lock:
        if _subtask_ocr_engine_instance is None:
            try:
                try:
                    from core.perception.ocr_engine import get_shared_ocr_engine
                    _subtask_ocr_engine_instance = get_shared_ocr_engine()
                except ImportError:
                    _subtask_ocr_engine_instance = None
                if _subtask_ocr_engine_instance is None:
                    from core.perception.ocr_engine import RapidOCREngine
                    if RapidOCREngine is not None:
                        _subtask_ocr_engine_instance = RapidOCREngine()
            except Exception as exc:
                logger.debug(f"Subtask 局部 OCR 引擎加载失败: {exc}")
                _subtask_ocr_engine_instance = None
        return _subtask_ocr_engine_instance


def _crop_digest(frame: Any, box: Sequence[float]) -> Optional[Tuple[int, int, int, int, bytes]]:
    """计算局部 ROI 像素降采样摘要，用于线程安全的跨帧 OCR 内容缓存"""
    if frame is None or not hasattr(frame, "shape") or getattr(frame, "size", 0) == 0:
        return None
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(round(float(box[0])))))
    y1 = max(0, min(h - 1, int(round(float(box[1])))))
    x2 = max(x1 + 1, min(w, int(round(float(box[2])))))
    y2 = max(y1 + 1, min(h, int(round(float(box[3])))))
    roi = frame[y1:y2, x1:x2]
    if getattr(roi, "size", 0) == 0:
        return None
    sample = roi[::2, ::2]
    try:
        digest = hashlib.blake2b(sample.tobytes(), digest_size=8).digest()
    except Exception:
        return None
    return (x1, y1, x2, y2, digest)


def extract_slots_ocr_if_needed(
    slots: Sequence[Dict[str, Any]],
    ctx: Optional[Any] = None,
) -> None:
    """对候选槽位列表按需补全 OCR 文本（优先复用槽位/缓存，缺失时调用局部 OCR 并写回）"""
    if not slots:
        return
    frame = getattr(ctx, "frame", None) if ctx is not None else None
    for slot in slots:
        if not isinstance(slot, dict):
            continue
        if any(slot.get(k) for k in ("ocr_text", "text", "raw_text")):
            continue
        box = slot.get("box")
        if not box or len(box) < 4:
            continue
        digest_key = _crop_digest(frame, box) if frame is not None else None
        if digest_key is not None:
            with _OCR_MEMO_LOCK:
                cached = _OCR_CONTENT_MEMO.get(digest_key)
                if cached is not None:
                    _OCR_CONTENT_MEMO.move_to_end(digest_key)
                    slot["ocr_text"] = cached
                    continue
        txt = extract_detection_ocr_text(slot, ctx)
        if txt and digest_key is not None:
            with _OCR_MEMO_LOCK:
                _OCR_CONTENT_MEMO[digest_key] = txt
                _OCR_CONTENT_MEMO.move_to_end(digest_key)
                while len(_OCR_CONTENT_MEMO) > _OCR_MEMO_MAX_SIZE:
                    _OCR_CONTENT_MEMO.popitem(last=False)


def extract_detection_ocr_text(det: Dict[str, Any], ctx: Optional[Any] = None) -> str:
    """提取检测目标的 OCR 文本（聚合 det 字段、ctx token 缓存与局部 RapidOCR）"""
    if not isinstance(det, dict):
        return ""

    for key in ("ocr_text", "text", "raw_text"):
        val = det.get(key)
        if val and str(val).strip():
            return str(val).strip()

    ocr_val = det.get("ocr")
    if isinstance(ocr_val, dict):
        raw = ocr_val.get("raw_text") or ocr_val.get("text")
        if raw and str(raw).strip():
            return str(raw).strip()
    elif isinstance(ocr_val, str) and ocr_val.strip():
        return ocr_val.strip()

    box = det.get("box", [])
    if ctx is not None and box and len(box) >= 4:
        if hasattr(ctx, "get_text_in_box"):
            t = ctx.get_text_in_box(box)
            if t and t.strip():
                det["ocr_text"] = t.strip()
                return t.strip()

    frame = getattr(ctx, "frame", None) if ctx else None
    if frame is not None and box and len(box) >= 4:
        ocr_eng = _get_subtask_ocr_engine()
        if ocr_eng and hasattr(ocr_eng, "recognize_roi"):
            try:
                ibox = [int(v) for v in box[:4]]
                t, _ = ocr_eng.recognize_roi(frame, box=ibox)
                if t and t.strip():
                    det["ocr_text"] = t.strip()
                    return t.strip()
            except Exception as e:
                logger.debug(f"局部 OCR 提取异常: {e}")

    return ""


def is_btn_battle_in_action(btn: Optional[Dict[str, Any]], ctx: Optional[Any] = None) -> bool:
    """判断 btn_battle 是否处于'敌方行动中'或'我方行动中'等对局执行中状态

    若处于行动中状态，则严禁对其执行点击，防止干扰对局流转或重复无效交互。
    """
    if not btn or not isinstance(btn, dict):
        return False
    txt = extract_detection_ocr_text(btn, ctx)
    if not txt:
        return False
    txt_clean = "".join(str(txt).split())
    return any(kw in txt_clean for kw in GLOBAL_SETTINGS.ocr.action_in_progress_keywords)


def find_confirm_target(ctx: Optional[PerceptionContext]) -> Optional[Dict[str, Any]]:
    """在检测列表中查找确认或战斗按钮（自动排除'敌方行动中'/'我方行动中'等非交互态）"""
    if not ctx or not getattr(ctx, "detections", None):
        return None
    confirm_classes = GLOBAL_SETTINGS.ocr.confirm_class_names
    for d in ctx.detections:
        if d.get("class_name") in confirm_classes:
            if is_btn_battle_in_action(d, ctx):
                continue
            return d
    return None


def find_confirm_button_by_ocr(
    ctx: Optional[PerceptionContext],
    required_keywords: Optional[List[str]] = None,
    forbidden_keywords: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """在检测列表中查找含有特定 OCR 文本的确认按钮 (btn_battle / btn_confirm)

    严格防误触规则：
    - 文本必须包含 required_keywords 中的任意一个（默认: ["确认选择", "确认", "确定", "认选择"]）
    - 文本不能包含 forbidden_keywords 中的任意一个（默认: ["出战", "战斗", "敌方行动中", "我方行动中", "行动中"]）
    - 若没有符合条件的确认按钮，严格返回 None（杜绝将右下角"出战"误当做确认按钮点击）
    """
    if not ctx or not getattr(ctx, "detections", None):
        return None

    req_kws = list(
        required_keywords
        if required_keywords is not None
        else GLOBAL_SETTINGS.ocr.confirm_required_keywords
    )
    forb_kws = list(
        forbidden_keywords
        if forbidden_keywords is not None
        else GLOBAL_SETTINGS.ocr.confirm_forbidden_keywords
    )

    confirm_classes = GLOBAL_SETTINGS.ocr.confirm_class_names
    for d in ctx.detections:
        if d.get("class_name") in confirm_classes:
            txt = extract_detection_ocr_text(d, ctx)
            d["ocr_text"] = txt
            txt_clean = "".join(str(txt).split())
            has_req = any(kw in txt_clean for kw in req_kws)
            has_forb = any(kw in txt_clean for kw in forb_kws)
            if has_req and not has_forb:
                return d
    return None


def find_keyword_target(ctx: Optional[PerceptionContext], keywords: List[str]) -> Optional[Dict[str, Any]]:
    """在 OCR 结果中查找匹配关键字的目标"""
    if not ctx:
        return None
    ocr_list = getattr(ctx, "ocr_tokens", []) or getattr(ctx, "ocr_results", [])
    for item in ocr_list:
        text = item.get("text", "") or item.get("raw_text", "")
        if any(kw in text for kw in keywords):
            return item
    return None


__all__ = [
    "CONFIRM_CLASS_NAMES",
    "CONFIRM_KEYWORDS",
    "SETTLEMENT_KEYWORDS",
    "ACTION_IN_PROGRESS_KEYWORDS",
    "extract_detection_ocr_text",
    "extract_slots_ocr_if_needed",
    "is_btn_battle_in_action",
    "find_confirm_target",
    "find_confirm_button_by_ocr",
    "find_keyword_target",
]
