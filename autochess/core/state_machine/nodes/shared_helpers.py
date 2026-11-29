# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/shared_helpers.py - 状态机节点通用辅助兼容门面

内部实现已下沉/拆分为：
- `core/state_machine/subtasks/ocr_guards.py` & `interaction.py`（OCR 与交互原子操作）
- `core/state_machine/nodes/three_card_selector.py`（投资环境/策略三选一与 `SeasonAssetManager` Matcher 对齐）
- `core/state_machine/nodes/modal_guard.py`（弹窗低相似度拦截）

本文件保留所有历史导出符号与方法签名 100% 向后兼容。
"""
from __future__ import annotations

import hashlib
import logging
from typing import Any, Dict, List, Optional, Tuple

from core.infra.action import ActionExecutor
from core.perception.ocr_engine import get_shared_ocr_engine
from core.state_machine.nodes.modal_guard import handle_low_similarity_modal_cards
from core.state_machine.nodes.three_card_selector import (
    ThreeCardRefreshTracker,
    _calc_strat_synergy,
    _execute_three_card_select,
    _get_card_ocr_text,
    _get_dual_matchers,
    _get_refresh_button_col,
    _get_refresh_state,
    _reset_shared_matchers,
    _reset_three_card_refresh_state,
    _three_card_refresh_state,
)
from core.state_machine.subtasks import (
    _click_card_and_confirm,
    card_left_axis as _card_left_axis,
    drag_safe as _subtask_drag_safe,
    is_same_button as _subtask_is_same_button,
)
from core.state_machine.subtasks.ocr_guards import (
    _OCR_CONTENT_MEMO,
    _OCR_MEMO_LOCK,
    _OCR_MEMO_MAX_SIZE as _OCR_MEMO_MAX,
)

logger = logging.getLogger("StateNodes.SharedHelpers")


def _is_same_button(a: Optional[Dict[str, Any]], b: Optional[Dict[str, Any]]) -> bool:
    """按 box/center 几何判断是否指向同一按钮（委托 subtasks.interaction.is_same_button 并兼容精确 box）。"""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    if a is b:
        return True
    box_a, box_b = a.get("box"), b.get("box")
    if isinstance(box_a, (list, tuple)) and isinstance(box_b, (list, tuple)) and len(box_a) >= 4 and len(box_b) >= 4:
        try:
            if [float(v) for v in box_a[:4]] == [float(v) for v in box_b[:4]]:
                return True
        except (TypeError, ValueError):
            pass
    return _subtask_is_same_button(a, b, tol_px=0.0)


def _drag_safe(
    executor: Optional[ActionExecutor],
    from_pt: Optional[Tuple[int, int]],
    to_pt: Optional[Tuple[int, int]],
    cap_w: Optional[int] = None,
    cap_h: Optional[int] = None,
) -> bool:
    """安全执行拖拽动作（委托 subtasks.interaction.drag_safe）。"""
    return _subtask_drag_safe(executor, from_pt, to_pt, cap_w=cap_w, cap_h=cap_h)


def _get_ocr_engine() -> Any:
    """统一委托线程安全的 get_shared_ocr_engine()，消除双套私有机体缓存。"""
    try:
        return get_shared_ocr_engine()
    except Exception as exc:
        logger.warning("按需局部 OCR 引擎加载失败: %s", exc)
        return None


def _crop_digest(crop: Any) -> str:
    """对裁剪像素内容做 64bit 内容摘要（blake2b）。"""
    return hashlib.blake2b(crop.tobytes(), digest_size=8).hexdigest()


def _extract_slot_ocr_if_needed(
    cards: List[Dict[str, Any]],
    ctx: Any,
    *,
    force_full_det: bool = False,
) -> None:
    """对候选卡片按需补全 OCR（单行扁平框走批量旁路，多行高卡片/强制全检走 DBNet recognize_roi，带 Lock 保护缓存）。"""
    frame = getattr(ctx, "frame", None)
    if frame is None or getattr(frame, "size", 0) == 0:
        return
    extra = getattr(ctx, "extra_info", None)
    ocr_eng = (extra.get("ocr_engine") if isinstance(extra, dict) else None) or _get_ocr_engine()
    if not ocr_eng:
        return

    fh, fw = frame.shape[:2]
    pending_batch: List[Tuple[Dict[str, Any], List[int], Optional[Tuple[str, int]]]] = []
    for c in cards:
        ocr_val = c.get("ocr")
        has_text = (
            (isinstance(ocr_val, dict) and bool(str(ocr_val.get("raw_text") or "").strip()))
            or (isinstance(ocr_val, str) and bool(ocr_val.strip()))
            or bool(str(c.get("ocr_text") or "").strip())
            or bool(str(c.get("text") or "").strip())
        )
        if has_text or not c.get("box"):
            continue
        try:
            raw_box = [int(round(float(v))) for v in c["box"][:4]]
            x1 = max(0, min(fw - 1, raw_box[0]))
            y1 = max(0, min(fh - 1, raw_box[1]))
            x2 = max(x1 + 1, min(fw, raw_box[2]))
            y2 = max(y1 + 1, min(fh, raw_box[3]))
            box = [x1, y1, x2, y2]
            crop = frame[y1:y2, x1:x2]
        except (TypeError, ValueError, IndexError) as e:
            logger.debug("局部卡片OCR裁剪异常: %s", e)
            continue
        if crop.size == 0:
            continue
        key: Optional[Tuple[str, int]] = None
        try:
            hh, ww = crop.shape[:2]
            key = (_crop_digest(crop), (hh << 16) | ww)
        except Exception as e:
            logger.debug("局部卡片OCR摘要计算异常: %s", e)
        if key is not None:
            with _OCR_MEMO_LOCK:
                hit = _OCR_CONTENT_MEMO.get(key)
                if hit is not None:
                    _OCR_CONTENT_MEMO.move_to_end(key)
                    if isinstance(hit, tuple) and len(hit) >= 2:
                        txt, conf = hit[0], hit[1]
                    else:
                        txt, conf = str(hit), 1.0
                    if txt:
                        c["ocr"] = {"raw_text": txt, "confidence": conf}
                        c["ocr_text"] = txt
                        c["text"] = txt
                    continue
        pending_batch.append((c, box, key))

    if not pending_batch:
        return

    def _call_recognize_roi(target_box: List[int]) -> Tuple[str, float]:
        if force_full_det:
            try:
                res = ocr_eng.recognize_roi(frame, box=target_box, skip_detection=False)
            except TypeError:
                res = ocr_eng.recognize_roi(frame, box=target_box)
        else:
            res = ocr_eng.recognize_roi(frame, box=target_box)
        if isinstance(res, (tuple, list)) and len(res) >= 2:
            return str(res[0] or ""), float(res[1] or 0.0)
        return str(res or ""), 1.0

    def _is_single_line_flat_box(b: Any) -> bool:
        if not isinstance(b, (list, tuple)) or len(b) < 4:
            return False
        bw = max(1.0, float(b[2]) - float(b[0]))
        bh = max(0.0, float(b[3]) - float(b[1]))
        return bh <= 64.0 and (bh / bw) < 0.35

    all_single_line = (not force_full_det) and all(_is_single_line_flat_box(item[1]) for item in pending_batch)
    if (
        len(pending_batch) > 1
        and all_single_line
        and hasattr(ocr_eng, "recognize_rois_bypass_batch")
        and not hasattr(ocr_eng, "_is_mock")
    ):
        try:
            boxes_only = [item[1] for item in pending_batch]
            batch_hits = ocr_eng.recognize_rois_bypass_batch(frame, boxes_only, use_cache=True)
            if isinstance(batch_hits, list) and len(batch_hits) == len(pending_batch):
                for (c, box, key), hit in zip(pending_batch, batch_hits):
                    txt, conf = hit if isinstance(hit, (tuple, list)) and len(hit) >= 2 else ("", 0.0)
                    if not txt:
                        txt, conf = _call_recognize_roi(box)
                    if key is not None:
                        with _OCR_MEMO_LOCK:
                            _OCR_CONTENT_MEMO[key] = (txt, conf)
                            _OCR_CONTENT_MEMO.move_to_end(key)
                            while len(_OCR_CONTENT_MEMO) > _OCR_MEMO_MAX:
                                _OCR_CONTENT_MEMO.popitem(last=False)
                    if txt:
                        c["ocr"] = {"raw_text": txt, "confidence": conf}
                        c["ocr_text"] = txt
                        c["text"] = txt
                return
        except Exception as e:
            logger.debug("批量局部卡片OCR回退单张模式: %s", e)

    for c, box, key in pending_batch:
        try:
            txt, conf = _call_recognize_roi(box)
        except Exception as e:
            logger.debug("局部卡片OCR提取异常: %s", e)
            continue
        if key is not None:
            with _OCR_MEMO_LOCK:
                _OCR_CONTENT_MEMO[key] = (txt, conf)
                _OCR_CONTENT_MEMO.move_to_end(key)
                while len(_OCR_CONTENT_MEMO) > _OCR_MEMO_MAX:
                    _OCR_CONTENT_MEMO.popitem(last=False)
        if txt:
            c["ocr"] = {"raw_text": txt, "confidence": conf}
            c["ocr_text"] = txt
            c["text"] = txt


__all__ = [
    "_OCR_CONTENT_MEMO",
    "ThreeCardRefreshTracker",
    "_three_card_refresh_state",
    "_get_refresh_state",
    "_reset_shared_matchers",
    "_reset_three_card_refresh_state",
    "_card_left_axis",
    "_is_same_button",
    "_drag_safe",
    "_get_card_ocr_text",
    "_calc_strat_synergy",
    "_get_ocr_engine",
    "_get_dual_matchers",
    "_crop_digest",
    "_extract_slot_ocr_if_needed",
    "_get_refresh_button_col",
    "_execute_three_card_select",
    "handle_low_similarity_modal_cards",
]
