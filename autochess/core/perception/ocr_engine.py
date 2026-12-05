# -*- coding: utf-8 -*-
"""
core/perception/ocr_engine.py - RapidOCR 字符识别推理引擎 (规范化感知包门面)
统一桥接 A:\YOLO\rapid_ocr\ocr_engine.py，杜绝跨盘散装挂载与 IDE 未解析告警。
"""
from __future__ import annotations

import threading
from typing import Optional

from core.infra.config import config

config.ensure_environment()

try:
    from rapid_ocr.ocr_engine import RapidOCREngine, safe_read_image
except ImportError:
    RapidOCREngine = None
    safe_read_image = None

_GLOBAL_OCR_ENGINE: Optional[RapidOCREngine] = None
_GLOBAL_OCR_LOCK = threading.Lock()


def get_shared_ocr_engine() -> Optional[RapidOCREngine]:
    global _GLOBAL_OCR_ENGINE
    if _GLOBAL_OCR_ENGINE is None and RapidOCREngine is not None:
        with _GLOBAL_OCR_LOCK:
            if _GLOBAL_OCR_ENGINE is None:
                _GLOBAL_OCR_ENGINE = RapidOCREngine()
    return _GLOBAL_OCR_ENGINE


def release_shared_ocr_engine() -> None:
    """释放全局共享的 RapidOCREngine 单例及其内部 ONNX 会话。"""
    global _GLOBAL_OCR_ENGINE
    with _GLOBAL_OCR_LOCK:
        eng = _GLOBAL_OCR_ENGINE
        _GLOBAL_OCR_ENGINE = None
    if eng is not None:
        rel = getattr(eng, "release", None)
        if callable(rel):
            try:
                rel()
            except Exception:
                pass
        else:
            try:
                eng.ocr = None
            except Exception:
                pass


__all__ = ["RapidOCREngine", "safe_read_image", "get_shared_ocr_engine", "release_shared_ocr_engine"]
