# -*- coding: utf-8 -*-
"""core/perception/_recognizer - LiveGameRecognizer 内部拆分模块包"""
from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher
from core.perception._recognizer.slot_ocr_pipeline import (
    SlotOcrPipeline,
    parse_ocr_decision,
    parse_population_text,
)
from core.perception._recognizer.yolo_runtime import (
    BOARD_UNIT_CLASSES,
    CHARACTER_SLOT_CLASSES,
    CLASS_CN_NAMES,
    CLASS_NAMES,
    ITEM_SLOT_CLASSES,
    OCR_ENABLED_CLASSES,
    SHOP_CARD_CLASSES,
    YoloRuntime,
)
from core.perception.debug_dump import FrameReporter, encode_frame_to_bytes_io

__all__ = [
    "CLASS_NAMES",
    "CLASS_CN_NAMES",
    "OCR_ENABLED_CLASSES",
    "SHOP_CARD_CLASSES",
    "BOARD_UNIT_CLASSES",
    "CHARACTER_SLOT_CLASSES",
    "ITEM_SLOT_CLASSES",
    "YoloRuntime",
    "SlotOcrPipeline",
    "SlotMetricMatcher",
    "FrameReporter",
    "parse_population_text",
    "parse_ocr_decision",
    "encode_frame_to_bytes_io",
]
