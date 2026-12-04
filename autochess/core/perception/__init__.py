# -*- coding: utf-8 -*-
"""core/perception - 视觉感知与特征识别子系统"""
from core.perception.debug_dump import (
    COLOR_PALETTE,
    ChineseLabelDrawer,
    build_overview_comparison_board,
    build_pair_comparison_card,
    fit_to_square,
    generate_html_report,
    print_terminal_summary,
    render_full_annotations,
)
from core.perception.metric_engine import DeepMetricEngine
from core.perception.ocr_engine import RapidOCREngine
from core.perception.recognizer import (
    CLASS_CN_NAMES,
    CLASS_NAMES,
    OCR_ENABLED_CLASSES,
    LiveGameRecognizer,
    main,
    parse_ocr_decision,
)

__all__ = [
    "LiveGameRecognizer",
    "DeepMetricEngine",
    "RapidOCREngine",
    "ChineseLabelDrawer",
    "COLOR_PALETTE",
    "CLASS_NAMES",
    "CLASS_CN_NAMES",
    "OCR_ENABLED_CLASSES",
    "parse_ocr_decision",
    "generate_html_report",
    "print_terminal_summary",
    "main",
    "fit_to_square",
    "render_full_annotations",
    "build_pair_comparison_card",
    "build_overview_comparison_board",
]
