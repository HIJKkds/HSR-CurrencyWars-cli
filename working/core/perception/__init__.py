# -*- coding: utf-8 -*-
"""
core/perception - 视觉感知与特征识别子系统
"""
from core.perception.metric_engine import DeepMetricEngine
from core.perception.ocr_engine import RapidOCREngine
from core.perception.recognizer import (
    CLASS_CN_NAMES,
    CLASS_NAMES,
    COLOR_PALETTE,
    OCR_ENABLED_CLASSES,
    ChineseLabelDrawer,
    LiveGameRecognizer,
    generate_html_report,
    main,
    parse_ocr_decision,
    print_terminal_summary,
)
from core.perception.visualizer import (
    build_overview_comparison_board,
    build_pair_comparison_card,
    fit_to_square,
    render_full_annotations,
)

__all__ = [
    # 识别中枢与视觉底座引擎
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
    # 可视化渲染
    "fit_to_square",
    "render_full_annotations",
    "build_pair_comparison_card",
    "build_overview_comparison_board",
]
