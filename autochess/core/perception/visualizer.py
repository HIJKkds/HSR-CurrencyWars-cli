# -*- coding: utf-8 -*-
"""core/perception/visualizer.py - 兼容转发层（实现已统一收口到 core.perception.debug_dump）

保留历史公开契约：渲染实现见 debug_dump.py，本模块不再持有重复绘制代码。"""
from __future__ import annotations

from core.perception.debug_dump import (  # noqa: F401  —— 实现已收口到 debug_dump，此处仅保留公开路径
    COLOR_PALETTE,
    ChineseLabelDrawer,
    build_overview_comparison_board,
    build_pair_comparison_card,
    fit_to_square,
    get_default_label_drawer,
    put_chinese_text,
    render_full_annotations,

    _OCR_SEMANTIC_COLORS,  # noqa: F401
)

__all__ = [
    "COLOR_PALETTE",
    "ChineseLabelDrawer",
    "put_chinese_text",
    "get_default_label_drawer",
    "fit_to_square",
    "render_full_annotations",
    "build_pair_comparison_card",
    "build_overview_comparison_board",
]
