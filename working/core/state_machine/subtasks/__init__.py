# -*- coding: utf-8 -*-
"""
core/state_machine/subtasks/__init__.py - 状态机原子操作辅助函数与兼容子任务定义 (聚合导出层)
"""
from __future__ import annotations

from core.state_machine.subtasks.base import BaseSubTask
from core.state_machine.subtasks.interaction import (
    _click_card_and_confirm,
    _is_valid_box,
    _is_valid_center,
    card_left_axis,
    click_target,
    drag_safe,
    get_ctx_resolution,
    is_same_button,
)
from core.state_machine.subtasks.ocr_guards import (
    ACTION_IN_PROGRESS_KEYWORDS,
    CONFIRM_CLASS_NAMES,
    CONFIRM_KEYWORDS,
    SETTLEMENT_KEYWORDS,
    extract_detection_ocr_text,
    extract_slots_ocr_if_needed,
    find_confirm_button_by_ocr,
    find_confirm_target,
    find_keyword_target,
    is_btn_battle_in_action,
)
from core.state_machine.subtasks.similarity import (
    get_card_similarity,
    is_low_similarity_card,
)

__all__ = [
    "CONFIRM_CLASS_NAMES",
    "CONFIRM_KEYWORDS",
    "SETTLEMENT_KEYWORDS",
    "ACTION_IN_PROGRESS_KEYWORDS",
    "get_ctx_resolution",
    "_is_valid_box",
    "_is_valid_center",
    "click_target",
    "_click_card_and_confirm",
    "card_left_axis",
    "is_same_button",
    "drag_safe",
    "find_confirm_target",
    "find_keyword_target",
    "find_confirm_button_by_ocr",
    "get_card_similarity",
    "is_low_similarity_card",
    "is_btn_battle_in_action",
    "extract_detection_ocr_text",
    "extract_slots_ocr_if_needed",
    "BaseSubTask",
]
