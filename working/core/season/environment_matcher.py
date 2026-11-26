# -*- coding: utf-8 -*-
"""
core/environment_matcher.py - 投资环境排行库加载与 OCR 文本模糊匹配中枢
(统一委托 core.season.fuzzy_matcher.FuzzyCardMatcher)
"""
from typing import Any, Dict, Optional
from core.season.fuzzy_matcher import FuzzyCardMatcher


class EnvironmentMatcher(FuzzyCardMatcher):
    """负责将 OCR 识别到的投资环境多选卡牌文字快速对齐至投资环境知识库"""

    def __init__(self, db_path: Optional[str] = None, **kwargs: Any):
        super().__init__(
            db_filename="investment_environment_weights.json",
            custom_path=db_path,
            kind_label="环境",
            **kwargs,
        )
