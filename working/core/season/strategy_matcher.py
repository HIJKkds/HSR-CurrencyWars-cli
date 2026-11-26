# -*- coding: utf-8 -*-
"""
core/strategy_matcher.py - 投资策略排行库加载与 OCR 文本模糊匹配中枢
(统一委托 core.season.fuzzy_matcher.FuzzyCardMatcher)
"""
from typing import Any, Dict, Optional
from core.season.fuzzy_matcher import FuzzyCardMatcher


class StrategyMatcher(FuzzyCardMatcher):
    """负责将 OCR 识别到的多选卡牌文字快速对齐至投资策略知识库"""

    def __init__(self, db_path: Optional[str] = None, **kwargs: Any):
        super().__init__(
            db_filename="investment_strategy_weights.json",
            custom_path=db_path,
            kind_label="策略",
            **kwargs,
        )
