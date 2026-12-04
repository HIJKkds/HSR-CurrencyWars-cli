"""core/season/strategy_matcher.py - 投资策略排行库 OCR 模糊匹配中枢 (委托 FuzzyCardMatcher)"""
from typing import Any, Optional
from core.season.fuzzy_matcher import FuzzyCardMatcher
class StrategyMatcher(FuzzyCardMatcher):
    def __init__(self, db_path: Optional[str] = None, **kwargs: Any): super().__init__(db_filename="investment_strategy_weights.json", custom_path=db_path, kind_label="策略", **kwargs)
