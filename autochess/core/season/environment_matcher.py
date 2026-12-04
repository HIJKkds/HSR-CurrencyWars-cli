"""core/season/environment_matcher.py - 投资环境排行库 OCR 模糊匹配中枢 (委托 FuzzyCardMatcher)"""
from typing import Any, Optional
from core.season.fuzzy_matcher import FuzzyCardMatcher
class EnvironmentMatcher(FuzzyCardMatcher):
    def __init__(self, db_path: Optional[str] = None, **kwargs: Any): super().__init__(db_filename="investment_environment_weights.json", custom_path=db_path, kind_label="环境", **kwargs)
