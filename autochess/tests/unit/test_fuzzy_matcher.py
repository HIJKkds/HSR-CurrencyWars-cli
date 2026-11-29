# -*- coding: utf-8 -*-
"""模糊匹配等价（F7）：剪枝 + 缓存实现必须与改造前暴力扫描结果一致。"""
from __future__ import annotations

import unittest

from tests.support.reference import reference_fuzzy_match


class TestFuzzyMatcherEquivalence(unittest.TestCase):
    def setUp(self) -> None:
        from core.season.fuzzy_matcher import FuzzyCardMatcher, normalize_card_text

        self.normalize = normalize_card_text
        titles = [
            "强化攻击", "强化防御", "强化生命", "强化速度", "纯美骑士", "超级大乐透",
            "战意奔涌", "充能专化", "财富自由", "复利奇迹", "清仓大减价", "风险投资",
            "稳健投资", "通用投资", "神秘药剂", "冒险者金币", "幸运硬币", "双倍收益",
            "护盾专精", "疾速突袭", "精准打击", "群体治疗", "能量循环", "极限闪避",
        ]
        self.entries = {t: {"description": f"{t}的描述文本", "weight": 1.0} for t in titles}
        self.clean_titles = [(t, self.normalize(t)) for t in titles]
        self.desc_cache = [(t, self.normalize(v.get("description", ""))) for t, v in self.entries.items()]
        self.matcher = FuzzyCardMatcher.__new__(FuzzyCardMatcher)
        self.matcher.entries = self.entries
        self.matcher.title_list = [t for t, _ in self.clean_titles]
        self.matcher._clean_titles = self.clean_titles
        self.matcher._desc_cache = self.desc_cache
        self.matcher._fuzzy_memo = {}

    def _compare(self, raw_text, tokens=None):
        expected_item, expected_score = reference_fuzzy_match(
            self.entries, self.clean_titles, self.desc_cache, raw_text, tokens)
        actual_item, actual_score = self.matcher.match(raw_text, tokens)
        self.assertEqual(actual_score, expected_score, f"分数不一致: {raw_text!r}")
        if expected_item is None:
            self.assertIsNone(actual_item)
        else:
            self.assertIsNotNone(actual_item)
            self.assertEqual(actual_item["title"], expected_item["title"])
            self.assertEqual(actual_item["match_type"], expected_item["match_type"])
        return actual_score

    def test_exact_and_substring_and_fuzzy(self):
        self.assertEqual(self._compare("强化攻击"), 0.95)             # 无 token 时走子串匹配
        self.assertEqual(self._compare("强化攻击", [{"text": "强化攻击"}]), 1.0)   # 精确词元
        self._compare("推荐选择 纯美骑士 路线")                        # 子串包含
        self._compare("强化公击")                                       # 一次错字的模糊匹配
        self._compare("完全不存在的卡牌标题XYZ")                        # 无匹配
        self._compare("")                                               # 空文本
        self._compare("战意奔勇", [{"text": "战意奔勇"}])               # 带 token 的模糊匹配

    def test_memoized_result_is_stable(self):
        first = self.matcher.match("强化公击")
        second = self.matcher.match("强化公击")
        self.assertEqual(first[1], second[1])
        self.assertEqual((first[0] or {}).get("title"), (second[0] or {}).get("title"))

    def test_results_match_reference_on_bulk_inputs(self):
        samples = [
            ("强化", None), ("强化防御", None), ("纯美骑土", None),
            ("大乐透", [{"text": "大乐透"}]), ("复利奇绩", None),
            ("幸运硬巾", None), ("极限闪壁", None),
        ]
        for raw, tokens in samples:
            with self.subTest(sample=raw):
                self._compare(raw, tokens)


if __name__ == "__main__":
    unittest.main()
