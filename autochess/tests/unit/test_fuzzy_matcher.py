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

    def test_stage3_short_title_recovery_on_long_ocr_text(self):
        """Stage 3 多尺度前缀：长 OCR 文本中的 4 字短标题含 1 个错字时不得被 12 字切片剪枝漏配。"""
        from core.season.fuzzy_matcher import FuzzyCardMatcher, normalize_card_text

        titles = ["纯美骑士", "强化攻击", "超级大乐透", "财富自由"]
        entries = {t: {"description": f"{t}的专属效果说明文本", "weight": 1.0} for t in titles}
        matcher = FuzzyCardMatcher.__new__(FuzzyCardMatcher)
        matcher.entries = entries
        matcher.title_list = list(titles)
        matcher._clean_titles = [(t, normalize_card_text(t)) for t in titles]
        matcher._desc_cache = [(t, normalize_card_text(v["description"])) for t, v in entries.items()]
        matcher._fuzzy_memo = {}

        # 情况 A：多行/空格拼接的长 OCR 文本，短标题含 1 个错字（"纯美骑土"）
        item_a, score_a = matcher.match("纯美骑土\n战斗开始时全队获得神圣守护并回复能量", tokens=None)
        self.assertIsNotNone(item_a)
        self.assertEqual(item_a["title"], "纯美骑士")
        self.assertEqual(item_a["match_type"], "fuzzy")
        self.assertGreaterEqual(score_a, 0.70)

        # 情况 B：无空格紧邻拼接的长 OCR 文本，靠多尺度前缀 [:4] 命中
        item_b, score_b = matcher.match("纯美骑土战斗开始时全队获得神圣守护并回复能量", tokens=None)
        self.assertIsNotNone(item_b)
        self.assertEqual(item_b["title"], "纯美骑士")
        self.assertEqual(item_b["match_type"], "fuzzy")
        self.assertGreaterEqual(score_b, 0.70)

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
