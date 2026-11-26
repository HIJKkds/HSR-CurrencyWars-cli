# -*- coding: utf-8 -*-
"""标注绘制像素等价（F4a）：新 ROI 实现 vs 改造前整帧实现。"""
from __future__ import annotations

import unittest

import numpy as np

from tests.support.reference import reference_draw_banner_texts


class TestVisualizerPixels(unittest.TestCase):
    def setUp(self) -> None:
        from core.perception.visualizer import ChineseLabelDrawer
        self.drawer = ChineseLabelDrawer()
        rng = np.random.default_rng(20261104)
        self.base = rng.integers(0, 255, size=(420, 720, 3), dtype=np.uint8)
        self.items = [
            {"text": "目标检出: 12 | 耗时 3.2ms", "pos": (18, 9), "font_size": 16,
             "bg_color": (35, 35, 45), "text_color": (0, 240, 255), "alpha": 0.0, "padding": 4},
            {"text": "#01 [slot_shop] 砂金 | 相似度: 92%", "pos": (40, 90), "font_size": 14,
             "bg_color": (90, 40, 120), "text_color": (255, 255, 255), "alpha": 0.85, "padding": 4},
            # 重叠文本：验证绘制顺序仍与旧实现一致
            {"text": "#02 [slot_bench] 托帕&账账（重叠）", "pos": (52, 100), "font_size": 14,
             "bg_color": (30, 30, 30), "text_color": (255, 255, 255), "alpha": 0.85, "padding": 4},
            {"text": "边缘越界文本", "pos": (690, 410), "font_size": 14,
             "bg_color": (20, 70, 190), "text_color": (255, 255, 255), "alpha": 0.85, "padding": 4},
        ]

    def test_batch_render_is_pixel_identical(self):
        expected = reference_draw_banner_texts(self.drawer, self.base.copy(), list(self.items))
        actual = self.drawer.draw_banner_texts_batch(self.base.copy(), list(self.items))
        diff = int(np.count_nonzero(expected != actual))
        self.assertEqual(diff, 0, f"与旧实现存在 {diff} 个像素差异")

    def test_single_banner_matches_reference(self):
        item = self.items[1]
        expected = reference_draw_banner_texts(self.drawer, self.base.copy(), [item])
        actual = self.drawer.draw_banner_text(
            self.base.copy(), item["text"], item["pos"], font_size=14,
            bg_color=item["bg_color"], text_color=item["text_color"], alpha=0.85, padding=4,
        )
        self.assertEqual(int(np.count_nonzero(expected != actual)), 0)

    def test_empty_items_returns_input(self):
        frame = self.base.copy()
        out = self.drawer.draw_banner_texts_batch(frame, [])
        self.assertIs(out, frame)


if __name__ == "__main__":
    unittest.main()
