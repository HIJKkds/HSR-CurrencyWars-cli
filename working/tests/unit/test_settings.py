# -*- coding: utf-8 -*-
"""全局设定字段契约"""

from __future__ import annotations

import unittest

import numpy as np




class TestSettings(unittest.TestCase):
    """全局设定字段契约"""
    def test_ui_settings_contract_fields(self):
        """UISettings 与 GLOBAL_SETTINGS 必须暴露规范锚点及全 14 大配置分组，不含已删除别名"""
        from core.settings import GLOBAL_SETTINGS
        self.assertEqual(GLOBAL_SETTINGS.ui.sell_zone_fallback_x_ratio, 0.0475)
        self.assertEqual(GLOBAL_SETTINGS.ui.sell_zone_fallback_y_ratio, 0.85)
        self.assertEqual(GLOBAL_SETTINGS.ui.park_cursor_safe_pos, (0.02, 0.50))
        self.assertEqual(GLOBAL_SETTINGS.timing.key_press_hold_s, 0.05)
        self.assertFalse(hasattr(GLOBAL_SETTINGS.ui, "park_cursor_anchor"))
        self.assertFalse(hasattr(GLOBAL_SETTINGS.timing, "key_hold_time_s"))
        expected_groups = (
            "economy", "shop", "bench", "equipment", "placement",
            "ocr", "ui", "timing", "strategy", "capture",
            "mouse", "detection_loss", "deep_metric", "season",
        )
        for group in expected_groups:
            self.assertTrue(hasattr(GLOBAL_SETTINGS, group), f"GLOBAL_SETTINGS 缺少分组 {group}")


if __name__ == "__main__":
    unittest.main()
