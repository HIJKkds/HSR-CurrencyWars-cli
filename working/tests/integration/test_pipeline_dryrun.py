# -*- coding: utf-8 -*-
"""8 大状态单步干跑闭环"""

from __future__ import annotations

import unittest

import numpy as np

from tests.support.case import DryRunCase


class TestPipelineDryRun(DryRunCase):
    """8 大状态单步干跑闭环"""
    def test_state_1_settlement_closed_loop(self):
        """冒烟：状态 1 结算层 (SETTLEMENT) 单步闭环"""
        from core.state_machine.base import StateID
        dets = [
            {"class_name": "btn_battle", "box": [860, 800, 1060, 880], "center": (960, 840), "confidence": 0.95}
        ]
        ctx = self._build_context(dets)
        res = self.sm.step(ctx, self.executor)
        self.assertTrue(res.success, f"SETTLEMENT step 失败: {res.message}")
        self.assertEqual(self.sm.current_state, StateID.SETTLEMENT)

    def test_state_2_env_select_closed_loop(self):
        """冒烟：状态 2 投资环境三选一 (ENV_SELECT) 单步闭环"""
        from core.state_machine.base import StateID
        dets = [
            {"class_name": "slot_shop", "box": [300, 300, 500, 600], "center": (400, 450), "ocr": {"raw_text": "通用投资", "confidence": 0.9}, "confidence": 0.9},
            {"class_name": "slot_shop", "box": [700, 300, 900, 600], "center": (800, 450), "ocr": {"raw_text": "风险投资", "confidence": 0.9}, "confidence": 0.9},
            {"class_name": "slot_shop", "box": [1100, 300, 1300, 600], "center": (1200, 450), "ocr": {"raw_text": "稳健投资", "confidence": 0.9}, "confidence": 0.9},
            {"class_name": "btn_refresh", "box": [900, 850, 1020, 900], "center": (960, 875), "confidence": 0.9},
        ]
        ctx = self._build_context(dets)
        res = self.sm.step(ctx, self.executor)
        self.assertTrue(res.success, f"ENV_SELECT step 失败: {res.message}")
        self.assertEqual(self.sm.current_state, StateID.ENV_SELECT)

    def test_state_3_strategy_select_closed_loop(self):
        """冒烟：状态 3 投资策略三选一 (STRATEGY_SELECT) 单步闭环"""
        from core.state_machine.base import StateID
        dets = [
            {"class_name": "slot_shop", "box": [300, 300, 500, 600], "center": (400, 450), "ocr": {"raw_text": "财富自由", "confidence": 0.9}, "confidence": 0.9},
            {"class_name": "slot_shop", "box": [700, 300, 900, 600], "center": (800, 450), "ocr": {"raw_text": "复利奇迹", "confidence": 0.9}, "confidence": 0.9},
            {"class_name": "slot_shop", "box": [1100, 300, 1300, 600], "center": (1200, 450), "ocr": {"raw_text": "清仓大减价", "confidence": 0.9}, "confidence": 0.9},
            {"class_name": "btn_refresh", "box": [800, 850, 920, 900], "center": (860, 875), "confidence": 0.9},
            {"class_name": "btn_refresh", "box": [1000, 850, 1120, 900], "center": (1060, 875), "confidence": 0.9},
        ]
        ctx = self._build_context(dets)
        res = self.sm.step(ctx, self.executor)
        self.assertTrue(res.success, f"STRATEGY_SELECT step 失败: {res.message}")
        self.assertEqual(self.sm.current_state, StateID.STRATEGY_SELECT)

    def test_state_4_supply_closed_loop(self):
        """冒烟：状态 4 补给阶段 (SUPPLY) 单步闭环"""
        from core.state_machine.base import StateID
        dets = []
        for i in range(8):
            dets.append({"class_name": "slot_shop", "box": [100 + i * 150, 200, 220 + i * 150, 500], "center": (160 + i * 150, 350), "confidence": 0.9})
        for i in range(4):
            dets.append({"class_name": "slot_item", "box": [100 + i * 150, 700, 200 + i * 150, 800], "center": (150 + i * 150, 750), "confidence": 0.9})

        ctx = self._build_context(dets)
        res = self.sm.step(ctx, self.executor)
        self.assertTrue(res.success, f"SUPPLY step 失败: {res.message}")
        self.assertEqual(self.sm.current_state, StateID.SUPPLY)

    def test_state_5_armament_box_closed_loop(self):
        """冒烟：状态 5 军备箱阶段已合并入补给状态 (SUPPLY) 的单步闭环"""
        from core.state_machine.base import StateID
        dets = [
            {"class_name": "slot_item", "box": [400, 400, 550, 550], "center": (475, 475), "confidence": 0.9, "ocr": {"raw_text": "提速核心"}},
            {"class_name": "slot_item", "box": [700, 400, 850, 550], "center": (775, 475), "confidence": 0.9, "ocr": {"raw_text": "防御模块"}},
            {"class_name": "slot_item", "box": [1000, 400, 1150, 550], "center": (1075, 475), "confidence": 0.9, "ocr": {"raw_text": "强攻护符"}},
        ]
        ctx = self._build_context(dets)
        res = self.sm.step(ctx, self.executor)
        self.assertTrue(res.success, f"SUPPLY(原军备箱) step 失败: {res.message}")
        self.assertEqual(self.sm.current_state, StateID.SUPPLY)

    def test_state_6_encounter_closed_loop(self):
        """冒烟：状态 6 遭遇对局阶段 (ENCOUNTER) 单步闭环"""
        from core.state_machine.base import StateID
        dets = [
            {"class_name": "slot_shop", "box": [400, 350, 650, 700], "center": (525, 525), "confidence": 0.9, "ocr": {"raw_text": "冒险者金币"}},
            {"class_name": "slot_shop", "box": [950, 350, 1200, 700], "center": (1075, 525), "confidence": 0.9, "ocr": {"raw_text": "神秘药剂"}},
        ]
        ctx = self._build_context(dets)
        res = self.sm.step(ctx, self.executor)
        self.assertTrue(res.success, f"ENCOUNTER step 失败: {res.message}")
        self.assertEqual(self.sm.current_state, StateID.ENCOUNTER)

    def test_state_7_combat_closed_loop(self):
        """冒烟：状态 7 战斗整备态 (COMBAT) 单步闭环 (全要素)"""
        from core.state_machine.base import StateID
        dets = [
            {"class_name": "btn_battle", "box": [1650, 920, 1850, 1000], "center": (1750, 960), "confidence": 0.95},
            {"class_name": "num_gold", "box": [800, 950, 880, 990], "center": (840, 970), "confidence": 0.9, "extracted_value": 50},
            {"class_name": "num_pop", "box": [700, 950, 780, 990], "center": (740, 970), "confidence": 0.9, "extracted_value": 7},
            {"class_name": "btn_buy_exp", "box": [100, 920, 250, 1000], "center": (175, 960), "confidence": 0.9},
        ]
        for i in range(8):
            dets.append({"class_name": "slot_bench", "box": [200 + i * 120, 800, 300 + i * 120, 900], "center": (250 + i * 120, 850), "confidence": 0.9})
        for i in range(10):
            dets.append({"class_name": "slot_front", "box": [200 + i * 100, 450, 280 + i * 100, 550], "center": (240 + i * 100, 500), "confidence": 0.9})

        ctx = self._build_context(dets)
        res = self.sm.step(ctx, self.executor)
        self.assertTrue(res.success, f"COMBAT step 失败: {res.message}")
        self.assertEqual(self.sm.current_state, StateID.COMBAT)

    def test_state_8_lobby_node_direct_step(self):
        """冒烟：状态 8 大厅准备节点 (LobbyStateNode) 单步闭环"""
        from core.state_machine.base import StateID
        dets = [
            {"class_name": "btn_battle", "box": [1650, 920, 1850, 1000], "center": (1750, 960), "confidence": 0.95, "ocr_text": "开始博弈"},
        ]

        ctx = self._build_context(dets)
        lobby_node = self.sm.get_state(StateID.LOBBY)
        self.assertIsNotNone(lobby_node)
        res = lobby_node.step(ctx, self.executor)
        self.assertTrue(res.success, f"LOBBY step 失败: {res.message}")
        self.assertEqual(res.action_type, "lobby_ready")


if __name__ == "__main__":
    unittest.main()
