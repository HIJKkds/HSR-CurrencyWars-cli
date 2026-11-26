# -*- coding: utf-8 -*-
"""节点级分支：行动中拦截、低相似度弹窗"""

from __future__ import annotations

import unittest

import numpy as np




class TestStateNodes(unittest.TestCase):
    """节点级分支：行动中拦截、低相似度弹窗"""
    def test_btn_battle_in_action_guard(self):
        """验证：当 btn_battle 识别内容为【敌方行动中/我方行动中】时，严格拦截点击"""
        from core.state_machine.subtasks import is_btn_battle_in_action, find_confirm_target, click_target
        from core.state_machine.nodes import CombatStateNode
        from core.state_machine.context import PerceptionContext
        from core.decision.board_ledger import BoardLedger

        class MockExecutor:
            def __init__(self):
                self.clicked = []
                self.dry_run = True

            def click_box(self, box, **kwargs):
                self.clicked.append(list(box))

            def click(self, x, y):
                self.clicked.append([x, y])

        btn_enemy = {"class_name": "btn_battle", "box": [1650, 650, 1900, 750], "ocr": {"raw_text": "敌方行动中"}}
        btn_ally = {"class_name": "btn_battle", "box": [1650, 650, 1900, 750], "text": "我方行动中"}
        btn_normal = {"class_name": "btn_battle", "box": [1650, 650, 1900, 750], "ocr": {"raw_text": "出战"}}

        self.assertTrue(is_btn_battle_in_action(btn_enemy))
        self.assertTrue(is_btn_battle_in_action(btn_ally))
        self.assertFalse(is_btn_battle_in_action(btn_normal))

        ctx_enemy = PerceptionContext(detections=[btn_enemy])
        self.assertIsNone(find_confirm_target(ctx_enemy))

        ex = MockExecutor()
        self.assertFalse(click_target(ex, btn_enemy, ctx=ctx_enemy))
        self.assertEqual(len(ex.clicked), 0)

        ledger = BoardLedger()
        ledger.current_round = 3
        combat_node = CombatStateNode(board_ledger=ledger)
        ctx_combat = PerceptionContext(detections=[
            {"class_name": "slot_front", "box": [200, 450, 280, 550], "name": "丹恒", "confidence": 0.9},
            btn_enemy,
        ])
        res = combat_node.step(ctx_combat, ex)
        self.assertTrue(res.success)
        self.assertEqual(res.action_type, "combat_in_progress")
        self.assertEqual(len(ex.clicked), 0)
        self.assertEqual(ledger.current_round, 3)

    def test_state_shop_decision_low_similarity_modal(self):
        """验证：低相似度（<85%）弹窗多选项自动选最左，且严格按特定 OCR 辨识确认按钮"""
        from core.state_machine.nodes import DecisionMakeNode
        from core.state_machine.subtasks import find_confirm_button_by_ocr
        from core.state_machine.context import PerceptionContext

        class DummyExecutor:
            def __init__(self):
                self.clicked_boxes = []
                self.dry_run = True

            def click_box(self, box, **kwargs):
                self.clicked_boxes.append(list(box))

            def click(self, x, y):
                self.clicked_boxes.append([x, y])

        node = DecisionMakeNode()

        # 场景 A: 4 张低相似度（<85%）卡槽（来自备战席道具/掉落开启后的选东西弹窗，无“确认选择”按钮且无经验按钮）
        # 新规则：识别为多选弹窗，固定选取最左侧卡槽（直接点击最左卡完成选择）
        dets_box = [
            {"class_name": "slot_shop", "name": "折叠小刀", "similarity": 0.50, "box": [300, 150, 450, 300], "center": (375, 225)},
            {"class_name": "slot_shop", "name": "生命之花", "similarity": 0.58, "box": [500, 150, 650, 300], "center": (575, 225)},
            {"class_name": "slot_shop", "name": "轮滑鞋", "similarity": 0.57, "box": [700, 150, 850, 300], "center": (775, 225)},
            {"class_name": "slot_shop", "name": "和平手枪", "similarity": 0.59, "box": [900, 150, 1050, 300], "center": (975, 225)},
            {"class_name": "btn_battle", "box": [1650, 650, 1900, 750], "center": (1775, 700), "ocr": {"raw_text": "出战"}},
        ]
        ctx_box = PerceptionContext(detections=dets_box)
        ex_box = DummyExecutor()
        res_box = node.step(ctx_box, ex_box)

        self.assertEqual(res_box.action_type, "modal_choice_picked")
        self.assertEqual(len(ex_box.clicked_boxes), 1)
        self.assertEqual(ex_box.clicked_boxes[0], [300, 150, 450, 300])  # 固定选取最左侧卡槽并点击

        # 场景 B: 类似 Image 1 (选择伙伴)，1个低相似度卡槽 + 明确的"确认选择"按钮 + 背景"出战"
        dets_partner = [
            {"class_name": "slot_shop", "name": "彦飞儿", "similarity": 0.68, "box": [800, 200, 1100, 450], "center": (950, 325)},
            {"class_name": "btn_battle", "box": [1300, 530, 1680, 590], "center": (1490, 560), "ocr": {"raw_text": "确认选择"}},
            {"class_name": "btn_battle", "box": [1650, 650, 1900, 750], "center": (1775, 700), "ocr": {"raw_text": "出战"}},
        ]
        ctx_partner = PerceptionContext(detections=dets_partner)
        ex_partner = DummyExecutor()
        res_partner = node.step(ctx_partner, ex_partner)

        self.assertTrue(res_partner.success)
        self.assertEqual(res_partner.action_type, "modal_choice_picked")
        self.assertEqual(len(ex_partner.clicked_boxes), 2)
        self.assertEqual(ex_partner.clicked_boxes[0], [800, 200, 1100, 450])  # 卡片
        self.assertEqual(ex_partner.clicked_boxes[1], [1300, 530, 1680, 590])  # 确认选择按钮（绝不点击出战）


if __name__ == "__main__":
    unittest.main()
