# -*- coding: utf-8 -*-
"""状态机安全守卫：metric 缺失/非法几何/拖拽失败/占位符"""

from __future__ import annotations

import unittest

import numpy as np

from tests.support.case import LedgerCase


class TestStateGuards(LedgerCase):
    """状态机安全守卫：metric 缺失/非法几何/拖拽失败/占位符"""
    def test_metric_unavailable_blocks_modal_blind_pick(self):
        """metric 不可用时即使存在确认按钮也不得走弹窗盲选/盲确认"""
        from core.state_machine.nodes import DecisionMakeNode
        from core.state_machine.context import PerceptionContext

        node = DecisionMakeNode()
        ctx = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "slot_shop", "name": "", "similarity": 0.20, "is_empty": False,
                 "box": [800, 200, 1100, 450], "center": (950, 325)},
                {"class_name": "btn_battle", "box": [1300, 530, 1680, 590], "center": (1490, 560),
                 "ocr": {"raw_text": "确认选择"}},
            ],
        )
        ctx.extra_info["metric_unavailable"] = True
        res = node.step(ctx, type("E", (), {"dry_run": True})(), )
        self.assertNotEqual(res.action_type, "modal_choice_picked")
        self.assertNotEqual(res.action_type, "modal_confirmed")

    def test_click_target_rejects_invalid_geometry(self):
        """click_target 必须拒绝 [0,0,0,0] 等非法包围盒，避免点击屏幕左上角"""
        from core.state_machine.subtasks import click_target

        class MockExecutor:
            def __init__(self):
                self.clicked = []
            def click_box(self, box, **kwargs):
                self.clicked.append(list(box))
            def click(self, x, y):
                self.clicked.append([x, y])

        ex = MockExecutor()
        self.assertFalse(click_target(ex, {"class_name": "btn_confirm", "box": [0, 0, 0, 0], "center": [0, 0]}))
        self.assertEqual(ex.clicked, [])

    def test_drag_failure_does_not_record(self):
        """拖拽坐标非法时节点必须返回 drag_failed 且不记账"""
        from core.state_machine.nodes import DecisionMakeNode
        from core.state_machine.context import PerceptionContext
        from core.decision.board_ledger import BoardLedger

        class _StubPolicy:
            def plan_shop_decision(self, **kwargs):
                return {"actions": [{"action_type": "bench_cleanup_sell", "from_pos": (0, 0),
                                     "to_pos": (0, 0), "role_name": "x", "reason": "test"}], "buy_indices": []}

        class MockExecutor:
            dry_run = True
            def __init__(self):
                self.drags = []
            def drag(self, *a, **k):
                self.drags.append((a, k))

        ex = MockExecutor()
        node = DecisionMakeNode(policy_engine=_StubPolicy(), board_ledger=BoardLedger())
        ctx = PerceptionContext(resolution=(1920, 1080), detections=[
            {"class_name": "slot_shop", "name": "花火", "similarity": 0.95, "box": [400, 400, 600, 600], "center": (500, 500)},
        ])
        res = node.step(ctx, ex)
        self.assertFalse(res.success)
        self.assertEqual(res.action_type, "drag_failed")
        self.assertEqual(ex.drags, [])
        self.assertEqual(node.board_ledger.current_gold, 0)

    def test_scorer_env_requires_empty_board(self):
        """ENV/STRATEGY 签名收紧：带金币/棋盘背景的帧不得被判为开局三选一"""
        from core.state_machine.scorer import MultiModalScorer
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext

        clean = PerceptionContext(detections=[
            {"class_name": "slot_shop", "box": [300 + i * 200, 150, 450 + i * 200, 300]} for i in range(3)
        ])
        self.assertGreater(float(MultiModalScorer.evaluate_state(StateID.ENV_SELECT, clean)), 0.5)
        with_gold = PerceptionContext(detections=[
            {"class_name": "slot_shop", "box": [300 + i * 200, 150, 450 + i * 200, 300]} for i in range(3)
        ] + [{"class_name": "num_gold", "box": [1700, 20, 1800, 60]}])
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.ENV_SELECT, with_gold)), 0.0)

    def test_placement_marks_unknown_nonempty_front_unit_as_placeholder(self):
        """场上非空但未识别的单位必须标记为占位符，不得被当作空位拖人"""
        from core.decision.placement_engine import PlacementManager
        from core.state_machine.context import PerceptionContext

        ctx = PerceptionContext(resolution=(1920, 1080), detections=[
            {"class_name": "slot_front", "box": [500, 450, 650, 580], "center": (575, 515),
             "is_empty": False, "match": {"canonical_name": "limao", "similarity": 0.9, "is_empty": False}},
        ])
        res = PlacementManager.classify_field_slots(ctx, screen_w=1920, screen_h=1080)
        self.assertEqual(len(res["all_slots"]), 1)
        slot = res["all_slots"][0]
        self.assertTrue(slot["is_placeholder"])
        self.assertTrue(slot["is_occupied"])

    def test_record_shop_sell_does_not_cross_region(self):
        """卖备战席同名重复卡不得误清场上角色/误减人口"""
        from core.decision.board_ledger import BoardLedger, BenchSlotState, FieldSlotState
        ledger = BoardLedger()
        ledger.current_pop = 2
        ledger.current_gold = 5
        ledger.field_slots.append(FieldSlotState(slot_id=0, role_name="丹恒", is_occupied=True, center=(400, 400)))
        ledger.bench_slots.append(BenchSlotState(slot_id=1, role_name="丹恒", is_occupied=True, center=(300, 800)))
        ledger.record_shop_sell("丹恒", (300, 800))
        self.assertTrue(ledger.field_slots[0].is_occupied)
        self.assertFalse(ledger.bench_slots[0].is_occupied)
        self.assertEqual(ledger.current_pop, 2)
        self.assertEqual(ledger.current_gold, 6)

    def test_field_position_adjustment_yields_to_higher_score(self):
        """测试场上站位微调：前后排均可处于前排时，低权重角色给高权重角色让路"""
        from core.decision.board_ledger import BoardLedger, FieldSlotState
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine

        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "开拓银轨"
        pe.client_override_bonds = {"开拓银轨"}

        # 场景 1：前排为托帕&账账(前后排, 1费低分)，后排为姬子·启行(前排, 开拓银轨高分) -> 托帕&账账让路给姬子·启行
        ledger = BoardLedger()
        ledger.current_pop = 2
        ledger.max_capacity = 2
        ledger.field_slots = [
            FieldSlotState(slot_id=1, role_name="托帕&账账", is_occupied=True, center=(400, 400), row="前排"),
            FieldSlotState(slot_id=2, role_name="姬子·启行", is_occupied=True, center=(600, 600), row="后排"),
        ]
        for _ in range(5):
            pe._drag_attempt_counts.clear()
            res = pe.evaluate_combat_action_bidding(ledger, ctx=None)
            self.assertEqual(res.get("action_type"), "unit_row_swap")
            self.assertEqual(res.get("role_name"), "姬子·启行")
            self.assertEqual(res.get("target_role"), "托帕&账账")
            self.assertEqual(res.get("from_pos"), (600, 600))
            self.assertEqual(res.get("to_pos"), (400, 400))
            self.assertIn("让路", res.get("reason", ""))

        # 场景 2：前排为托帕&账账(前后排, 150分)，后排为缇宝(前后排, 216分) -> 都能处于前排，低分让路
        pe2 = CurrencyWarPolicyEngine()
        pe2.main_bond = "开拓银轨"
        pe2.client_override_bonds = {"开拓银轨"}
        ledger2 = BoardLedger()
        ledger2.current_pop = 2
        ledger2.max_capacity = 2
        ledger2.field_slots = [
            FieldSlotState(slot_id=1, role_name="托帕&账账", is_occupied=True, center=(400, 400), row="前排"),
            FieldSlotState(slot_id=2, role_name="缇宝", is_occupied=True, center=(600, 600), row="后排"),
        ]
        for _ in range(5):
            pe2._drag_attempt_counts.clear()
            res2 = pe2.evaluate_combat_action_bidding(ledger2, ctx=None)
            self.assertEqual(res2.get("action_type"), "unit_row_swap")
            self.assertEqual(res2.get("role_name"), "缇宝")
            self.assertEqual(res2.get("target_role"), "托帕&账账")

        # 场景 3：前排已是高分(姬子·启行)，后排为低分(托帕&账账) -> 站位已最优，不发生对调
        pe3 = CurrencyWarPolicyEngine()
        pe3.main_bond = "开拓银轨"
        pe3.client_override_bonds = {"开拓银轨"}
        ledger3 = BoardLedger()
        ledger3.current_pop = 2
        ledger3.max_capacity = 2
        ledger3.field_slots = [
            FieldSlotState(slot_id=1, role_name="姬子·启行", is_occupied=True, center=(400, 400), row="前排"),
            FieldSlotState(slot_id=2, role_name="托帕&账账", is_occupied=True, center=(600, 600), row="后排"),
        ]
        for _ in range(5):
            pe3._drag_attempt_counts.clear()
            res3 = pe3.evaluate_combat_action_bidding(ledger3, ctx=None)
            self.assertNotEqual(res3.get("action_type"), "unit_row_swap")


if __name__ == "__main__":
    unittest.main()
