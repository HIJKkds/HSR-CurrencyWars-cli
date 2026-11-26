# -*- coding: utf-8 -*-
"""备战席满员清理与特殊物品优先点击（全流程）"""

from __future__ import annotations

import unittest

import numpy as np

from tests.support.case import LedgerCase


class TestPolicyBench(LedgerCase):
    """备战席满员清理与特殊物品优先点击（全流程）"""
    def test_universal_bench_full_and_clickable_item_compatibility(self):
        """
        验证全流程备战席满员卖角色逻辑，以及与 jywzx 等非角色特殊物品点击的兼容性：
        1. is_bench_full 在 8/9 槽位满时正确返回 True，未满返回 False。
        2. get_eviction_candidate 绝不出售 jywzx 等特殊物品或工具，同权重选最靠右角色，未知角色以低分优先腾位。
        3. evaluate_combat_action_bidding (战斗/整备中枢)：
           - 备战席含 jywzx 等特殊物品时，优先触发 Tier 1.8 执行 click_item 点击打开；
           - 备战席满员且无特殊物品时，优先触发 Tier 2 执行 bench_cleanup_sell 出售最低分/最靠右角色腾位。
        4. plan_shop_decision (商店决策) 与 DecisionMakeNode：
           - 备战席含 jywzx 等特殊物品时优先输出 click_item 并在 DecisionMakeNode 中成功执行点击；
           - 备战席满员时输出 bench_cleanup_sell 卖角色腾位。
        """
        from core.decision.board_ledger import BoardLedger, BenchSlotState, FieldSlotState
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.state_machine.context import PerceptionContext
        from core.state_machine.nodes import CombatStateNode, DecisionMakeNode

        pe = CurrencyWarPolicyEngine()

        # 1. 测试 is_bench_full
        # 9 槽位，9 个全满
        full_9_slots = [
            BenchSlotState(slot_id=i+1, role_name=f"role_{i}", is_occupied=True, center=(200 + i * 100, 800))
            for i in range(9)
        ]
        self.assertTrue(pe.is_bench_full(full_9_slots))

        # 9 槽位，8 个满，1 个空
        not_full_9_slots = list(full_9_slots)
        not_full_9_slots[8] = BenchSlotState(slot_id=9, role_name="", is_occupied=False, center=(1000, 800))
        self.assertFalse(pe.is_bench_full(not_full_9_slots))

        # 2. 测试 get_eviction_candidate
        # 构造包含 7 个已知角色、1 个未知角色、1 个 jywzx 的满席
        mixed_slots = [
            BenchSlotState(slot_id=1, role_name="丹恒·饮月", is_occupied=True, center=(200, 800)),
            BenchSlotState(slot_id=2, role_name="三月七", is_occupied=True, center=(300, 800)),
            BenchSlotState(slot_id=3, role_name="姬子·启行", is_occupied=True, center=(400, 800)),
            BenchSlotState(slot_id=4, role_name="丹恒·饮月", is_occupied=True, center=(500, 800)),
            BenchSlotState(slot_id=5, role_name="三月七", is_occupied=True, center=(600, 800)),
            BenchSlotState(slot_id=6, role_name="姬子·启行", is_occupied=True, center=(700, 800)),
            BenchSlotState(slot_id=7, role_name="丹恒·饮月", is_occupied=True, center=(800, 800)),
            BenchSlotState(slot_id=8, role_name="unknown_npc", is_occupied=True, center=(900, 800)),
            BenchSlotState(slot_id=9, role_name="简易武装箱", is_occupied=True, center=(1000, 800)),
        ]
        # jywzx 绝不可被选中，未知角色 unknown_npc 得分最低(10.0)应被选为淘汰位
        evict = pe.get_eviction_candidate(mixed_slots)
        self.assertIsNotNone(evict)
        self.assertEqual(evict.role_name, "unknown_npc")

        # 若全是已知同分角色，选最靠右 (center_x 最大)
        same_score_slots = [
            BenchSlotState(slot_id=i+1, role_name="三月七", is_occupied=True, center=(200 + i * 100, 800))
            for i in range(9)
        ]
        evict_same = pe.get_eviction_candidate(same_score_slots)
        self.assertIsNotNone(evict_same)
        self.assertEqual(evict_same.slot_id, 9)
        self.assertEqual(evict_same.center, (1000, 800))

        # 3. 测试 evaluate_combat_action_bidding (战斗/整备阶段)
        ledger = BoardLedger()
        ledger.current_gold = 10
        ledger.current_pop = 2
        ledger.max_capacity = 4
        # 场上有 2 名角色
        ledger.field_slots.append(FieldSlotState(slot_id=1, role_name="丹恒·饮月", is_occupied=True, center=(400, 400), row="前排"))
        ledger.field_slots.append(FieldSlotState(slot_id=2, role_name="姬子·启行", is_occupied=True, center=(600, 500), row="后排"))

        # 场景 A：备战席 9 个全满，含 jywzx 与 unknown_npc -> 置于所有 Tier 之前优先卖出角色 (Tier 0.5 bench_cleanup_sell)
        for s in mixed_slots:
            ledger.bench_slots.append(s)

        ctx = PerceptionContext(resolution=(1920, 1080))
        bidding_a = pe.evaluate_combat_action_bidding(ledger, ctx)
        self.assertEqual(bidding_a.get("tier"), 0.5)
        self.assertEqual(bidding_a.get("action_type"), "bench_cleanup_sell")
        self.assertEqual(bidding_a.get("role_name"), "unknown_npc")

        # 场景 A2：备战席未满员、商店已处理完且人口已满 -> 触发 Tier 5.8 click_item 点击打开特殊物品
        ledger_a2 = BoardLedger()
        ledger_a2.current_gold = 10
        ledger_a2.current_pop = 2
        ledger_a2.max_capacity = 2
        ledger_a2.round_shop_opened = True
        ledger_a2.field_slots.append(FieldSlotState(slot_id=1, role_name="丹恒", is_occupied=True, center=(400, 400), row="前排"))
        ledger_a2.field_slots.append(FieldSlotState(slot_id=2, role_name="三月七", is_occupied=True, center=(600, 500), row="后排"))
        # 备战席均为重名角色 + 简易武装箱，且有空位
        ledger_a2.bench_slots = [
            BenchSlotState(slot_id=1, role_name="丹恒", is_occupied=True, center=(200, 800)),
            BenchSlotState(slot_id=2, role_name="三月七", is_occupied=True, center=(300, 800)),
            BenchSlotState(slot_id=3, role_name="简易武装箱", is_occupied=True, center=(400, 800)),
            BenchSlotState(slot_id=4, role_name="", is_occupied=False, center=(500, 800)),
        ]
        bidding_a2 = pe.evaluate_combat_action_bidding(ledger_a2, ctx)
        self.assertEqual(bidding_a2.get("tier"), 5.8)
        self.assertEqual(bidding_a2.get("action_type"), "click_item")
        self.assertEqual(bidding_a2.get("item_name"), "简易武装箱")

        # 场景 B：备战席 9 个全满，均为角色(无特殊箱子物品) -> 触发 Tier 2 bench_cleanup_sell
        ledger_b = BoardLedger()
        ledger_b.current_gold = 10
        ledger_b.current_pop = 2
        ledger_b.max_capacity = 4
        ledger_b.field_slots.append(FieldSlotState(slot_id=1, role_name="丹恒", is_occupied=True, center=(400, 400), row="前排"))
        for s in same_score_slots:
            ledger_b.bench_slots.append(s)

        bidding_b = pe.evaluate_combat_action_bidding(ledger_b, ctx)
        self.assertEqual(bidding_b.get("tier"), 0.5)
        self.assertEqual(bidding_b.get("action_type"), "bench_cleanup_sell")
        self.assertEqual(bidding_b.get("role_name"), "三月七")
        self.assertEqual(bidding_b.get("from_pos"), (1000, 800))  # 多个最低选最靠右

        # 4. 测试 plan_shop_decision (商店决策) 与 DecisionMakeNode
        # 场景 C：商店打开时聚焦买人/刷新，不直接点备战席；备战席未满时买强力卡
        plan_shop = pe.plan_shop_decision(
            bench_units=mixed_slots[:7],
            shop_cards=[{"class_name": "slot_shop", "name": "花火", "cost": 3, "center": (500, 500)}],
            field_units=ledger.field_slots,
            current_gold=10,
        )
        self.assertEqual(len(plan_shop.get("actions", [])), 1)
        self.assertEqual(plan_shop["actions"][0]["action_type"], "buy")
        self.assertEqual(plan_shop["actions"][0]["role_name"], "花火")

        # 场景 D：商店打开时备战席 9 槽全满(无特殊物品) -> 输出 bench_cleanup_sell 卖角色腾位
        plan_shop_full = pe.plan_shop_decision(
            bench_units=same_score_slots,
            shop_cards=[{"class_name": "slot_shop", "name": "花火", "cost": 3, "center": (500, 500)}],
            field_units=ledger.field_slots,
            current_gold=10,
        )
        self.assertEqual(len(plan_shop_full.get("actions", [])), 1)
        self.assertEqual(plan_shop_full["actions"][0]["action_type"], "bench_cleanup_sell")
        self.assertEqual(plan_shop_full["actions"][0]["role_name"], "三月七")
        self.assertEqual(plan_shop_full["actions"][0]["from_pos"], (1000, 800))

        # 场景 E：在 DecisionMakeNode 中检出未知卡槽(<85%相似度)时执行 modal_choice_picked
        class MockShopExecutor:
            def __init__(self):
                self.clicked_boxes = []
                self.dry_run = True

            def click_box(self, box, **kwargs):
                self.clicked_boxes.append(list(box))

            def click(self, x, y):
                self.clicked_boxes.append([x, y])

        ex_shop = MockShopExecutor()
        node_shop = DecisionMakeNode(policy_engine=pe, board_ledger=ledger)
        ctx_shop = PerceptionContext(
            resolution=(1920, 1080),
            detections=[{"class_name": "slot_shop", "name": "折叠小刀", "similarity": 0.55, "box": [400, 400, 600, 600], "center": (500, 500)}],
        )
        res_shop = node_shop.step(ctx_shop, ex_shop)
        self.assertTrue(res_shop.success)
        self.assertEqual(res_shop.action_type, "modal_choice_picked")
        self.assertIn("折叠小刀", res_shop.message)
        self.assertGreater(len(ex_shop.clicked_boxes), 0)


if __name__ == "__main__":
    unittest.main()
