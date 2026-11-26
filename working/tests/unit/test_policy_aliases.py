# -*- coding: utf-8 -*-
"""角色别名解析、备战席点击与淘汰基础规则"""

from __future__ import annotations

import unittest

import numpy as np

from tests.support.case import LedgerCase


class TestPolicyAliases(LedgerCase):
    """角色别名解析、备战席点击与淘汰基础规则"""
    def test_alias_ly_tp_normalized(self):
        """流萤/托帕&账账 的拼音别名必须能解析为角色，jb/limao 等杂项不得当角色"""
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        pe = CurrencyWarPolicyEngine()
        self.assertTrue(pe.is_known_character("ly"))
        self.assertTrue(pe.is_known_character("ly2"))
        self.assertEqual(pe.resolve_role_name("ly"), "流萤")
        self.assertTrue(pe.is_known_character("tp"))
        self.assertEqual(pe.resolve_role_name("tp"), "托帕&账账")
        self.assertFalse(pe.is_known_character("jb"))
        self.assertFalse(pe.is_known_character("limao"))

    def test_named_roster_char_on_bench_is_not_clicked_and_can_deploy(self):
        """已识别角色(tp=托帕&账账)在备战席不得被当道具点击，且可正常上阵"""
        from core.decision.board_ledger import BenchSlotState
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        pe = CurrencyWarPolicyEngine()
        ledger = self._ledger_with_vacancy()
        ledger.bench_slots.append(BenchSlotState(slot_id=1, role_name="tp", is_occupied=True, center=(300, 800)))
        res = pe.evaluate_combat_action_bidding(ledger, self._ctx())
        self.assertNotEqual(res.get("action_type"), "click_item")
        self.assertEqual(res.get("tier"), 3)

    def test_unknown_bench_item_clicked_at_most_once_per_round(self):
        """库外未知项/稀有掉落：与白名单同等执行点击打开，且具备冷却防刷"""
        from core.decision.board_ledger import BenchSlotState
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        pe = CurrencyWarPolicyEngine()
        ledger = self._ledger_with_vacancy()
        ledger.bench_slots.append(BenchSlotState(slot_id=1, role_name="神秘角色", is_occupied=True, center=(300, 800)))
        ctx = self._ctx()
        first = pe.evaluate_combat_action_bidding(ledger, ctx)
        self.assertEqual(first.get("action_type"), "click_item")
        second = pe.evaluate_combat_action_bidding(ledger, ctx)
        self.assertNotEqual(second.get("action_type"), "click_item")

    def test_bench_9_slots_8_occupied_is_not_full(self):
        """9 槽 8 占 1 空：不得判满、不得触发 Tier2 卖人；9 槽全满才允许清理"""
        from core.decision.board_ledger import BenchSlotState
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        pe = CurrencyWarPolicyEngine()
        slots = [BenchSlotState(slot_id=i + 1, role_name="三月七", is_occupied=True, center=(100 + i * 100, 800)) for i in range(8)]
        slots.append(BenchSlotState(slot_id=9, role_name="", is_occupied=False, center=(1000, 800)))
        self.assertFalse(pe.is_bench_full(slots))
        ledger = self._ledger_with_vacancy()
        for s in slots:
            ledger.bench_slots.append(s)
        res = pe.evaluate_combat_action_bidding(ledger, self._ctx())
        self.assertNotEqual(res.get("action_type"), "bench_cleanup_sell")
        # 仅检出 8 格（9 槽局漏检 1 格）也不得误判满
        ledger9 = self._ledger_with_vacancy()
        ledger9.max_bench_capacity = 9
        for s in slots[:8]:
            ledger9.bench_slots.append(s)
        self.assertFalse(pe.is_bench_full(ledger9))
        # 9 槽全满 -> 允许 Tier2
        full = [BenchSlotState(slot_id=i + 1, role_name="三月七", is_occupied=True, center=(100 + i * 100, 800)) for i in range(9)]
        self.assertTrue(pe.is_bench_full(full))

    def test_bench_unit_and_special_drops_action_logic(self):
        """已知英雄(tp=托帕&账账)不被误当为道具点击；未知稀有掉落与白名单特殊物品执行点击打开"""
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.decision.board_ledger import BoardLedger, BenchSlotState

        policy = CurrencyWarPolicyEngine()
        ledger = self._ledger_with_vacancy()
        # 放置已知角色别名 tp (托帕&账账)，应进入部署或整备，绝不误当道具点击
        b_unit = BenchSlotState(slot_id=1, role_name="tp", is_occupied=True, center=(200, 800), box=[180, 780, 220, 820])
        ledger.bench_slots.append(b_unit)

        action = policy.evaluate_combat_action_bidding(ledger, self._ctx())
        if action:
            self.assertNotEqual(
                action.get("action_type"), "click_item",
                f"已知英雄被误判为道具点击: {action}"
            )

        # 验证白名单特殊物品能够正确触发 click_item
        ledger2 = self._ledger_with_vacancy()
        b_box = BenchSlotState(slot_id=1, role_name="jywzx", is_occupied=True, center=(200, 800), box=[180, 780, 220, 820])
        ledger2.bench_slots.append(b_box)
        action2 = policy.evaluate_combat_action_bidding(ledger2, self._ctx())
        self.assertIsNotNone(action2)
        self.assertEqual(action2.get("action_type"), "click_item")

        # 验证未知稀有掉落能够正确触发 click_item
        ledger3 = self._ledger_with_vacancy()
        b_rare = BenchSlotState(slot_id=1, role_name="未知稀有掉落", is_occupied=True, center=(350, 800), box=[330, 780, 370, 820])
        ledger3.bench_slots.append(b_rare)
        action3 = policy.evaluate_combat_action_bidding(ledger3, self._ctx())
        self.assertIsNotNone(action3)
        self.assertEqual(action3.get("action_type"), "click_item")

    def test_nine_slot_bench_full_logic(self):
        """9 槽模式下 8 占 1 空严禁误判为满席触发误卖；全满时才触发 is_bench_full"""
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.decision.board_ledger import BenchSlotState

        policy = CurrencyWarPolicyEngine()

        # 9 槽，8 个人，1 个空
        slots_8_of_9 = [
            BenchSlotState(slot_id=i, role_name="role" if i < 8 else "", is_occupied=(i < 8), center=(100 + i * 50, 800))
            for i in range(9)
        ]
        self.assertFalse(policy.is_bench_full(slots_8_of_9), "9 槽 8 占 1 空不应判为满席")

        # 9 槽，9 个人全满
        slots_9_of_9 = [
            BenchSlotState(slot_id=i, role_name="role", is_occupied=True, center=(100 + i * 50, 800))
            for i in range(9)
        ]
        self.assertTrue(policy.is_bench_full(slots_9_of_9), "9 槽 9 占应判为满席")

        # 9 槽模式下仅检出 8 格（漏检 1 格）也不得误判满席
        slots_8_of_8 = [
            BenchSlotState(slot_id=i, role_name="role", is_occupied=True, center=(100 + i * 50, 800))
            for i in range(8)
        ]
        from core.decision.board_ledger import BoardLedger
        ledger9 = BoardLedger()
        ledger9.max_bench_capacity = 9
        for s in slots_8_of_8:
            ledger9.bench_slots.append(s)
        self.assertFalse(policy.is_bench_full(ledger9), "9 槽模式下仅检出 8 格不应误判为满席")

    def test_jmczbs_and_tools_are_functional_items(self):
        """精密拆装扳手 jmczbs 等必须被判定为功能道具，严禁当装备拖拽"""
        from core.decision.equipment_engine import is_functional_item, is_wearable_equipment
        self.assertTrue(is_functional_item("jmczbs"))
        self.assertTrue(is_functional_item("精密拆装扳手"))
        self.assertFalse(is_wearable_equipment("jmczbs"))


if __name__ == "__main__":
    unittest.main()
