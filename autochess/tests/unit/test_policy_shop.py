# -*- coding: utf-8 -*-
"""商店购买/售卖/刷新与期望值排序"""

from __future__ import annotations

import unittest

import numpy as np

from tests.support.case import LedgerCase


class TestPolicyShop(LedgerCase):
    """商店购买/售卖/刷新与期望值排序"""
    def test_shop_buy_when_score_greater_than_100(self):
        """验证 score > 105 即可购买，score <= 105 不购买"""
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "开拓银轨"

        # 模拟商店有两张卡：
        # 1. 姬子·启行：命中主羁绊开拓银轨，得分 100 * 5.0 = 500 > 105 -> 购买
        # 2. 黑天鹅（无开拓银轨命中）：得分 <= 105 -> 不购买
        cards = [
            {"class_name": "slot_shop", "name": "姬子·启行", "cost": 4, "center": (300, 500)},
            {"class_name": "slot_shop", "name": "黑天鹅", "cost": 1, "center": (600, 500)},
        ]
        # 黑天鹅无开拓银轨羁绊，若黑天鹅得分 <= 105，则不购买
        plan = pe.plan_shop_decision(
            bench_units=[],
            shop_cards=cards,
            field_units=[],
            current_gold=20,
            current_pop=10,
            max_pop=10,
        )
        bought_names = [a.get("role_name") for a in plan.get("actions", []) if a.get("action_type") == "buy"]
        self.assertIn("姬子·启行", bought_names)
        hte_score = pe.calculate_role_score("黑天鹅")
        if hte_score <= 105.0:
            self.assertNotIn("黑天鹅", bought_names)
        else:
            self.assertIn("黑天鹅", bought_names)

    def test_bench_full_sell_runs_before_all_tiers_and_shop_buy(self):
        """备战席满优先于捡矿、场上极低分卖出及商店买牌，置于所有 Tier 之前"""
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.decision.board_ledger import BoardLedger, BenchSlotState, FieldSlotState
        from core.state_machine.context import PerceptionContext

        pe = CurrencyWarPolicyEngine()
        ledger = BoardLedger()
        ledger.current_gold = 20
        ledger.current_pop = 2
        ledger.max_capacity = 4
        ledger.field_slots.append(FieldSlotState(slot_id=1, role_name="丹恒", is_occupied=True, center=(400, 400), row="前排"))
        ledger.field_slots.append(FieldSlotState(slot_id=2, role_name="三月七", is_occupied=True, center=(600, 500), row="后排"))

        # 9 槽全满
        full_slots = [
            BenchSlotState(slot_id=i+1, role_name="三月七" if i < 8 else "unknown_npc", is_occupied=True, center=(200 + i * 100, 800))
            for i in range(9)
        ]
        ledger.bench_slots = full_slots

        # 画面中同时出现晶矿 drop_mineral (原 Tier 1)
        ctx = PerceptionContext(
            resolution=(1920, 1080),
            detections=[{"class_name": "drop_mineral", "center": (500, 300), "box": [480, 280, 520, 320]}],
        )

        # 验证：满席时绝不先捡矿，必须优先触发 bench_cleanup_sell (Tier 0.5)
        res = pe.evaluate_combat_action_bidding(ledger, ctx)
        self.assertEqual(res.get("action_type"), "bench_cleanup_sell")
        self.assertEqual(res.get("tier"), 0.5)
        self.assertEqual(res.get("role_name"), "unknown_npc")

        # 验证商店状态：即使有强力卡可买，满席时也必须先触发 bench_cleanup_sell
        plan_shop = pe.plan_shop_decision(
            bench_units=full_slots,
            shop_cards=[{"class_name": "slot_shop", "name": "花火", "cost": 3, "center": (500, 500)}],
            field_units=ledger.field_slots,
            current_gold=20,
        )
        self.assertEqual(plan_shop["actions"][0]["action_type"], "bench_cleanup_sell")
        self.assertEqual(plan_shop["actions"][0]["role_name"], "unknown_npc")

    def test_opening_with_three_field_roles_skips_shop_spending(self):
        """开局场上已有 3 人：整备态直接出战；商店态即使刷出高分主羁绊卡也不买，直接 shop_close。"""
        from core.decision.board_ledger import BoardLedger
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.state_machine.context import PerceptionContext

        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "开拓银轨"
        ledger = BoardLedger(policy_engine=pe)
        ledger.round_num = 1
        ledger.current_gold = 8
        ledger.current_pop = 3
        ledger.max_capacity = 3
        ledger.round_shop_opened = False
        ledger.update_field_slot(0, role_name="三月七", is_occupied=True, center=(400, 420), row="前排")
        ledger.update_field_slot(1, role_name="瓦尔特", is_occupied=True, center=(550, 420), row="前排")
        ledger.update_field_slot(2, role_name="黑天鹅", is_occupied=True, center=(500, 620), row="后排")

        combat_ctx = PerceptionContext(
            resolution=(1920, 1080),
            extra_info={"stage_code": "1-1"},
            detections=[
                {"class_name": "num_gold", "box": [800, 950, 880, 990], "center": (840, 970), "extracted_value": 8},
                {"class_name": "btn_battle", "box": [1650, 920, 1850, 1000], "center": (1750, 960), "ocr_text": "出战"},
            ],
        )
        # 整备态：不触发 shop_open，直接进入出战
        self.assertEqual(pe.evaluate_combat_action_bidding(ledger, combat_ctx).get("action_type"), "combat_started")

        # 商店态：即使刷出高分主羁绊付费卡，开局场上已有 3 人也不花钱购买，直接收起商店
        shop_plan = pe.plan_shop_decision(
            bench_units=[],
            field_units=ledger.field_slots,
            shop_cards=[{"class_name": "slot_shop", "name": "星期日", "cost": 2, "center": (400, 750)}],
            current_gold=8,
            current_pop=3,
            max_pop=3,
            round_num=1,
            stage="1-1",
            ctx=combat_ctx,
        )
        self.assertEqual(shop_plan["buy_indices"], [])
        self.assertEqual(shop_plan["actions"][0]["action_type"], "shop_close")

    def test_population_backfill_priority_when_no_empty_slot_detected(self):
        """YOLO 漏检空 slot_front 时，current_pop < max_capacity 且有可上阵角色 -> 优先上满人口，
        绝不先卖场上角色或直接点击出战。"""
        from core.decision.board_ledger import BoardLedger
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.state_machine.context import PerceptionContext

        pe = CurrencyWarPolicyEngine()
        ledger = BoardLedger(policy_engine=pe)
        ledger.current_gold = 10
        ledger.current_pop = 2
        ledger.max_capacity = 4
        ledger.round_shop_opened = True
        ledger.update_field_slot(0, role_name="三月七", is_occupied=True, center=(400, 440), row="前排")
        ledger.update_field_slot(1, role_name="瓦尔特", is_occupied=True, center=(600, 440), row="前排")
        ledger.update_bench_slot(1, role_name="流萤", is_occupied=True, center=(300, 880))

        ctx = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "btn_battle", "box": [1650, 920, 1850, 1000], "center": (1750, 960), "ocr_text": "出战"},
            ],
        )
        bid = pe.evaluate_combat_action_bidding(ledger, ctx)
        self.assertEqual(bid.get("action_type"), "unit_deployment")
        self.assertEqual(bid.get("role_name"), "流萤")
        self.assertNotEqual(bid.get("to_pos"), (0, 0))

    def test_shop_buys_all_missing_population_cards_after_one_purchase(self):
        """缺 2 人口时，即使 3.1 已买 1 张主羁绊卡，仍须补买第 2 张非重名卡以填满人口。"""
        from core.decision.board_ledger import FieldSlotState
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine

        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "开拓银轨"
        plan = pe.plan_shop_decision(
            bench_units=[],
            field_units=[FieldSlotState(slot_id=0, role_name="三月七", is_occupied=True)],
            shop_cards=[
                {"class_name": "slot_shop", "name": "瓦尔特", "cost": 1, "center": (300, 750)},
                {"class_name": "slot_shop", "name": "黑天鹅", "cost": 1, "center": (500, 750)},
            ],
            current_gold=10,
            current_pop=1,
            max_pop=3,
            round_num=2,
            stage="1-4",
        )
        self.assertEqual(sorted(plan["buy_indices"]), [0, 1])

    def test_strategy_select_three_refresh_buttons_sequential(self):
        """投资策略三选一刷新逻辑：3个刷新按钮严格从左到右(0, 1, 2)各点击一次，绝不重复点击同列"""
        from core.state_machine.nodes import StrategySelectStateNode, _reset_three_card_refresh_state, _three_card_refresh_state
        from core.state_machine.context import PerceptionContext

        class MockStrategyExecutor:
            def __init__(self):
                self.clicks = []
                self.dry_run = True

            def click_box(self, box, **kwargs):
                self.clicks.append(list(box))

            def click(self, x, y):
                self.clicks.append([x, y])

        node = StrategySelectStateNode()
        _reset_three_card_refresh_state()

        # 3 张无 T0/T1 低权重卡片
        cards = [
            {"class_name": "slot_shop", "box": [300, 300, 500, 600], "center": (400, 450), "ocr": {"raw_text": "平平无奇A", "confidence": 0.9}},
            {"class_name": "slot_shop", "box": [700, 300, 900, 600], "center": (800, 450), "ocr": {"raw_text": "平平无奇B", "confidence": 0.9}},
            {"class_name": "slot_shop", "box": [1100, 300, 1300, 600], "center": (1200, 450), "ocr": {"raw_text": "平平无奇C", "confidence": 0.9}},
        ]
        # 3 个刷新按钮（归属列 0, 1, 2）
        btn0 = {"class_name": "btn_refresh", "box": [350, 850, 450, 900], "center": (400, 875), "confidence": 0.9}
        btn1 = {"class_name": "btn_refresh", "box": [750, 850, 850, 900], "center": (800, 875), "confidence": 0.9}
        btn2 = {"class_name": "btn_refresh", "box": [1150, 850, 1250, 900], "center": (1200, 875), "confidence": 0.9}

        # 帧 1：3个按钮均在场，应点击第1个（列0）
        ex1 = MockStrategyExecutor()
        ctx1 = PerceptionContext(resolution=(1920, 1080), detections=cards + [btn0, btn1, btn2])
        res1 = node.step(ctx1, ex1)
        self.assertEqual(res1.action_type, "strategy_refreshed")
        self.assertIn("第1个刷新按钮", res1.message)
        self.assertEqual(ex1.clicks, [[350, 850, 450, 900]])

        # 帧 2：按钮0仍在场（动画过渡期），但已被记录刷新，严格跳过列0，点击第2个（列1）
        ex2 = MockStrategyExecutor()
        ctx2 = PerceptionContext(resolution=(1920, 1080), detections=cards + [btn0, btn1, btn2])
        res2 = node.step(ctx2, ex2)
        self.assertEqual(res2.action_type, "strategy_refreshed")
        self.assertIn("第2个刷新按钮", res2.message)
        self.assertEqual(ex2.clicks, [[750, 850, 850, 900]])

        # 帧 3：按钮0与按钮1均消失或残留，严格点击第3个（列2）
        ex3 = MockStrategyExecutor()
        ctx3 = PerceptionContext(resolution=(1920, 1080), detections=cards + [btn1, btn2])
        res3 = node.step(ctx3, ex3)
        self.assertEqual(res3.action_type, "strategy_refreshed")
        self.assertIn("第3个刷新按钮", res3.message)
        self.assertEqual(ex3.clicks, [[1150, 850, 1250, 900]])

        # 帧 4：3次刷新已满，不再刷新，选取最高分策略卡
        ex4 = MockStrategyExecutor()
        ctx4 = PerceptionContext(resolution=(1920, 1080), detections=cards + [btn2])
        res4 = node.step(ctx4, ex4)
        self.assertEqual(res4.action_type, "strategy_selected")
        _reset_three_card_refresh_state()

    def test_unknown_slot_shop_modal_picks_leftmost_card(self):
        """出现未知的 slot_shop 时（置信度足够但与所有模板相似度低于85%），固定选最左侧的 slot_shop"""
        from core.state_machine.nodes import DecisionMakeNode, CombatStateNode
        from core.state_machine.context import PerceptionContext

        class MockExecutor:
            def __init__(self):
                self.clicked_boxes = []
                self.dry_run = True

            def click_box(self, box, **kwargs):
                self.clicked_boxes.append(list(box))

            def click(self, x, y):
                self.clicked_boxes.append([x, y])

        unknown_cards = [
            {"class_name": "slot_shop", "name": "未知奖励A", "similarity": 0.60, "box": [200, 400, 350, 600], "center": (275, 500)},
            {"class_name": "slot_shop", "name": "未知奖励B", "similarity": 0.55, "box": [500, 400, 650, 600], "center": (575, 500)},
            {"class_name": "slot_shop", "name": "未知奖励C", "similarity": 0.62, "box": [800, 400, 950, 600], "center": (875, 500)},
        ]

        # 1. 在 DecisionMakeNode 中（无确认按钮），自动选取最左侧卡片 (box: [200, 400, 350, 600])
        ex_dm = MockExecutor()
        dm_node = DecisionMakeNode()
        ctx_dm = PerceptionContext(resolution=(1920, 1080), detections=unknown_cards)
        res_dm = dm_node.step(ctx_dm, ex_dm)
        self.assertEqual(res_dm.action_type, "modal_choice_picked")
        self.assertEqual(len(ex_dm.clicked_boxes), 1)
        self.assertEqual(ex_dm.clicked_boxes[0], [200, 400, 350, 600])

        # 2. 在 CombatStateNode 中（无确认按钮），同样自动拦截并选取最左侧卡片
        ex_cb = MockExecutor()
        cb_node = CombatStateNode()
        ctx_cb = PerceptionContext(resolution=(1920, 1080), detections=unknown_cards)
        res_cb = cb_node.step(ctx_cb, ex_cb)
        self.assertEqual(res_cb.action_type, "modal_choice_picked")
        self.assertEqual(len(ex_cb.clicked_boxes), 1)
        self.assertEqual(ex_cb.clicked_boxes[0], [200, 400, 350, 600])

    def test_cost_to_base_score_gradient_restored(self):
        """所有角色未自定义分数时，基础分均设置为 100.0"""
        from core.settings import GLOBAL_SETTINGS
        self.assertEqual(
            dict(GLOBAL_SETTINGS.bench.cost_to_base_score),
            {1: 100.0, 2: 100.0, 3: 100.0, 4: 100.0, 5: 100.0},
        )
        self.assertEqual(GLOBAL_SETTINGS.bench.default_base_score, 100.0)

    def test_eviction_prefers_fewest_duplicates_at_equal_score(self):
        """同分时优先卖“同名个数最少”的角色，再按最靠右兜底"""
        from core.decision.board_ledger import BenchSlotState
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        pe = CurrencyWarPolicyEngine()
        pe.calculate_role_score = lambda _n: 100.0
        slots = (
            [BenchSlotState(slot_id=i + 1, role_name="A", is_occupied=True, center=(100 + i * 100, 800)) for i in range(2)]
            + [BenchSlotState(slot_id=3 + i, role_name="B", is_occupied=True, center=(300 + i * 100, 800)) for i in range(3)]
            + [BenchSlotState(slot_id=6, role_name="C", is_occupied=True, center=(600, 800))]
        )
        evict = pe.get_eviction_candidate(slots)
        self.assertEqual((evict.role_name, evict.slot_id), ("C", 6))


if __name__ == "__main__":
    unittest.main()
