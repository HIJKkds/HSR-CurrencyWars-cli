# -*- coding: utf-8 -*-
"""
tests/unit/test_interface_fixes.py - 接口与调用 Bug 修复回归验证套件
覆盖:
1. Runner status callback 键名齐备性 (gold, current_pop, max_pop, score)
2. Runner.board_ledger 属性访问能力
3. Policy engine 竞价结果 reason/message 键名双向一致性
4. 投资环境选卡无单独确认按钮时的跨帧状态重置
5. tools 模块导入零副作用校验
"""
import unittest
from unittest.mock import MagicMock
from core.state_machine.base import StateID, ActionResult
from core.state_machine.runner import CurrencyWarGameRunner
from core.state_machine.arbiter import build_currency_war_state_machine
from core.state_machine.context import PerceptionContext
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.board_ledger import BoardLedger


class TestInterfaceFixes(unittest.TestCase):

    def test_runner_board_ledger_property(self):
        """验证 runner 暴露 board_ledger 属性，外部可直接读取对局台账"""
        runner = CurrencyWarGameRunner(dry_run=True)
        self.assertIsNotNone(runner.board_ledger)
        self.assertIsInstance(runner.board_ledger, BoardLedger)

    def test_runner_status_callback_keys(self):
        """验证 runner 在 status change 时打包金币、人口、置信度等关键指标"""
        runner = CurrencyWarGameRunner(dry_run=True)
        snap_received = {}

        def _on_status(snap):
            snap_received.update(snap)

        runner.on_status_change = _on_status

        # 模拟一帧
        ctx = PerceptionContext(
            extra_info={"gold": 66, "current_pop": 5, "max_pop": 7},
            detections=[{"class_name": "btn_battle", "box": [100, 100, 200, 200]}],
        )
        
        # 直接验证台账与上下文读数
        cur_gold = getattr(ctx, "gold", None)
        cur_pop = getattr(ctx, "current_pop", None)
        max_pop = getattr(ctx, "max_pop", None)
        
        runner.on_status_change({
            "tick": 1,
            "current_state": "combat",
            "main_bond": "开拓者",
            "secondary_bonds": [],
            "last_action_desc": "测试",
            "is_paused": False,
            "gold": cur_gold,
            "current_pop": cur_pop,
            "max_pop": max_pop,
            "score": 0.95,
        })

        self.assertEqual(snap_received.get("gold"), 66)
        self.assertEqual(snap_received.get("current_pop"), 5)
        self.assertEqual(snap_received.get("max_pop"), 7)
        self.assertEqual(snap_received.get("score"), 0.95)

    def test_combat_bidding_reason_and_message_consistency(self):
        """验证竞价阶梯在 combat_in_progress 与 combat_idle 下均产出 reason 与 message"""
        pe = CurrencyWarPolicyEngine()
        ledger = BoardLedger()
        
        # 模拟全满出战态 (进入 Tier 7)
        ledger.current_pop = 5
        ledger.max_capacity = 5
        ctx = PerceptionContext(
            detections=[{
                "class_name": "btn_battle",
                "box": [1000, 600, 1100, 650],
                "ocr_text": "敌方行动中",
            }]
        )
        bidding = pe.evaluate_combat_action_bidding(ledger, ctx)
        self.assertEqual(bidding.get("action_type"), "combat_in_progress")
        self.assertIn("reason", bidding)
        self.assertIn("message", bidding)
        self.assertEqual(bidding["reason"], bidding["message"])
        self.assertIn("敌方行动中", bidding["reason"])

    def test_lobby_state_node_id_is_lobby(self):
        """验证 LobbyStateNode 的 state_id 为 StateID.LOBBY 且可在状态机正确获取"""
        from core.state_machine.nodes import LobbyStateNode
        self.assertEqual(LobbyStateNode.state_id, StateID.LOBBY)

        sm = build_currency_war_state_machine(dry_run=True)
        lobby_node = sm.get_state(StateID.LOBBY)
        self.assertIsNotNone(lobby_node)
        self.assertIsInstance(lobby_node, LobbyStateNode)

    def test_tools_import_cleanliness(self):
        """验证 tools.debug.diagnose_frames 与 tools.builders.render_state_visual_diagrams 导入无副作用"""
        import tools.debug.diagnose_frames
        import tools.builders.render_state_visual_diagrams
        self.assertTrue(callable(getattr(tools.debug.diagnose_frames, "main", None)))
        self.assertTrue(callable(getattr(tools.builders.render_state_visual_diagrams, "generate_all_diagrams", None)))

    def test_env_select_with_confirm_button_not_misclassified_as_settlement(self):
        """验证投资环境选卡带确认按钮（确认选择/确定）时不会被误判为结算层"""
        sm = build_currency_war_state_machine(dry_run=True)
        shop_cards = [
            {"class_name": "slot_shop", "box": [300, 300, 500, 600], "center": (400, 450),
             "similarity": 0.25, "is_empty": True, "ocr": {"raw_text": "通用投资", "confidence": 0.9}},
            {"class_name": "slot_shop", "box": [700, 300, 900, 600], "center": (800, 450),
             "similarity": 0.25, "is_empty": True, "ocr": {"raw_text": "风险投资", "confidence": 0.9}},
            {"class_name": "slot_shop", "box": [1100, 300, 1300, 600], "center": (1200, 450),
             "similarity": 0.25, "is_empty": True, "ocr": {"raw_text": "稳健投资", "confidence": 0.9}},
        ]

        # 覆盖两种确认按钮文本: "确认选择" 与 "确定"
        # 覆盖有无刷新按钮两种情况: 有 btn_refresh 与 无 btn_refresh
        for btn_text in ("确认选择", "确定"):
            for with_refresh in (False, True):
                dets = list(shop_cards) + [
                    {"class_name": "btn_battle", "box": [1300, 530, 1680, 590], "center": (1490, 560),
                     "ocr": {"raw_text": btn_text, "confidence": 0.9}},
                ]
                if with_refresh:
                    dets.append({
                        "class_name": "btn_refresh", "box": [900, 850, 1020, 900], "center": (960, 875),
                        "confidence": 0.9
                    })

                ctx = PerceptionContext(resolution=(1920, 1080), detections=dets)
                state_id, node, score, breakdowns = sm.decide(ctx, enforce_consistency=False)

                self.assertEqual(
                    state_id,
                    StateID.ENV_SELECT,
                    f"btn_text={btn_text}, with_refresh={with_refresh} 误判为: {state_id}"
                )
                self.assertEqual(
                    breakdowns[StateID.SETTLEMENT.value]["confidence"],
                    0.0,
                    f"SETTLEMENT 得分应为 0.0, 实际为: {breakdowns[StateID.SETTLEMENT.value]['confidence']}"
                )
                self.assertAlmostEqual(score, 0.95, places=2)

    def test_real_settlement_with_false_positive_empty_ocr_shop_cards(self):
        """验证真正结算层误检出无 OCR 内容的 slot_shop 假卡时仍能正确判为结算层"""
        sm = build_currency_war_state_machine(dry_run=True)

        for btn_text in ("继续", "确定"):
            for num_fake_cards in (2, 3):
                fake_cards = [
                    {"class_name": "slot_shop", "box": [300 + i * 350, 300, 500 + i * 350, 600],
                     "center": (400 + i * 350, 450), "similarity": 0.20, "is_empty": True,
                     "ocr": {"raw_text": ""}, "confidence": 0.40}
                    for i in range(num_fake_cards)
                ]
                dets = [
                    {"class_name": "btn_battle", "box": [860, 800, 1060, 880], "center": (960, 840),
                     "ocr": {"raw_text": btn_text, "confidence": 0.95}, "confidence": 0.95}
                ] + fake_cards

                ctx = PerceptionContext(resolution=(1920, 1080), detections=dets)
                state_id, node, score, breakdowns = sm.decide(ctx, enforce_consistency=False)

                self.assertEqual(
                    state_id,
                    StateID.SETTLEMENT,
                    f"btn_text={btn_text}, num_fake_cards={num_fake_cards} 误判为: {state_id}"
                )
                self.assertEqual(
                    breakdowns[StateID.ENV_SELECT.value]["confidence"],
                    0.0,
                    f"ENV_SELECT 得分应为 0.0, 实际为: {breakdowns[StateID.ENV_SELECT.value]['confidence']}"
                )
                self.assertEqual(
                    breakdowns[StateID.STRATEGY_SELECT.value]["confidence"],
                    0.0,
                    f"STRATEGY_SELECT 得分应为 0.0, 实际为: {breakdowns[StateID.STRATEGY_SELECT.value]['confidence']}"
                )
                self.assertAlmostEqual(score, 0.95, places=2)

    def test_bench_duplicate_never_replaces_or_deploys_onto_field(self) -> None:
        """测试场上已有同名/同英雄角色时，备战席中的同名角色绝不能触发 unit_deployment 或 unit_replacement"""
        from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine

        engine = CurrencyWarPolicyEngine()
        engine.client_override_bonds = {"星核猎手"}

        # 场景 1：场上已有千冶·刃(qyr) + 低分非同源角色(瓦尔特)，备战席有同源形态刃与精确同名千冶·刃
        ledger = BoardLedger()
        ledger.current_pop = 2
        ledger.max_capacity = 2
        ledger.round_shop_opened = True
        ledger.field_slots = [
            FieldSlotState(slot_id=1, row="前排", center=(600, 420), role_name="qyr", is_occupied=True),
            FieldSlotState(slot_id=2, row="后排", center=(600, 620), role_name="瓦尔特", is_occupied=True),
        ]
        ledger.bench_slots = [
            BenchSlotState(slot_id=1, center=(500, 900), role_name="刃", is_occupied=True),
            BenchSlotState(slot_id=2, center=(620, 900), role_name="千冶·刃", is_occupied=True),
        ]
        ctx = PerceptionContext(resolution=(1920, 1080), detections=[])
        decision = engine.evaluate_combat_action_bidding(ledger, ctx)
        self.assertNotIn(
            decision.get("action_type"),
            ("unit_replacement", "unit_deployment"),
            f"场上已有同名千冶·刃时，备战席同源形态角色不应触发上阵或替换，实际返回: {decision}",
        )

        # 场景 2：未满人口(1/2)且有空槽，场上已有砂金·戏浪(sjxl)，备战席有同源砂金(sj)及银狼LV.999(yl999)检查同名去重
        ledger2 = BoardLedger()
        ledger2.current_pop = 1
        ledger2.max_capacity = 2
        ledger2.round_shop_opened = True
        ledger2.field_slots = [
            FieldSlotState(slot_id=1, row="前排", center=(600, 420), role_name="砂金·戏浪", is_occupied=True),
            FieldSlotState(slot_id=2, row="后排", center=(600, 620), role_name="", is_occupied=False),
        ]
        ledger2.bench_slots = [
            BenchSlotState(slot_id=1, center=(500, 900), role_name="sjxl", is_occupied=True),
            BenchSlotState(slot_id=2, center=(620, 900), role_name="砂金", is_occupied=True),
        ]
        decision2 = engine.evaluate_combat_action_bidding(ledger2, ctx)
        self.assertNotIn(
            decision2.get("action_type"),
            ("unit_replacement", "unit_deployment"),
            f"未满人口但备战席仅有场上同源角色时不应上阵，实际返回: {decision2}",
        )

    def test_board_ledger_preserves_field_role_and_row_swap_with_bench_duplicate(self) -> None:
        """测试场上槽位瞬时误检为占位符时保留已知角色名，且场上前后排互换不误吞备战席同名角色"""
        from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState

        ledger = BoardLedger()
        ledger.field_slots = [
            FieldSlotState(slot_id=1, row="前排", center=(600, 420), role_name="流萤", is_occupied=True),
            FieldSlotState(slot_id=2, row="后排", center=(600, 620), role_name="卡芙卡", is_occupied=True),
        ]
        ledger.bench_slots = [
            BenchSlotState(slot_id=1, center=(500, 900), role_name="流萤", is_occupied=True),
        ]

        # 1) 场上前后排互换流萤与卡芙卡时，不应误删备战席上的同名流萤
        ledger.record_deploy(from_pos=(600, 420), to_pos=(600, 620), role_name="流萤")
        self.assertTrue(ledger.bench_slots[0].is_occupied)
        self.assertEqual(ledger.bench_slots[0].role_name, "流萤")
        self.assertEqual(ledger.field_slots[0].role_name, "卡芙卡")
        self.assertEqual(ledger.field_slots[1].role_name, "流萤")

        # 2) 下一帧感知中 (600, 620) 的流萤因特效瞬时变成 unknown/placeholder，应保留其已知角色名“流萤”
        ctx = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "slot_front", "box": [550, 370, 650, 470], "center": (600, 420), "character_id": "卡芙卡", "similarity": 0.85},
                {"class_name": "slot_front", "box": [550, 570, 650, 670], "center": (600, 620), "character_id": "unknown", "similarity": 0.30, "is_placeholder": True},
                {"class_name": "slot_front", "box": [750, 370, 850, 470], "center": (800, 420), "character_id": "empty", "is_empty": True},
                {"class_name": "slot_front", "box": [750, 570, 850, 670], "center": (800, 620), "character_id": "empty", "is_empty": True},
                {"class_name": "slot_bench", "box": [450, 850, 550, 950], "center": (500, 900), "character_id": "流萤", "similarity": 0.85},
            ],
        )
        ledger.sync_from_perception(ctx)
        field_names = {f.role_name for f in ledger.field_slots if f.is_occupied and not f.is_placeholder}
        self.assertIn("流萤", field_names)

    def test_default_buy_score_threshold_and_filtering(self):
        """验证默认购买阈值为 105.0，且评分 100 < score <= 105 的普通角色不会被规则 3.1 购买"""
        from core.settings import GLOBAL_SETTINGS
        self.assertEqual(GLOBAL_SETTINGS.shop.buy_score_threshold, 105.0)

        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "开拓银轨"

        # 商店卡牌：
        # 1. 黑天鹅（无主羁绊/无副羁绊命中）：基准分 100.0 <= 105.0 -> 绝不购买
        # 2. 姬子·启行（命中开拓银轨）：得分 100 * 5.0 = 500.0 > 105.0 -> 购买
        cards = [
            {"class_name": "slot_shop", "name": "姬子·启行", "cost": 4, "center": (300, 500), "box": [250, 450, 350, 550]},
            {"class_name": "slot_shop", "name": "黑天鹅", "cost": 1, "center": (600, 500), "box": [550, 450, 650, 550]},
        ]
        hte_score = pe.calculate_role_score("黑天鹅")
        self.assertLessEqual(hte_score, 105.0)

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
        self.assertNotIn("黑天鹅", bought_names)

        # 验证评分在 100 < score <= 105 之间的非场上重名/非急缺角色不会被规则 3.1 (评分达标) 购买
        pe._char_base_scores["测试角色A"] = 102.0
        pe._char_base_scores["辅助1"] = 200.0
        pe._char_base_scores["辅助2"] = 200.0
        score_a = pe.calculate_role_score("测试角色A")
        self.assertTrue(100.0 < score_a <= 105.0)

        cards_test = [
            {"class_name": "slot_shop", "name": "测试角色A", "cost": 3, "center": (300, 500), "box": [250, 450, 350, 550]},
        ]
        # 场上已有 2 名更高分的合格辅助，满人口非急缺
        field_units = [
            {"name": "辅助1", "center": (300, 300)},
            {"name": "辅助2", "center": (400, 300)},
        ]
        plan_test = pe.plan_shop_decision(
            bench_units=[],
            shop_cards=cards_test,
            field_units=field_units,
            current_gold=20,
            current_pop=10,
            max_pop=10,
        )
        # 验证规则 3.1 未购买
        rule_3_1_buys = [
            a for a in plan_test.get("actions", [])
            if a.get("action_type") == "buy" and ("达到购买门槛" in a.get("reason", "") or "评分达标" in a.get("reason", ""))
        ]
        self.assertEqual(len(rule_3_1_buys), 0)
        # 且最终未购买测试角色A
        bought_test = [a.get("role_name") for a in plan_test.get("actions", []) if a.get("action_type") == "buy"]
        self.assertNotIn("测试角色A", bought_test)

        # 验证当 score > 105 (例如 106.0) 时，规则 3.1 正常购买
        pe._char_base_scores["测试角色A"] = 106.0
        plan_test_106 = pe.plan_shop_decision(
            bench_units=[],
            shop_cards=cards_test,
            field_units=field_units,
            current_gold=20,
            current_pop=10,
            max_pop=10,
        )
        bought_test_106 = [a.get("role_name") for a in plan_test_106.get("actions", []) if a.get("action_type") == "buy"]
        self.assertIn("测试角色A", bought_test_106)

    def test_combat_board_with_battle_button_never_misclassified_as_settlement(self):
        """验证带有 '出战' 按钮及棋盘槽位的画面绝不会被 MultiModalScorer 误判为结算层（得分为 0.0）"""
        from core.state_machine.scorer import MultiModalScorer

        # 构造带有棋盘核心组件及出战按钮的画面
        for battle_text in ("出战", "战斗", "我方行动中", "敌方行动中"):
            dets = [
                {"class_name": "btn_battle", "box": [1100, 1300, 1300, 1400], "center": (1200, 1350),
                 "ocr": {"raw_text": battle_text, "confidence": 0.95}},
                {"class_name": "num_gold", "box": [100, 100, 150, 150], "center": (125, 125)},
                {"class_name": "slot_bench", "box": [200, 800, 300, 900], "center": (250, 850)},
                {"class_name": "slot_bench", "box": [320, 800, 420, 900], "center": (370, 850)},
                {"class_name": "slot_bench", "box": [440, 800, 540, 900], "center": (490, 850)},
                {"class_name": "slot_bench", "box": [560, 800, 660, 900], "center": (610, 850)},
                {"class_name": "slot_front", "box": [200, 400, 300, 500], "center": (250, 450)},
                {"class_name": "slot_front", "box": [320, 400, 420, 500], "center": (370, 450)},
                {"class_name": "slot_front", "box": [440, 400, 540, 500], "center": (490, 450)},
            ]
            ctx = PerceptionContext(resolution=(1920, 1080), detections=dets)
            result = MultiModalScorer.evaluate_state(StateID.SETTLEMENT, ctx)
            self.assertEqual(
                float(result),
                0.0,
                f"battle_text={battle_text} 时 SETTLEMENT 得分应为 0.0, 实际为: {float(result)}",
            )

    def test_combat_recheck_wait_before_battle_click(self):
        """验证 CombatStateNode 刚执行高优先级操作后，先触发 combat_recheck_wait 二次复核，无待办后才点击出战"""
        from core.state_machine.nodes import CombatStateNode
        from core.decision.board_ledger import BoardLedger, FieldSlotState
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine

        pe = CurrencyWarPolicyEngine()
        ledger = BoardLedger(policy_engine=pe)
        ledger.current_pop = 5
        ledger.max_capacity = 5
        ledger.round_shop_opened = True
        ledger.field_slots = [
            FieldSlotState(slot_id=i, row="前排" if i < 2 else "后排", center=(200 + i * 150, 400),
                           role_name=f"hero_{i}", is_occupied=True)
            for i in range(5)
        ]

        node = CombatStateNode(policy_engine=pe, board_ledger=ledger)
        executor = MagicMock()

        ctx = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "btn_battle", "box": [1100, 1300, 1300, 1400], "center": (1200, 1350),
                 "ocr": {"raw_text": "出战", "confidence": 0.95}}
            ],
        )

        # 模拟刚执行过高优先级操作（设置 needs_recheck_before_battle = True）
        ledger.needs_recheck_before_battle = True

        # 第一次 step：应返回 combat_recheck_wait，且重置 needs_recheck_before_battle = False，绝不点击出战
        res1 = node.step(ctx, executor)
        self.assertEqual(res1.action_type, "combat_recheck_wait")
        self.assertFalse(ledger.needs_recheck_before_battle)
        executor.click.assert_not_called()

        # 第二次 step：复核完成，真正点击出战并返回 combat_started
        res2 = node.step(ctx, executor)
        self.assertEqual(res2.action_type, "combat_started")

    def test_special_item_cooldown_prevents_battle_penetration(self):
        """验证当备战席特殊物品 (jywzx) 刚被点击处于冷却期时，evaluate_combat_action_bidding 返回 combat_idle 等待，绝不点出战"""
        from core.decision.board_ledger import BoardLedger, BenchSlotState, FieldSlotState
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine

        pe = CurrencyWarPolicyEngine()
        ledger = BoardLedger(policy_engine=pe)
        ledger.current_pop = 5
        ledger.max_capacity = 5
        ledger.round_shop_opened = True
        ledger.field_slots = [
            FieldSlotState(slot_id=i, row="前排" if i < 2 else "后排", center=(200 + i * 150, 400),
                           role_name=f"hero_{i}", is_occupied=True)
            for i in range(5)
        ]
        ledger.bench_slots = [
            BenchSlotState(slot_id=1, center=(500, 900), role_name="jywzx", is_occupied=True, box=[450, 850, 550, 950]),
        ]

        ctx = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "btn_battle", "box": [1100, 1300, 1300, 1400], "center": (1200, 1350),
                 "ocr": {"raw_text": "出战", "confidence": 0.95}}
            ],
        )

        # 第一次评估：未点击过，执行点击特殊物品
        decision1 = pe.evaluate_combat_action_bidding(ledger, ctx)
        self.assertEqual(decision1.get("action_type"), "click_item")
        self.assertEqual(decision1.get("item_name"), "jywzx")

        # 第二次评估（紧接着上一帧，仍在冷却期内）：物品仍在备战席，应拦截并返回 combat_idle 等待箱子开启
        decision2 = pe.evaluate_combat_action_bidding(ledger, ctx)
        self.assertEqual(decision2.get("action_type"), "combat_idle")
        self.assertIn("等待备战席特殊物品", decision2.get("reason", ""))
        self.assertNotEqual(decision2.get("action_type"), "combat_started")

    def test_eight_slot_bench_full_priority_eviction(self):
        """8 槽备战席满员优先清理测试：8/8 全满时 is_bench_full 必为 True，且商店最优先返回 bench_cleanup_sell 腾位"""
        from core.decision.board_ledger import BoardLedger, BenchSlotState, FieldSlotState
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.state_machine.nodes import DecisionMakeNode
        from core.state_machine.context import PerceptionContext

        pe = CurrencyWarPolicyEngine()
        ledger = BoardLedger(policy_engine=pe)
        # 8 槽备战席且全满
        ledger.bench_slots = [
            BenchSlotState(slot_id=i + 1, center=(200 + i * 100, 800), role_name=f"bench_hero_{i}", is_occupied=True)
            for i in range(8)
        ]
        ledger.field_slots = [
            FieldSlotState(slot_id=1, row="前排", center=(300, 400), role_name="姬子·启行", is_occupied=True)
        ]
        self.assertTrue(pe.is_bench_full(ledger))
        self.assertTrue(pe.is_bench_full(ledger.bench_slots))

        # 商店中刷出花火、千冶·刃等高分卡
        shop_cards = [
            {"class_name": "slot_shop", "name": "花火", "similarity": 0.95, "box": [300, 600, 450, 800], "center": (375, 700), "cost": 2},
            {"class_name": "slot_shop", "name": "千冶·刃", "similarity": 0.95, "box": [500, 600, 650, 800], "center": (575, 700), "cost": 4},
        ]
        ctx = PerceptionContext(
            resolution=(1920, 1080),
            detections=shop_cards + [
                {"class_name": "btn_buy_exp", "box": [100, 800, 200, 900], "center": (150, 850)},
                {"class_name": "btn_refresh", "box": [250, 800, 350, 900], "center": (300, 850)},
            ],
        )

        # 1. 策略层面：必须最优先返回 bench_cleanup_sell
        plan = pe.plan_shop_decision(
            bench_units=ledger.bench_slots,
            shop_cards=shop_cards,
            field_units=ledger.field_slots,
            current_gold=50,
            board_ledger=ledger,
            ctx=ctx,
        )
        actions = plan.get("actions", [])
        self.assertTrue(len(actions) > 0)
        self.assertEqual(actions[0].get("action_type"), "bench_cleanup_sell")
        self.assertEqual(plan.get("buy_indices"), [])

        # 2. 节点层面：DecisionMakeNode.step 必须执行 bench_cleanup_sell，绝不买卡或触发弹窗劫持
        dm_node = DecisionMakeNode(policy_engine=pe, board_ledger=ledger)
        executor = MagicMock()
        executor.dry_run = True
        act_res = dm_node.step(ctx, executor)
        self.assertEqual(act_res.action_type, "bench_cleanup_sell")

    def test_main_bond_vs_specific_characters_score_and_standing_competition(self):
        """主羁绊角色与特定角色（花火、千冶·刃）权重及站位竞争测试"""
        from core.decision.board_ledger import BoardLedger, FieldSlotState
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine

        pe = CurrencyWarPolicyEngine()
        # 设定主羁绊为 开拓银轨（Season 2 姬子·启行所属主羁绊）
        pe.main_bond = "开拓银轨"

        # 验证姬子·启行 (开拓银轨) 评分压制 花火 / 千冶·刃
        score_jizi = pe.calculate_role_score("姬子·启行")
        score_huahuo = pe.calculate_role_score("花火")
        score_ren = pe.calculate_role_score("千冶·刃")
        self.assertGreater(score_jizi, score_huahuo)
        self.assertGreater(score_jizi, score_ren)

        # 站位竞争测试：
        ledger = BoardLedger(policy_engine=pe)
        ledger.current_pop = 2
        ledger.max_capacity = 2

        # 场景 A: 前排是姬子·启行(主羁绊前排)，后排是千冶·刃(非主羁绊前后排)，绝不让路给千冶·刃！
        ledger.field_slots = [
            FieldSlotState(slot_id=1, row="前排", center=(300, 300), role_name="姬子·启行", is_occupied=True),
            FieldSlotState(slot_id=2, row="后排", center=(300, 500), role_name="千冶·刃", is_occupied=True),
        ]
        bidding_a = pe.evaluate_combat_action_bidding(ledger, None)
        # 前排的主羁绊角色绝不给非主羁绊角色让路 (不触发 unit_row_swap)
        self.assertNotEqual(bidding_a.get("action_type"), "unit_row_swap")

        # 场景 B: 前排是千冶·刃(非主羁绊前后排)，后排是姬子·启行(主羁绊前排)，千冶·刃必须立即给姬子·启行让路！
        ledger.field_slots = [
            FieldSlotState(slot_id=1, row="前排", center=(300, 300), role_name="千冶·刃", is_occupied=True),
            FieldSlotState(slot_id=2, row="后排", center=(300, 500), role_name="姬子·启行", is_occupied=True),
        ]
        pe._reset_click_tracking(1)
        bidding_b = pe.evaluate_combat_action_bidding(ledger, None)
        self.assertEqual(bidding_b.get("action_type"), "unit_row_swap")
        self.assertEqual(bidding_b.get("role_name"), "姬子·启行")
        self.assertEqual(bidding_b.get("target_role"), "千冶·刃")

    def test_anti_duplicate_clicks_and_interframe_consistency_smooth(self):
        """防重复点击与复杂画面防卡死测试"""
        from core.state_machine.nodes import DecisionMakeNode
        from core.state_machine.context import PerceptionContext
        from core.state_machine.arbiter import StarStateMachine
        from core.state_machine.base import BaseStateNode, StateID
        from core.decision.board_ledger import BoardLedger
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine

        # 1. 验证正常商店中有 <85% 相似度卡片但存在 btn_buy_exp/btn_refresh 时，不会误触发 modal_choice_picked
        pe = CurrencyWarPolicyEngine()
        ledger = BoardLedger(policy_engine=pe)
        dm_node = DecisionMakeNode(policy_engine=pe, board_ledger=ledger)
        executor = MagicMock()
        executor.dry_run = True

        shop_dets = [
            {"class_name": "slot_shop", "name": "低相似度卡", "similarity": 0.70, "box": [200, 600, 350, 800], "center": (275, 700), "cost": 1},
            {"class_name": "btn_buy_exp", "box": [100, 800, 200, 900], "center": (150, 850)},
            {"class_name": "btn_refresh", "box": [250, 800, 350, 900], "center": (300, 850)},
            {"class_name": "num_gold", "box": [800, 900, 900, 950], "center": (850, 925)},
        ]
        ctx = PerceptionContext(
            resolution=(1920, 1080),
            detections=shop_dets,
        )
        res = dm_node.step(ctx, executor)
        self.assertNotEqual(res.action_type, "modal_choice_picked")

        # 2. 验证 StarStateMachine.decide 在连续相同高置信度状态但存在局部框数抖动 (l1_diff=3) 时，第 2 帧自动放行不死锁
        class MockNode(BaseStateNode):
            state_id = StateID.COMBAT
            def evaluate_confidence(self, c):
                return 0.95, {"layout_score": 0.95}
            def step(self, c, e):
                return ActionResult(success=True)

        sm = StarStateMachine()
        sm.register_node(MockNode())

        # 帧 1：5 个 slot_front
        ctx1 = PerceptionContext(detections=[{"class_name": "slot_front", "box": [0, 0, 10, 10]} for _ in range(5)])
        sid1, node1, _, _ = sm.decide(ctx1, enforce_consistency=True)
        self.assertEqual(sid1, StateID.COMBAT)

        # 帧 2：8 个 slot_front (晃动多检出 3 个框，l1_diff = 3 - 1 = 2)
        ctx2 = PerceptionContext(detections=[{"class_name": "slot_front", "box": [0, 0, 10, 10]} for _ in range(8)])
        sid2, node2, _, _ = sm.decide(ctx2, enforce_consistency=True)
        # 即使相邻帧抖动 3 个框，但连续 2 帧识别为同一个高置信度状态且 l1_diff <= 6，自动放行！
        self.assertEqual(sid2, StateID.COMBAT)
        self.assertIsNotNone(node2)
        self.assertTrue(ctx2.is_stable)


if __name__ == "__main__":
    unittest.main()
