# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[2]
AUTOCHESS_DIR = REPO_ROOT / "autochess"
if str(AUTOCHESS_DIR) not in sys.path:
    sys.path.insert(0, str(AUTOCHESS_DIR))


class TestBatchEconomyFailsafeAndRouter(unittest.TestCase):
    def test_01_economy_model_learns_interest_preservation_and_surplus_spending(self) -> None:
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.decision.mechanics.ledger_models import FieldSlotState
        from core.decision.rules.shop_rules import ShopRules

        pe = CurrencyWarPolicyEngine()
        field7 = [
            FieldSlotState(slot_id=i, role_name=nm, star=1, is_occupied=True, center=(360 + i * 70, 450))
            for i, nm in enumerate(("海瑟音", "椒丘", "黑天鹅", "娜塔莎", "云璃", "卡芙卡", "风堇"))
        ]
        junk_shop = [
            {"role_name": "波提欧", "cost": 1, "center": (500, 900), "box": [480, 880, 520, 920]},
            {"role_name": "忘归人", "cost": 1, "center": (650, 900), "box": [630, 880, 670, 920]},
        ]

        # 1. 血量健康 (75 HP) 且处于利息边界 (21G / 31G)：不靠硬规则，由重训后的经济头自主守住 20/30 息不破档
        for boundary_gold in (21, 31):
            plan_save = ShopRules.plan_shop_decision(
                pe, bench_units=[], shop_cards=junk_shop, field_units=field7,
                current_gold=boundary_gold, current_pop=7, max_pop=7, player_hp=75, stage="2-1", round_num=7,
            )
            acts_save = plan_save.get("actions") or []
            self.assertTrue(acts_save)
            self.assertEqual(acts_save[0].get("action_type") or acts_save[0].get("action"), "shop_close")
            self.assertIn("v2.1 model economy", str(acts_save[0].get("reason", "")))

        # 2. 满 50 息余钱 (54G)：经济头自主花出多余金币（搜牌或买经验）
        plan_surplus = ShopRules.plan_shop_decision(
            pe, bench_units=[], shop_cards=junk_shop, field_units=field7,
            current_gold=54, current_pop=7, max_pop=7, player_hp=75, stage="2-4", round_num=9,
        )
        self.assertIn(plan_surplus["actions"][0].get("action_type"), ("refresh_shop", "buy_exp"))

        # 3. 残血危机 (15 HP, 24G, 2-4)：经济头自主果断刷牌锁血
        plan_low_hp = ShopRules.plan_shop_decision(
            pe, bench_units=[], shop_cards=junk_shop, field_units=field7[:5],
            current_gold=24, current_pop=5, max_pop=5, player_hp=15, stage="2-4", round_num=9,
        )
        self.assertEqual(plan_low_hp["actions"][0].get("action_type"), "refresh_shop")

        # 4. 捡晶矿刚到 13G（血量健康、已逛店）：经济头自主拒绝二次开店
        reopen = pe.lineup_model_scorer.predict_economy_action(
            gold=13, hp=78, stage_plane=2, stage_code="2-1",
            current_pop=7, max_pop=7, avg_board_star=1.2, pair_count=1,
            shop_open=False, round_shop_opened=True, allowed_actions=("hold_close", "open_shop"),
        )
        self.assertEqual(reopen["action"], "hold_close")

    def test_02_guinaifen_never_replaces_main_carry_hysilens_on_field(self) -> None:
        from core.decision.board_ledger import BoardLedger
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.decision.equipment_engine import EquipmentManager
        from core.state_machine.context import PerceptionContext

        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "持续伤害"
        ledger = BoardLedger()
        ledger.round_num = 8
        ledger.max_capacity = 5
        ledger.current_pop = 5
        ledger.current_gold = 12
        ledger.player_hp = 60
        ledger.update_field_slot(0, role_name="海瑟音", star=2, is_occupied=True, equipped_items=["永动机", "蓄能帆", "火力风暴潮"], row="front", center=(420, 440))
        ledger.update_field_slot(1, role_name="椒丘", star=2, is_occupied=True, equipped_items=[], row="front", center=(520, 440))
        ledger.update_field_slot(2, role_name="黑天鹅", star=2, is_occupied=True, equipped_items=[], row="back", center=(420, 620))
        ledger.update_field_slot(3, role_name="罗刹", star=2, is_occupied=True, equipped_items=[], row="front", center=(620, 440))
        ledger.update_field_slot(4, role_name="卡芙卡", star=1, is_occupied=True, equipped_items=[], row="front", center=(720, 440))
        ledger.update_bench_slot(0, role_name="桂乃芬", star=1, is_occupied=True, equipped_items=[], center=(320, 820))

        eq_mgr = EquipmentManager(policy_engine=pe)
        ctx = PerceptionContext(frame=None, detections=[], all_ocr_text="2-1")
        bid = pe.evaluate_combat_action_bidding(ledger, ctx, eq_mgr)
        if bid.get("action_type") == "unit_replacement":
            self.assertNotEqual(bid.get("to_pos"), (420, 440), f"备战席桂乃芬绝不可替换主C海瑟音: {bid}")

    def test_03_failsafe_corner_pauses_preserving_memory_and_recovers_safely(self) -> None:
        from core.decision.board_ledger import BoardLedger
        from core.infra.action import ActionExecutor
        from core.state_machine.runner import CurrencyWarGameRunner

        ledger = BoardLedger()
        ledger.round_num = 9
        ledger.current_gold = 42
        ledger.update_field_slot(0, role_name="阿格莱雅", star=2, is_occupied=True, equipped_items=["梦境交织星徽"], row="front")

        paused_reasons = []
        exe = ActionExecutor(dry_run=True)
        with patch("core.state_machine.runner.get_shared_capture", return_value=MagicMock()):
            runner = CurrencyWarGameRunner(
                dry_run=True,
                executor=exe,
                on_failsafe_paused=lambda r: paused_reasons.append(r),
            )
        runner._board_ledger = ledger
        runner._running = True

        # 触发 (0, 0) Fail-Safe：锁存执行器、进入暂停态、保留局内记忆、不停止线程
        runner._enter_failsafe_pause("Fail-Safe 触发: 光标处于屏幕极左上角 (0, 0)，强制终止自动化执行！")
        self.assertTrue(exe.is_fused)
        self.assertTrue(runner.is_paused)
        self.assertTrue(runner._failsafe_latched)
        self.assertEqual(len(paused_reasons), 1)
        self.assertEqual(runner._board_ledger.current_gold, 42)
        self.assertEqual(runner._board_ledger.field_slots[0].role_name, "阿格莱雅")

        # 鼠标仍在 (0, 0) 时点击恢复：拒绝解除熔断并提示先移开鼠标
        with patch.object(ActionExecutor, "is_cursor_in_failsafe_corner", return_value=True):
            with self.assertRaises(RuntimeError):
                runner.resume()
        self.assertTrue(exe.is_fused)
        self.assertTrue(runner.is_paused)

        # 鼠标移离左上角后恢复：解除熔断、清除锁存、恢复运行且局内记忆完整保留
        with patch.object(ActionExecutor, "is_cursor_in_failsafe_corner", return_value=False), \
             patch.object(runner, "_start_kill_switch_sentinel"):
            runner.resume()
        self.assertFalse(exe.is_fused)
        self.assertFalse(runner.is_paused)
        self.assertFalse(runner._failsafe_latched)
        self.assertEqual(runner._board_ledger.current_gold, 42)
        self.assertEqual(runner._board_ledger.field_slots[0].equipped_items, ["梦境交织星徽"])

    def test_04_exp_progress_ocr_and_serialized_minerals_shop_buy_and_buy_exp(self) -> None:
        from core.decision.board_ledger import BoardLedger
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.infra.action import ActionExecutor
        from core.perception._recognizer.slot_ocr_pipeline import parse_exp_progress
        from core.state_machine.context import PerceptionContext
        from core.state_machine.nodes.combat_node import CombatStateNode
        from core.state_machine.nodes.shop_node import DecisionMakeNode

        # 1) EXP 框 OCR 解析
        ep = parse_exp_progress("购买经验 8/20 4")
        self.assertIsNotNone(ep)
        self.assertEqual(ep["current"], 8)
        self.assertEqual(ep["max"], 20)
        self.assertEqual(ep["needed"], 12)
        self.assertEqual(ep["clicks_to_level"], 3)
        self.assertEqual(parse_exp_progress("O/4")["clicks_to_level"], 1)
        self.assertIsNone(parse_exp_progress("无进度文本"))

        # 2) 批量连捡 3 颗掉落晶矿
        pe = CurrencyWarPolicyEngine()
        ledger = BoardLedger()
        ledger.round_num = 5
        combat_node = CombatStateNode(policy_engine=pe, board_ledger=ledger)
        exe = ActionExecutor(dry_run=True)
        minerals = [
            {"class_name": "drop_mineral", "conf": 0.95, "center": (400, 500), "box": [380, 480, 420, 520]},
            {"class_name": "drop_mineral", "conf": 0.94, "center": (600, 520), "box": [580, 500, 620, 540]},
            {"class_name": "drop_mineral", "conf": 0.93, "center": (800, 510), "box": [780, 490, 820, 530]},
        ]
        ctx_m = PerceptionContext(frame=None, detections=minerals)
        with patch("core.state_machine.nodes.combat_node.click_target", return_value=True) as mock_click, \
             patch("core.state_machine.nodes.combat_node.time.sleep"):
            res_m = combat_node.step(ctx_m, exe)
        self.assertTrue(res_m.success)
        self.assertEqual(res_m.action_type, "mineral_picked")
        self.assertEqual(mock_click.call_count, 3)

        # 3) 商店单帧序列化连买 3 张角色
        ledger_s = BoardLedger()
        ledger_s.round_num = 6
        ledger_s.current_gold = 30
        ledger_s.max_capacity = 6
        for i in range(6):
            ledger_s.update_bench_slot(i, role_name="", is_occupied=False, center=(300 + i * 90, 820))
        shop_node = DecisionMakeNode(policy_engine=pe, board_ledger=ledger_s)
        shop_cards = [
            {"class_name": "slot_shop", "role_name": "海瑟音", "cost": 2, "center": (400, 900), "box": [360, 860, 440, 940]},
            {"class_name": "slot_shop", "role_name": "卡芙卡", "cost": 5, "center": (600, 900), "box": [560, 860, 640, 940]},
            {"class_name": "slot_shop", "role_name": "风堇", "cost": 4, "center": (800, 900), "box": [760, 860, 840, 940]},
        ]
        ctx_s = PerceptionContext(frame=None, detections=shop_cards)
        fake_plan = {
            "actions": [
                {"action_type": "buy", "shop_index": 0, "role_name": "海瑟音", "cost": 2, "reason": "test"},
                {"action_type": "buy", "shop_index": 1, "role_name": "卡芙卡", "cost": 5, "reason": "test"},
                {"action_type": "buy", "shop_index": 2, "role_name": "风堇", "cost": 4, "reason": "test"},
            ],
            "buy_indices": [0, 1, 2],
        }
        with patch.object(pe, "plan_shop_decision", return_value=fake_plan), \
             patch("core.state_machine.nodes.shop_node.click_target", return_value=True) as mock_shop_click, \
             patch("core.state_machine.nodes.shop_node.time.sleep"):
            res_buy = shop_node._run_shop_budget_flow(ctx_s, exe, shop_cards, None, None)
        self.assertIsNotNone(res_buy)
        self.assertTrue(res_buy.success)
        self.assertEqual(res_buy.action_type, "shop_buy")
        self.assertEqual(mock_shop_click.call_count, 3)
        self.assertEqual(ledger_s.current_gold, 30 - 2 - 5 - 4)

        # 4) 批量连买 3 次经验并同步推进 exp_progress
        ledger_e = BoardLedger()
        ledger_e.round_num = 8
        ledger_e.current_gold = 64
        ledger_e.exp_progress = {"current": 8, "max": 20, "needed": 12, "clicks_to_level": 3}
        shop_node_e = DecisionMakeNode(policy_engine=pe, board_ledger=ledger_e)
        exp_btn = {"class_name": "btn_buy_exp", "center": (160, 880), "box": [120, 840, 200, 920]}
        ctx_e = PerceptionContext(frame=None, detections=[exp_btn])
        fake_exp_plan = {"actions": [{"action_type": "buy_exp", "times": 3, "reason": "连点升级"}], "buy_indices": []}
        with patch.object(pe, "plan_shop_decision", return_value=fake_exp_plan), \
             patch("core.state_machine.nodes.shop_node.click_target", return_value=True) as mock_exp_click, \
             patch("core.state_machine.nodes.shop_node.time.sleep"):
            res_exp = shop_node_e._run_shop_budget_flow(ctx_e, exe, [], exp_btn, None)
        self.assertIsNotNone(res_exp)
        self.assertTrue(res_exp.success)
        self.assertEqual(res_exp.action_type, "buy_exp")
        self.assertEqual(mock_exp_click.call_count, 3)
        self.assertEqual(ledger_e.current_gold, 64 - 12)
        self.assertIsNone(ledger_e.exp_progress)

    def test_05_screen_state_router_recognizes_armament_box_and_protagonist_select(self) -> None:
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.screen_router import ScreenStateRouter

        router = ScreenStateRouter()
        self.assertTrue(router.is_available)

        dets_arm4 = [
            {"class_name": "slot_shop", "box": [300 + i * 260, 180, 520 + i * 260, 420], "conf": 0.96, "similarity": 0.15, "ocr": {"raw_text": n}}
            for i, n in enumerate(("折叠小刀", "光能电池", "生命之花", "幸运星"))
        ] + [
            {"class_name": "slot_bench", "box": [220 + i * 100, 820, 310 + i * 100, 950], "conf": 0.95} for i in range(6)
        ] + [
            {"class_name": "slot_front", "box": [400 + i * 120, 560, 500 + i * 120, 700], "conf": 0.95} for i in range(4)
        ] + [
            {"class_name": "btn_buy_exp", "box": [120, 820, 210, 950], "conf": 0.98},
            {"class_name": "num_gold", "box": [1550, 820, 1680, 950], "conf": 0.98},
        ]
        p_arm4 = router.predict(
            PerceptionContext(frame=None, detections=dets_arm4, all_ocr_text="简易武装箱 请选择1个 折叠小刀 光能电池 生命之花 幸运星"),
            include_visual=False,
        )
        self.assertEqual(p_arm4.state_id, StateID.ARMAMENT_BOX)
        self.assertEqual(p_arm4.affordance, "card_modal_pick")
        self.assertGreaterEqual(p_arm4.confidence, 0.85)

        dets_arm3 = [
            {"class_name": "slot_item", "box": [360 + i * 320, 320, 540 + i * 320, 540], "conf": 0.94, "ocr": {"raw_text": n}}
            for i, n in enumerate(("高周波电锯", "永动机", "星航履"))
        ] + [
            {"class_name": "btn_confirm", "box": [850, 840, 1070, 910], "conf": 0.95, "ocr": {"raw_text": "确认选择"}},
        ] + [
            {"class_name": "slot_bench", "box": [220 + i * 100, 820, 310 + i * 100, 950], "conf": 0.92} for i in range(6)
        ]
        p_arm3 = router.predict(
            PerceptionContext(frame=None, detections=dets_arm3, all_ocr_text="进阶武装箱 请选择1个 高周波电锯 永动机 星航履 确认选择"),
            include_visual=False,
        )
        self.assertEqual(p_arm3.state_id, StateID.ARMAMENT_BOX)
        self.assertEqual(p_arm3.affordance, "card_modal_pick")

        dets_protag = [
            {"class_name": "slot_shop", "box": [240, 220, 620, 740], "conf": 0.95, "similarity": 0.12},
            {"class_name": "slot_shop", "box": [1320, 220, 1700, 740], "conf": 0.94, "similarity": 0.76},
            {"class_name": "btn_refresh", "box": [280, 750, 480, 810], "conf": 0.88},
            {"class_name": "btn_refresh", "box": [1360, 750, 1560, 810], "conf": 0.87},
            {"class_name": "slot_front", "box": [800, 500, 900, 620], "conf": 0.97},
            {"class_name": "num_gold", "box": [1160, 840, 1400, 910], "conf": 0.96},
            {"class_name": "btn_battle", "box": [730, 840, 1140, 910], "conf": 0.95, "ocr": {"raw_text": "确认"}},
        ]
        p_protag = router.predict(
            PerceptionContext(frame=None, detections=dets_protag, all_ocr_text="选择一个角色获得主角光环 返回备战界面 苦战寻宝 脆弱杀手 确认"),
            include_visual=False,
        )
        self.assertEqual(p_protag.state_id, StateID.PROTAGONIST_SELECT)
        self.assertEqual(p_protag.affordance, "card_modal_pick")
        self.assertGreaterEqual(p_protag.confidence, 0.85)

    def test_06_last_match_session_persistence_restore_and_delete(self) -> None:
        import tempfile
        from core.decision.board_ledger import BoardLedger
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.decision.equipment_engine import EquipmentManager
        from core.state_machine._session.store import MatchSessionStore

        with tempfile.TemporaryDirectory() as tmp:
            store = MatchSessionStore(session_dir=tmp)
            try:
                pe = CurrencyWarPolicyEngine()
                pe.main_bond = "持续伤害"
                pe.secondary_bonds = ["治疗"]
                pe.lineup_commitment.state.locked_primary_carry = "海瑟音"
                pe.lineup_commitment.state.locked_main_bond = "持续伤害"
                pe.lineup_commitment.state.target_core_roles = ("海瑟音", "卡芙卡", "黑天鹅", "风堇")

                ledger = BoardLedger()
                ledger.round_num = 8
                ledger.current_gold = 34
                ledger.current_pop = 5
                ledger.max_capacity = 6
                ledger.update_field_slot(0, role_name="海瑟音", star=2, is_occupied=True, equipped_items=["梦境交织星徽", "永动机"], row="front")
                ledger.update_field_slot(1, role_name="大丽花", star=2, is_occupied=True, equipped_items=[], row="front")

                eq_mgr = EquipmentManager(policy_engine=pe)
                eq_mgr._hero_equipped_items_by_role = {"海瑟音": ["梦境交织星徽", "永动机"]}

                store.sync_from_runtime(
                    board_ledger=ledger,
                    policy_engine=pe,
                    equipment_mgr=eq_mgr,
                    current_state="combat",
                )
                store.flush()

                summary = store.get_saved_session_summary()
                self.assertTrue(summary["exists"])
                self.assertEqual(summary["round_num"], 8)
                self.assertEqual(summary["main_bond"], "持续伤害")
                self.assertEqual(summary["locked_primary_carry"], "海瑟音")
                self.assertEqual(len(summary["field_roles"]), 2)
                self.assertEqual(summary["field_roles"][0]["role_name"], "海瑟音")

                # 恢复到全新运行态实例（模拟重启后指定从该进度继续打）
                pe2 = CurrencyWarPolicyEngine()
                ledger2 = BoardLedger()
                eq_mgr2 = EquipmentManager(policy_engine=pe2)
                ok = store.restore_to_runtime(board_ledger=ledger2, policy_engine=pe2, equipment_mgr=eq_mgr2)
                self.assertTrue(ok)
                self.assertEqual(pe2.main_bond, "持续伤害")
                self.assertEqual(pe2.lineup_commitment.state.locked_primary_carry, "海瑟音")
                self.assertEqual(ledger2.round_num, 8)
                self.assertEqual(ledger2.current_gold, 34)
                self.assertEqual(eq_mgr2._hero_equipped_items_by_role.get("海瑟音"), ["梦境交织星徽", "永动机"])

                # 手动删除存档
                self.assertTrue(store.delete_saved_session())
                self.assertFalse(store.get_saved_session_summary()["exists"])
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
