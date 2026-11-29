# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

WORKING_ROOT = Path(__file__).resolve().parents[2]
if str(WORKING_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKING_ROOT))

from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.infra.action import ActionExecutor
from core.state_machine.arbiter import build_currency_war_state_machine
from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.nodes.combat_node import CombatStateNode
from core.state_machine.nodes.modal_guard import handle_low_similarity_modal_cards
from core.state_machine.nodes.modals.base import SpecialModalContext
from core.state_machine.nodes.modals.train_shop import TrainShopHandler
from core.state_machine.nodes.shop_node import DecisionMakeNode
from core.state_machine.nodes.special_multi_select_node import SpecialMultiSelectStateNode
from core.state_machine.scorer import MultiModalScorer


class TestInstantModalPreemptionAndFlow(unittest.TestCase):
    def setUp(self) -> None:
        GLOBAL_MATCH_STATE.reset_for_new_match("test_instant_modal")

    def tearDown(self) -> None:
        GLOBAL_MATCH_STATE.reset_for_new_match("test_instant_modal_teardown")

    @staticmethod
    def _prep_shop_bg(with_refresh: bool = True, with_buy_exp: bool = True) -> list:
        dets = [
            {"class_name": "slot_bench", "box": [200 + i * 90, 850, 280 + i * 90, 940], "center": (240 + i * 90, 895)}
            for i in range(5)
        ]
        dets.append({"class_name": "num_gold", "box": [1400, 840, 1500, 920], "center": (1450, 880), "ocr_text": "30"})
        dets.append({"class_name": "btn_battle", "box": [1650, 700, 1850, 780], "center": (1750, 740), "ocr_text": "出战"})
        if with_refresh:
            dets.append({"class_name": "btn_refresh", "box": [120, 820, 200, 900], "center": (160, 860)})
        if with_buy_exp:
            dets.append({"class_name": "btn_buy_exp", "box": [120, 720, 200, 800], "center": (160, 760)})
        return dets

    def test_01_train_shop_preempts_shop_and_combat_even_with_leaked_refresh(self) -> None:
        bg = self._prep_shop_bg(with_refresh=True, with_buy_exp=True)
        ctx = PerceptionContext(
            detections=bg + [
                {"class_name": "slot_special_shop", "box": [1200, 200, 1350, 260], "center": (1275, 230), "ocr_text": "开拓力 40"},
                {"class_name": "slot_shop", "box": [300, 300, 480, 550], "center": (390, 425), "ocr": {"raw_text": "列车 姬子·启行"}},
                {"class_name": "slot_shop", "box": [520, 300, 700, 550], "center": (610, 425), "ocr": {"raw_text": "瓦尔特"}},
            ]
        )
        sp_score = float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, ctx))
        shop_score = float(MultiModalScorer.evaluate_state(StateID.SHOP_DECISION, ctx))
        combat_score = float(MultiModalScorer.evaluate_state(StateID.COMBAT, ctx))
        self.assertGreaterEqual(sp_score, 0.98)
        self.assertEqual(shop_score, 0.0)
        self.assertEqual(combat_score, 0.0)

    def test_02_instant_modal_with_confirm_preempts_shop_and_preserves_normal_shop(self) -> None:
        bg = self._prep_shop_bg(with_refresh=True, with_buy_exp=True)
        normal_shop_ctx = PerceptionContext(
            detections=bg + [
                {"class_name": "slot_shop", "box": [300 + i * 200, 300, 460 + i * 200, 550], "center": (380 + i * 200, 425), "ocr": {"raw_text": name}}
                for i, name in enumerate(["黑天鹅", "黄泉", "砂金", "花火", "流萤"])
            ]
        )
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.SHOP_DECISION, normal_shop_ctx)), 0.90)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, normal_shop_ctx)), 0.0)

        modal_over_shop_ctx = PerceptionContext(
            detections=bg + [
                {"class_name": "slot_shop", "box": [300 + i * 220, 300, 480 + i * 220, 550], "center": (390 + i * 220, 425), "ocr": {"raw_text": name}}
                for i, name in enumerate(["黑天鹅", "黄泉", "流萤"])
            ] + [
                {"class_name": "btn_battle", "box": [850, 620, 1050, 690], "center": (950, 655), "ocr_text": "确认选择"},
            ]
        )
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, modal_over_shop_ctx)), 0.96)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.SHOP_DECISION, modal_over_shop_ctx)), 0.0)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.COMBAT, modal_over_shop_ctx)), 0.0)

    def test_03_arbiter_injects_ledger_preempts_and_converges_fast(self) -> None:
        sm = build_currency_war_state_machine(dry_run=True, max_l1_diff_threshold=1)
        sm.board_ledger.update_field_slot(0, role_name="三月七", row="前排", is_occupied=True)
        sm.board_ledger.update_field_slot(1, role_name="瓦尔特", row="前排", is_occupied=True)
        sm.policy_engine.main_bond = "开拓银轨"

        # 先喂一帧常规商店态建立 _last_vector
        shop_dets = self._prep_shop_bg(with_refresh=True, with_buy_exp=True) + [
            {"class_name": "slot_shop", "box": [300 + i * 200, 300, 460 + i * 200, 550], "center": (380 + i * 200, 425), "ocr": {"raw_text": "角色"}}
            for i in range(5)
        ]
        st0, _, _, _ = sm.decide(PerceptionContext(detections=shop_dets))
        self.assertEqual(st0, StateID.SHOP_DECISION)

        # 下一帧突然弹出列车商店，伴随大量 slot_front/slot_item 消失导致 l1_diff > 6
        train_dets = [
            {"class_name": "slot_bench", "box": [200, 850, 280, 940], "center": (240, 895)},
            {"class_name": "num_gold", "box": [1400, 840, 1500, 920], "center": (1450, 880), "ocr_text": "30"},
            {"class_name": "btn_battle", "box": [1650, 700, 1850, 780], "center": (1750, 740), "ocr_text": "出战"},
            {"class_name": "slot_special_shop", "box": [1200, 200, 1350, 260], "center": (1275, 230), "ocr_text": "开拓力 40"},
            {"class_name": "slot_shop", "box": [300, 300, 480, 550], "center": (390, 425), "ocr": {"raw_text": "瓦尔特"}},
            {"class_name": "slot_shop", "box": [520, 300, 700, 550], "center": (610, 425), "ocr": {"raw_text": "三月七"}},
        ]
        ctx1 = PerceptionContext(detections=train_dets)
        st1, _, _, _ = sm.decide(ctx1)
        self.assertEqual(st1, StateID.UNKNOWN)  # 首帧防滑入保护
        self.assertIn("board_ledger", ctx1.extra_info)
        self.assertIn("policy_engine", ctx1.extra_info)

        # 第 2 帧即使仍有大波动（例如背景多检出几个图标），也应快速收敛放行 SPECIAL_MULTI_SELECT
        ctx2 = PerceptionContext(
            detections=train_dets + [
                {"class_name": "slot_item", "box": [50, 300 + i * 60, 100, 350 + i * 60]}
                for i in range(8)
            ]
        )
        st2, _, score2, _ = sm.decide(ctx2)
        self.assertEqual(st2, StateID.SPECIAL_MULTI_SELECT)
        self.assertGreaterEqual(score2, 0.98)

    def test_04_train_shop_handler_matches_partial_cards_1_to_3(self) -> None:
        ledger = BoardLedger()
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "开拓银轨"
        node = SpecialMultiSelectStateNode(policy_engine=pe, board_ledger=ledger)
        ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_special_shop", "box": [1200, 200, 1350, 260], "center": (1275, 230), "ocr_text": "开拓力 40"},
                {"class_name": "slot_shop", "box": [300, 300, 480, 550], "center": (390, 425), "ocr": {"raw_text": "瓦尔特"}},
                {"class_name": "slot_shop", "box": [520, 300, 700, 550], "center": (610, 425), "ocr": {"raw_text": "三月七"}},
            ]
        )
        mctx = SpecialModalContext(
            node=node,
            ctx=ctx,
            shop_cards=[d for d in ctx.detections if d["class_name"] == "slot_shop"],
            cards_with_ocr=[(d, d["ocr"]["raw_text"]) for d in ctx.detections if d["class_name"] == "slot_shop"],
            all_card_text="瓦尔特三月七",
            full_ocr_text="开拓力40瓦尔特三月七",
            modal_confirm_btn=None,
            special_cfg={"train_shop": {"by_title": {"瓦尔特启行": {"price": 30, "weight": 80.0, "aliases": ["瓦尔特"]}}}},
        )
        matched = TrainShopHandler().match(mctx)
        self.assertIsNotNone(matched)

    def test_05_shop_combat_and_modal_guard_delegate_known_modals(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sp_db = Path(td) / "special.json"
            sp_db.write_text(
                json.dumps(
                    {
                        "train_shop": {
                            "trigger_keywords": ["列车", "瓦尔特", "三月七", "星期日", "姬子·启行"],
                            "by_title": {
                                "瓦尔特启行": {"price": 30, "weight": 80.0, "aliases": ["瓦尔特"]},
                            },
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            pe = CurrencyWarPolicyEngine()
            pe.main_bond = "开拓银轨"
            ledger = BoardLedger(policy_engine=pe)
            exe = ActionExecutor(dry_run=True)
            ctx = PerceptionContext(
                detections=self._prep_shop_bg(with_refresh=True, with_buy_exp=True) + [
                    {"class_name": "slot_special_shop", "box": [1200, 200, 1350, 260], "center": (1275, 230), "ocr_text": "开拓力 40"},
                    {"class_name": "slot_shop", "box": [300, 300, 480, 550], "center": (390, 425), "ocr": {"raw_text": "未知卡"}},
                    {"class_name": "slot_shop", "box": [520, 300, 700, 550], "center": (610, 425), "ocr": {"raw_text": "瓦尔特"}},
                ]
            )
            # 验证 shop_node / combat_node / modal_guard 均能委托给已知弹窗处理器，而非盲点最左或执行常规购买
            shop_node = DecisionMakeNode(policy_engine=pe, board_ledger=ledger)
            combat_node = CombatStateNode(policy_engine=pe, board_ledger=ledger)
            # 通过 GLOBAL_MATCH_STATE 激活羁绊，确保默认 special_multi_select 配置下 TrainShopHandler 命中并执行
            GLOBAL_MATCH_STATE.sync_active_synergies({"开拓银轨": 2})
            res_guard = handle_low_similarity_modal_cards(shop_node, ctx, exe, is_shop_mode=True)
            self.assertIsNotNone(res_guard)
            self.assertIn(res_guard.action_type, ("special_train_shop_bought", "special_train_shop_exit"))

            res_shop = shop_node.step(ctx, exe)
            self.assertIn(res_shop.action_type, ("special_train_shop_bought", "special_train_shop_exit"))

            res_combat = combat_node.step(ctx, exe)
            self.assertIn(res_combat.action_type, ("special_train_shop_bought", "special_train_shop_exit"))

    def test_06_settlement_does_not_hijack_lobby_with_multiple_btn_battle(self) -> None:
        sm = build_currency_war_state_machine(dry_run=True)
        lobby_ctx = PerceptionContext(
            detections=[
                {"class_name": "btn_battle", "box": [100, 800, 300, 880], "center": (200, 840), "ocr_text": "图鉴"},
                {"class_name": "btn_battle", "box": [1500, 900, 1800, 980], "center": (1650, 940), "ocr_text": "开始游戏"},
            ]
        )
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.SETTLEMENT, lobby_ctx)), 0.0)
        st, _, _, _ = sm.decide(lobby_ctx)
        self.assertEqual(st, StateID.LOBBY)

    def test_07_train_shop_handler_single_card_and_non_train_board_gate(self) -> None:
        pe = CurrencyWarPolicyEngine()
        ledger = BoardLedger(policy_engine=pe)
        node = SpecialMultiSelectStateNode(policy_engine=pe, board_ledger=ledger)

        # 1 张卡 + 开拓力数值 + 空台账 -> 允许匹配
        ctx_one = PerceptionContext(
            detections=[
                {"class_name": "slot_special_shop", "box": [1200, 200, 1350, 260], "center": (1275, 230), "ocr_text": "开拓力 20"},
                {"class_name": "slot_shop", "box": [300, 300, 480, 550], "center": (390, 425), "ocr": {"raw_text": "瓦尔特"}},
            ]
        )
        mctx_one = SpecialModalContext(
            node=node,
            ctx=ctx_one,
            shop_cards=[ctx_one.detections[1]],
            cards_with_ocr=[(ctx_one.detections[1], "瓦尔特")],
            all_card_text="瓦尔特",
            full_ocr_text="开拓力20瓦尔特",
            modal_confirm_btn=None,
            special_cfg={"train_shop": {"by_title": {"瓦尔特启行": {"price": 30, "weight": 80.0, "aliases": ["瓦尔特"]}}}},
        )
        self.assertIsNotNone(TrainShopHandler().match(mctx_one))

        # 完整非列车阵容且主羁绊非列车 -> 维持门控返回 None
        ledger.update_field_slot(0, role_name="不死途", row="前排", is_occupied=True)
        ledger.update_field_slot(1, role_name="赛飞儿", row="前排", is_occupied=True)
        pe.main_bond = "奇美拉花园"
        self.assertIsNone(TrainShopHandler().match(mctx_one))


if __name__ == "__main__":
    unittest.main()
