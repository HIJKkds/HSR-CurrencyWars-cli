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
from tests.support.builders import build_ctx, build_ledger, det, field_slot, shop_card
from tests.support.fakes import FakeExecutor


# ---------------------------------------------------------------------------
# 多帧构造辅助工具（迁移自一次性压力测试套件，仅保留仍被回归断言引用的部分）
# ---------------------------------------------------------------------------

def _bench_dets(count: int = 6) -> list:
    return [
        det(
            "slot_bench",
            [180 + i * 130, 860, 290 + i * 130, 970],
            is_empty=(i >= 2),
            name=("三月七" if i == 0 else "empty"),
        )
        for i in range(count)
    ]


def _front_dets(roles=("瓦尔特", "三月七", "丹恒·饮月", "花火")) -> list:
    res = []
    for i, r in enumerate(roles):
        res.append(
            det(
                "slot_front",
                [420 + i * 210, 460, 580 + i * 210, 620],
                name=r,
                similarity=0.92 if r and r != "empty" else 0.0,
                is_empty=(not r or r == "empty"),
            )
        )
    return res


def _combat_frame_dets(*, front_roles=("瓦尔特", "三月七", "丹恒·饮月", "花火"), bench_count: int = 6, item_count: int = 2) -> list:
    dets = _front_dets(front_roles) + _bench_dets(bench_count)
    for i in range(item_count):
        dets.append(det("slot_item", [1640, 220 + i * 90, 1710, 290 + i * 90], name="简易装备", similarity=0.88))
    dets.append(det("num_gold", [920, 960, 1020, 1010], extracted_value=24, ocr_text="24"))
    dets.append(det("num_pop", [820, 960, 900, 1010], population=(len(front_roles), 6), ocr_text=f"{len(front_roles)}/6"))
    dets.append(det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"))
    return dets


def _regular_shop_frame_dets(*, bench_count: int = 6) -> list:
    dets = _bench_dets(bench_count)
    for i, role in enumerate(("黄泉", "砂金", "知更鸟", "黑天鹅", "花火")):
        dets.append(shop_card([260 + i * 280, 520, 500 + i * 280, 760], name=role, similarity=0.94, ocr_text=role))
    dets.append(det("btn_refresh", [1520, 820, 1660, 890], ocr_text="刷新"))
    dets.append(det("btn_buy_exp", [140, 820, 280, 890], ocr_text="升级"))
    dets.append(det("num_gold", [920, 960, 1020, 1010], extracted_value=30, ocr_text="30"))
    dets.append(det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"))
    return dets


def _train_shop_modal_dets(*, items=("星期日", "瓦尔特", "三月七", "前台强度Ⅰ"), power_text: str = "开拓力 45", leak_shop_bg: bool = True) -> list:
    dets = [det("slot_special_shop", [40, 110, 190, 175], ocr_text=power_text)]
    for i, title in enumerate(items):
        dets.append(shop_card([300 + i * 310, 360, 560 + i * 310, 680], name="empty", similarity=0.25, ocr_text=title))
    if leak_shop_bg:
        dets.extend(_bench_dets(6))
        dets.append(det("btn_refresh", [1520, 820, 1660, 890], ocr_text="刷新"))
        dets.append(det("btn_buy_exp", [140, 820, 280, 890], ocr_text="升级"))
        dets.append(det("num_gold", [920, 960, 1020, 1010], extracted_value=20, ocr_text="20"))
        dets.append(det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"))
    return dets


def _fresh_state_machine(field_roles=()):
    GLOBAL_MATCH_STATE.reset_for_new_match("test_instant_modal_migrated")
    ledger = build_ledger(current_gold=30, current_pop=len(field_roles), max_capacity=6)
    ledger.field_slots = [
        field_slot(slot_id=i, role_name=r, row="前排", center=(480 + i * 200, 520))
        for i, r in enumerate(field_roles)
    ]
    sm = build_currency_war_state_machine(dry_run=True, board_ledger=ledger)
    sm.reset_history()
    return sm, FakeExecutor()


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

    # ------------------------------------------------------------------
    # 以下 3 项迁移自一次性压力测试套件，仅保留唯一回归断言
    # ------------------------------------------------------------------
    def test_08_train_shop_instant_popup_over_transparent_shop_bg(self) -> None:
        """商店买卡凑齐 2 开拓银轨瞬间弹出列车商店，且半透明背景漏检 btn_refresh/btn_buy_exp/slot_bench。"""
        sm, exe = _fresh_state_machine(field_roles=("瓦尔特", "三月七"))

        # 帧 1：常规商店态
        sid1, _, _, _ = sm.decide(build_ctx(_regular_shop_frame_dets()), enforce_consistency=True)
        self.assertEqual(sid1, StateID.SHOP_DECISION)

        # 帧 2：列车商店瞬间弹出（背景仍漏检刷新/升级/备战席）-> 首帧滑入 L1 跳变应被拦截为 UNKNOWN
        ts_dets = _train_shop_modal_dets(items=("星期日", "瓦尔特", "三月七", "前台强度Ⅰ"), power_text="开拓力 45")
        sid2, _, _, _ = sm.decide(build_ctx(ts_dets), enforce_consistency=True)
        self.assertEqual(sid2, StateID.UNKNOWN, f"首帧滑入跳变应触发过渡保护，实际={sid2}")

        # 帧 3：连续第 2 帧一致 -> 即时弹窗快速放行，绝不被 SHOP_DECISION 抢跑
        f3 = build_ctx(ts_dets)
        sid3, node3, score3, _ = sm.decide(f3, enforce_consistency=True)
        self.assertEqual(sid3, StateID.SPECIAL_MULTI_SELECT, f"列车商店应抢占常规商店，实际={sid3}")
        self.assertGreaterEqual(score3, 0.95)
        self.assertIsNotNone(node3)

        # 执行购卡：星期日(weight=103, price=35) 应胜过 瓦尔特(weight=100, price=15)
        res = node3.step(f3, exe)
        self.assertTrue(res.success)
        self.assertEqual(res.action_type, "special_train_shop_bought")
        self.assertIn("星期日", res.message)
        self.assertGreaterEqual(len(exe.box_clicks) + len(exe.clicks), 1)

    def test_09_25_frame_transition_slide_in_fast_pass_and_3d_jitter(self) -> None:
        """25 帧真实切屏过渡：3D 晃动 ±1 抖动不误拦截，首帧滑入必拦，连续抖动绝不永久卡死 UNKNOWN。"""
        sm, _ = _fresh_state_machine(field_roles=("瓦尔特", "三月七", "黄泉", "花火"))

        # 帧 1-3：稳定 COMBAT
        base_combat = _combat_frame_dets(item_count=2)
        for i in range(3):
            sid, _, _, _ = sm.decide(build_ctx(base_combat), enforce_consistency=True)
            self.assertEqual(sid, StateID.COMBAT, f"Frame {i + 1} 应为 COMBAT")

        # 帧 4-11：3D 角色晃动导致 slot_front(4<->3) / slot_item(2<->3) ±1 抖动 -> 全部稳定放行
        for i in range(8):
            front_n = 4 if i % 2 == 0 else 3
            item_n = 2 if i % 2 == 0 else 3
            jitter_dets = _combat_frame_dets(
                front_roles=("瓦尔特", "三月七", "黄泉", "花火")[:front_n],
                item_count=item_n,
            )
            sid, _, _, _ = sm.decide(build_ctx(jitter_dets), enforce_consistency=True)
            self.assertEqual(sid, StateID.COMBAT, f"3D 晃动 ±1 抖动帧 {i + 4} 不应被误拦截，实际={sid}")

        # 帧 12：弹窗首帧滑入（L1 剧烈变化 + 首次出现 SPECIAL_MULTI_SELECT）-> 必须拦截返回 UNKNOWN
        modal_dets = [
            *_bench_dets(5),
            det("num_gold", [920, 960, 1020, 1010], extracted_value=20),
            shop_card([260, 380, 500, 680], name="empty", similarity=0.2, ocr_text="召唤"),
            shop_card([580, 380, 820, 680], name="empty", similarity=0.2, ocr_text="连击"),
            shop_card([900, 380, 1140, 680], name="empty", similarity=0.2, ocr_text="守护"),
            shop_card([1220, 380, 1460, 680], name="empty", similarity=0.2, ocr_text="反击"),
            det("btn_battle", [860, 820, 1060, 890], ocr_text="确认选择"),
            det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"),
        ]
        sid12, _, _, _ = sm.decide(build_ctx(modal_dets), enforce_consistency=True)
        self.assertEqual(sid12, StateID.UNKNOWN, f"弹窗首帧滑入必须触发动画拦截，实际={sid12}")

        # 帧 13：连续第 2 帧一致 -> 快速放行，且重置不一致计数
        sid13, _, score13, _ = sm.decide(build_ctx(modal_dets), enforce_consistency=True)
        self.assertEqual(sid13, StateID.SPECIAL_MULTI_SELECT)
        self.assertGreaterEqual(score13, 0.90)
        self.assertEqual(sm._inconsistent_streak, 0, "快速收敛放行后必须重置 _inconsistent_streak")

        # 帧 14-18：回到 COMBAT（14 帧大跳变拦截，15-18 帧放行）
        sid14, _, _, _ = sm.decide(build_ctx(base_combat), enforce_consistency=True)
        self.assertEqual(sid14, StateID.UNKNOWN)
        for f_idx in range(15, 19):
            sid_c, _, _, _ = sm.decide(build_ctx(base_combat), enforce_consistency=True)
            self.assertEqual(sid_c, StateID.COMBAT, f"Frame {f_idx} 切回 COMBAT 失败，实际={sid_c}")

        # 帧 19-25：连续 7 帧剧烈粒子噪声（slot_bench 在 4/8 间跳变）-> 不得永久卡死 UNKNOWN
        passed_count = 0
        for i in range(7):
            noisy_dets = _combat_frame_dets(bench_count=(4 if i % 2 == 0 else 8))
            sid_n, _, _, _ = sm.decide(build_ctx(noisy_dets), enforce_consistency=True)
            if sid_n == StateID.COMBAT:
                passed_count += 1
        self.assertGreaterEqual(passed_count, 5, f"连续同状态抖动不应永久卡死在 UNKNOWN，放行帧数={passed_count}")

    def test_10_dreamweave_unavailable_toast_anti_loop_graceful_exit(self) -> None:
        """梦境交织「当前情况下不可调整 / 前置流程未完成」提示时必须安全退出，禁止盲点最左卡死循环。"""
        sm, exe = _fresh_state_machine(field_roles=("黑天鹅", "黄泉"))
        node = sm.get_state(StateID.SPECIAL_MULTI_SELECT)
        self.assertIsInstance(node, SpecialMultiSelectStateNode)

        # Case A：提示文案叠加在卡片 OCR 中，所有卡片都不可用
        dets_a = [
            *_bench_dets(5),
            det("num_gold", [920, 960, 1020, 1010], extracted_value=15),
            shop_card([380, 380, 660, 680], name="empty", similarity=0.3, ocr_text="黑天鹅 当前情况下不可调整"),
            shop_card([780, 380, 1060, 680], name="empty", similarity=0.3, ocr_text="黄泉 前置流程未完成，请稍后再试"),
            det("btn_battle", [860, 820, 1060, 890], ocr_text="确认选择"),
            det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"),
        ]
        ctx_a = build_ctx(dets_a, extra_info={"_special_header_ocr": "梦境交织：选择两位角色进行共舞"})
        res_a = node.step(ctx_a, exe)
        self.assertTrue(res_a.success)
        self.assertEqual(
            res_a.action_type,
            "special_dreamweave_unavailable_exit",
            f"梦境交织全卡命中不可调时应安全退出，实际 action_type={res_a.action_type}, msg={res_a.message}",
        )

        # Case B：提示文案出现在全屏 Toast (all_ocr_text) 中
        dets_b = [
            *_bench_dets(5),
            det("num_gold", [920, 960, 1020, 1010], extracted_value=15),
            shop_card([380, 380, 660, 680], name="empty", similarity=0.3, ocr_text="黑天鹅"),
            shop_card([780, 380, 1060, 680], name="empty", similarity=0.3, ocr_text="黄泉"),
            det("btn_battle", [860, 820, 1060, 890], ocr_text="确认选择"),
            det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"),
        ]
        ctx_b = build_ctx(
            dets_b,
            extra_info={"_special_header_ocr": "梦境交织"},
            all_ocr_text="当前情况下不可调整 前置流程未完成 请稍后再试",
        )
        res_b = node.step(ctx_b, exe)
        self.assertTrue(res_b.success)
        self.assertEqual(
            res_b.action_type,
            "special_dreamweave_unavailable_exit",
            f"梦境交织全屏 Toast 提示不可调时应安全退出，实际 action_type={res_b.action_type}, msg={res_b.message}",
        )


if __name__ == "__main__":
    unittest.main()
