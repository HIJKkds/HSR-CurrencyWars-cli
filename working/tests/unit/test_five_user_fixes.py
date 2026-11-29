# -*- coding: utf-8 -*-
"""
tests/unit/test_five_user_fixes.py - 五项核心体验与策略修复回归测试套件

覆盖：
1. 特征匹配精度优化（核心裁剪 + 2x2 空间 HSV + Lab 结构 ZNCC + 商店底部名牌 OCR 联合校验）
2. 悬浮面板数据链路（奇遇伙伴 + 三位面 Boss OCR 模糊查表 -> GLOBAL_MATCH_STATE -> EngineService MatchState）
3. 列车商店状态步骤仅当开启「开拓银轨」羁绊时才检查（Scorer + TrainShopHandler 双门控）
4. 开局先检查场上已有角色，角色够 3 个一般不在商店里花钱（CombatBidRules + ShopRules）
5. 人口检查强化与最高优先上满人口（parse_population_text 斜杠误识容错 + 无空框合成落点 + 优先于低分卖卡/开店/出战）
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from api.engine_service import EngineService
from api.event_bus import EventBus
from api.game_detector import GameProcessDetector
from api.season_service import SeasonDataService
from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher
from core.perception._recognizer.slot_ocr_pipeline import parse_population_text
from core.season.repository import get_data_repository
from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.nodes.boss_preview_node import _resolve_boss_name
from core.state_machine.nodes.modals.train_shop import is_train_shop_bond_active
from core.state_machine.scorer import MultiModalScorer
from deep_metric.metric_engine import DeepMetricEngine, crop_core_region


class TestFiveUserFixes(unittest.TestCase):
    def setUp(self) -> None:
        GLOBAL_MATCH_STATE.reset_for_new_match("test_five_fixes_setup")

    def tearDown(self) -> None:
        GLOBAL_MATCH_STATE.reset_for_new_match("test_five_fixes_teardown")

    # ------------------------------------------------------------------
    # 1. 特征匹配精度增强（核心裁剪 / 空间色彩 / Lab 结构 / 商店名牌 OCR 校验）
    # ------------------------------------------------------------------
    def test_01_metric_core_descriptors_and_shop_ocr_verification(self) -> None:
        img_a = np.zeros((100, 100, 3), dtype=np.uint8)
        img_a[20:80, 20:50] = (20, 40, 230)   # 左红
        img_a[20:80, 50:80] = (230, 40, 20)   # 右蓝
        img_b = np.zeros((100, 100, 3), dtype=np.uint8)
        img_b[20:80, 20:50] = (230, 40, 20)   # 左蓝
        img_b[20:80, 50:80] = (20, 40, 230)   # 右红

        # 全局直方图无法区分左右镜像色彩布局，2x2 空间直方图 + 核心结构 ZNCC 必须明显拉开差距
        sp_a = DeepMetricEngine.extract_spatial_color_histogram(img_a, category="items")
        sp_b = DeepMetricEngine.extract_spatial_color_histogram(img_b, category="items")
        self.assertEqual(sp_a.shape, (288,))
        self.assertLess(float(np.dot(sp_a, sp_b)), 0.30)

        st_a = DeepMetricEngine.extract_core_structure_vector(img_a, category="items")
        st_b = DeepMetricEngine.extract_core_structure_vector(img_b, category="items")
        self.assertEqual(st_a.shape, (1728,))
        self.assertLess(float(np.dot(st_a, st_b)), 0.35)
        self.assertAlmostEqual(float(np.dot(st_a, st_a)), 1.0, places=4)

        core = crop_core_region(img_a, "items")
        self.assertEqual(core.shape[:2], (60, 60))

        # 商店卡牌底部名牌 OCR 纠偏（当视觉 Top-1 误判但 Top-3 / OCR 清晰命中真实角色时）
        fake_owner = SimpleNamespace(
            metric_engine=SimpleNamespace(
                gallery=SimpleNamespace(categories=("characters", "characters_low", "items")),
                query_batch=lambda *a, **kw: [[
                    {"name": "jl", "canonical_name": "jl", "similarity": 0.79, "category": "characters", "template_path": "a.png", "margin": 0.02},
                    {"name": "ly", "canonical_name": "ly", "similarity": 0.77, "category": "characters", "template_path": "b.png", "margin": 0.0},
                ]],
            ),
            ocr_engine=object(),
            _get_cache_lock=lambda: __import__("threading").RLock(),
        )
        fake_season = SimpleNamespace(
            characters={"镜流": {}, "流萤": {}},
            resolve_character_name=lambda n: {"jl": "镜流", "ly": "流萤", "流萤": "流萤"}.get(n, n),
            resolve_equipment_name=lambda n: n,
        )
        frame = np.full((300, 300, 3), 120, dtype=np.uint8)
        dets = [{"class_name": "slot_shop", "box": [20, 20, 180, 260], "center": (100, 140)}]
        with mock.patch(
            "core.perception._recognizer.slot_ocr_pipeline.SlotOcrPipeline.ocr_roi_cached",
            return_value=("流萤 2", 0.92),
        ):
            applied, _ = SlotMetricMatcher.run_metric_stage(fake_owner, frame, dets, run_metric=True, season_mgr=fake_season)
        self.assertTrue(applied)
        self.assertEqual(dets[0]["name"], "流萤")
        self.assertGreaterEqual(dets[0]["similarity"], 0.90)
        self.assertTrue(dets[0].get("ocr_verified"))

    # ------------------------------------------------------------------
    # 2. 悬浮面板：奇遇伙伴 + 三位面 Boss OCR 查表与 API 暴露
    # ------------------------------------------------------------------
    def test_02_hud_partner_and_three_plane_bosses_lookup_and_sync(self) -> None:
        boss_db = get_data_repository().get_json("bwiki_bosses.json", default={})
        competitors = boss_db.get("competitors", [])

        # 精确 + 模糊查表容错
        self.assertEqual(_resolve_boss_name("一位面 可可莉亚 凛冬", competitors), "可可利亚")
        self.assertEqual(_resolve_boss_name("二位面 史瓦梦", competitors), "史瓦罗")
        self.assertEqual(_resolve_boss_name("三位面 丰饶玄麾", competitors), "丰饶玄鹿")

        # 帧级感知同步写入 GLOBAL_MATCH_STATE，并被 EngineService.get_match_state() 暴露给 HUD
        ctx = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "slot_partner", "box": [40, 180, 260, 260], "ocr_text": "三月兔"},
                {"class_name": "slot_shop", "box": [260, 140, 594, 923], "center": (427, 531), "ocr_text": "可可莉亚"},
                {"class_name": "slot_shop", "box": [780, 140, 1114, 923], "center": (947, 531), "ocr_text": "史瓦罗"},
                {"class_name": "slot_shop", "box": [1300, 140, 1634, 923], "center": (1467, 531), "ocr_text": "丰饶玄鹿"},
                {"class_name": "num_stage", "box": [860, 20, 960, 60], "ocr_text": "2-3"},
            ],
        )
        GLOBAL_MATCH_STATE.update_from_perception(ctx)
        self.assertIsNotNone(GLOBAL_MATCH_STATE.partner)
        self.assertEqual(GLOBAL_MATCH_STATE.partner.name, "三月兔")
        self.assertEqual(GLOBAL_MATCH_STATE.match_bosses, ("可可利亚", "史瓦罗", "丰饶玄鹿"))
        self.assertEqual(GLOBAL_MATCH_STATE.current_boss, "史瓦罗")

        bus = EventBus()
        svc = EngineService(
            event_bus=bus,
            game_detector=GameProcessDetector(bus),
            season_service=SeasonDataService(),
        )
        with svc._lock:
            payload = svc._sync_match_state_locked()
        self.assertEqual(payload["partner_name"], "三月兔")
        self.assertEqual(payload["match_bosses"], ["可可利亚", "史瓦罗", "丰饶玄鹿"])
        self.assertEqual(payload["current_boss"], "史瓦罗")

    # ------------------------------------------------------------------
    # 3. 列车商店状态步骤仅当开启「开拓银轨」羁绊时才检查
    # ------------------------------------------------------------------
    def test_03_train_shop_gated_by_active_bond(self) -> None:
        # 仅有 slot_special_shop + 1张 slot_shop（无整备背景且无双确认键）
        ctx_sp = PerceptionContext(
            detections=[
                {"class_name": "slot_special_shop", "box": [1200, 200, 1350, 260], "ocr_text": "开拓力 40"},
                {"class_name": "slot_shop", "box": [300, 300, 500, 550], "center": (400, 425), "ocr_text": "瓦尔特"},
            ]
        )
        self.assertFalse(is_train_shop_bond_active(ctx=ctx_sp))
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, ctx_sp)), 0.0)

        # 激活「开拓银轨」羁绊后 -> 允许进入 SPECIAL_MULTI_SELECT 检查列车商店
        GLOBAL_MATCH_STATE.sync_active_synergies({"开拓银轨": 2})
        ctx_sp2 = PerceptionContext(detections=list(ctx_sp.detections))
        self.assertTrue(is_train_shop_bond_active(ctx=ctx_sp2))
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, ctx_sp2)), 0.95)

    # ------------------------------------------------------------------
    # 4. 开局先检查场上已有角色，角色够 3 个一般不在商店里花钱
    # ------------------------------------------------------------------
    def test_04_opening_with_three_field_roles_skips_shop_spending(self) -> None:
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
        bid = pe.evaluate_combat_action_bidding(ledger, combat_ctx)
        self.assertEqual(bid.get("action_type"), "combat_started")

        # 商店态：即使商店里刷出高分主羁绊付费卡，开局场上已有 3 人也不花钱购买，直接收起商店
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

    # ------------------------------------------------------------------
    # 5. 人口检查强化与最高优先上满人口
    # ------------------------------------------------------------------
    def test_05_population_parsing_and_strict_fill_priority(self) -> None:
        # 5a) OCR 斜杠误识容错
        self.assertEqual(parse_population_text("3|4"), (3, 4))
        self.assertEqual(parse_population_text("2l4"), (2, 4))
        self.assertEqual(parse_population_text("214"), (2, 4))
        self.assertEqual(parse_population_text("O/3"), (0, 3))
        self.assertEqual(parse_population_text("10/10"), (10, 10))
        self.assertEqual(parse_population_text("10|10"), (10, 10))

        # 5b) 即使 YOLO 漏检空 slot_front 框，只要 current_pop < max_capacity 且备战席有可上阵角色，
        # 也必须优先合成安全落点上满人口，绝不先卖场上角色或直接点击出战
        pe = CurrencyWarPolicyEngine()
        ledger = BoardLedger(policy_engine=pe)
        ledger.current_gold = 10
        ledger.current_pop = 2
        ledger.max_capacity = 4
        ledger.round_shop_opened = True
        ledger.update_field_slot(0, role_name="三月七", is_occupied=True, center=(400, 440), row="前排")
        ledger.update_field_slot(1, role_name="瓦尔特", is_occupied=True, center=(600, 440), row="前排")
        # 注意：field_slots 中没有任何空位槽！但 current_pop(2) < max_capacity(4)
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

        # 5c) 商店缺 2 人口时，即使 3.1 已买 1 张主羁绊卡，3.3 仍须补买第 2 张非重名卡以填满人口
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


if __name__ == "__main__":
    unittest.main()
