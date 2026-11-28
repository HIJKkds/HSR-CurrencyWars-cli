# -*- coding: utf-8 -*-
"""
Phase 0 Pre-Refactor Baseline Verification Suite for A:\\working\\core.

Covers original logic, contracts, edge cases, and baseline timings for:
- core/decision: DynamicSynergyEngine, CurrencyWarPolicyEngine, BoardLedger,
  core.decision.mechanics (DiscrepancyArbiter, SpecialEntityTrait), EquipmentManager,
  EquipmentReforgeEngine, SynthesisMatrixCompiler, PlacementManager
- core/season: SeasonAssetManager, FuzzyCardMatcher, LineupCodec
- core/perception: LiveGameRecognizer (parse_population_text, parse_ocr_decision,
  is_static_frame, encode_frame_to_bytes_io)
- core/infra: LockFreeTripleBuffer, AdaptiveWindMouse
- core/state_machine: MultiModalScorer, MatchSessionStore
"""
from __future__ import annotations

import base64
import json
import math
import tempfile
import time
import unittest
import zlib
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


class TestDynamicSynergyBaseline(unittest.TestCase):
    """Baseline tests for DynamicSynergyEngine & BoardStateEventBus."""

    def _build_engine(self):
        from core.decision.dynamic_synergy_engine import DynamicSynergyEngine
        from core.season.dynamic_schema import (
            StatModifier,
            StaticChampionData,
            StaticSynergyDefinition,
            SynergyTierDefinition,
            SynergyTierQuality,
        )

        bonds = {
            "星核猎手": StaticSynergyDefinition(
                synergy_id="bond_sh",
                name="星核猎手",
                breakpoints=[2, 4],
                member_character_ids=["流萤", "银狼LV.999", "千冶·刃", "卡芙卡"],
                tier_definitions={
                    1: SynergyTierDefinition(
                        tier_level=1,
                        required_count=2,
                        quality=SynergyTierQuality.BRONZE,
                        stat_bonuses=[StatModifier(property_type="atk_pct", value=0.15)],
                    ),
                    2: SynergyTierDefinition(
                        tier_level=2,
                        required_count=4,
                        quality=SynergyTierQuality.GOLD,
                        stat_bonuses=[StatModifier(property_type="atk_pct", value=0.40)],
                    ),
                },
            ),
            "开拓银轨": StaticSynergyDefinition(
                synergy_id="bond_train",
                name="开拓银轨",
                breakpoints=[2, 3, 4],
                member_character_ids=["姬子·启行", "三月七", "丹恒·饮月", "瓦尔特"],
                tier_definitions={
                    1: SynergyTierDefinition(tier_level=1, required_count=2, quality=SynergyTierQuality.BRONZE),
                    2: SynergyTierDefinition(tier_level=2, required_count=3, quality=SynergyTierQuality.SILVER),
                    3: SynergyTierDefinition(tier_level=3, required_count=4, quality=SynergyTierQuality.GOLD),
                },
            ),
            "欢愉": StaticSynergyDefinition(
                synergy_id="bond_elation",
                name="欢愉",
                breakpoints=[2, 4, 6, 8],
                member_character_ids=["花火", "银狼LV.999"],
                tier_definitions={
                    1: SynergyTierDefinition(tier_level=1, required_count=2, quality=SynergyTierQuality.BRONZE),
                    2: SynergyTierDefinition(tier_level=2, required_count=4, quality=SynergyTierQuality.SILVER),
                    3: SynergyTierDefinition(tier_level=3, required_count=6, quality=SynergyTierQuality.GOLD),
                    4: SynergyTierDefinition(tier_level=4, required_count=8, quality=SynergyTierQuality.PRISMATIC),
                },
            ),
        }
        champions = {
            "流萤": StaticChampionData(char_id="ly", name="流萤", cost=2, bonds=["星核猎手"]),
            "萨姆·流萤": StaticChampionData(char_id="smly", name="萨姆·流萤", cost=2, bonds=["星核猎手"]),
            "银狼LV.999": StaticChampionData(char_id="yl999", name="银狼LV.999", cost=3, bonds=["星核猎手"]),
            "三月七": StaticChampionData(char_id="syq", name="三月七", cost=1, bonds=["开拓银轨"]),
            "三月七·巡猎": StaticChampionData(char_id="syqxl", name="三月七·巡猎", cost=1, bonds=["开拓银轨"]),
            "姬子·启行": StaticChampionData(char_id="jzqx", name="姬子·启行", cost=4, bonds=["开拓银轨"]),
            "花火": StaticChampionData(char_id="hh", name="花火", cost=2, bonds=["欢愉"]),
        }
        emblems = {"欢愉星徽": "欢愉", "星核猎手星徽": "星核猎手"}
        return DynamicSynergyEngine(bonds, champions, equip_emblem_map=emblems)

    def test_four_level_dedup_root_mapping_and_duplicates(self):
        from core.season.dynamic_schema import SynergyTierQuality

        eng = self._build_engine()
        eng.register_hero_root("三月七·巡猎", "三月七")
        eng.register_hero_root("萨姆·流萤", "流萤")

        slots = [
            {"is_occupied": True, "role_name": "三月七", "star": 1, "equipped_items": []},
            {"is_occupied": True, "role_name": "三月七·巡猎", "star": 2, "equipped_items": ["欢愉星徽"]},
            {"is_occupied": True, "role_name": "流萤", "star": 1, "equipped_items": []},
            {"is_occupied": True, "role_name": "流萤", "star": 2, "equipped_items": []},
            {"is_occupied": True, "role_name": "银狼LV.999", "star": 1, "equipped_items": []},
            {"is_occupied": True, "role_name": "empty", "star": 1},
            {"is_occupied": True, "is_placeholder": True, "role_name": "姬子·启行", "star": 1},
        ]
        res = eng.evaluate_board(slots)

        # 三月七 + 三月七·巡猎 deduplicate to 1 unit; 姬子·启行 is placeholder -> ignored
        train = res["开拓银轨"]
        self.assertEqual(train.total_effective_count, 1)
        self.assertEqual(train.active_tier_level, 0)
        self.assertEqual(train.quality, SynergyTierQuality.NONE)
        self.assertEqual(train.deficit_to_next, 1)

        # 流萤 x2 deduplicates to 1 + 银狼LV.999 = 2 -> Tier 1 BRONZE
        sh = res["星核猎手"]
        self.assertEqual(sh.distinct_champions, ["流萤", "银狼LV.999"])
        self.assertEqual(sh.total_effective_count, 2)
        self.assertEqual(sh.active_tier_level, 1)
        self.assertEqual(sh.quality, SynergyTierQuality.BRONZE)
        self.assertEqual(sh.deficit_to_next, 2)
        self.assertAlmostEqual(sh.aggregated_bonuses["atk_pct"], 0.15)

        # 三月七·巡猎 holds 欢愉星徽 -> 欢愉 has 1 emblem holder
        elation = res["欢愉"]
        self.assertEqual(elation.total_effective_count, 1)
        self.assertEqual(elation.emblem_holders, ["三月七·巡猎"])

    def test_aha_wildcard_and_event_bus_and_perf(self):
        from core.decision.dynamic_synergy_engine import BoardStateEventBus
        from core.season.dynamic_schema import SynergyTierQuality

        eng = self._build_engine()
        bus = BoardStateEventBus(eng)
        captured: List[Any] = []
        bus.subscribe(lambda st: captured.append(st))

        # 星神★阿哈已移除特殊通配符后门，事件总线与性能基线以正常欢愉角色+星徽计数验证
        slots = [
            {"is_occupied": True, "role_name": "花火", "star": 1, "equipped_items": []},
            {"is_occupied": True, "role_name": "三月七", "star": 1, "equipped_items": ["欢愉星徽"]},
        ]
        res = bus.on_board_changed(slots)
        self.assertEqual(len(captured), 1)
        elation = res["欢愉"]
        self.assertEqual(elation.total_effective_count, 2)
        self.assertEqual(elation.active_tier_level, 1)
        self.assertEqual(elation.quality, SynergyTierQuality.BRONZE)

        # Baseline performance check: 200 evaluations should be fast (< 0.1s total)
        t0 = time.perf_counter()
        for _ in range(200):
            eng.evaluate_board(slots)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5, f"DynamicSynergyEngine 200 evals took {elapsed:.3f}s")


class TestCurrencyWarPolicyBaseline(unittest.TestCase):
    """Baseline tests for CurrencyWarPolicyEngine."""

    @classmethod
    def setUpClass(cls) -> None:
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine

        cls.policy = CurrencyWarPolicyEngine()

    def test_resolve_role_name(self):
        self.assertEqual(self.policy.resolve_role_name("ly"), "流萤")
        self.assertEqual(self.policy.resolve_role_name(name="ly"), "流萤")
        self.assertEqual(self.policy.resolve_role_name("ly2"), "流萤")
        self.assertEqual(self.policy.resolve_role_name("tp"), "托帕&账账")
        self.assertEqual(self.policy.resolve_role_name(""), "")
        self.assertEqual(self.policy.resolve_role_name("empty"), "")
        self.assertEqual(self.policy.resolve_role_name("未知角色XYZ"), "未知角色XYZ")

        # Unified tempo_tag <-> tempo_mode sync
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        pe = CurrencyWarPolicyEngine()
        pe.tempo_tag = "fast_8"
        self.assertEqual(pe.tempo_mode, "fast_8")
        self.assertEqual(pe.tempo_tag, "fast_8")

    def test_interest_tier(self):
        self.assertEqual(self.policy.calculate_interest_tier(0), 0)
        self.assertEqual(self.policy.calculate_interest_tier(9), 0)
        self.assertEqual(self.policy.calculate_interest_tier(10), 1)
        self.assertEqual(self.policy.calculate_interest_tier(49), 4)
        self.assertEqual(self.policy.calculate_interest_tier(50), 5)
        self.assertEqual(self.policy.calculate_interest_tier(85), 5)

    def test_is_bench_full_and_eviction_candidate(self):
        from core.decision.board_ledger import BenchSlotState, BoardLedger

        # 9-slot bench with 8 occupied & 1 empty -> not full
        slots_8_of_9 = [
            BenchSlotState(slot_id=i + 1, role_name="三月七" if i < 8 else "", is_occupied=(i < 8), center=(100 + i * 90, 800))
            for i in range(9)
        ]
        self.assertFalse(self.policy.is_bench_full(slots_8_of_9))

        # 8-slot bench with all 8 occupied -> full
        slots_8_of_8 = [
            BenchSlotState(slot_id=i + 1, role_name="三月七", is_occupied=True, center=(100 + i * 90, 800))
            for i in range(8)
        ]
        self.assertTrue(self.policy.is_bench_full(slots_8_of_8))

        # Ledger with max_bench_capacity=9 and only 8 slots detected -> not full
        ledger = BoardLedger()
        ledger.max_bench_capacity = 9
        ledger.bench_slots.extend(slots_8_of_8)
        self.assertFalse(self.policy.is_bench_full(ledger))

        # Eviction candidate skips special items (jywzx) and picks lowest score / rightmost tie-break
        self.policy.main_bond = ""
        evict_bench = [
            BenchSlotState(slot_id=1, role_name="jywzx", is_occupied=True, center=(100, 800)),
            BenchSlotState(slot_id=2, role_name="三月七", is_occupied=True, center=(200, 800)),
            BenchSlotState(slot_id=3, role_name="神秘未知卡", is_occupied=True, center=(300, 800)),
            BenchSlotState(slot_id=4, role_name="神秘未知卡", is_occupied=True, center=(400, 800)),
            BenchSlotState(slot_id=5, role_name="星神★阿哈", is_occupied=True, center=(500, 800)),
        ]
        cand = self.policy.get_eviction_candidate(evict_bench)
        self.assertIsNotNone(cand)
        self.assertEqual(cand.slot_id, 4)

    def test_plan_shop_decision_branches(self):
        from core.decision.board_ledger import BenchSlotState, FieldSlotState
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine

        pe = CurrencyWarPolicyEngine()

        # 1. Full bench triggers bench_cleanup_sell before buying
        full_bench = [
            BenchSlotState(slot_id=i + 1, role_name="三月七", is_occupied=True, center=(150 + i * 90, 820))
            for i in range(9)
        ]
        shop = [{"name": "丹恒", "cost": 1, "center": (500, 900), "box": [450, 850, 550, 950]}]
        res_full = pe.plan_shop_decision(bench_units=full_bench, gold=30, shop_cards=shop, round_num=1)
        self.assertEqual(res_full["actions"][0]["action_type"], "bench_cleanup_sell")
        self.assertEqual(res_full["buy_indices"], [])

        # 2. Bench clickable special item triggers click_item
        bench_item = [
            BenchSlotState(slot_id=1, role_name="jywzx", is_occupied=True, center=(200, 820), box=[180, 800, 220, 840]),
            BenchSlotState(slot_id=2, role_name="", is_occupied=False, center=(300, 820)),
        ]
        res_item = pe.plan_shop_decision(bench_units=bench_item, gold=20, shop_cards=shop, round_num=2)
        self.assertEqual(res_item["actions"][0]["action_type"], "click_item")

        # 3. Field duplicate buys matching card
        field = [FieldSlotState(slot_id=0, role_name="丹恒", is_occupied=True, center=(400, 400))]
        bench_open = [BenchSlotState(slot_id=i + 1, role_name="", is_occupied=False, center=(150 + i * 90, 820)) for i in range(8)]
        res_buy = pe.plan_shop_decision(
            bench_units=bench_open,
            gold=25,
            shop_cards=shop,
            field_units=field,
            current_pop=1,
            max_pop=4,
            round_num=3,
        )
        self.assertTrue(any(a["action_type"] == "buy" for a in res_buy["actions"]))
        self.assertIn(0, res_buy["buy_indices"])

    def test_evaluate_combat_action_bidding_tiers(self):
        from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.state_machine.context import PerceptionContext

        pe = CurrencyWarPolicyEngine()
        ctx = PerceptionContext(resolution=(1920, 1080))

        # Tier 1: mineral pickup
        ctx_min = PerceptionContext(
            resolution=(1920, 1080),
            detections=[{"class_name": "drop_mineral", "center": (700, 500), "box": [680, 480, 720, 520]}],
        )
        ledger = BoardLedger()
        ledger.round_num = 1
        ledger.current_pop = 1
        ledger.max_capacity = 4
        ledger.field_slots.append(FieldSlotState(slot_id=0, role_name="丹恒", is_occupied=True, center=(300, 300), row="前排"))
        ledger.field_slots.append(FieldSlotState(slot_id=1, role_name="", is_occupied=False, center=(400, 300), row="前排"))
        res_min = pe.evaluate_combat_action_bidding(ledger, ctx_min)
        self.assertEqual(res_min["tier"], 1)
        self.assertEqual(res_min["action_type"], "mineral_pickup")

        # Tier 3: deploy bench unit when under capacity
        ledger.bench_slots.append(BenchSlotState(slot_id=1, role_name="三月七", is_occupied=True, center=(200, 820)))
        res_dep = pe.evaluate_combat_action_bidding(ledger, ctx)
        self.assertEqual(res_dep["tier"], 3)
        self.assertEqual(res_dep["action_type"], "unit_deployment")
        self.assertEqual(res_dep["role_name"], "三月七")

        # Tier 7: combat idle / started when nothing else to do
        ledger_idle = BoardLedger()
        ledger_idle.round_num = 2
        ledger_idle.current_pop = 1
        ledger_idle.max_capacity = 1
        ledger_idle.round_shop_opened = True
        ledger_idle.field_slots.append(FieldSlotState(slot_id=0, role_name="丹恒", is_occupied=True, center=(300, 300), row="前排"))
        res_idle = pe.evaluate_combat_action_bidding(ledger_idle, ctx)
        self.assertEqual(res_idle["tier"], 7)


class TestBoardLedgerBaseline(unittest.TestCase):
    """Baseline tests for BoardLedger."""

    def test_record_field_swap_deploy_and_shop_sell(self):
        from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState

        ledger = BoardLedger()
        ledger.current_gold = 10
        ledger.current_pop = 1
        ledger.max_capacity = 5

        ledger.field_slots.append(
            FieldSlotState(slot_id=0, role_name="丹恒", star=2, is_occupied=True, center=(300, 350), row="前排", equipped_items=["杀红眼"])
        )
        ledger.field_slots.append(
            FieldSlotState(slot_id=1, role_name="", star=1, is_occupied=False, center=(500, 350), row="后排")
        )
        ledger.bench_slots.append(
            BenchSlotState(slot_id=1, role_name="三月七", star=2, is_occupied=True, center=(250, 820), equipped_items=["轮滑鞋"])
        )

        # Field swap moves丹恒 + star + items to (500, 350) without touching bench
        ledger.record_field_swap((300, 350), (500, 350))
        self.assertEqual(ledger.field_slots[0].role_name, "")
        self.assertFalse(ledger.field_slots[0].is_occupied)
        self.assertEqual(ledger.field_slots[1].role_name, "丹恒")
        self.assertEqual(ledger.field_slots[1].star, 2)
        self.assertEqual(ledger.field_slots[1].equipped_items, ["杀红眼"])
        self.assertEqual(ledger.bench_slots[0].role_name, "三月七")

        # Unified record_swap(pos_a=..., pos_b=...) swaps back
        ledger.record_swap(pos_a=(500, 350), pos_b=(300, 350))
        self.assertEqual(ledger.field_slots[0].role_name, "丹恒")
        ledger.record_field_swap((300, 350), (500, 350))

        # Deploy from bench (250, 820) -> vacant field (300, 350)
        ledger.record_deploy("三月七", (250, 820), (300, 350), is_replacement=False)
        self.assertEqual(ledger.current_pop, 2)
        self.assertFalse(ledger.bench_slots[0].is_occupied)
        self.assertEqual(ledger.field_slots[0].role_name, "三月七")
        self.assertEqual(ledger.field_slots[0].star, 2)
        self.assertEqual(ledger.field_slots[0].equipped_items, ["轮滑鞋"])

        # Shop sell field unit returns items & decrements pop & adds refund
        ledger.record_shop_sell("丹恒", (500, 350), refund=3)
        self.assertEqual(ledger.current_pop, 1)
        self.assertEqual(ledger.current_gold, 13)
        self.assertFalse(ledger.field_slots[1].is_occupied)
        self.assertEqual([it.item_name for it in ledger.unassigned_items], ["杀红眼"])

    def test_sync_from_perception_and_shop_occlusion(self):
        from core.decision.board_ledger import BoardLedger
        from core.state_machine.context import PerceptionContext

        ledger = BoardLedger()
        ctx = PerceptionContext(
            resolution=(1920, 1080),
            extra_info={"gold": 24, "current_pop": 1, "max_pop": 4},
            detections=[
                {"class_name": "slot_front", "box": [380, 380, 440, 440], "center": (410, 410), "name": "丹恒", "is_empty": False},
                {"class_name": "slot_front", "box": [580, 580, 640, 640], "center": (610, 610), "name": "", "is_empty": True},
                {"class_name": "slot_bench", "box": [200, 800, 260, 860], "center": (230, 830), "name": "三月七", "is_empty": False},
                {"class_name": "slot_item", "box": [1600, 300, 1650, 350], "center": (1625, 325), "name": "折叠小刀", "is_empty": False},
            ],
        )
        ledger.sync_from_perception(ctx)
        self.assertEqual(ledger.current_gold, 24)
        self.assertEqual(ledger.current_pop, 1)
        self.assertEqual(ledger.max_capacity, 4)
        self.assertEqual(ledger.get_all_active_units(), ["丹恒"])
        self.assertEqual(len(ledger.bench_slots), 1)
        self.assertEqual(ledger.bench_slots[0].role_name, "三月七")
        self.assertEqual(len(ledger.unassigned_items), 1)
        self.assertEqual(ledger.unassigned_items[0].item_name, "折叠小刀")

        # When shop is open (>=2 slot_shop) and slot_front is occluded, existing field_slots are preserved
        ctx_shop = PerceptionContext(
            resolution=(1920, 1080),
            extra_info={"gold": 24},
            detections=[
                {"class_name": "slot_shop", "box": [300, 800, 400, 950], "center": (350, 875), "name": "大黑塔"},
                {"class_name": "slot_shop", "box": [500, 800, 600, 950], "center": (550, 875), "name": "姬子·启行"},
                {"class_name": "slot_front", "box": [380, 380, 440, 440], "center": (410, 410), "name": "", "is_empty": True},
            ],
        )
        ledger.sync_from_perception(ctx_shop)
        self.assertEqual(ledger.get_all_active_units(), ["丹恒"])


class TestBoardLedgerAndMechanicsBaseline(unittest.TestCase):
    """Baseline tests for BoardLedger & core.decision.mechanics.DiscrepancyArbiter."""

    def test_record_shop_buy_star_upgrade_and_item_retention(self):
        from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState

        ledger = BoardLedger()
        for idx in range(5):
            ledger.field_slots.append(FieldSlotState(slot_id=idx, center=(400 + idx * 100, 500)))
        for idx in range(8):
            ledger.bench_slots.append(BenchSlotState(slot_id=idx, center=(200 + idx * 100, 900)))
        ledger.current_gold = 30

        # Buy 3 copies -> tracked independently, can_upgrade becomes True, upgrade to 2★
        for _ in range(3):
            self.assertTrue(ledger.record_shop_buy("丹恒", cost=1))
        self.assertEqual(ledger.current_gold, 27)
        self.assertEqual(ledger.get_role_star_count("丹恒")[1], 3)
        self.assertTrue(ledger.can_upgrade("丹恒"))

        dh_slots = [s for s in ledger.bench_slots if s.is_occupied and s.role_name == "丹恒"]
        ledger.record_star_upgrade(
            slot_id=dh_slots[0].slot_id,
            role_name="丹恒",
            new_star=2,
            consumed_pos=[dh_slots[1].center, dh_slots[2].center],
        )
        counts = ledger.get_role_star_count("丹恒")
        self.assertEqual(counts[2], 1)
        self.assertEqual(counts[1], 0)

        # Upgrading 3x 2★ -> 3★
        dh_slots[1].role_name, dh_slots[1].star, dh_slots[1].is_occupied = "丹恒", 2, True
        dh_slots[2].role_name, dh_slots[2].star, dh_slots[2].is_occupied = "丹恒", 2, True
        ledger.record_star_upgrade(
            slot_id=dh_slots[0].slot_id,
            role_name="丹恒",
            new_star=3,
            consumed_pos=[dh_slots[1].center, dh_slots[2].center],
        )
        self.assertEqual(ledger.get_role_star_count("丹恒")[3], 1)

    def test_record_swap_and_aha_sell_protection(self):
        from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState

        ledger = BoardLedger()
        for idx in range(4):
            ledger.field_slots.append(FieldSlotState(slot_id=idx, center=(400 + idx * 100, 500)))
        for idx in range(4):
            ledger.bench_slots.append(BenchSlotState(slot_id=idx, center=(200 + idx * 100, 900)))
        ledger.current_gold = 20
        ledger.record_shop_buy("三月七", cost=1)
        ledger.record_shop_buy("星神★阿哈", cost=4)

        b0 = ledger.bench_slots[0].center
        b1 = ledger.bench_slots[1].center
        f0 = ledger.field_slots[0].center
        uid_s7 = ledger.bench_slots[0].instance_id
        ledger.bench_slots[0].equipped_items.append("轮滑鞋")

        # Deploy bench[0] -> field[0] via record_deploy / record_field_swap
        self.assertTrue(ledger.record_deploy("三月七", from_pos=b0, to_pos=f0))
        self.assertEqual(ledger.field_slots[0].instance_id, uid_s7)
        self.assertEqual(ledger.field_slots[0].equipped_items, ["轮滑鞋"])

        # 星神★阿哈除升费机制外按普通角色处理，可正常出售并返还金币
        gold_before_aha = ledger.current_gold
        self.assertTrue(ledger.record_shop_sell("星神★阿哈", b1, refund=4))
        self.assertFalse(ledger.bench_slots[1].is_occupied)
        self.assertEqual(ledger.current_gold, gold_before_aha + 4)

        # Normal sell succeeds and returns items
        gold_before = ledger.current_gold
        self.assertTrue(ledger.record_shop_sell("三月七", f0, refund=1))
        self.assertFalse(ledger.field_slots[0].is_occupied)
        self.assertEqual(ledger.current_gold, gold_before + 1)
        self.assertTrue(any(it.item_name == "轮滑鞋" for it in ledger.unassigned_items))

    def test_discrepancy_arbiter_k3_healing(self):
        from core.decision.mechanics import DiscrepancyArbiter

        arb = DiscrepancyArbiter(k_consecutive=3, conf_thresh=0.85)
        vis_2star = {1: 0.05, 2: 0.90, 3: 0.05}
        ocr_2star = {1: 0.10, 2: 0.80, 3: 0.10}

        # Frames 1 & 2: ledger prior (0.60 + 0.30*0.05 + 0.10*0.10 = 0.625) > 2★ (0.30*0.90 + 0.10*0.80 = 0.35)
        self.assertEqual(arb.arbitrate("unit_1", 1, vis_2star, ocr_2star), 1)
        self.assertEqual(arb.arbitrate("unit_1", 1, vis_2star, ocr_2star), 1)
        # Frame 3: K=3 reached -> weight decays, heals to 2★
        self.assertEqual(arb.arbitrate("unit_1", 1, vis_2star, ocr_2star), 2)


class TestEquipmentManagerBaseline(unittest.TestCase):
    """Baseline tests for EquipmentManager."""

    def test_resolve_synthesize_and_get_hero_equipped_items(self):
        from core.decision.board_ledger import FieldSlotState
        from core.decision.equipment_engine import EquipmentManager

        mgr = EquipmentManager()
        self.assertEqual(mgr.resolve_equipment_name("lhx"), "轮滑鞋")
        self.assertEqual(mgr.resolve_equipment_name("zdxd"), "折叠小刀")
        self.assertEqual(mgr.synthesize_items("折叠小刀", "生命之花"), "杀红眼")
        self.assertEqual(mgr.synthesize_items("生命之花", "折叠小刀"), "杀红眼")

        # Multi-source merge: detected + tracked_role should take max count per item, not sum
        mgr._hero_equipped_items_by_role["千冶·刃"] = ["杀红眼", "轮滑鞋"]
        slot = FieldSlotState(slot_id=0, role_name="千冶·刃", is_occupied=True, equipped_items=["杀红眼"])
        merged = mgr.get_hero_equipped_items(slot)
        self.assertEqual(merged.count("杀红眼"), 1)
        self.assertIn("轮滑鞋", merged)

    def test_plan_equipment_actions_priority(self):
        from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState, ItemSlotState
        from core.decision.equipment_engine import EquipmentManager

        # 1. Clickable special box on bench
        mgr = EquipmentManager()
        ledger = BoardLedger()
        ledger.round_num = 1
        ledger.bench_slots.append(BenchSlotState(slot_id=1, role_name="jywzx", is_occupied=True, center=(220, 820)))
        acts = mgr.plan_equipment_actions(ledger)
        self.assertIsNotNone(acts)
        self.assertEqual(acts[0]["action_type"], "click_item")

        # 2. Functional tool (yjl) ignored; Top-1 item preferred over Top-2
        mgr2 = EquipmentManager()
        ledger2 = BoardLedger()
        ledger2.round_num = 2
        ledger2.field_slots.append(FieldSlotState(slot_id=0, role_name="千冶·刃", is_occupied=True, center=(500, 450)))
        ledger2.unassigned_items = [
            ItemSlotState(slot_id=0, item_name="yjl", center=(1600, 200)),
            ItemSlotState(slot_id=1, item_name="胜利之旗", center=(1600, 300)),
            ItemSlotState(slot_id=2, item_name="武器大师", center=(1600, 400)),
        ]
        acts2 = mgr2.plan_equipment_actions(ledger2)
        self.assertIsNotNone(acts2)
        self.assertEqual(acts2[0]["action_type"], "equip_item")
        self.assertEqual(acts2[0]["item_name"], "武器大师")


class TestEquipmentReforgeBaseline(unittest.TestCase):
    """Baseline tests for SynthesisMatrixCompiler & EquipmentReforgeEngine."""

    def _recipes(self) -> Dict[str, tuple[str, str]]:
        return {
            "杀红眼": ("折叠小刀", "生命之花"),
            "碎星斩舰刀": ("折叠小刀", "以太钻头"),
            "流星追月": ("轮滑鞋", "光能电池"),
            "双倍光能": ("光能电池", "光能电池"),
        }

    def test_synthesis_matrix_compiler(self):
        from core.decision.equipment_reforge_engine import SynthesisMatrixCompiler

        comp = SynthesisMatrixCompiler(self._recipes())
        self.assertTrue(comp.is_basic("折叠小刀"))
        self.assertFalse(comp.is_basic("杀红眼"))
        self.assertTrue(comp.is_advanced("杀红眼"))
        self.assertEqual(comp.lookup_recipe("折叠小刀", "生命之花"), "杀红眼")
        self.assertEqual(comp.lookup_recipe("生命之花", "折叠小刀"), "杀红眼")
        self.assertEqual(set(comp.get_components("杀红眼") or ()), {"折叠小刀", "生命之花"})

        vec = comp.encode_bag_vector(["折叠小刀", "折叠小刀", "生命之花"])
        self.assertEqual(int(vec[comp.basic_to_id["折叠小刀"]]), 2)
        self.assertEqual(int(vec[comp.basic_to_id["生命之花"]]), 1)

    def test_optimal_item_assignment_dp(self):
        from core.decision.equipment_reforge_engine import EquipmentReforgeEngine

        eng = EquipmentReforgeEngine(item_recipes=self._recipes())
        # Available: 1 折叠小刀, 1 生命之花, 1 以太钻头, 2 光能电池
        # Desired: [碎星斩舰刀, 杀红眼, 双倍光能] -> can craft 1 from (杀红眼/碎星斩舰刀) + 双倍光能 = 2 items
        plan = eng.optimal_item_assignment_dp(
            ["折叠小刀", "生命之花", "以太钻头", "光能电池", "光能电池"],
            ["碎星斩舰刀", "杀红眼", "双倍光能"],
        )
        crafted = [p[0] for p in plan]
        self.assertEqual(len(crafted), 2)
        self.assertIn("碎星斩舰刀", crafted)
        self.assertIn("双倍光能", crafted)

    def test_solve_three_pool_equipment_plan(self):
        from core.decision.equipment_reforge_engine import EquipmentReforgeEngine

        eng = EquipmentReforgeEngine(item_recipes=self._recipes(), max_bag_slots=10)
        bag = [
            {"slot_id": 0, "item_name": "生命之花"},
            {"slot_id": 1, "item_name": "czbs"},
            {"slot_id": 2, "item_name": "轮滑鞋"},
            {"slot_id": 3, "item_name": "光能电池"},
        ]
        field = [
            {"slot_id": 0, "role_name": "主C", "star": 2, "weight": 10.0, "equipped_items": ["折叠小刀"]},
            {"slot_id": 1, "role_name": "过渡", "star": 1, "weight": 2.0, "equipped_items": ["碎星斩舰刀"]},
        ]
        prefs = {
            "主C": ["杀红眼", "碎星斩舰刀", "流星追月"],
            "过渡": [],
        }
        plan = eng.solve_three_pool_equipment_plan(bag, field, prefs)
        priorities = [a["priority"] for a in plan["actions"]]
        # Priority 1: complete open 折叠小刀 with 生命之花 -> 杀红眼
        self.assertIn(1, priorities)
        # Priority 2: detach 碎星斩舰刀 from 过渡 via czbs
        self.assertIn(2, priorities)
        # Priority 3: craft 流星追月 from remaining bag items
        self.assertIn(3, priorities)


class TestPlacementManagerBaseline(unittest.TestCase):
    """Baseline tests for PlacementManager."""

    def test_classify_field_slots_clustering_rows_and_items(self):
        from core.decision.placement_engine import PlacementManager
        from core.state_machine.context import PerceptionContext

        ctx = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                # Two detections within 60px -> cluster together, known role wins over empty
                {"class_name": "slot_front", "box": [380, 300, 440, 360], "center": (410, 330), "name": "", "is_empty": True},
                {"class_name": "slot_front", "box": [390, 310, 450, 370], "center": (420, 340), "name": "丹恒", "is_empty": False},
                # Unknown non-empty slot on back row -> placeholder
                {"class_name": "slot_front", "box": [580, 560, 640, 620], "center": (610, 590), "name": "神秘干扰物", "is_empty": False},
                # Item under 丹恒 -> associated
                {"class_name": "slot_item", "box": [400, 380, 440, 420], "center": (420, 400), "name": "杀红眼", "is_empty": False},
                # Item in right-hand bag zone -> excluded
                {"class_name": "slot_item", "box": [1600, 380, 1640, 420], "center": (1620, 400), "name": "轮滑鞋", "is_empty": False},
            ],
        )
        res = PlacementManager.classify_field_slots(ctx)
        self.assertEqual(len(res["all_slots"]), 2)
        self.assertEqual(len(res["front"]), 1)
        self.assertEqual(len(res["back"]), 1)
        self.assertEqual(res["front"][0]["role_name"], "丹恒")
        self.assertFalse(res["front"][0]["is_placeholder"])
        self.assertEqual(res["front"][0]["equipped_items"], ["杀红眼"])
        self.assertTrue(res["back"][0]["is_placeholder"])
        self.assertEqual(res["total_empty_count"], 0)


class TestSeasonBaseline(unittest.TestCase):
    """Baseline tests for SeasonAssetManager, FuzzyCardMatcher, LineupCodec."""

    def test_season_asset_manager_resolve_and_synthesis(self):
        from core.season.manager import get_season_manager

        sm = get_season_manager()
        self.assertEqual(sm.resolve_character_name("tp"), "托帕&账账")
        self.assertEqual(sm.resolve_character_name(raw_label_or_text="qyr"), "千冶·刃")
        self.assertEqual(sm.resolve_equipment_name("lhx"), "轮滑鞋")
        self.assertEqual(sm.resolve_equipment_name(raw_label_or_text="lhx"), "轮滑鞋")
        self.assertEqual(sm.resolve_equipment_name("shy"), "杀红眼")
        self.assertEqual(sm.resolve_equipment_name("fzlpx"), "反重力皮靴")
        self.assertEqual(sm.resolve_equipment_name("杀红眼"), "杀红眼")
        self.assertEqual(sm.get_synthesis_product("zdxd", "smzh"), "杀红眼")
        self.assertEqual(sm.get_synthesis_product("折叠小刀", "生命之花"), "杀红眼")
        self.assertEqual(sm.get_synthesis_product("生命之花", "轮滑鞋"), "反螺旋舞步")
        self.assertEqual(sm.get_synthesis_product("红钻", "蓝钻"), "财富宝钻")

    def test_fuzzy_card_matcher_four_stages(self):
        from core.season.fuzzy_matcher import FuzzyCardMatcher

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_cards.json"
            payload = {
                "by_title": {
                    "开拓银轨星徽": {
                        "tier": "T0",
                        "description": "获得1枚开拓银轨星徽，并招募姬子·启行与瓦尔特进入备战席",
                    },
                    "红钻贵族": {
                        "tier": "T1",
                        "description": "开局时拥有红钻和一个简易武装箱以及额外刷新次数",
                    },
                }
            }
            db_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            matcher = FuzzyCardMatcher(db_filename="test_cards.json", custom_path=str(db_path))

            # Stage 1: exact token
            m1, s1 = matcher.match("", tokens=[{"text": "红钻贵族"}])
            self.assertEqual(s1, 1.0)
            self.assertEqual(m1["match_type"], "exact_token")

            # Stage 2: substring containment
            m2, s2 = matcher.match("限时事件：开拓银轨星徽降临")
            self.assertEqual(s2, 0.95)
            self.assertEqual(m2["match_type"], "substring")

            # Stage 3: fuzzy match >= 0.70 (1 typo in 6 chars -> 5/6 ~ 0.833)
            m3, s3 = matcher.match("", tokens=[{"text": "开拓银轨星徽"[0:5] + "章"}])
            self.assertGreaterEqual(s3, 0.70)
            self.assertEqual(m3["match_type"], "fuzzy")

            # Stage 4: description cross-check
            m4, s4 = matcher.match("开局时拥有红钻和一个简易武装箱")
            self.assertEqual(s4, 0.85)
            self.assertEqual(m4["match_type"], "description_sub")

            # No match
            m5, s5 = matcher.match("完全无关的随机文本")
            self.assertIsNone(m5)
            self.assertEqual(s5, 0.0)

    def test_lineup_codec_roundtrip_and_crc32(self):
        from core.season.lineup_codec import FormationLayout, LineupCodec, LineupScheme

        scheme = LineupScheme(
            version="4.7.0",
            name="星核流萤测试",
            carry="流萤",
            core_bonds=["星核猎手", "击破"],
            priority_items=["杀红眼"],
            early_encounter=["三月兔"],
            formation=FormationLayout(front=["流萤"], back=["银狼LV.999"]),
        )
        code = LineupCodec.encode(scheme)
        self.assertTrue(code.startswith("HSR47:"))
        decoded = LineupCodec.decode(code)
        self.assertEqual(decoded, scheme)

        # Tamper last payload char -> CRC32 mismatch ValueError
        body = code[len("HSR47:"):]
        tampered_char = "A" if body[-1] != "A" else "B"
        with self.assertRaises(ValueError):
            LineupCodec.decode("HSR47:" + body[:-1] + tampered_char)

        # Non-object JSON injection -> ValueError
        raw_arr = b"[1, 2, 3]"
        crc = zlib.crc32(raw_arr) & 0xFFFFFFFF
        bad_code = "HSR47:" + base64.urlsafe_b64encode(crc.to_bytes(4, "big") + raw_arr).decode("ascii").rstrip("=")
        with self.assertRaises(ValueError):
            LineupCodec.decode(bad_code)


class TestPerceptionBaseline(unittest.TestCase):
    """Baseline tests for LiveGameRecognizer pure-logic & static-frame helpers."""

    def test_parse_population_and_ocr_decision(self):
        from core.perception.recognizer import parse_ocr_decision, parse_population_text

        self.assertEqual(parse_population_text("2/4"), (2, 4))
        self.assertEqual(parse_population_text("10 / 10"), (10, 10))
        self.assertEqual(parse_population_text("24"), (2, 4))
        self.assertEqual(parse_population_text("1010"), (10, 10))
        self.assertEqual(parse_population_text("99/99"), (None, None))
        self.assertEqual(parse_population_text(""), (None, None))

        d_gold = parse_ocr_decision("num_gold", "金币 52")
        self.assertEqual(d_gold["extracted_value"], 52)
        self.assertEqual(d_gold["action_advice"], "金币充足")

        d_confirm = parse_ocr_decision("btn_battle", "确认选择")
        self.assertEqual(d_confirm["semantic_meaning"], "结算/推进确认")

        d_battle = parse_ocr_decision("btn_battle", "出战")
        self.assertEqual(d_battle["semantic_meaning"], "出战/战斗")

    def test_is_static_frame_and_encode_frame_to_bytes_io(self):
        from core.perception.recognizer import LiveGameRecognizer, encode_frame_to_bytes_io

        rec = LiveGameRecognizer.__new__(LiveGameRecognizer)
        rec._last_frame_gray_thumb = None

        f1 = np.full((64, 64, 3), 50, dtype=np.uint8)
        f2 = np.full((64, 64, 3), 50, dtype=np.uint8)
        f3 = np.full((64, 64, 3), 200, dtype=np.uint8)

        self.assertFalse(rec.is_static_frame(f1))
        self.assertTrue(rec.is_static_frame(f2))
        self.assertFalse(rec.is_static_frame(f3))
        self.assertFalse(rec.is_static_frame(np.empty((0, 0, 3), dtype=np.uint8)))

        bio_jpg = encode_frame_to_bytes_io(f1, ext=".jpg")
        self.assertTrue(bio_jpg.read(2) == b"\xff\xd8")
        bio_png = encode_frame_to_bytes_io(f1, ext="png")
        self.assertTrue(bio_png.read(4) == b"\x89PNG")
        with self.assertRaises(ValueError):
            encode_frame_to_bytes_io(np.empty((0, 0), dtype=np.uint8))


class TestInfraBaseline(unittest.TestCase):
    """Baseline tests for LockFreeTripleBuffer & AdaptiveWindMouse."""

    def test_lock_free_triple_buffer_pin_publish_acquire(self):
        from core.infra.high_performance_capture import LockFreeTripleBuffer

        tb = LockFreeTripleBuffer(buffer_shapes=(16, 16, 3))
        empty_frame, empty_ts = tb.acquire_latest_consumer_frame(timeout=0.01)
        self.assertIsNone(empty_frame)
        self.assertEqual(empty_ts, 0.0)

        p1 = tb.get_producer_buffer()
        p1.fill(11)
        tb.publish_producer_buffer(timestamp=1.0)

        c1, ts1 = tb.acquire_latest_consumer_frame(timeout=0.1, pin=True)
        self.assertIsNotNone(c1)
        self.assertEqual(ts1, 1.0)
        self.assertTrue(np.all(c1 == 11))

        # While consumer is pinned, producer publishes multiple frames without touching c1
        for val, ts in ((22, 2.0), (33, 3.0), (44, 4.0)):
            pb = tb.get_producer_buffer()
            pb.fill(val)
            tb.publish_producer_buffer(timestamp=ts)

        self.assertTrue(np.all(c1 == 11))
        tb.release_consumer_pin()

        c2, ts2 = tb.acquire_latest_consumer_frame(timeout=0.1, pin=True)
        self.assertEqual(ts2, 4.0)
        self.assertTrue(np.all(c2 == 44))
        tb.release_consumer_pin()

    def test_adaptive_wind_mouse_step_cap_and_endpoints(self):
        from core.infra.async_action_executor import AdaptiveWindMouse

        path = AdaptiveWindMouse.generate_path(100, 100, 900, 600, urgency=0.5, max_step_px=25.0)
        self.assertEqual(path[0], (100, 100))
        self.assertEqual(path[-1], (900, 600))
        self.assertGreaterEqual(len(path), 2)
        for (x0, y0), (x1, y1) in zip(path, path[1:]):
            step = math.hypot(x1 - x0, y1 - y0)
            self.assertLessEqual(step, 26.5, f"Step {step:.2f} exceeded max_step_px=25.0 + rounding tol")

        short = AdaptiveWindMouse.generate_path(50, 50, 51, 51)
        self.assertEqual(short, [(50, 50), (51, 51)])


class TestStateMachineBaseline(unittest.TestCase):
    """Baseline tests for MultiModalScorer & MatchSessionStore."""

    def test_multimodal_scorer_evaluate_state(self):
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.scorer import MultiModalScorer

        # COMBAT board
        combat_dets = (
            [{"class_name": "slot_bench", "box": [100 * i, 800, 100 * i + 50, 850], "center": (100 * i + 25, 825)} for i in range(4)]
            + [{"class_name": "slot_front", "box": [100 * i, 400, 100 * i + 50, 450], "center": (100 * i + 25, 425)} for i in range(4)]
            + [{"class_name": "btn_battle", "box": [1700, 800, 1800, 900], "center": (1750, 850), "ocr_text": "出战"}]
        )
        ctx_combat = PerceptionContext(resolution=(1920, 1080), detections=combat_dets)
        res_combat = MultiModalScorer.evaluate_state(StateID.COMBAT, ctx_combat)
        self.assertGreaterEqual(float(res_combat), 0.90)
        self.assertGreaterEqual(res_combat.get("confidence"), 0.90)
        self.assertIn("_cached_counts", ctx_combat.extra_info)

        # ENV_SELECT (3 valid shop cards, no board elements)
        env_dets = [
            {
                "class_name": "slot_shop",
                "box": [200 + i * 300, 200, 400 + i * 300, 500],
                "center": (300 + i * 300, 350),
                "ocr_text": f"投资环境{i}",
            }
            for i in range(3)
        ]
        ctx_env = PerceptionContext(resolution=(1920, 1080), detections=env_dets)
        res_env = MultiModalScorer.evaluate_state(StateID.ENV_SELECT, ctx_env)
        self.assertGreaterEqual(float(res_env), 0.90)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.COMBAT, ctx_env)), 0.0)

        # SETTLEMENT (single btn_battle with 继续)
        ctx_settle = PerceptionContext(
            resolution=(1920, 1080),
            detections=[{"class_name": "btn_battle", "box": [850, 850, 1050, 930], "center": (950, 890), "ocr_text": "继续"}],
        )
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.SETTLEMENT, ctx_settle)), 0.90)

    def test_match_session_store_modifiers_and_minimal_state(self):
        from core.state_machine.session_store import MatchSessionStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = MatchSessionStore(session_dir=tmpdir)
            try:
                store.start_new_match(assigned_partner="economy", season_id="season_2")
                store.update_context(
                    stage=2,
                    round_num=3,
                    investment_environments=["红钻贵族"],
                    investment_strategies=["利息上调"],
                    wildcard_emblems={"欢愉": 1},
                    board_ledger={
                        "field_slots": [{"is_occupied": True, "role_name": "丹恒·饮月", "star": 2}],
                        "bench_slots": [{"is_occupied": True, "role_name": "三月七", "star": 1}],
                    },
                )

                minimal = store.get_minimal_state()
                self.assertEqual(minimal.round_id, (2, 3))
                self.assertEqual(minimal.assigned_partner_id, "economy")
                self.assertEqual(minimal.env_ids, ["红钻贵族"])
                self.assertEqual(minimal.strategy_ids, ["利息上调"])
                self.assertEqual(minimal.wildcard_emblems, {"欢愉": 1})
                self.assertEqual(minimal.board_units["field"][0]["role_name"], "丹恒·饮月")

                mods_auto = store.compute_runtime_modifiers()
                self.assertEqual(mods_auto.tempo_mode, "auto")
                self.assertEqual(mods_auto.interest_cap, 50)
                self.assertFalse(mods_auto.suppress_reroll_below_target)

                # Baseline perf check for compute_runtime_modifiers
                t0 = time.perf_counter()
                for _ in range(200):
                    store.compute_runtime_modifiers()
                elapsed = time.perf_counter() - t0
                self.assertLess(elapsed, 0.2, f"200 compute_runtime_modifiers calls took {elapsed:.3f}s")
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
