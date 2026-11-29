# -*- coding: utf-8 -*-
"""
回归测试：验证阵容推理模型（ONNX + 官方三阶段攻略库）全面接管 5 大决策面：
1. CurrencyWarPolicyEngine 自动加载 LineupModelScorer（含参数名修复）与动态双羁绊推演（尊重陷阱羁绊黑名单）
2. 备战席淘汰（get_eviction_candidate）与场上/备战席打分替换统一模型口径
3. 投资策略 & 投资环境三选一接入推理模型共识加分
4. 主角光环选择接入推理模型共识加分与满意判定（含按角色精准匹配主角光环）
5. 补给包/背包穿装接入攻略装备优先级，前后排通用角色接入攻略站位先验
"""
from __future__ import annotations

import unittest
from unittest import mock

from core.decision.board_ledger import BenchSlotState, FieldSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import EquipmentManager
from core.decision.lineup_model_scorer import LineupModelScorer
from core.decision.rules.combat_bid_rules import CombatBidRules
from core.decision.rules.supply_rules import SupplyRules
from core.ml.schema import (
    GuideLineupRecord,
    OpeningConditionSpec,
    StageLineupSnapshot,
    StageRoleUnit,
)
from core.state_machine.nodes.protagonist_node import ProtagonistSelectStateNode


def _make_sample_guides() -> list[GuideLineupRecord]:
    g1 = GuideLineupRecord(
        post_id="test_g1",
        title="奇兽花园阿格莱雅速通流",
        main_bond="奇兽花园",
        support_bond="治疗",
        roles=["阿格莱雅", "风堇", "那刻夏", "罗刹"],
        main_carries=["阿格莱雅"],
        early_stage=StageLineupSnapshot(
            stage="Early",
            front_roles=[
                StageRoleUnit(name="阿格莱雅", row="front", is_carry=True, preferred_equipments=["极速推进器"]),
            ],
            back_roles=[
                StageRoleUnit(name="风堇", row="back", preferred_equipments=["能量核心"]),
            ],
            active_bonds={"奇兽花园": 2, "治疗": 1},
        ),
        mid_stage=StageLineupSnapshot(
            stage="Mid",
            front_roles=[
                StageRoleUnit(name="阿格莱雅", row="front", is_carry=True, preferred_equipments=["极速推进器", "暴击核心"]),
            ],
            back_roles=[
                StageRoleUnit(name="风堇", row="back"),
                StageRoleUnit(name="那刻夏", row="back"),
                StageRoleUnit(name="罗刹", row="back"),
            ],
            active_bonds={"奇兽花园": 3, "治疗": 2},
        ),
        final_stage=StageLineupSnapshot(
            stage="Final",
            front_roles=[
                StageRoleUnit(name="阿格莱雅", row="front", is_carry=True, preferred_equipments=["极速推进器", "暴击核心"]),
            ],
            back_roles=[
                StageRoleUnit(name="风堇", row="back"),
                StageRoleUnit(name="那刻夏", row="back"),
                StageRoleUnit(name="罗刹", row="back"),
            ],
            active_bonds={"奇兽花园": 3, "治疗": 2},
        ),
        protagonist_halos={
            "阿格莱雅": {"preferred": ["极速狂潮"], "secondary": ["不灭壁垒"]},
        },
        role_equipments={
            "阿格莱雅": {"preferred": ["极速推进器", "暴击核心"], "secondary": ["能量核心"]},
        },
        preferred_strategies=["奇兽大丰收", "高速运转"],
        secondary_strategies=["星币滚雪球"],
        recommended_environments=["黄金时刻"],
        basic_equip_priority=["能量核心", "速度鞋"],
        advanced_equip_priority=["极速推进器", "暴击核心"],
        opening_conditions=OpeningConditionSpec(
            favorable_environments=["黄金时刻"],
            favorable_strategies=["奇兽大丰收"],
            required_opening_roles=["阿格莱雅"],
        ),
        quality_weight=2.0,
        bookmarks=5000,
    )
    g_trap = GuideLineupRecord(
        post_id="test_trap",
        title="云上五骁测试陷阱阵",
        main_bond="云上五骁",
        support_bond="追击",
        roles=["景元", "镜流", "刃"],
        main_carries=["景元"],
        final_stage=StageLineupSnapshot(
            stage="Final",
            front_roles=[],
            back_roles=[StageRoleUnit(name="景元", row="back", is_carry=True)],
            active_bonds={"云上五骁": 3},
        ),
        protagonist_halos={"景元": {"preferred": ["陷阱专属光环"], "secondary": []}},
        preferred_strategies=["陷阱专属策略"],
        quality_weight=3.0,
        bookmarks=9999,
    )
    return [g1, g_trap]


class _FakeScorer(LineupModelScorer):
    """注入可控测试攻略与候选分的轻量测试替身。"""

    def __init__(self, pe, guides, score_map=None):
        super().__init__(policy_engine=pe, enabled=True)
        self._guides = list(guides)
        self._loaded = True
        self._available = True
        self._score_map = dict(score_map or {})

    def score_candidates(self, board_roles, bench_roles, candidate_roles, **kwargs):
        return {str(c): float(self._score_map.get(str(c), 0.0)) for c in candidate_roles}


class TestLineupModelFullIntegration(unittest.TestCase):
    def test_policy_engine_auto_initializes_lineup_model_scorer(self) -> None:
        pe = CurrencyWarPolicyEngine()
        self.assertIsNotNone(pe.lineup_model_scorer)
        self.assertIsInstance(pe.lineup_model_scorer, LineupModelScorer)

    def test_suggest_dual_bonds_respects_trap_blacklist_and_guides_derivation(self) -> None:
        pe = CurrencyWarPolicyEngine()
        pe._bond_types["云上五骁"] = ("陷阱",)
        pe._bond_types["奇兽花园"] = ("主攻",)
        pe._bond_types["治疗"] = ("辅助",)
        guides = _make_sample_guides()
        pe.lineup_model_scorer = _FakeScorer(pe, guides)

        sug = pe.lineup_model_scorer.suggest_dual_bonds(
            board_roles=["阿格莱雅"],
            stage_plane=1,
            environment="黄金时刻",
            offensive_bonds=pe.get_offensive_bonds(),
            overlapping_support_fn=lambda mb: pe.get_overlapping_support_bonds(mb),
        )
        self.assertIsNotNone(sug)
        self.assertEqual(sug["main_bond"], "奇兽花园")
        self.assertEqual(sug["support_bond"], "治疗")
        self.assertNotEqual(sug["main_bond"], "云上五骁")

        pe.main_bond = ""
        pe.support_bond = ""
        with mock.patch(
            "core.decision.lineup_model_scorer.collect_live_match_context",
            return_value={
                "stage_plane": 1,
                "environment": "黄金时刻",
                "strategies": ("奇兽大丰收",),
                "items": (),
                "main_bond": "",
                "support_bond": "",
            },
        ):
            chosen = pe.derive_main_bond(
                [
                    FieldSlotState(slot_id=1, role_name="阿格莱雅", is_occupied=True, center=(400, 400)),
                    FieldSlotState(slot_id=2, role_name="风堇", is_occupied=True, center=(520, 400)),
                ],
                [],
            )
        self.assertEqual(chosen, "奇兽花园")
        self.assertEqual(pe.support_bond, "治疗")
        self.assertEqual(getattr(pe, "active_guide_summary", {}).get("guide_id"), "test_g1")

    def test_strategy_environment_and_protagonist_halo_scoring(self) -> None:
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "奇兽花园"
        guides = _make_sample_guides()
        scorer = _FakeScorer(pe, guides)
        pe.lineup_model_scorer = scorer

        # 投资策略：首选 > 备选 > 未命中
        s_pref, pref_tags = scorer.score_investment_strategy(
            "奇兽大丰收", owned_roles=["阿格莱雅", "风堇"], main_bond="奇兽花园"
        )
        s_sec, _ = scorer.score_investment_strategy(
            "星币滚雪球", owned_roles=["阿格莱雅", "风堇"], main_bond="奇兽花园"
        )
        s_none, _ = scorer.score_investment_strategy(
            "完全无关策略", owned_roles=["阿格莱雅", "风堇"], main_bond="奇兽花园"
        )
        self.assertGreater(s_pref, s_sec)
        self.assertGreater(s_sec, 0.0)
        self.assertEqual(s_none, 0.0)
        self.assertTrue(any("首选" in t for t in pref_tags))

        # 投资环境
        e_hit, _ = scorer.score_investment_environment(
            "黄金时刻", owned_roles=["阿格莱雅"], main_bond="奇兽花园"
        )
        self.assertGreater(e_hit, 10.0)

        # 主角光环：首选 > 备选 > 未命中
        h1, h1_tags = scorer.score_protagonist_halo(
            "极速狂潮", owned_roles=["阿格莱雅", "风堇"], main_bond="奇兽花园"
        )
        h2, _ = scorer.score_protagonist_halo(
            "不灭壁垒", owned_roles=["阿格莱雅", "风堇"], main_bond="奇兽花园"
        )
        h0, _ = scorer.score_protagonist_halo(
            "无关光环", owned_roles=["阿格莱雅", "风堇"], main_bond="奇兽花园"
        )
        self.assertGreater(h1, h2)
        self.assertGreater(h2, h0)
        self.assertEqual(h0, 0.0)
        self.assertTrue(any("首选光环" in t for t in h1_tags))

        # ProtagonistSelectStateNode 真实接入验证：模型首选光环大幅提升 effective_weight 并触发满意判定
        node = ProtagonistSelectStateNode(policy_engine=pe, satisfactory_weight=80.0)
        fake_ctx = mock.MagicMock()
        fake_card = {"box": [100, 100, 300, 300], "center": (200, 200), "ocr_text": "极速狂潮"}
        with mock.patch("core.state_machine.nodes.protagonist_node._get_card_ocr_text", return_value="极速狂潮"), \
             mock.patch.object(
                 node.halo_matcher,
                 "match",
                 return_value=({"title": "极速狂潮", "halo_id": "h_speed", "weight": 55.0, "suitable_roles": [], "suitable_bonds": []}, 0.95),
             ):
            node.halo_matcher.entries = {"h_speed": {"title": "极速狂潮"}}
            ev = node._evaluate_halo_card(fake_card, fake_ctx, {"阿格莱雅", "风堇"}, {"阿格莱雅"})
        self.assertGreater(ev["effective_weight"], 75.0)
        self.assertTrue(ev["satisfactory"])

    def test_eviction_and_equipment_and_row_preference_use_model(self) -> None:
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "开拓银轨"
        pe.support_bond = "能量"
        guides = _make_sample_guides()
        pe._char_base_scores["波提欧"] = 100.0
        pe._char_base_scores["银狼"] = 100.0
        pe.lineup_model_scorer = _FakeScorer(pe, guides, score_map={"波提欧": 40.0, "银狼": -25.0})

        bench = [
            BenchSlotState(slot_id=1, role_name="波提欧", is_occupied=True, center=(300, 850)),
            BenchSlotState(slot_id=2, role_name="银狼", is_occupied=True, center=(420, 850)),
        ]
        evict = CombatBidRules.get_eviction_candidate(pe, bench)
        self.assertIsNotNone(evict)
        self.assertEqual(evict.role_name, "银狼")

        # 装备优先级 & 补给装备加分
        pe.main_bond = "奇兽花园"
        eq_mgr = EquipmentManager(policy_engine=pe)
        opts = eq_mgr.get_character_optimal_equipments("阿格莱雅")
        self.assertTrue(opts)
        self.assertEqual(opts[0], "极速推进器")

        prio = pe.lineup_model_scorer.get_guide_equipment_priorities(
            owned_roles=["阿格莱雅"], main_bond="奇兽花园"
        )
        sc_with, _, hv = SupplyRules.score_supply_item(
            pe, {"name": "极速推进器"}, eq_mgr, [], guide_equip_prio=prio
        )
        sc_without, _, _ = SupplyRules.score_supply_item(
            pe, {"name": "极速推进器"}, eq_mgr, [], guide_equip_prio=None
        )
        self.assertGreater(sc_with, sc_without)
        self.assertTrue(hv)

        # 前后排站位先验
        self.assertEqual(
            pe.lineup_model_scorer.get_guide_row_preference("阿格莱雅", owned_roles=["阿格莱雅"], stage_plane=1, main_bond="奇兽花园"),
            "前排",
        )
        self.assertEqual(
            pe.lineup_model_scorer.get_guide_row_preference("风堇", owned_roles=["阿格莱雅"], stage_plane=1, main_bond="奇兽花园"),
            "后排",
        )

    def test_unlimited_support_bonds_and_middle_dot_and_stage_plane(self) -> None:
        from core.decision.lineup_model_scorer import collect_live_match_context
        from core.state_machine.match_state import GLOBAL_MATCH_STATE

        pe = CurrencyWarPolicyEngine()
        # 1. 中文间隔号 • 与 · 等价解析
        self.assertEqual(pe.resolve_role_name("千冶•刃"), "千冶·刃")
        self.assertEqual(pe.resolve_role_name("丹恒•饮月"), "丹恒·饮月")

        # 2. MatchRuntimeState.stage="3-1" -> stage_plane=3
        prev_stage = GLOBAL_MATCH_STATE.stage
        try:
            GLOBAL_MATCH_STATE.stage = "3-1"
            mctx = collect_live_match_context(pe)
            self.assertEqual(mctx["stage_plane"], 3)
        finally:
            GLOBAL_MATCH_STATE.stage = prev_stage

        # 3. 辅助羁绊不限个数：同时场上激活多个与主攻羁绊【开拓银轨】交叉的非陷阱辅助羁绊（如小小巨人 + 群攻 + 能量）
        pe.main_bond = "开拓银轨"
        field = [
            FieldSlotState(slot_id=1, role_name="瓦尔特", is_occupied=True, center=(400, 400)),
            FieldSlotState(slot_id=2, role_name="花火", is_occupied=True, center=(500, 400)),
            FieldSlotState(slot_id=3, role_name="开拓者", is_occupied=True, center=(600, 400)),
            FieldSlotState(slot_id=4, role_name="星期日", is_occupied=True, center=(700, 400)),
        ]
        chosen_supports = pe.derive_support_bonds(field, auto_commit=True)
        self.assertGreaterEqual(len(chosen_supports), 2)
        self.assertEqual(pe.support_bonds, chosen_supports)
        self.assertEqual(pe.support_bond, chosen_supports[0])
        for sb in chosen_supports:
            self.assertFalse(pe.is_trap_bond(sb))
            self.assertIn("辅助", pe.get_bond_types(sb))


if __name__ == "__main__":
    unittest.main()
