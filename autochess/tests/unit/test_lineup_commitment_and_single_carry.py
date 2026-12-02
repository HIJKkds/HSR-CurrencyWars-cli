# -*- coding: utf-8 -*-
"""
tests/unit/test_lineup_commitment_and_single_carry.py - 单主 C + 攻略阵容强锁定机制回归

覆盖：
1. 开局定向锁定唯一主攻略 / 唯一主 C / 兄弟过渡攻略，位面 2 之后不因杂牌扰动改阵；
2. 位面 1 压倒性改阵契机（领先 >= 0.40 且连续 2 次一致 / 主羁绊转陷阱 / 开局 critical-high 信号）；
3. 同体系或同羁绊的其他主 C 定位角色绝不被误杀，无羁绊关联的外部纯主 C 被温和压制；
4. 装备优先集中喂给唯一主 C（满 3 件前）；
5. 36 维 ONNX 正常加载推理、账号无关、reset_for_new_match() 清零无跨局残留。
"""
from __future__ import annotations

import statistics
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from core.decision.board_ledger import FieldSlotState, ItemSlotState, BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import EquipmentManager
from core.decision.lineup_model_scorer import LineupModelScorer
from core.decision.mechanics.lineup_commitment import (
    INERTIA_BONUS_BY_PLANE,
    MAX_SIBLING_GUIDES,
    GuideCandidate,
    LineupCommitmentManager,
)
from core.infra.config import get_data_dir
from core.ml.dataset_builder import LineupDatasetBuilder
from core.ml.feature_extractor import FEATURE_NAMES, LineupFeatureExtractor
from core.ml.schema import GuideLineupRecord, StageLineupSnapshot, StageRoleUnit

NEW_FEATURES = (
    "is_locked_primary_carry",
    "in_locked_guide_final",
    "in_locked_guide_stage",
    "shares_bond_with_primary_carry",
    "is_unrelated_external_carry",
    "board_carry_saturation",
)


def _snapshot(stage: str, front, back, bonds) -> StageLineupSnapshot:
    return StageLineupSnapshot(
        stage=stage,
        front_roles=[
            StageRoleUnit(name=name, row="front", is_carry=(idx == 0))
            for idx, name in enumerate(front)
        ],
        back_roles=[StageRoleUnit(name=name, row="back") for name in back],
        active_bonds=dict(bonds),
    )


def _make_guides() -> list:
    """构造三套真实角色体系攻略：欢愉主体系 / 欢愉过渡兄弟套 / 击破外部体系。"""
    joy_main = GuideLineupRecord(
        post_id="lc_joy_main",
        title="欢愉砂金戏浪主体系",
        main_bond="欢愉",
        support_bond="千星商会",
        roles=["砂金·戏浪", "银狼LV.999", "花火", "星神★阿哈"],
        main_carries=["砂金·戏浪"],
        early_stage=_snapshot("Early", ["砂金·戏浪"], ["花火"], {"欢愉": 2}),
        mid_stage=_snapshot("Mid", ["砂金·戏浪"], ["银狼LV.999", "花火"], {"欢愉": 3}),
        final_stage=_snapshot(
            "Final",
            ["砂金·戏浪"],
            ["银狼LV.999", "花火", "星神★阿哈"],
            {"欢愉": 4, "千星商会": 2},
        ),
        quality_weight=4.0,
        bookmarks=9000,
    )
    joy_sibling = GuideLineupRecord(
        post_id="lc_joy_sibling",
        title="欢愉银狼过渡套",
        main_bond="欢愉",
        support_bond="千星商会",
        roles=["银狼LV.999", "砂金·戏浪", "花火"],
        main_carries=["银狼LV.999"],
        final_stage=_snapshot("Final", ["银狼LV.999"], ["砂金·戏浪", "花火"], {"欢愉": 3}),
        quality_weight=2.0,
        bookmarks=1200,
    )
    break_outer = GuideLineupRecord(
        post_id="lc_break_outer",
        title="击破波提欧体系",
        main_bond="击破",
        roles=["波提欧", "飞霄", "大黑塔", "黄泉"],
        main_carries=["波提欧"],
        final_stage=_snapshot(
            "Final", ["波提欧"], ["飞霄", "大黑塔", "黄泉"], {"击破": 3}
        ),
        quality_weight=2.5,
        bookmarks=1500,
    )
    return [joy_main, joy_sibling, break_outer]


class _InjectedScorer(LineupModelScorer):
    """注入可控攻略库的真实 LineupModelScorer（其余推理逻辑完全复用生产实现）。"""

    def __init__(self, pe, guides):
        super().__init__(policy_engine=pe, enabled=True)
        self._guides = list(guides)
        self._loaded = True
        self._available = True


def _fresh_engine() -> CurrencyWarPolicyEngine:
    pe = CurrencyWarPolicyEngine()
    pe.account_profile = None
    pe.runtime_modifiers = None
    pe.tempo_mode = "auto"
    pe.lineup_model_scorer = None
    return pe


class TestLineupCommitmentLocking(unittest.TestCase):
    """开局定向、惯性加分与强滞后锁定（纯 Layer 2）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = _fresh_engine()
        cls.engine.main_bond = "欢愉"

    def _classifier(self) -> dict:
        pe = self.engine
        return {
            "is_carry_role": lambda name: "主c" in (pe.get_character_role_types(name) or ()),
            "role_position": lambda name: pe.get_role_position_type(name),
        }

    def _cand(self, gid, title, bond, score, carries, finals, stages=None) -> GuideCandidate:
        return GuideCandidate(
            guide_id=gid,
            title=title,
            main_bond=bond,
            score=score,
            carry_roles=tuple(carries),
            final_roles=tuple(finals),
            stage_roles=tuple(stages if stages is not None else finals),
        )

    def test_opening_lock_primary_carry_siblings_and_inertia(self) -> None:
        cm = LineupCommitmentManager()
        cb = self._classifier()
        main = self._cand(
            "g_joy_main",
            "欢愉主体系",
            "欢愉",
            0.80,
            ("砂金·戏浪",),
            ("砂金·戏浪", "银狼LV.999", "花火"),
            ("砂金·戏浪", "花火"),
        )
        outer = self._cand("g_break", "击破体系", "击破", 0.60, ("波提欧",), ("波提欧", "飞霄"))
        sibling = self._cand(
            "g_joy_sibling", "欢愉过渡", "欢愉", 0.55, ("砂金·戏浪",), ("砂金·戏浪", "花火")
        )
        state = cm.observe([main, outer, sibling], stage_plane=1, **cb)
        self.assertEqual(state.locked_guide_id, "g_joy_main")
        self.assertEqual(state.locked_primary_carry, "砂金·戏浪")
        self.assertEqual(state.lock_plane, 1)
        self.assertEqual(state.lock_score, 0.80)
        self.assertIn("g_joy_sibling", state.sibling_guide_ids)
        self.assertNotIn("g_break", state.sibling_guide_ids)
        self.assertLessEqual(len(state.sibling_guide_ids), MAX_SIBLING_GUIDES)
        core_roles = cm.get_core_lineup_roles()
        self.assertIn("砂金·戏浪", core_roles)
        self.assertIn("银狼LV.999", core_roles)
        # 位面递增惯性加分：锁定攻略与兄弟攻略同步享受
        for plane, expected in zip((1, 2, 3), INERTIA_BONUS_BY_PLANE):
            self.assertAlmostEqual(cm.inertia_bonus("g_joy_main", plane), expected, places=4)
            self.assertAlmostEqual(cm.inertia_bonus("g_joy_sibling", plane), expected, places=4)
            self.assertAlmostEqual(cm.inertia_bonus("g_break", plane), 0.0, places=4)
        self.assertEqual(tuple(INERTIA_BONUS_BY_PLANE), (0.25, 0.45, 0.65))

    def test_pivot_requires_two_consecutive_dominant_leads_on_plane_one(self) -> None:
        cm = LineupCommitmentManager()
        cb = self._classifier()
        locked = self._cand("g_a", "A", "欢愉", 0.80, ("砂金·戏浪",), ("砂金·戏浪",))
        cm.observe([locked], stage_plane=1, **cb)
        strong = self._cand("g_b", "B", "击破", 1.30, ("波提欧",), ("波提欧",))
        # 第 1 次领先 0.50（>= 0.40）但尚未连续一致 -> 维持原锁定
        state = cm.observe([strong, locked], stage_plane=1, **cb)
        self.assertEqual(state.locked_guide_id, "g_a")
        self.assertEqual(state.pivot_candidate_id, "g_b")
        self.assertEqual(state.pivot_streak, 1)
        # 第 2 次连续一致 -> 位面 1 压倒性契机成立，允许改阵
        state = cm.observe([strong, locked], stage_plane=1, **cb)
        self.assertEqual(state.locked_guide_id, "g_b")
        self.assertEqual(state.locked_primary_carry, "波提欧")
        self.assertEqual(state.last_pivot_reason, "dominant_lead")
        self.assertEqual(state.switch_count, 1)
        self.assertEqual(state.pivot_streak, 0)

    def test_plane_one_small_lead_never_pivots(self) -> None:
        cm = LineupCommitmentManager()
        cb = self._classifier()
        locked = self._cand("g_a", "A", "欢愉", 0.80, ("砂金·戏浪",), ("砂金·戏浪",))
        cm.observe([locked], stage_plane=1, **cb)
        weak = self._cand("g_b", "B", "击破", 1.05, ("波提欧",), ("波提欧",))
        for _ in range(5):
            state = cm.observe([weak, locked], stage_plane=1, **cb)
        self.assertEqual(state.locked_guide_id, "g_a")
        self.assertEqual(state.switch_count, 0)

    def test_no_pivot_after_plane_two_even_with_huge_disturbance(self) -> None:
        cm = LineupCommitmentManager()
        cb = self._classifier()
        locked_p1 = self._cand(
            "g_a", "A", "欢愉", 0.80, ("砂金·戏浪",), ("砂金·戏浪", "银狼LV.999"), ("砂金·戏浪",)
        )
        cm.observe([locked_p1], stage_plane=1, **cb)
        self.assertEqual(cm.get_locked_guide_id(), "g_a")
        locked_p2 = self._cand(
            "g_a", "A", "欢愉", 0.30, ("砂金·戏浪",), ("砂金·戏浪", "银狼LV.999"), ("砂金·戏浪", "花火")
        )
        huge = self._cand("g_zzz", "杂牌", "击破", 9.90, ("波提欧",), ("波提欧", "飞霄"), ("波提欧",))
        state = cm.observe([huge, locked_p2], stage_plane=2, **cb)
        self.assertEqual(state.locked_guide_id, "g_a")
        self.assertEqual(state.locked_primary_carry, "砂金·戏浪")
        self.assertEqual(state.lock_plane, 1)
        self.assertEqual(state.stage_roles, {"砂金·戏浪", "花火"})
        locked_p3 = self._cand(
            "g_a", "A", "欢愉", 0.10, ("砂金·戏浪",), ("砂金·戏浪", "银狼LV.999"), ("砂金·戏浪", "花火", "星神★阿哈")
        )
        state = cm.observe([huge, locked_p3], stage_plane=3, **cb)
        self.assertEqual(state.locked_guide_id, "g_a")
        self.assertEqual(state.locked_primary_carry, "砂金·戏浪")
        self.assertEqual(state.switch_count, 0)
        self.assertEqual(state.stage_roles, {"砂金·戏浪", "花火", "星神★阿哈"})

    def test_trap_main_bond_and_opening_high_signal_allow_plane_one_pivot(self) -> None:
        cm = LineupCommitmentManager()
        old = self._cand("g_trap", "旧体系", "云上五骁", 0.90, ("镜流",), ("镜流",))
        new = self._cand("g_new", "新体系", "连击", 0.80, ("阿格莱雅",), ("阿格莱雅", "风堇"))
        cm.observe([old, new], stage_plane=1)
        self.assertEqual(cm.get_locked_guide_id(), "g_trap")
        state = cm.observe([new, old], stage_plane=1, is_trap_bond=lambda bond: bond == "云上五骁")
        self.assertEqual(state.locked_guide_id, "g_new")
        self.assertEqual(state.last_pivot_reason, "trap_main_bond")
        self.assertEqual(state.locked_primary_carry, "阿格莱雅")

        cm2 = LineupCommitmentManager()
        cm2.observe([old, new], stage_plane=1)
        state2 = cm2.observe([new, old], stage_plane=1, opening_signals=("high",))
        self.assertEqual(state2.locked_guide_id, "g_new")
        self.assertEqual(state2.last_pivot_reason, "opening_high_signal")
        self.assertTrue(state2.opening_signal_consumed)
        # 信号只消费一次，后续不得再次触发换阵
        third = self._cand("g_third", "第三套", "追击", 0.10, ("飞霄",), ("飞霄",))
        state3 = cm2.observe([new, old, third], stage_plane=1, opening_signals=("critical",))
        self.assertEqual(state3.locked_guide_id, "g_new")
        self.assertEqual(state3.switch_count, 1)

    def test_select_primary_carry_filters_pure_back_row_when_front_available(self) -> None:
        cb = self._classifier()
        pick = LineupCommitmentManager.select_primary_carry(
            ("三月七", "阿格莱雅"), ("三月七", "阿格莱雅"), **cb
        )
        self.assertEqual(pick, "阿格莱雅")
        # 仅剩后排主 C 时不得丢弃，仍要选出唯一主 C（过滤只针对「有前排/前后排可选」场景）
        self.assertEqual(
            LineupCommitmentManager.select_primary_carry(("三月七",), ("三月七",), **cb),
            "三月七",
        )
        # 无主 C 定位角色时（纯辅助/生存）：排除纯辅助/生存定位，宁可返回空串（不设主 C）
        self.assertEqual(
            LineupCommitmentManager.select_primary_carry(("风堇",), ("风堇",), **cb),
            "",
        )


class TestIsUnrelatedExternalCarry(unittest.TestCase):
    """关键业务口径：唯一主 C 不代表其他主 C 定位角色不能上。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = _fresh_engine()

    def _bonds(self, name):
        return list(self.engine.get_character_bonds(name))

    def _manager(self) -> LineupCommitmentManager:
        cm = LineupCommitmentManager()
        cm.commit_guide(
            "g_joy",
            title="欢愉砂金戏浪",
            main_bond="欢愉",
            carry_roles=["砂金·戏浪"],
            final_roles=["砂金·戏浪", "银狼LV.999", "花火"],
        )
        return cm

    def test_same_system_carries_are_never_marked_unrelated(self) -> None:
        cm = self._manager()
        primary_bonds = self._bonds("砂金·戏浪")
        common = dict(
            is_carry_role=True,
            primary_carry_bonds=primary_bonds,
            main_bond="欢愉",
        )
        core = cm.get_core_lineup_roles()
        self.assertIn("银狼LV.999", core)
        self.assertFalse(
            cm.is_unrelated_external_carry(
                "银狼LV.999", role_bonds=self._bonds("银狼LV.999"), core_roles=core, **common
            )
        )
        # 即使不在核心阵容，只要与唯一主 C 共享【欢愉】羁绊，也绝不算无关
        self.assertFalse(
            cm.is_unrelated_external_carry(
                "银狼LV.999",
                role_bonds=self._bonds("银狼LV.999"),
                core_roles={"砂金·戏浪"},
                **common,
            )
        )
        # 唯一主 C 自身 / 非主 C 定位角色都不判为无关
        self.assertFalse(
            cm.is_unrelated_external_carry(
                "砂金·戏浪", role_bonds=primary_bonds, core_roles=set(), **common
            )
        )
        self.assertFalse(
            cm.is_unrelated_external_carry(
                "风堇",
                is_carry_role=False,
                role_bonds=self._bonds("风堇"),
                primary_carry_bonds=primary_bonds,
                main_bond="欢愉",
                core_roles=set(),
            )
        )

    def test_bond_unrelated_external_carries_are_marked(self) -> None:
        cm = self._manager()
        primary_bonds = self._bonds("砂金·戏浪")
        core = cm.get_core_lineup_roles()
        for name in ("波提欧", "飞霄", "大黑塔"):
            self.assertTrue(
                cm.is_unrelated_external_carry(
                    name,
                    is_carry_role=True,
                    role_bonds=self._bonds(name),
                    primary_carry_bonds=primary_bonds,
                    main_bond="欢愉",
                    core_roles=core,
                ),
                f"{name} 应与【欢愉】体系毫无羁绊交集，应判为无关外部主 C",
            )

    def test_main_bond_intersection_is_not_unrelated(self) -> None:
        cm = LineupCommitmentManager()
        cm.commit_guide("g_chain", main_bond="连击", carry_roles=["阿格莱雅"], final_roles=["阿格莱雅"])
        self.assertFalse(
            cm.is_unrelated_external_carry(
                "镜流",
                is_carry_role=True,
                role_bonds=self._bonds("镜流"),
                primary_carry_bonds=self._bonds("阿格莱雅"),
                main_bond="连击",
                core_roles={"阿格莱雅"},
            )
        )


class TestPolicyEngineSingleCarryIntegration(unittest.TestCase):
    """策略引擎 SSOT 契约、稳定核心加权与商店/装备资源集中。"""

    def _engine_with_lock(self) -> CurrencyWarPolicyEngine:
        pe = _fresh_engine()
        pe.main_bond = "欢愉"
        pe.lineup_commitment.commit_guide(
            "g_joy",
            title="欢愉砂金戏浪",
            main_bond="欢愉",
            carry_roles=["砂金·戏浪"],
            final_roles=["砂金·戏浪", "银狼LV.999", "花火"],
            stage_roles=["砂金·戏浪", "花火"],
        )
        return pe

    def test_ssot_query_contract(self) -> None:
        pe = self._engine_with_lock()
        self.assertEqual(pe.get_locked_primary_carry(), "砂金·戏浪")
        self.assertTrue(pe.is_locked_primary_carry("砂金·戏浪"))
        self.assertFalse(pe.is_locked_primary_carry("银狼LV.999"))
        core = pe.get_core_lineup_roles()
        self.assertIn("砂金·戏浪", core)
        self.assertIn("银狼LV.999", core)
        snapshot = pe.get_lineup_commitment_snapshot()
        self.assertEqual(snapshot["locked_guide_id"], "g_joy")
        self.assertEqual(snapshot["locked_primary_carry"], "砂金·戏浪")
        self.assertEqual(snapshot["core_lineup_roles"], sorted(core))
        self.assertEqual(snapshot["lock_plane"], 1)
        self.assertTrue(pe.is_unrelated_external_carry("波提欧"))
        self.assertFalse(pe.is_unrelated_external_carry("银狼LV.999"))
        self.assertFalse(pe.is_unrelated_external_carry("风堇"))

    def test_stable_core_bonus_and_mild_external_carry_suppression(self) -> None:
        pe = self._engine_with_lock()

        from core.decision.rules.synergy_and_role_rules import SynergyAndRoleRules

        def delta(name: str) -> float:
            base = pe.calculate_role_score(name)
            unified = SynergyAndRoleRules.evaluate_unified_role_score(pe, name)
            return round(unified - base, 4)

        self.assertAlmostEqual(delta("砂金·戏浪"), 18.0, places=4)
        self.assertAlmostEqual(delta("银狼LV.999"), 0.0, places=4)
        self.assertAlmostEqual(delta("风堇"), 0.0, places=4)
        self.assertAlmostEqual(delta("波提欧"), -10.0, places=4)
        # 温和压制：绝不把外部主 C 打到 0 分，仍可正常购买
        self.assertGreater(
            SynergyAndRoleRules.evaluate_unified_role_score(pe, "波提欧"), 0.0
        )

    def test_shop_buys_locked_primary_carry_with_top_priority(self) -> None:
        pe = self._engine_with_lock()
        plan = pe.plan_shop_decision(
            bench_units=[],
            shop_cards=[
                {"class_name": "slot_shop", "name": "砂金·戏浪", "cost": 4, "center": (300, 500)},
            ],
            field_units=[],
            current_gold=20,
            current_pop=10,
            max_pop=10,
        )
        buys = [a for a in plan.get("actions", []) if a.get("action_type") == "buy"]
        self.assertTrue(buys)
        self.assertEqual(buys[0]["role_name"], "砂金·戏浪")
        self.assertIn("唯一主 C", buys[0]["reason"])

    def _pick_shared_advanced_item(self, mgr: EquipmentManager, primary: str):
        primary_opts = mgr.get_character_optimal_equipments(primary)
        self.assertGreaterEqual(len(primary_opts), 2)
        for other in ("银狼LV.999", "砂金·戏浪", "大黑塔", "镜流", "那刻夏", "景元", "白厄", "飞霄"):
            if other == primary:
                continue
            other_opts = mgr.get_character_optimal_equipments(other)
            if not other_opts:
                continue
            for idx, item in enumerate(primary_opts):
                if idx == 0:
                    continue
                if item in other_opts and other_opts.index(item) < idx:
                    return other, item
        return None, None

    def test_equipment_concentrates_on_locked_primary_carry(self) -> None:
        pe = self._engine_with_lock()
        pe.lineup_commitment.commit_guide(
            "g_gear",
            main_bond="奇兽花园",
            carry_roles=["阿格莱雅"],
            final_roles=["阿格莱雅", "风堇"],
        )
        self.assertEqual(pe.get_locked_primary_carry(), "阿格莱雅")
        mgr = EquipmentManager(policy_engine=pe)
        rival, item = self._pick_shared_advanced_item(mgr, "阿格莱雅")
        self.assertIsNotNone(rival, "未能找到与主 C 共享进阶装备的副 C 样本")

        ledger = BoardLedger()
        ledger.round_num = 5
        ledger.field_slots = [
            FieldSlotState(slot_id=0, role_name="阿格莱雅", is_occupied=True, center=(300, 400), row="前排"),
            FieldSlotState(slot_id=1, role_name=rival, is_occupied=True, center=(500, 400), row="前排"),
        ]
        ledger.unassigned_items = [ItemSlotState(item_name=item, center=(1500, 300))]
        acts = mgr.plan_equipment_actions(ledger, policy_engine=pe)
        self.assertTrue(acts)
        self.assertEqual(acts[0]["target_role"], "阿格莱雅")
        self.assertEqual(acts[0]["to_pos"], (300, 400))

        # 对照：无锁定状态下同一件装备会被更高顺位的副 C 抢走
        pe_plain = _fresh_engine()
        pe_plain.main_bond = "奇兽花园"
        self.assertEqual(pe_plain.get_locked_primary_carry(), "")
        mgr_plain = EquipmentManager(policy_engine=pe_plain)
        ledger_plain = BoardLedger()
        ledger_plain.round_num = 5
        ledger_plain.field_slots = [
            FieldSlotState(slot_id=0, role_name="阿格莱雅", is_occupied=True, center=(300, 400), row="前排"),
            FieldSlotState(slot_id=1, role_name=rival, is_occupied=True, center=(500, 400), row="前排"),
        ]
        ledger_plain.unassigned_items = [ItemSlotState(item_name=item, center=(1500, 300))]
        acts_plain = mgr_plain.plan_equipment_actions(ledger_plain, policy_engine=pe_plain)
        self.assertTrue(acts_plain)
        self.assertEqual(acts_plain[0]["target_role"], rival)


class TestScorerCommitmentWiring(unittest.TestCase):
    """LineupModelScorer 惯性加分与锁定摘要透出。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.guides = _make_guides()

    def test_suggest_dual_bonds_locks_and_exposes_summary(self) -> None:
        pe = _fresh_engine()
        scorer = _InjectedScorer(pe, self.guides)
        pe.lineup_model_scorer = scorer
        suggestion = scorer.suggest_dual_bonds(
            board_roles=["砂金·戏浪", "花火", "银狼LV.999"],
            bench_roles=[],
            stage_plane=1,
            offensive_bonds=pe.get_offensive_bonds(),
            overlapping_support_fn=lambda mb: pe.get_overlapping_support_bonds(mb),
        )
        self.assertIsNotNone(suggestion)
        assert suggestion is not None
        self.assertEqual(suggestion["locked_guide_id"], "lc_joy_main")
        self.assertEqual(suggestion["locked_primary_carry"], "砂金·戏浪")
        self.assertIsInstance(suggestion["sibling_guide_ids"], list)
        self.assertIn("lc_joy_sibling", suggestion["sibling_guide_ids"])
        self.assertIn("砂金·戏浪", suggestion["core_lineup_roles"])
        self.assertEqual(suggestion["carry_roles"][0], "砂金·戏浪")
        self.assertEqual(pe.get_locked_primary_carry(), "砂金·戏浪")

        # 位面 2/3 判定为锁死：外部体系再高契合也不改阵
        raw = scorer.recommend_top_guides(
            ["波提欧", "飞霄", "大黑塔", "黄泉"], stage_plane=2, top_k=3
        )
        self.assertTrue(raw)
        self.assertEqual(pe.get_locked_primary_carry(), "砂金·戏浪")
        self.assertEqual(scorer.commitment.get_locked_guide_id(), "lc_joy_main")

    def test_inertia_bonus_boosts_locked_guide_ranking(self) -> None:
        pe = _fresh_engine()
        scorer = _InjectedScorer(pe, self.guides)
        pe.lineup_model_scorer = scorer
        owned = ["砂金·戏浪", "花火", "银狼LV.999"]
        first = scorer.recommend_top_guides(owned, stage_plane=1, top_k=3)
        self.assertTrue(first)
        locked_id = scorer.commitment.get_locked_guide_id()
        self.assertEqual(locked_id, "lc_joy_main")
        stage_plane = 3
        raw = scorer.commitment
        scored_pairs = [
            (rec, raw.state.lock_score if rec.post_id == locked_id else 0.0) for rec, _s in first
        ]
        adjusted = scorer.apply_commitment_inertia(scored_pairs, stage_plane)
        bonus = dict((rec.post_id, score) for rec, score in adjusted)
        self.assertAlmostEqual(
            bonus[locked_id] - (raw.state.lock_score if locked_id else 0.0),
            0.65,
            places=4,
        )

    def test_derive_main_bond_exposes_locked_summary(self) -> None:
        pe = _fresh_engine()
        scorer = _InjectedScorer(pe, self.guides)
        pe.lineup_model_scorer = scorer
        field_units = [
            FieldSlotState(slot_id=1, role_name="砂金·戏浪", is_occupied=True, center=(400, 400)),
            FieldSlotState(slot_id=2, role_name="花火", is_occupied=True, center=(520, 400)),
            FieldSlotState(slot_id=3, role_name="银狼LV.999", is_occupied=True, center=(640, 400)),
        ]
        with mock.patch(
            "core.decision.lineup_model_scorer.collect_live_match_context",
            return_value={
                "stage_plane": 1,
                "environment": "",
                "strategies": (),
                "items": (),
                "main_bond": "",
                "support_bond": "",
                "support_bonds": (),
            },
        ):
            chosen = pe.derive_main_bond(field_units, [])
        self.assertEqual(chosen, "欢愉")
        summary = dict(getattr(pe, "active_guide_summary", {}) or {})
        self.assertEqual(summary.get("locked_guide_id"), "lc_joy_main")
        self.assertEqual(summary.get("locked_primary_carry"), "砂金·戏浪")
        self.assertIn("砂金·戏浪", summary.get("core_lineup_roles") or [])
        self.assertIsInstance(summary.get("sibling_guide_ids"), list)


class TestOnnxSingleCarryFeaturesAndLifecycle(unittest.TestCase):
    """36 维 ONNX 加载 / 账号无关 / 推理延迟 / 跨局清零。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.target_roles = ["砂金·戏浪", "银狼LV.999", "花火", "那刻夏", "波提欧", "飞霄"]

    def _enable(self) -> CurrencyWarPolicyEngine:
        pe = _fresh_engine()
        pe.main_bond = "欢愉"
        self.assertTrue(pe.enable_lineup_model(), "ONNX 阵容模型未能加载")
        return pe

    def test_feature_signature_is_40_and_onnx_infers(self) -> None:
        self.assertEqual(len(FEATURE_NAMES), 40)
        self.assertEqual(tuple(FEATURE_NAMES[30:36]), NEW_FEATURES)
        pe = self._enable()
        scorer = pe.lineup_model_scorer
        self.assertIsNotNone(scorer)
        assert scorer is not None
        meta_path = Path(get_data_dir()) / "ml" / "models" / "lineup_ranker.meta.json"
        self.assertTrue(meta_path.is_file())
        import json

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(int(meta.get("feature_dim") or 0), 40)
        self.assertEqual(list(meta.get("feature_names") or []), list(FEATURE_NAMES))
        self.assertGreaterEqual(float((meta.get("val_metrics") or {}).get("trap_avoid_rate", 0.0)), 0.99)
        self.assertLess(float(meta.get("onnx_max_abs_diff", 1.0)), 1e-4)

        scores = scorer.score_candidates(
            board_roles=["砂金·戏浪"],
            bench_roles=["花火"],
            candidate_roles=self.target_roles,
            stage_plane=2,
            gold=30,
            current_pop=2,
            max_pop=6,
            main_bond="欢愉",
        )
        self.assertTrue(scores)
        for value in scores.values():
            self.assertGreaterEqual(value, -25.0)
            self.assertLessEqual(value, 45.0)

    def test_inference_is_account_agnostic_and_fast(self) -> None:
        pe = self._enable()
        scorer = pe.lineup_model_scorer
        assert scorer is not None
        kwargs = dict(
            board_roles=["砂金·戏浪"],
            bench_roles=[],
            candidate_roles=["银狼LV.999", "波提欧"],
            stage_plane=1,
            main_bond="欢愉",
        )
        base = scorer.score_candidates(**kwargs)
        pe.account_profile = SimpleNamespace(
            compute_account_multiplier=lambda *a, **k: 3.0,
            owned_skins=["x"],
        )
        try:
            after = scorer.score_candidates(**kwargs)
        finally:
            pe.account_profile = None
        self.assertEqual(base, after)

        feats = scorer._extractor.extract_batch(
            board_roles=["砂金·戏浪"],
            bench_roles=[],
            candidate_roles=["银狼LV.999"],
            stage_plane=1,
            main_bond="欢愉",
        )
        self.assertEqual(feats.shape, (1, 40))
        session = scorer._session
        self.assertIsNotNone(session)
        session.run(["scores"], {"features": feats})
        timings = []
        for _ in range(120):
            t0 = time.perf_counter()
            session.run(["scores"], {"features": feats})
            timings.append((time.perf_counter() - t0) * 1000.0)
        median_ms = statistics.median(timings)
        self.assertLess(median_ms, 1.0, f"CPU 单次推理中位延迟 {median_ms:.4f} ms 超标")

    def test_high_cooccur_support_outranks_redundant_bond_filler(self) -> None:
        """40 维 ONNX 账号无关排序：高共现功能辅助（星期日/风堇）必须高于同羁绊非辅助凑数挂件（镜流）。"""
        import json

        meta_path = Path(get_data_dir()) / "ml" / "models" / "lineup_ranker.meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(float(meta["val_metrics"]["ndcg3"]), 0.95)
        self.assertGreaterEqual(float(meta["val_metrics"]["trap_avoid_rate"]), 0.99)

        pe = _fresh_engine()
        pe.main_bond = "连击"
        self.assertTrue(pe.enable_lineup_model(), "ONNX 阵容模型未能加载")
        scorer = pe.lineup_model_scorer
        self.assertIsNotNone(scorer)
        assert scorer is not None

        scores = scorer.score_candidates(
            board_roles=["阿格莱雅", "那刻夏"],
            bench_roles=[],
            candidate_roles=["星期日", "风堇", "刻律德菈", "藿藿", "镜流"],
            stage_plane=2,
            gold=35,
            current_pop=2,
            max_pop=6,
            main_bond="连击",
            support_bond="奇兽花园",
        )
        self.assertGreater(scores["星期日"], scores["镜流"], f"高共现核心辅助应高于非辅助挂件: {scores}")
        self.assertGreater(scores["风堇"], scores["镜流"], f"高共现生存辅助应高于非辅助挂件: {scores}")

    def test_reset_for_new_match_clears_lock_without_residue(self) -> None:
        pe = self._enable()
        pe.lineup_commitment.commit_guide(
            "g_reset",
            main_bond="欢愉",
            carry_roles=["砂金·戏浪"],
            final_roles=["砂金·戏浪", "银狼LV.999"],
            sibling_guide_ids=["g_reset_sibling"],
        )
        self.assertEqual(pe.get_locked_primary_carry(), "砂金·戏浪")
        scorer = pe.lineup_model_scorer
        assert scorer is not None
        before = scorer.score_candidates(
            board_roles=[],
            bench_roles=[],
            candidate_roles=["银狼LV.999"],
            stage_plane=1,
            main_bond="欢愉",
        )
        self.assertTrue(before)

        pe.reset_for_new_match()
        self.assertEqual(pe.get_locked_primary_carry(), "")
        self.assertEqual(pe.lineup_commitment.state.locked_guide_id, "")
        self.assertEqual(pe.lineup_commitment.state.sibling_guide_ids, [])
        self.assertEqual(pe.get_core_lineup_roles(), set())
        self.assertFalse(pe.is_locked_primary_carry("砂金·戏浪"))
        self.assertFalse(pe.is_unrelated_external_carry("波提欧"))
        self.assertEqual(dict(pe.get_lineup_commitment_snapshot()).get("locked_guide_id"), "")
        self.assertEqual(pe.active_guide_summary, {})

        after = scorer.score_candidates(
            board_roles=[],
            bench_roles=[],
            candidate_roles=["银狼LV.999"],
            stage_plane=1,
            main_bond="欢愉",
        )
        self.assertTrue(after)
        self.assertTrue(all(abs(v) <= 45.0 for v in after.values()))


class TestDatasetLockFeatures(unittest.TestCase):
    """训练样本自动派生 6 维锁定特征（零账号特征、零验证集泄漏）。"""

    def test_builder_derives_six_lock_features(self) -> None:
        guides = _make_guides()
        builder = LineupDatasetBuilder(samples_per_stage=4, negatives_per_group=4)
        ds = builder.build(guides, val_ratio=0.34)
        self.assertEqual(tuple(ds.feature_names[30:36]), NEW_FEATURES)
        self.assertEqual(ds.X_train.shape[1], 40)
        self.assertEqual(ds.X_val.shape[1], 40)
        self.assertTrue(set(ds.train_guide_ids).isdisjoint(set(ds.val_guide_ids)))
        for offset, name in enumerate(NEW_FEATURES):
            column = ds.X_train[:, 30 + offset]
            self.assertTrue((column >= 0.0).all() and (column <= 1.0).all(), name)
        stage_col = ds.X_train[:, 32]
        pos_stage = float(stage_col[ds.y_train > 0.5].mean()) if (ds.y_train > 0.5).any() else 0.0
        neg_stage = float(stage_col[ds.y_train < 0.5].mean()) if (ds.y_train < 0.5).any() else 0.0
        self.assertGreater(pos_stage, neg_stage)
        # 约 1/4 冷启动样本：保证锁定特征并非标签的完美复制（避免过拟合）
        self.assertLess(pos_stage, 1.0)

    def test_runtime_extractor_uses_live_lock_state(self) -> None:
        pe = _fresh_engine()
        pe.main_bond = "欢愉"
        pe.lineup_commitment.commit_guide(
            "g_live",
            main_bond="欢愉",
            carry_roles=["砂金·戏浪"],
            final_roles=["砂金·戏浪", "银狼LV.999"],
            stage_roles=["砂金·戏浪", "花火"],
        )
        extractor = LineupFeatureExtractor(policy_engine=pe)
        hot = dict(zip(FEATURE_NAMES, extractor.extract_candidate_features(
            board_roles=["砂金·戏浪"], bench_roles=[], candidate_role="银狼LV.999", stage_plane=1
        ).tolist()))
        cold = dict(zip(FEATURE_NAMES, extractor.extract_candidate_features(
            board_roles=["砂金·戏浪"], bench_roles=[], candidate_role="波提欧", stage_plane=1
        ).tolist()))
        self.assertEqual(hot["in_locked_guide_final"], 1.0)
        self.assertEqual(hot["shares_bond_with_primary_carry"], 1.0)
        self.assertEqual(hot["is_unrelated_external_carry"], 0.0)
        self.assertEqual(cold["in_locked_guide_final"], 0.0)
        self.assertEqual(cold["is_unrelated_external_carry"], 1.0)
        self.assertAlmostEqual(hot["board_carry_saturation"], 1.0 / 3.0, places=5)
        primary_vec = dict(zip(FEATURE_NAMES, extractor.extract_candidate_features(
            board_roles=[], bench_roles=[], candidate_role="砂金·戏浪", stage_plane=1
        ).tolist()))
        self.assertEqual(primary_vec["is_locked_primary_carry"], 1.0)


if __name__ == "__main__":
    unittest.main()
