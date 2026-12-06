# -*- coding: utf-8 -*-
"""v2.2 升级专项回归测试：精确扣血、装备限定/扳手/卖出回收、账号星魂动态响应、白厄禁选与 58 维双头 ONNX。"""
from __future__ import annotations

import ctypes
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

if not hasattr(ctypes, "WinDLL"):
    ctypes.WinDLL = MagicMock()
    ctypes.windll = MagicMock()

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "autochess"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)


class TestV22Upgrades(unittest.TestCase):
    def test_equipment_restrictions_exclusive_unique_and_hotel_dishes(self):
        from core.decision.equipment_engine import EquipmentManager
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine

        pe = CurrencyWarPolicyEngine()
        em = EquipmentManager(policy_engine=pe)
        # 1. 银狼骇客改件仅限银狼LV.999 / 银狼
        self.assertTrue(em.can_equip_item_on_role("分身墨镜", "银狼LV.999", policy_engine=pe))
        self.assertFalse(em.can_equip_item_on_role("分身墨镜", "绯英", policy_engine=pe))
        self.assertFalse(em.can_equip_item_on_role("管理员手⬛？！", "那刻夏", policy_engine=pe))
        # 2. 帕姆王专属模块仅限帕姆王
        self.assertTrue(em.can_equip_item_on_role("超载能源模块", "帕姆王", policy_engine=pe))
        self.assertFalse(em.can_equip_item_on_role("超载能源模块", "瓦尔特", policy_engine=pe))
        # 3. 黄金大饭店菜品无穿戴者羁绊硬锁（1/2费常规角色可穿明星苏乐达）
        self.assertTrue(em.can_equip_item_on_role("明星苏乐达", "那刻夏", policy_engine=pe))
        # 4. 唯一装备同角色不可双穿（含特权版）
        self.assertFalse(em.can_equip_item_on_role("蓄能帆", "花火", policy_engine=pe, equipped_items=["蓄能帆"]))
        self.assertFalse(em.can_equip_item_on_role("蓄能帆·特权", "花火", policy_engine=pe, equipped_items=["蓄能帆"]))
        self.assertTrue(em.can_equip_item_on_role("火力风暴潮", "绯英", policy_engine=pe, equipped_items=["火力风暴潮"]))
        # 5. 羁绊星徽不可重复且不可穿戴自身原生已有羁绊
        self.assertFalse(em.can_equip_item_on_role("欢愉星徽", "爻光", policy_engine=pe))
        self.assertFalse(em.can_equip_item_on_role("连击星徽", "花火", policy_engine=pe, equipped_items=["连击星徽"]))

    def test_wrench_evicts_support_gear_on_carry_and_skips_planned_sell(self):
        from core.decision.equipment_reforge_engine import EquipmentReforgeEngine, ReforgeActionType

        eng = EquipmentReforgeEngine()
        # 1. 过渡角色标记 planned_for_sell=True 时，禁止浪费拆装扳手（留给卖出直接回收）
        dec_skip = eng.plan_reforge_and_detachment(
            bag_items=[{"item_name": "拆装扳手", "slot_id": 0}],
            field_units=[
                {"role_name": "绯英", "slot_id": 1, "equipped_items": []},
                {"role_name": "万敌", "slot_id": 2, "equipped_items": ["火力风暴潮"], "planned_for_sell": True},
            ],
            main_carry_name="绯英",
            desired_completed_items=["火力风暴潮", "永动机"],
            round_num=5,
        )
        self.assertEqual(dec_skip.action_type, ReforgeActionType.NONE)

        # 2. 主C误穿纯辅助装（信心注入器）时，即使背包暂无新成装，也立即触发拆装扳手卸下
        dec_fix = eng.plan_reforge_and_detachment(
            bag_items=[{"item_name": "拆装扳手", "slot_id": 0}],
            field_units=[
                {"role_name": "绯英", "slot_id": 1, "equipped_items": ["信心注入器"]},
                {"role_name": "花火", "slot_id": 2, "equipped_items": []},
            ],
            main_carry_name="绯英",
            desired_completed_items=["火力风暴潮", "永动机"],
            round_num=6,
        )
        self.assertEqual(dec_fix.action_type, ReforgeActionType.USE_WRENCH_DETACH)
        self.assertEqual(dec_fix.target_role_name, "绯英")

    def test_account_profile_v22_power_spikes_and_studio_io(self):
        from core.season.lineup_codec import RoleAccountStatus, UserAccountProfile
        from web import studio_io

        prof = UserAccountProfile(
            enabled=True,
            high_eidolon_threshold=2,
            characters={
                "景元": RoleAccountStatus(owned=True, eidolon=0, qiyuan_eidolon=True, investment_score=1.1),
                "流萤": RoleAccountStatus(owned=True, eidolon=2, qiyuan_eidolon=False, investment_score=1.1),
                "千冶·刃": RoleAccountStatus(owned=True, eidolon=2, qiyuan_eidolon=False, investment_score=1.1),
                "丹恒·饮月": RoleAccountStatus(owned=True, eidolon=2, qiyuan_eidolon=True, investment_score=1.2),
            },
        )
        self.assertTrue(prof.is_bond_unlocked_by_account("击破"))
        self.assertTrue(prof.allows_frontrow_carry("千冶·刃"))
        self.assertGreater(prof.compute_account_multiplier("景元"), 1.5)
        # 丹恒·饮月仅绝对主C生效，非主C返回 1.0
        self.assertEqual(prof.compute_account_multiplier("丹恒·饮月", is_primary_carry=False), 1.0)
        self.assertGreater(prof.compute_account_multiplier("丹恒·饮月", is_primary_carry=True), 1.8)
        summary = prof.build_agent_prompt_summary()
        self.assertIn("解锁[击破]羁绊", summary)
        self.assertIn("可前排主C", summary)

        # Studio IO 读写闭环测试
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            res = studio_io.save_module_config(
                "account_profile",
                {"enabled": True, "high_eidolon_threshold": 2, "characters": {"景元": {"owned": True, "eidolon": 0, "qiyuan_eidolon": True}}},
                project_root=Path(tmp),
            )
            self.assertEqual(res["count"], 1)
            loaded = studio_io.load_module_config("account_profile", project_root=Path(tmp))
            self.assertTrue(loaded["characters"]["景元"]["qiyuan_eidolon"])

    def test_v22_onnx_model_responds_to_account_overrides_and_bans_phainon(self):
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.decision.lineup_model_scorer import LineupModelScorer
        from core.season.lineup_codec import RoleAccountStatus, UserAccountProfile

        pe = CurrencyWarPolicyEngine()
        scorer = LineupModelScorer(policy_engine=pe)
        self.assertTrue(scorer.is_available)
        self.assertEqual(scorer._meta.get("schema_version"), "2.2")
        self.assertLessEqual(int(scorer._meta.get("param_count", 0)), 2_000_000)

        # 1. 全试用下，欢愉体系+火力风暴潮：绯英与风堇应高于白厄
        res_trial = scorer.score_candidates(
            board_roles=["爻光", "花火", "真珠"],
            bench_roles=[],
            candidate_roles=["绯英", "风堇", "白厄"],
            stage_plane=2, stage_code="2-4", gold=35, hp=65,
            items=["火力风暴潮"],
        )
        self.assertGreater(res_trial["绯英"], res_trial["白厄"])
        self.assertGreater(res_trial["风堇"], res_trial["白厄"])

        # 2. 开启奇缘星魂景元后，模型对景元的推理打分实时抬升
        base_jy = scorer.score_candidates(
            board_roles=["花火", "寒鸦", "白露"], bench_roles=[], candidate_roles=["景元", "白厄"],
            stage_plane=2, stage_code="2-2", gold=30, hp=80,
        )["景元"]
        pe.set_account_profile(UserAccountProfile(
            enabled=True,
            characters={"景元": RoleAccountStatus(owned=True, eidolon=2, qiyuan_eidolon=True, investment_score=1.3)},
        ))
        boosted_jy = scorer.score_candidates(
            board_roles=["花火", "寒鸦", "白露"], bench_roles=[], candidate_roles=["景元", "白厄"],
            stage_plane=2, stage_code="2-2", gold=30, hp=80,
        )["景元"]
        self.assertGreater(boosted_jy, base_jy)


if __name__ == "__main__":
    unittest.main()
