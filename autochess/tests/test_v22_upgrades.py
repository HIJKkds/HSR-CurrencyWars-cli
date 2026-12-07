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

    def test_dreamweave_emblem_carry_dahlia_sparkle_end_to_end(self):
        """梦境交织星徽端到端验证：装备引擎优先给绝对主C、共舞弹窗选[主C+大丽花/花火]、58维推理模型强抬升大丽花与花火。"""
        import json
        from core.decision.board_ledger import BoardLedger
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.decision.equipment_engine import EquipmentManager
        from core.decision.lineup_model_scorer import LineupModelScorer
        from core.decision.mechanics.ledger_models import FieldSlotState, ItemSlotState
        from core.ml.feature_extractor import FEATURE_NAMES
        from core.state_machine.nodes.modals.dreamweave import collect_dreamweave_roles_and_weights

        pe = CurrencyWarPolicyEngine()

        # 1. 装备引擎：背包有梦境交织星徽时，优先给绝对主C（阿格莱雅）佩戴，而非塞给辅助（星期日）
        ledger_eq = BoardLedger()
        ledger_eq.round_num = 8
        ledger_eq.update_field_slot(0, role_name="阿格莱雅", star=2, is_occupied=True, equipped_items=[], row="front", center=(400, 420))
        ledger_eq.update_field_slot(1, role_name="星期日", star=2, is_occupied=True, equipped_items=[], row="front", center=(520, 420))
        ledger_eq.add_unassigned_item(ItemSlotState(slot_id=0, item_name="梦境交织星徽", center=(90, 320)))
        pe.lineup_commitment.state.locked_primary_carry = "阿格莱雅"
        eq_mgr = EquipmentManager()
        eq_actions = eq_mgr.plan_equipment_actions(ledger_eq, policy_engine=pe, require_two_frame_confirm=False)
        self.assertTrue(eq_actions, "应规划装备梦境交织星徽")
        self.assertEqual(eq_actions[0].get("item_name"), "梦境交织星徽")
        self.assertEqual(eq_actions[0].get("target_role"), "阿格莱雅")

        # 2. 状态机共舞弹窗：绝对主C佩戴梦境交织星徽后，权重排序 绝对主C(150) > 大丽花(115) > 花火(98) > 黑天鹅(75) > 长夜月(40)
        ledger_dw = BoardLedger()
        ledger_dw.update_field_slot(0, role_name="阿格莱雅", star=2, is_occupied=True, equipped_items=["梦境交织星徽"], row="front")
        ledger_dw.update_field_slot(1, role_name="大丽花", star=2, is_occupied=True, equipped_items=[], row="front")
        ledger_dw.update_field_slot(2, role_name="花火", star=2, is_occupied=True, equipped_items=[], row="front")
        dw_cfg = json.loads((Path(__file__).resolve().parents[1] / "data" / "dreamweave_weights.json").read_text(encoding="utf-8"))
        allowed, weights, default_w = collect_dreamweave_roles_and_weights(
            dw_cfg, policy_engine=pe, board_ledger=ledger_dw,
        )
        self.assertIn("阿格莱雅", allowed)
        self.assertGreater(weights.get("阿格莱雅", default_w), weights.get("大丽花", default_w))
        self.assertGreater(weights.get("大丽花", default_w), weights.get("花火", default_w))
        self.assertGreater(weights.get("花火", default_w), weights.get("黑天鹅", default_w))
        self.assertGreater(weights.get("黑天鹅", default_w), weights.get("长夜月", default_w))
        top2_with_dahlia = sorted(["阿格莱雅", "大丽花", "花火", "长夜月"], key=lambda r: weights.get(r, default_w), reverse=True)[:2]
        top2_with_sparkle = sorted(["阿格莱雅", "花火", "黑天鹅", "长夜月"], key=lambda r: weights.get(r, default_w), reverse=True)[:2]
        self.assertEqual(top2_with_dahlia, ["阿格莱雅", "大丽花"])
        self.assertEqual(top2_with_sparkle, ["阿格莱雅", "花火"])

        # 3. 58维特征提取器与实装 ONNX 推理模型：穿在主C（FieldSlotState.equipped_items）或背包均触发星徽条件增益
        scorer = LineupModelScorer(policy_engine=pe)
        self.assertTrue(scorer.is_available)
        board_with_obj = [
            FieldSlotState(slot_id=0, role_name="阿格莱雅", star=2, is_occupied=True, equipped_items=["梦境交织星徽", "高周波电锯"], row="front"),
            FieldSlotState(slot_id=1, role_name="星期日", star=2, is_occupied=True, equipped_items=[], row="front"),
            FieldSlotState(slot_id=2, role_name="风堇", star=2, is_occupied=True, equipped_items=[], row="front"),
            FieldSlotState(slot_id=3, role_name="昔涟", star=2, is_occupied=True, equipped_items=[], row="front"),
        ]
        board_no_obj = [
            FieldSlotState(slot_id=0, role_name="阿格莱雅", star=2, is_occupied=True, equipped_items=["高周波电锯"], row="front"),
            FieldSlotState(slot_id=1, role_name="星期日", star=2, is_occupied=True, equipped_items=[], row="front"),
            FieldSlotState(slot_id=2, role_name="风堇", star=2, is_occupied=True, equipped_items=[], row="front"),
            FieldSlotState(slot_id=3, role_name="昔涟", star=2, is_occupied=True, equipped_items=[], row="front"),
        ]
        feats_on = scorer._extractor.extract_batch(
            board_with_obj, [], ["大丽花", "花火"], stage_plane=2, stage_code="2-5", gold=30, hp=80, current_pop=4, max_pop=6,
        )
        self.assertEqual(feats_on[0, FEATURE_NAMES.index("has_emblem_for_cand_bond")], 1.0)
        self.assertEqual(feats_on[0, FEATURE_NAMES.index("field_triggers_useful_bp")], 1.0)
        self.assertEqual(feats_on[0, FEATURE_NAMES.index("is_unrelated_external_carry")], 0.0)

        cands = ["大丽花", "花火", "长夜月", "黑天鹅", "真珠"]
        sc_on = scorer.score_candidates(board_with_obj, [], cands, stage_plane=2, stage_code="2-5", gold=30, hp=80, current_pop=4, max_pop=6)
        sc_bag = scorer.score_candidates(board_no_obj, [], cands, stage_plane=2, stage_code="2-5", gold=30, hp=80, current_pop=4, max_pop=6, items=["梦境交织星徽"])
        sc_no = scorer.score_candidates(board_no_obj, [], cands, stage_plane=2, stage_code="2-5", gold=30, hp=80, current_pop=4, max_pop=6)

        self.assertGreater(sc_on["大丽花"], sc_no["大丽花"] + 20.0)
        self.assertGreater(sc_bag["大丽花"], sc_no["大丽花"] + 20.0)
        self.assertGreater(sc_on["花火"], sc_no["花火"] + 10.0)
        self.assertGreater(sc_on["大丽花"], sc_on["花火"])
        self.assertGreater(sc_on["花火"], sc_on["长夜月"])
        self.assertGreater(sc_on["大丽花"], sc_on["黑天鹅"])


if __name__ == "__main__":
    unittest.main()
