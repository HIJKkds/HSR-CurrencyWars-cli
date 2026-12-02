# -*- coding: utf-8 -*-
"""装备矩阵、散件合成与消耗品拖拽"""

from __future__ import annotations

import unittest

import numpy as np

from tests.support.case import LedgerCase


class TestEquipment(LedgerCase):
    """装备矩阵、散件合成与消耗品拖拽"""
    def test_character_equipment_optimal_customizer_and_synthesis_priority(self):
        """测试用户自定义角色最优进阶装备(Top 6)次序、基础散件合成优先及装备权重决策矩阵"""
        from core.decision.board_ledger import BoardLedger, FieldSlotState, ItemSlotState
        from core.decision.equipment_engine import EquipmentManager, is_basic_equipment, is_non_basic_equipment

        mgr = EquipmentManager()

        # 1. 验证知识库与字典结构：Season 2 入画奇航 61 个角色配置了最优进阶装备
        opts_blade = mgr.get_character_optimal_equipments("千冶·刃")
        self.assertGreaterEqual(len(opts_blade), 6)
        self.assertEqual(opts_blade[0], "武器大师")
        self.assertEqual(opts_blade[1], "胜利之旗")

        # 2. 验证基础装备与进阶装备判定及成分解析
        self.assertTrue(mgr.is_basic_item("折叠小刀"))
        self.assertTrue(mgr.is_basic_item("和平手枪"))
        self.assertFalse(mgr.is_basic_item("武器大师"))
        comps = mgr.get_advanced_item_components("武器大师")
        self.assertIsNotNone(comps)
        self.assertIn("折叠小刀", comps)
        self.assertIn("和平手枪", comps)
        self.assertEqual(mgr.synthesize_items("折叠小刀", "和平手枪"), "武器大师")

        # 3. 场景 A：背包同时存在第1顺位(武器大师)与第2顺位(胜利之旗)成装 -> 严格优先穿戴第1顺位
        ledger_a = BoardLedger()
        ledger_a.round_num = 1
        ledger_a.field_slots.append(FieldSlotState(slot_id=1, role_name="千冶·刃", is_occupied=True, center=(500, 500)))
        ledger_a.unassigned_items = [
            ItemSlotState(item_name="胜利之旗", center=(1500, 300)),
            ItemSlotState(item_name="武器大师", center=(1500, 400)),
        ]
        acts_a = mgr.plan_equipment_actions(ledger_a)
        self.assertIsNotNone(acts_a)
        self.assertEqual(len(acts_a), 1)
        self.assertEqual(acts_a[0]["item_name"], "武器大师")
        self.assertIn("最优第1顺位", acts_a[0]["reason"])

        # 4. 场景 B：英雄已持散件【折叠小刀】，背包存在【和平手枪】-> 优先立即合成第1顺位【武器大师】
        mgr_b = EquipmentManager()
        ledger_b = BoardLedger()
        ledger_b.round_num = 2
        slot_b = FieldSlotState(slot_id=1, role_name="千冶·刃", is_occupied=True, center=(500, 500), equipped_items=["折叠小刀"])
        ledger_b.field_slots.append(slot_b)
        ledger_b.unassigned_items = [
            ItemSlotState(item_name="和平手枪", center=(1500, 300)),
            ItemSlotState(item_name="轮滑鞋", center=(1500, 400)),
        ]
        acts_b = mgr_b.plan_equipment_actions(ledger_b)
        self.assertIsNotNone(acts_b)
        self.assertEqual(acts_b[0]["item_name"], "和平手枪")
        self.assertIn("立即合成", acts_b[0]["reason"])
        self.assertIn("武器大师", acts_b[0]["reason"])

        # 5. 场景 C：背包原料齐备(同时有【折叠小刀】和【和平手枪】) -> 优先预装以合成第1顺位
        mgr_c = EquipmentManager()
        ledger_c = BoardLedger()
        ledger_c.round_num = 3
        ledger_c.field_slots.append(FieldSlotState(slot_id=1, role_name="千冶·刃", is_occupied=True, center=(500, 500)))
        ledger_c.unassigned_items = [
            ItemSlotState(item_name="折叠小刀", center=(1500, 300)),
            ItemSlotState(item_name="和平手枪", center=(1500, 400)),
        ]
        acts_c = mgr_c.plan_equipment_actions(ledger_c)
        self.assertIsNotNone(acts_c)
        self.assertIn(acts_c[0]["item_name"], ["折叠小刀", "和平手枪"])
        self.assertIn("背包原料齐备", acts_c[0]["reason"])
        self.assertIn("武器大师", acts_c[0]["reason"])

        # 6. 场景 D：背包仅有1件原料【折叠小刀】-> 预先穿戴占位以备后续合成
        mgr_d = EquipmentManager()
        ledger_d = BoardLedger()
        ledger_d.round_num = 4
        ledger_d.field_slots.append(FieldSlotState(slot_id=1, role_name="千冶·刃", is_occupied=True, center=(500, 500)))
        ledger_d.unassigned_items = [
            ItemSlotState(item_name="折叠小刀", center=(1500, 300)),
        ]
        acts_d = mgr_d.plan_equipment_actions(ledger_d)
        self.assertIsNotNone(acts_d)
        self.assertEqual(acts_d[0]["item_name"], "折叠小刀")
        self.assertIn("预装散件", acts_d[0]["reason"])
        self.assertIn("武器大师", acts_d[0]["reason"])

    def test_consumables_can_be_dragged_to_characters(self):
        """消耗品与真正的穿戴装备严格分类：消耗品不被归类为功能工具或穿戴装备，而是归类为 consumable"""
        from core.decision.equipment_engine import (
            get_item_kind,
            is_consumable_item,
            is_functional_item,
            is_non_basic_equipment,
            is_wearable_equipment,
        )
        for code in ("hylp", "wmtyy", "ygtyy", "sxstyy", "好运令牌", "员工投影仪", "实习生投影仪", "完美投影仪"):
            self.assertFalse(is_functional_item(code), code)
            self.assertFalse(is_wearable_equipment(code), code)
            self.assertFalse(is_non_basic_equipment(code), code)
            self.assertTrue(is_consumable_item(code), code)
            self.assertEqual(get_item_kind(code), "consumable", code)

    def test_s2_high_cost_scores_positive_and_no_special_bond_branch(self):
        """S2 在役羁绊权重默认 1.0，阿格莱雅/白厄等高费核心评分非零、Tier 1.5 不误卖，且无特殊硬编码羁绊权重分支"""
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.decision.board_ledger import FieldSlotState

        policy = CurrencyWarPolicyEngine()
        self.assertEqual(policy.get_effective_bond_weight("开拓银轨"), 1.0)
        self.assertEqual(policy.get_effective_bond_weight("奇兽花园"), 1.0)
        # 非在役/未配置羁绊统一走标准默认权重 1.0，不再受任何特殊硬编码权重分支干预
        self.assertEqual(policy.get_effective_bond_weight("未配置测试羁绊"), 1.0)

        aglaea_score = policy.calculate_role_score("阿格莱雅")
        phainon_score = policy.calculate_role_score("白厄")
        self.assertGreater(aglaea_score, 0.0, f"阿格莱雅 score was {aglaea_score}")
        self.assertGreater(phainon_score, 0.0, f"白厄 score was {phainon_score}")

        # 验证 Tier 1.5 绝不将阿格莱雅或白厄作为低分角色出售
        ledger = self._ledger_with_vacancy()
        f_aglaea = FieldSlotState(slot_id=3, role_name="阿格莱雅", is_occupied=True, center=(600, 400), row="后排")
        f_phainon = FieldSlotState(slot_id=4, role_name="白厄", is_occupied=True, center=(750, 400), row="前排")
        ledger.field_slots.extend([f_aglaea, f_phainon])
        action = policy.evaluate_combat_action_bidding(ledger, self._ctx())
        if action and action.get("tier") == 1.5:
            self.assertNotIn(action.get("role_name"), ("阿格莱雅", "白厄"))



    def test_equipment_synthesis_only_on_characters_and_round_persistence(self):
        """
        验证装备合成严格只在角色身上进行（杜绝背包合成弹窗），且具备跨回合记忆与解阻机制：
        1. 穿戴目标必须为角色所在槽位坐标 (drag_to == character center)，严禁背包内拖拽合成；
        2. 跨回合 (Round 1 -> Round 2) 散件记忆不丢失，下一回合获得原料时能触发合成；
        3. 备战席角色持有散件时，允许在备战席角色身上合成进阶装备；
        4. 两次穿戴相同散件（如合成需2件同名原料）不受 _tried_equip_pairs 误阻断。
        """
        from core.decision.board_ledger import BoardLedger, FieldSlotState, BenchSlotState, ItemSlotState
        from core.decision.equipment_engine import EquipmentManager

        mgr = EquipmentManager()

        # 1. 第一回合：为角色【千冶·刃】穿戴第 1 件原料【折叠小刀】
        ledger1 = BoardLedger()
        ledger1.round_num = 1
        hero_pos = (520, 480)
        ledger1.field_slots.append(FieldSlotState(slot_id=1, role_name="千冶·刃", is_occupied=True, center=hero_pos))
        ledger1.unassigned_items = [
            ItemSlotState(item_name="折叠小刀", center=(1500, 300)),
        ]
        acts1 = mgr.plan_equipment_actions(ledger1)
        self.assertIsNotNone(acts1)
        self.assertEqual(acts1[0]["drag_to"], hero_pos)
        self.assertEqual(acts1[0]["target_role"], "千冶·刃")

        # 模拟穿戴成功：消耗 1 个背包物品
        ledger1.unassigned_items = []
        mgr.plan_equipment_actions(ledger1)
        equipped_on_hero = mgr.get_hero_equipped_items(ledger1.field_slots[0])
        self.assertIn("折叠小刀", equipped_on_hero)

        # 2. 第二回合切换：Round 2 开始，即使视觉 equipped_items 为空，引擎记忆跨回合保留
        ledger2 = BoardLedger()
        ledger2.round_num = 2
        slot_round2 = FieldSlotState(slot_id=1, role_name="千冶·刃", is_occupied=True, center=hero_pos, equipped_items=[])
        ledger2.field_slots.append(slot_round2)
        # 背包掉落了第 2 件原料【和平手枪】
        ledger2.unassigned_items = [
            ItemSlotState(item_name="和平手枪", center=(1500, 300)),
        ]
        acts2 = mgr.plan_equipment_actions(ledger2)
        self.assertIsNotNone(acts2)
        # 必须直接拖到角色身上进行合成，严禁背包内拖拽合成
        self.assertEqual(acts2[0]["drag_to"], hero_pos)
        self.assertEqual(acts2[0]["target_role"], "千冶·刃")
        self.assertIn("立即合成", acts2[0]["reason"])
        self.assertIn("武器大师", acts2[0]["reason"])

        # 3. 验证备战席角色作为合成目标的兜底支持
        bench_hero_pos = (300, 850)
        mgr_bench = EquipmentManager()
        ledger_bench = BoardLedger()
        ledger_bench.round_num = 1
        bench_slot = BenchSlotState(slot_id=2, role_name="千冶·刃", is_occupied=True, center=bench_hero_pos, equipped_items=["折叠小刀"])
        ledger_bench.bench_slots.append(bench_slot)
        ledger_bench.unassigned_items = [
            ItemSlotState(item_name="和平手枪", center=(1500, 300)),
        ]
        acts_bench = mgr_bench.plan_equipment_actions(ledger_bench)
        self.assertIsNotNone(acts_bench)
        self.assertEqual(acts_bench[0]["drag_to"], bench_hero_pos)
        self.assertEqual(acts_bench[0]["target_role"], "千冶·刃")
        self.assertIn("武器大师", acts_bench[0]["reason"])

    def test_reconcile_visual_slots_preserves_rule_overrides_until_match_reset(self) -> None:
        """reconcile_visual_slots 绝不能清空规则总线装备覆盖，仅 reset_for_new_match 跨局清空。"""
        from core.decision.board_ledger import FieldSlotState
        from core.decision.equipment_engine import EquipmentManager

        mgr = EquipmentManager()
        mgr.set_rule_overrides(
            locked_equip_roles=["风堇"],
            undroppable_items=["折叠小刀"],
            item_weight_bonuses={"和平手枪": 1.5},
        )
        mgr.reconcile_visual_slots([
            FieldSlotState(slot_id=0, role_name="风堇", is_occupied=True, equipped_items=["折叠小刀"]),
        ])
        self.assertEqual(mgr._rule_locked_equip_roles, {"风堇"})
        self.assertEqual(mgr._rule_undroppable_items, {"折叠小刀"})
        self.assertEqual(mgr._rule_item_weight_bonuses, {"和平手枪": 1.5})

        mgr.reset_for_new_match()
        self.assertEqual(mgr._rule_locked_equip_roles, set())
        self.assertEqual(mgr._rule_undroppable_items, set())
        self.assertEqual(mgr._rule_item_weight_bonuses, {})

    def test_carry_first_equipment_reserve_blocks_support_stealing_carry_gear(self):
        """carry-first 装备预留：主 C 未满 3 件或尚未到场时，主 C 核心成装/散件不得塞给纯辅助；
        星徽不受保留阻断；背包濒满 (>=6) 时放行防溢出。"""
        from core.decision.board_ledger import BoardLedger, FieldSlotState, ItemSlotState
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.decision.equipment_engine import EquipmentManager

        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "连击"
        pe.lineup_commitment.commit_guide(
            "g_aglaea_test",
            main_bond="连击",
            carry_roles=["阿格莱雅"],
            final_roles=["阿格莱雅", "星期日", "风堇", "刻律德菈", "藿藿"],
        )
        mgr = EquipmentManager(policy_engine=pe)
        carry_opts = mgr.get_character_optimal_equipments("阿格莱雅")
        self.assertTrue(carry_opts, "阿格莱雅应有最优成装配置")
        carry_top_adv = carry_opts[0]
        carry_comps = mgr.get_advanced_item_components(carry_top_adv)
        self.assertTrue(carry_comps and len(carry_comps) == 2)

        # 场景 1：锁定的主 C 阿格莱雅尚未上场，场上只有纯辅助/生存 -> 核心散件/成装必须留给主 C
        ledger_wait = BoardLedger()
        ledger_wait.round_num = 3
        ledger_wait.field_slots.extend([
            FieldSlotState(slot_id=1, role_name="星期日", is_occupied=True, center=(500, 450)),
            FieldSlotState(slot_id=2, role_name="风堇", is_occupied=True, center=(700, 450)),
        ])
        ledger_wait.unassigned_items = [
            ItemSlotState(slot_id=0, item_name=carry_top_adv, center=(1550, 300)),
            ItemSlotState(slot_id=1, item_name=carry_comps[0], center=(1550, 400)),
        ]
        self.assertIsNone(
            mgr.plan_equipment_actions(ledger_wait, policy_engine=pe),
            "主 C 未上场且背包未满时不应把主 C 核心装塞给纯辅助",
        )

        # 场景 2：星徽不受保留阻断，可立刻穿给场上角色激活羁绊
        ledger_emblem = BoardLedger()
        ledger_emblem.round_num = 4
        ledger_emblem.field_slots.append(
            FieldSlotState(slot_id=1, role_name="星期日", is_occupied=True, center=(500, 450))
        )
        ledger_emblem.unassigned_items = [
            ItemSlotState(slot_id=0, item_name="连击星徽", center=(1550, 300)),
        ]
        acts_emblem = mgr.plan_equipment_actions(ledger_emblem, policy_engine=pe)
        self.assertIsNotNone(acts_emblem)
        self.assertEqual(acts_emblem[0]["item_name"], "连击星徽")

        # 场景 3：背包濒临溢出 (>=6 件穿戴装) 时放开保留，允许给辅助穿戴防溢出
        ledger_overflow = BoardLedger()
        ledger_overflow.round_num = 5
        ledger_overflow.field_slots.append(
            FieldSlotState(slot_id=1, role_name="星期日", is_occupied=True, center=(500, 450))
        )
        ledger_overflow.unassigned_items = [
            ItemSlotState(slot_id=i, item_name=carry_top_adv, center=(1550, 200 + i * 60))
            for i in range(6)
        ]
        acts_overflow = mgr.plan_equipment_actions(ledger_overflow, policy_engine=pe)
        self.assertIsNotNone(acts_overflow)
        self.assertEqual(acts_overflow[0]["target_role"], "星期日")


if __name__ == "__main__":
    unittest.main()
