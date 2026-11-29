# -*- coding: utf-8 -*-
"""
回归测试：覆盖用户提出的三项核心需求
1. 装备内部细分类（穿戴装备 vs 消耗品 vs 武装箱 vs 工具）与消耗品目标角色约束（员工投影仪<=3费、实习生投影仪<=1费等）
2. 取消主羁绊全员乘数加权，改为仅为主羁绊的主 C 加分
3. 特殊多选状态强制 OCR 识别 slot_shop 与弹窗标题栏（精准区分翡翠黑市与其他多选），不认识的状态兜底选择最左侧卡片
"""
from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import numpy as np

from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState, ItemSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import (
    EquipmentManager,
    get_consumable_constraints,
    get_item_kind,
    is_clickable_special_item,
    is_consumable_item,
    is_functional_item,
    is_non_basic_equipment,
    is_wearable_equipment,
)
from core.infra.action import ActionExecutor
from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.special_multi_select_node import SpecialMultiSelectStateNode
from core.state_machine.scorer import MultiModalScorer


class TestEquipmentAndConsumableClassification(unittest.TestCase):
    """需求 1：装备内部细分类与消耗品目标角色限制"""

    def test_item_kind_classification(self) -> None:
        # 真正的穿戴装备（含基础、进阶、特权、星徽、黄金大饭店穿戴料理）
        for eq in ("折叠小刀", "武器大师", "武器大师·特权", "欢愉星徽", "红烧狮子头", "坍缩奇点"):
            self.assertEqual(get_item_kind(eq), "equipment", eq)
            self.assertTrue(is_wearable_equipment(eq), eq)
            self.assertFalse(is_consumable_item(eq), eq)

        # 消耗品（与穿戴装备严格区分，不计入 3 件穿戴槽位上限）
        for cons in ("员工投影仪", "ygtyy", "实习生投影仪", "sxstyy", "完美投影仪", "wmtyy", "好运令牌", "hylp", "幻月·主角光环", "zjgh", "奇美拉投影仪", "qmltyy"):
            self.assertEqual(get_item_kind(cons), "consumable", cons)
            self.assertTrue(is_consumable_item(cons), cons)
            self.assertFalse(is_wearable_equipment(cons), cons)
            self.assertFalse(is_non_basic_equipment(cons), cons)
            self.assertFalse(is_functional_item(cons), cons)

        # 可点击武装箱/聘用书
        for box in ("简易武装箱", "特权武装箱", "阿哈·简易武装箱", "星徽秘典", "5费聘用书"):
            self.assertEqual(get_item_kind(box), "clickable_box", box)
            self.assertTrue(is_clickable_special_item(box), box)
            self.assertFalse(is_wearable_equipment(box), box)

        # 工具/杂项
        for tool in ("拆装扳手", "冶金炉", "千星特权卡", "qxtqk", "黄金垃圾袋", "hjljd", "财富", "cf"):
            self.assertEqual(get_item_kind(tool), "tool", tool)
            self.assertTrue(is_functional_item(tool), tool)
            self.assertFalse(is_wearable_equipment(tool), tool)

    def test_staff_projector_only_targets_cost_le_3_and_skips_high_cost(self) -> None:
        """员工投影仪（ygtyy）只能复制 3 费及以下角色，严禁拖向 4/5 费角色或特殊实体阿哈"""
        pe = CurrencyWarPolicyEngine()
        mgr = EquipmentManager(policy_engine=pe)

        c = get_consumable_constraints("员工投影仪")
        self.assertIsNotNone(c)
        self.assertEqual(c["max_cost"], 3)

        self.assertFalse(mgr.can_use_consumable_on_role("员工投影仪", "阿格莱雅", policy_engine=pe))  # 5费
        self.assertFalse(mgr.can_use_consumable_on_role("ygtyy", "姬子·启行", policy_engine=pe))  # 4费
        self.assertFalse(mgr.can_use_consumable_on_role("ygtyy", "星神★阿哈", policy_engine=pe))  # 特殊实体
        self.assertTrue(mgr.can_use_consumable_on_role("员工投影仪", "飞霄", policy_engine=pe))  # 3费
        self.assertTrue(mgr.can_use_consumable_on_role("ygtyy", "瓦尔特", policy_engine=pe))  # 1费

        # 场景 A：场上同时有 5 费阿格莱雅（即使分更高）、3 费飞霄（已满 3 件装备！）与 1 费瓦尔特 -> 选中 3 费飞霄
        ledger = BoardLedger()
        ledger.round_num = 1
        ledger.field_slots = [
            FieldSlotState(slot_id=1, role_name="阿格莱雅", is_occupied=True, center=(400, 400)),
            FieldSlotState(
                slot_id=2,
                role_name="飞霄",
                is_occupied=True,
                center=(600, 400),
                equipped_items=["武器大师", "胜利之旗", "追逐星辰"],
            ),
            FieldSlotState(slot_id=3, role_name="瓦尔特", is_occupied=True, center=(800, 400)),
        ]
        ledger.bench_slots = [
            BenchSlotState(slot_id=1, role_name="", is_occupied=False, center=(300, 850)),
        ]
        ledger.unassigned_items = [ItemSlotState(item_name="ygtyy", center=(1600, 350))]

        pe.main_bond = "奇兽花园"  # 让阿格莱雅评分达到 300.0，测试消耗品是否仍严格排除 5 费
        acts = mgr.plan_equipment_actions(ledger, policy_engine=pe)
        self.assertIsNotNone(acts)
        self.assertEqual(acts[0]["target_role"], "飞霄")
        self.assertEqual(acts[0]["item_kind"], "consumable")
        # 消耗品不得污染角色的穿戴装备列表
        self.assertNotIn("ygtyy", mgr.get_hero_equipped_items(ledger.field_slots[1]))

        # 场景 B：场上只有 4/5 费角色 -> 员工投影仪不得盲拖，直接返回 None
        mgr_b = EquipmentManager(policy_engine=pe)
        ledger_b = BoardLedger()
        ledger_b.field_slots = [
            FieldSlotState(slot_id=1, role_name="阿格莱雅", is_occupied=True, center=(400, 400)),
            FieldSlotState(slot_id=2, role_name="姬子·启行", is_occupied=True, center=(600, 400)),
        ]
        ledger_b.unassigned_items = [ItemSlotState(item_name="员工投影仪", center=(1600, 350))]
        self.assertIsNone(mgr_b.plan_equipment_actions(ledger_b, policy_engine=pe))

        # 场景 C：备战席已满 -> 投影仪需要备战席空位，暂缓使用返回 None
        mgr_c = EquipmentManager(policy_engine=pe)
        ledger_c = BoardLedger()
        ledger_c.field_slots = [
            FieldSlotState(slot_id=1, role_name="飞霄", is_occupied=True, center=(600, 400)),
        ]
        ledger_c.bench_slots = [
            BenchSlotState(slot_id=i, role_name="瓦尔特", is_occupied=True, center=(200 + i * 80, 850))
            for i in range(1, 5)
        ]
        ledger_c.unassigned_items = [ItemSlotState(item_name="员工投影仪", center=(1600, 350))]
        self.assertIsNone(mgr_c.plan_equipment_actions(ledger_c, policy_engine=pe))

    def test_intern_projector_only_targets_1_cost_and_widget_consumables_skipped(self) -> None:
        """实习生投影仪（sxstyy）只能复制 1 费角色；奇美拉投影仪仅作用于控件不拖向角色"""
        pe = CurrencyWarPolicyEngine()
        mgr = EquipmentManager(policy_engine=pe)

        self.assertTrue(mgr.can_use_consumable_on_role("实习生投影仪", "瓦尔特", policy_engine=pe))  # 1费
        self.assertFalse(mgr.can_use_consumable_on_role("sxstyy", "云璃", policy_engine=pe))  # 2费
        self.assertFalse(mgr.can_use_consumable_on_role("实习生投影仪", "飞霄", policy_engine=pe))  # 3费
        self.assertFalse(mgr.can_use_consumable_on_role("奇美拉投影仪", "瓦尔特", policy_engine=pe))

        # 仅 2/3 费角色在场 -> 实习生投影仪跳过
        ledger = BoardLedger()
        ledger.field_slots = [
            FieldSlotState(slot_id=1, role_name="云璃", is_occupied=True, center=(500, 400)),
            FieldSlotState(slot_id=2, role_name="飞霄", is_occupied=True, center=(700, 400)),
        ]
        ledger.unassigned_items = [ItemSlotState(item_name="sxstyy", center=(1600, 350))]
        self.assertIsNone(mgr.plan_equipment_actions(ledger, policy_engine=pe))

        # 加入 1 费瓦尔特 -> 精准作用于瓦尔特
        ledger.field_slots.append(FieldSlotState(slot_id=3, role_name="瓦尔特", is_occupied=True, center=(900, 400)))
        acts = mgr.plan_equipment_actions(ledger, policy_engine=pe)
        self.assertIsNotNone(acts)
        self.assertEqual(acts[0]["target_role"], "瓦尔特")

        # 开拓·员工投影仪限定 3 费及以下且拥有【开拓银轨】羁绊
        self.assertTrue(mgr.can_use_consumable_on_role("开拓·员工投影仪", "三月七", policy_engine=pe))
        self.assertFalse(mgr.can_use_consumable_on_role("开拓·员工投影仪", "飞霄", policy_engine=pe))
        self.assertFalse(mgr.can_use_consumable_on_role("开拓·员工投影仪", "姬子·启行", policy_engine=pe))  # 4费

        # 专属装备约束：超载能源模块仅限帕姆王穿戴
        self.assertTrue(mgr.can_equip_item_on_role("超载能源模块", "帕姆王", policy_engine=pe))
        self.assertFalse(mgr.can_equip_item_on_role("超载能源模块", "阿格莱雅", policy_engine=pe))


class TestMainBondMainCarryOnlyBonus(unittest.TestCase):
    """需求 2：主羁绊全员加权取消，仅为主羁绊主 C 加分"""

    def test_no_blanket_main_bond_multiplier_only_carry_boosted(self) -> None:
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "开拓银轨"
        pe.support_bond = ""

        # 1. 主羁绊与副羁绊乘数均已取消（均为 1.0）
        self.assertEqual(pe.get_effective_bond_weight("开拓银轨"), 1.0)
        pe.secondary_bonds = ["千星商会"]
        self.assertEqual(pe.get_effective_bond_weight("千星商会"), 1.0)

        # 2. 主羁绊普通成员仅获得克制/不夸张的适度加分（135.0），远低于过去 500.0 暴涨
        self.assertFalse(pe.is_main_bond_carry("三月七"))
        self.assertFalse(pe.is_main_bond_carry("瓦尔特"))
        self.assertEqual(pe.calculate_role_score("三月七"), 135.0)
        self.assertEqual(pe.calculate_role_score("瓦尔特"), 135.0)

        # 3. 主羁绊主 C（姬子·启行、丹恒·饮月）在适度加分基础上获得主 C 专项加分（200.0）
        self.assertTrue(pe.is_main_bond_carry("姬子·启行"))
        self.assertTrue(pe.is_main_bond_carry("丹恒·饮月"))
        self.assertGreater(pe.calculate_role_score("姬子·启行"), pe.calculate_role_score("瓦尔特"))
        self.assertGreater(pe.calculate_role_score("丹恒·饮月"), pe.calculate_role_score("三月七"))
        self.assertEqual(pe.calculate_role_score("姬子·启行"), 200.0)

        # 4. 切换主羁绊为奇兽花园：阿格莱雅 200、那刻夏 135，非双羁绊角色姬子·启行按权重分 100.0 判定
        pe.main_bond = "奇兽花园"
        self.assertEqual(pe.calculate_role_score("阿格莱雅"), 200.0)
        self.assertEqual(pe.calculate_role_score("那刻夏"), 135.0)
        self.assertEqual(pe.calculate_role_score("姬子·启行"), 100.0)


class TestSpecialMultiSelectSlotOcrAndLeftmostFallback(unittest.TestCase):
    """需求 3：特殊多选强制 OCR slot_shop 区分翡翠黑市，未知状态选择最左侧卡片"""

    def _base_bg(self) -> list[dict]:
        return [
            {"class_name": "slot_bench", "box": [200 + i * 100, 860, 280 + i * 100, 960], "center": (240 + i * 100, 910)}
            for i in range(5)
        ] + [
            {"class_name": "slot_front", "box": [400, 420, 480, 500], "center": (440, 460)},
            {"class_name": "num_gold", "box": [1620, 820, 1710, 870], "center": (1665, 845)},
            {"class_name": "btn_battle", "box": [1680, 920, 1850, 1000], "center": (1765, 960), "ocr_text": "出战"},
        ]

    def test_scorer_runs_slot_shop_ocr_even_with_prep_background(self) -> None:
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[300:560, 300:500] = 40
        frame[300:560, 700:900] = 80
        mock_ocr = MagicMock()
        mock_ocr._is_mock = True
        mock_ocr.recognize_roi.side_effect = lambda img, box=None, **kw: (
            ("翡翠黑市·高息契约", 0.96) if box and box[0] < 500 else ("黑市商品", 0.94)
        )
        dets = self._base_bg() + [
            {"class_name": "slot_shop", "box": [300, 300, 500, 560], "center": (400, 430)},
            {"class_name": "slot_shop", "box": [700, 300, 900, 560], "center": (800, 430)},
        ]
        ctx = PerceptionContext(detections=dets, frame=frame, extra_info={"ocr_engine": mock_ocr})
        score = float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, ctx))
        self.assertGreater(score, 0.5)
        self.assertTrue(ctx.extra_info.get("_shop_ocr_extracted"))
        self.assertIn("翡翠黑市", dets[-2].get("ocr", {}).get("raw_text", ""))

    def test_jade_black_market_distinguished_via_card_or_header_ocr_exits_safely(self) -> None:
        """卡面 OCR 或弹窗标题栏 OCR 识别出翡翠黑市 -> 精准退出（不误选最左侧）"""
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[100:600, 200:1200] = 25

        # 场景 A：翡翠黑市文字仅出现在弹窗标题栏（slot_shop 卡片上方），卡片内只有商品描述
        mock_ocr_header = MagicMock()
        mock_ocr_header._is_mock = True

        def _fake_ocr_header(img, box=None, **kw):
            if box and box[1] < 260:
                return ("翡翠黑市", 0.98)
            return ("随机商品优惠", 0.92)

        mock_ocr_header.recognize_roi.side_effect = _fake_ocr_header

        dets = self._base_bg() + [
            {"class_name": "slot_shop", "box": [300, 320, 520, 580], "center": (410, 450)},
            {"class_name": "slot_shop", "box": [620, 320, 840, 580], "center": (730, 450)},
        ]
        ctx = PerceptionContext(detections=dets, frame=frame, extra_info={"ocr_engine": mock_ocr_header})
        node = SpecialMultiSelectStateNode()
        exe = ActionExecutor(dry_run=True)
        res = node.step(ctx, exe)
        self.assertEqual(res.action_type, "special_ignored_exit")

    def test_unknown_special_modal_picks_leftmost_card_and_confirms(self) -> None:
        """未识别的特殊多选状态 -> 兜底选择最左侧 slot_shop 卡片（无视 detections 乱序）"""
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[300:580, 260:1150] = 60
        mock_ocr = MagicMock()
        mock_ocr._is_mock = True
        mock_ocr.recognize_roi.return_value = ("神秘奇遇效果", 0.90)

        confirm_btn = {
            "class_name": "btn_battle",
            "box": [860, 820, 1060, 890],
            "center": (960, 855),
            "ocr_text": "确认选择",
        }
        # 故意乱序排列 slot_shop（最左侧 x=380 放在列表最后）
        dets = self._base_bg() + [
            confirm_btn,
            {"class_name": "slot_shop", "box": [900, 320, 1120, 580], "center": (1010, 450)},
            {"class_name": "slot_shop", "box": [590, 320, 810, 580], "center": (700, 450)},
            {"class_name": "slot_shop", "box": [270, 320, 490, 580], "center": (380, 450)},
        ]
        ctx = PerceptionContext(detections=dets, frame=frame, extra_info={"ocr_engine": mock_ocr})
        node = SpecialMultiSelectStateNode()

        clicked_pts = []
        exe = MagicMock()
        exe.dry_run = True

        def _rec_click_box(box, **kw):
            cx = int(round((box[0] + box[2]) / 2.0))
            cy = int(round((box[1] + box[3]) / 2.0))
            clicked_pts.append((cx, cy))
            return True

        exe.click_box.side_effect = _rec_click_box
        exe.click.side_effect = lambda x, y, **kw: (clicked_pts.append((int(x), int(y))), True)[1]

        res = node.step(ctx, exe)
        self.assertTrue(res.success)
        self.assertEqual(res.action_type, "special_unknown_pick_leftmost")
        self.assertGreaterEqual(len(clicked_pts), 1)
        # 第一次点击必须是最左侧卡片中心 (380, 450)
        self.assertEqual(clicked_pts[0], (380, 450))
        # 第二次点击确认按钮 (960, 855)
        self.assertIn((960, 855), clicked_pts)


if __name__ == "__main__":
    unittest.main()
