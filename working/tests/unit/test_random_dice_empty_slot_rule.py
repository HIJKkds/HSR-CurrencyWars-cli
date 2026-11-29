# -*- coding: utf-8 -*-
"""
随便骰子 / 随便骰子·特权「仅限完全无装备角色穿戴」硬约束单元测试。
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.decision.board_ledger import BoardLedger, FieldSlotState, ItemSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import EquipmentManager


def _make_ledger(field_slots, items):
    ledger = BoardLedger()
    ledger.round_num = 1
    ledger.field_slots = field_slots
    ledger.unassigned_items = items
    return ledger


def test_random_dice_blocked_if_hero_has_any_equipment():
    em = EquipmentManager()
    pe = CurrencyWarPolicyEngine()

    for dice_name in ("随便骰子", "随便骰子·特权", "sbtz"):
        assert em.requires_empty_equipment_slots(dice_name) is True
        assert em.can_equip_item_on_role(dice_name, "飞霄", policy_engine=pe, equipped_items=[]) is True
        # 哪怕只有 1 件基础散件 / 1 件星徽 / 1 件进阶装都严禁装备
        assert em.can_equip_item_on_role(dice_name, "飞霄", policy_engine=pe, equipped_items=["折叠小刀"]) is False
        assert em.can_equip_item_on_role(dice_name, "飞霄", policy_engine=pe, equipped_items=["追击星徽"]) is False
        assert em.can_equip_item_on_role(dice_name, "飞霄", policy_engine=pe, equipped_items=["高周波电锯"]) is False


def test_random_dice_skips_equipped_carry_and_picks_empty_hero():
    em = EquipmentManager()
    pe = CurrencyWarPolicyEngine()
    pe.main_bond = "追击"

    # 主 C 飞霄已有 1 件散件，托帕完全无装备
    s_carry = FieldSlotState(slot_id=1, row="前排", center=(600, 420), role_name="飞霄", is_occupied=True, equipped_items=["折叠小刀"])
    s_empty = FieldSlotState(slot_id=2, row="后排", center=(800, 620), role_name="托帕&账账", is_occupied=True, equipped_items=[])
    dice_item = ItemSlotState(slot_id=1, center=(1850, 300), item_name="随便骰子")

    ledger = _make_ledger([s_carry, s_empty], [dice_item])
    actions = em.plan_equipment_actions(ledger, policy_engine=pe)
    assert actions
    assert actions[0]["target_role"] == "托帕&账账"
    assert actions[0]["item_name"] == "随便骰子"


def test_random_dice_held_when_all_heroes_have_equipment():
    em = EquipmentManager()
    pe = CurrencyWarPolicyEngine()

    s1 = FieldSlotState(slot_id=1, row="前排", center=(600, 420), role_name="飞霄", is_occupied=True, equipped_items=["折叠小刀"])
    s2 = FieldSlotState(slot_id=2, row="后排", center=(800, 620), role_name="托帕&账账", is_occupied=True, equipped_items=["光能电池"])
    dice_item = ItemSlotState(slot_id=1, center=(1850, 300), item_name="随便骰子")

    ledger = _make_ledger([s1, s2], [dice_item])
    actions = em.plan_equipment_actions(ledger, policy_engine=pe)
    assert not actions


def test_random_dice_synthesis_blocked_when_hero_holds_extra_item():
    em = EquipmentManager()
    pe = CurrencyWarPolicyEngine()

    # 飞霄已有 [武器大师, 幸运星]（已有1件成装+1件幸运星），不可再合成随便骰子；托帕仅持 [幸运星]，可以合成随便骰子
    s_blocked = FieldSlotState(slot_id=1, row="前排", center=(600, 420), role_name="飞霄", is_occupied=True, equipped_items=["武器大师", "幸运星"])
    s_ok = FieldSlotState(slot_id=2, row="后排", center=(800, 620), role_name="托帕&账账", is_occupied=True, equipped_items=["幸运星"])
    star_item = ItemSlotState(slot_id=1, center=(1850, 300), item_name="幸运星")

    ledger = _make_ledger([s_blocked, s_ok], [star_item])
    actions = em.plan_equipment_actions(ledger, policy_engine=pe)
    assert actions
    assert actions[0]["target_role"] == "托帕&账账"


def test_hero_wearing_random_dice_rejects_additional_items():
    em = EquipmentManager()
    pe = CurrencyWarPolicyEngine()
    assert em.can_equip_item_on_role("高周波电锯", "飞霄", policy_engine=pe, equipped_items=["随便骰子"]) is False
    assert em.can_equip_item_on_role("折叠小刀", "飞霄", policy_engine=pe, equipped_items=["随便骰子·特权"]) is False
