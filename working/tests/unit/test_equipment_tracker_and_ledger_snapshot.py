# -*- coding: utf-8 -*-
"""Unit tests for core/decision/mechanics/equipment_tracker.py and core/decision/mechanics/ledger_snapshot.py."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from core.decision.board_ledger import BoardLedger
from core.decision.mechanics.equipment_tracker import EquipmentTracker, center_grid
from core.decision.mechanics.ledger_models import (
    BenchSlotState,
    FieldSlotState,
    ItemSlotState,
    StarLevel,
)
from core.decision.mechanics.ledger_snapshot import (
    LedgerSnapshotSerializer,
    export_ledger_snapshot,
    restore_ledger_snapshot,
)
from core.settings import GLOBAL_SETTINGS


class _DummyCatalog:
    def __init__(self, basic_items=None, aliases=None):
        self._basic = set(basic_items or ())
        self._aliases = dict(aliases or {})

    def resolve_equipment_name(self, name: str) -> str:
        clean = str(name or "").strip()
        return self._aliases.get(clean, clean)

    def resolve_character_name(self, name: str, default_policy=None) -> str:
        return str(name or "").strip()

    def is_basic_item(self, name: str) -> bool:
        return name in self._basic


class TestEquipmentTracker:
    def test_center_grid_and_extract_bag_item_name(self):
        div = max(1, int(GLOBAL_SETTINGS.equipment.cell_grouping_divisor))
        assert center_grid((div * 3 + 5, div * 2 + 1)) == (3, 2)
        assert center_grid(None) == (0, 0)
        assert center_grid(("bad",)) == (0, 0)

        cat = _DummyCatalog(aliases={"无尽": "无尽之刃"})
        assert EquipmentTracker.extract_bag_item_name("无尽", cat) == "无尽之刃"
        assert EquipmentTracker.extract_bag_item_name({"item_name": "反甲"}, cat) == "反甲"
        assert EquipmentTracker.extract_bag_item_name(SimpleNamespace(item_name="狂徒"), cat) == "狂徒"
        assert EquipmentTracker.extract_bag_item_name("empty", cat) == ""
        assert EquipmentTracker.extract_bag_item_name("", cat) == ""

    def test_verify_bag_item_stability_two_frame_consensus(self):
        tracker = EquipmentTracker()
        cat = _DummyCatalog(aliases={"剑": "暴风大剑"})

        # Without two-frame requirement: always passes through
        f1 = ["剑", "反曲之弓"]
        assert tracker.verify_bag_item_stability(f1, cat, require_two_frame_confirm=False) == f1

        # Reset and test require_two_frame_confirm=True
        tracker.reset_for_new_match()
        # First frame has no previous frame -> returns current list as baseline
        assert tracker.verify_bag_item_stability(["剑", "剑", "反曲之弓"], cat, require_two_frame_confirm=True) == ["剑", "剑", "反曲之弓"]
        # Second frame: 1x 剑 confirmed, 1x 巨人腰带 dropped (was not in frame 1), 1x 反曲之弓 confirmed
        confirmed = tracker.verify_bag_item_stability(["剑", "巨人腰带", "反曲之弓"], cat, require_two_frame_confirm=True)
        assert confirmed == ["剑", "反曲之弓"]

    def test_get_hero_equipped_items_synced_vs_unsynced_and_memory_merge(self, monkeypatch):
        import core.state_machine.match_state as ms_mod

        monkeypatch.setattr(ms_mod, "GLOBAL_MATCH_STATE", SimpleNamespace(field_characters={}))
        tracker = EquipmentTracker()
        cat = _DummyCatalog(basic_items={"暴风大剑"})
        tracker.hero_equipped_items_by_role["丹恒"] = ["无尽之刃", "饮血剑"]

        # visual_items_synced=True: authoritative visual detection, does not merge stale role memory
        synced_slot = SimpleNamespace(
            slot_id=0,
            role_name="丹恒",
            character_id="丹恒",
            center=(300, 400),
            equipped_items=["反甲"],
            visual_items_synced=True,
            is_occupied=True,
        )
        assert tracker.get_hero_equipped_items(synced_slot, cat) == ["反甲"]
        assert tracker.hero_equipped_items[center_grid((300, 400))] == ["反甲"]

        # visual_items_synced=False: merges visual + tracked role memory + consensus
        unsynced_slot = SimpleNamespace(
            slot_id=0,
            role_name="丹恒",
            character_id="丹恒",
            center=(300, 400),
            equipped_items=["反甲"],
            visual_items_synced=False,
            is_occupied=True,
        )
        merged = tracker.get_hero_equipped_items(unsynced_slot, cat)
        assert set(merged) == {"反甲", "无尽之刃", "饮血剑"}
        assert tracker.is_slot_full_non_basic(unsynced_slot, cat) is True

    def test_reconcile_visual_slots_multi_frame_consensus_and_cleanup(self, monkeypatch):
        import core.state_machine.match_state as ms_mod

        updated_calls = []
        monkeypatch.setattr(
            ms_mod,
            "GLOBAL_MATCH_STATE",
            SimpleNamespace(
                field_characters={},
                update_field_character_equipments=lambda role, eqs: updated_calls.append((role, list(eqs))),
            ),
        )
        tracker = EquipmentTracker()
        cat = _DummyCatalog()
        slot_a = SimpleNamespace(
            is_occupied=True,
            is_placeholder=False,
            role_name="三月七",
            character_id="三月七",
            center=(400, 500),
            visual_items_synced=True,
            equipped_items=["狂徒", "反甲"],
        )
        slot_unsynced = SimpleNamespace(
            is_occupied=True,
            is_placeholder=False,
            role_name="姬子",
            character_id="姬子",
            center=(600, 500),
            visual_items_synced=False,
            equipped_items=["帽子"],
        )

        tracker.reconcile_visual_slots([slot_a, slot_unsynced], cat)
        tracker.reconcile_visual_slots([slot_a, slot_unsynced], cat)
        assert tracker.hero_equipped_items_by_role["三月七"] == ["狂徒", "反甲"]
        assert "姬子" not in tracker.hero_equipped_items_by_role
        assert any(r == "三月七" for r, _ in updated_calls)

        # Round reset & inactive role pruning
        tracker.tried_click_cells.add((1, 2))
        tracker.suspect_full.add((1, 2))
        tracker.reset_for_round(cur_round=2, active_roles={"丹恒"}, reset_two_frame_bag=True)
        assert "三月七" not in tracker.hero_equipped_items_by_role
        assert tracker.tried_click_cells == set()
        assert tracker.suspect_full == set()
        assert tracker.has_prev_frame_bag is False

        # Full match reset
        tracker.hero_equipped_items[(1, 1)] = ["狂徒"]
        tracker.reset_for_new_match()
        assert tracker.hero_equipped_items == {}
        assert tracker.hero_equipped_items_by_role == {}
        assert tracker.last_round_num == -1


class TestLedgerSnapshot:
    def test_snapshot_roundtrip_preserves_all_key_fields(self):
        ledger = BoardLedger()
        ledger.current_gold = 42
        ledger.current_pop = 4
        ledger.max_capacity = 7
        ledger.round_num = 9
        ledger.round_shop_opened = True
        ledger.max_bench_capacity = 8
        ledger.blocked_deploy_roles = {"黑天鹅"}
        ledger.empowered_synergy_roles = {"开拓银轨": {"姬子·启行"}}
        ledger.aha_present = True
        ledger.aha_tier = 2
        ledger.aha_props_inventory = ["神秘道具"]
        ledger.field_slots = [
            FieldSlotState(
                slot_id=0,
                box=[10, 20, 110, 120],
                center=(60, 70),
                row="前排",
                role_name="丹恒",
                star=2,
                is_occupied=True,
                equipped_items=["无尽之刃"],
                instance_id="inst-1",
            ),
            FieldSlotState(
                slot_id=1,
                box=[120, 20, 220, 120],
                center=(170, 70),
                row="后排",
                role_name="星神★阿哈",
                star=StarLevel.NON_STAR,
                is_occupied=True,
                is_special_entity=True,
                special_tier=3,
            ),
        ]
        ledger.bench_slots = [
            BenchSlotState(
                slot_id=1,
                box=[10, 200, 90, 280],
                center=(50, 240),
                role_name="三月七",
                star=1,
                is_occupied=True,
                equipped_items=["反甲"],
            )
        ]
        ledger.item_slots = [ItemSlotState(slot_id=0, item_name="暴风大剑", box=[1, 2, 3, 4], center=(2, 3))]
        ledger.unassigned_items = [ItemSlotState(slot_id=1, item_name="反曲之弓", box=[5, 6, 7, 8], center=(6, 7))]

        snap = export_ledger_snapshot(ledger)
        # Must be strictly JSON-serializable
        encoded = json.dumps(snap, ensure_ascii=False)
        decoded = json.loads(encoded)

        restored = BoardLedger()
        assert restore_ledger_snapshot(restored, decoded) is True
        assert restored.current_gold == 42
        assert restored.current_pop == 4
        assert restored.max_capacity == 7
        assert restored.round_num == 9
        assert restored.round_shop_opened is True
        assert restored.max_bench_capacity == 8
        assert restored.blocked_deploy_roles == {"黑天鹅"}
        assert restored.empowered_synergy_roles == {"开拓银轨": {"姬子·启行"}}
        assert restored.aha_present is True
        assert restored.aha_tier == 2
        assert restored.aha_props_inventory == ["神秘道具"]
        assert len(restored.field_slots) == 2
        assert restored.field_slots[0].role_name == "丹恒"
        assert restored.field_slots[0].equipped_items == ["无尽之刃"]
        assert restored.field_slots[1].is_special_entity is True
        assert int(restored.field_slots[1].star) == int(StarLevel.NON_STAR)
        assert len(restored.bench_slots) == 1
        assert restored.bench_slots[0].role_name == "三月七"
        assert len(restored.item_slots) == 1
        assert restored.item_slots[0].item_name == "暴风大剑"
        assert len(restored.unassigned_items) == 1
        assert restored.unassigned_items[0].item_name == "反曲之弓"

    def test_empty_ledger_and_invalid_snapshot_boundary(self):
        empty = BoardLedger()
        snap = export_ledger_snapshot(empty)
        assert snap["field_slots"] == []
        assert snap["bench_slots"] == []
        assert snap["item_slots"] == []
        assert snap["unassigned_items"] == []
        assert snap["empowered_synergy_roles"] == {}

        serializer = LedgerSnapshotSerializer()
        assert serializer.restore_from_snapshot(empty, {}) is False
        assert serializer.restore_from_snapshot(empty, None) is False
        assert serializer.restore_from_snapshot(empty, ["bad"]) is False
