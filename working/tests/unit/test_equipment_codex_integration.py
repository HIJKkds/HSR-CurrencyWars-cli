# -*- coding: utf-8 -*-
"""
tests/unit/test_equipment_codex_integration.py - 154 件实机装备图鉴数据整合与决策接入测试
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from core.decision.equipment_engine import EquipmentManager
from core.decision.mechanics.equipment_catalog import EquipmentCatalog
from core.decision.mechanics.ledger_models import FieldSlotState, ItemSlotState


class TestEquipmentCodexIntegration(unittest.TestCase):
    def test_official_codex_json_covers_all_154_items_and_61_characters(self) -> None:
        data_dir = Path(__file__).resolve().parents[2] / "data"
        codex = json.loads((data_dir / "equipment_codex_official.json").read_text(encoding="utf-8"))
        chars = json.loads((data_dir / "characters.json").read_text(encoding="utf-8"))
        ce = json.loads((data_dir / "character_equipment.json").read_text(encoding="utf-8"))

        self.assertEqual(codex["total_count"], 154)
        self.assertIn("黄金垃圾袋", codex["items"])
        self.assertIn("光速螺旋桨", codex["items"])
        self.assertIn("武器大师", codex["items"])

        # 所有 61 位 S2 角色均已在官方图鉴反向索引中覆盖
        all_61 = {c["name"] for c in chars}
        self.assertEqual(all_61 - set(codex["by_character"].keys()), set())

        # 验证关键专属改件与角色适配关系
        self.assertIn("超载能源模块", codex["by_character"]["帕姆王"])
        self.assertIn("进化改装模块", codex["by_character"]["帕姆王"])
        self.assertIn("数据拷贝仪LV.1", codex["by_character"]["银狼LV.999"])
        self.assertIn("蝶豆糕", codex["by_character"]["遐蝶"])
        self.assertNotIn("数据拷贝仪LV.1", codex["by_character"]["白厄"])

        # character_equipment.json 保留原结构且已附带官方图鉴分组字段
        for ch_name in ("刃", "帕姆王", "银狼LV.999", "遐蝶"):
            self.assertIn("optimal_advanced_equipments", ce[ch_name])
            self.assertIn("official_codex_all", ce[ch_name])

    def test_equipment_catalog_loads_and_queries_codex_affinities(self) -> None:
        cat = EquipmentCatalog()
        self.assertIn("刃", cat.get_official_recommended_roles("幻造巨铠"))
        self.assertIn("刃", cat.get_official_recommended_roles("幻造巨铠·特权"))
        self.assertTrue(cat.is_official_recommended_for("超载能源模块", "帕姆王"))
        self.assertTrue(cat.is_official_recommended_for("数据拷贝仪LV.2", "银狼LV.999"))
        self.assertTrue(cat.is_official_recommended_for("数据拷贝仪", "银狼LV.999"))
        self.assertTrue(cat.is_official_recommended_for("蝶豆糕", "遐蝶"))
        self.assertFalse(cat.is_official_recommended_for("超载能源模块", "白厄"))

    def test_pinyin_item_gallery_and_variant_base_mapping(self) -> None:
        from core.season.manager import get_season_manager

        cat = EquipmentCatalog()
        mgr = get_season_manager()
        # 拼音首字母与多版本后缀 (_v2/_v3) 及特权/分级改件均逻辑映射到原装备
        self.assertEqual(cat.resolve_equipment_name("hzjk"), "幻造巨铠")
        self.assertEqual(cat.resolve_equipment_name("hzjk_v2"), "幻造巨铠")
        self.assertEqual(cat.resolve_equipment_name("幻造巨铠·特权"), "幻造巨铠")
        self.assertEqual(cat.resolve_equipment_name("sjkby_v3"), "数据拷贝仪")
        self.assertEqual(cat.resolve_equipment_name("数据拷贝仪LV.3"), "数据拷贝仪")
        self.assertEqual(cat.resolve_equipment_name("xkmj_v2"), "炫酷墨镜LV.1")
        self.assertEqual(mgr.resolve_equipment_name("炫酷墨镜LV.3"), "炫酷墨镜LV.1")
        self.assertIn(mgr.resolve_equipment_name("管理员手套ProMax"), ("管理员手套？！", "管理员手⬛？！"))
        self.assertEqual(mgr.resolve_equipment_name("hjljd"), "黄金垃圾袋")

        items_dir = Path(__file__).resolve().parents[3] / "YOLO" / "deep_metric" / "gallery" / "items"
        if items_dir.exists():
            self.assertEqual(len(list(items_dir.glob("*.png"))), 154)
            self.assertEqual(len(list(items_dir.glob("snapshot_*.png"))), 0)

    def test_xuzhao_alias_resolves_to_aha(self) -> None:
        from core.season.manager import get_season_manager

        mgr = get_season_manager()
        mgr.load()
        self.assertEqual(mgr.resolve_character_name("虚照"), "星神★阿哈")
        self.assertEqual(mgr.resolve_character_name("xz"), "星神★阿哈")

    def test_protagonist_halo_mutual_exclusion_rule(self) -> None:
        from core.decision.match_rule_bus import get_match_rule_bus
        from core.infra.action import ActionExecutor
        from core.state_machine.context import PerceptionContext
        from core.state_machine.match_state import GLOBAL_MATCH_STATE
        from core.state_machine.nodes.protagonist_node import ProtagonistSelectStateNode

        # 1. MatchRuleBus 全局互斥检查（即使未知光环名也禁止重复授予已有光环角色）
        bus = get_match_rule_bus()
        ev_blocked = bus.evaluate_halo_for_role("任意测试光环", "刃", has_existing_halo=True)
        self.assertFalse(ev_blocked.allowed)
        self.assertIn("role_already_has_protagonist_halo", ev_blocked.reasons)

        # 2. MatchState 覆盖语义与已持有光环角色集合查询
        GLOBAL_MATCH_STATE.reset_for_new_match()
        try:
            GLOBAL_MATCH_STATE.assign_protagonist_halo("刃", "光环A")
            self.assertIn("刃", GLOBAL_MATCH_STATE.get_roles_with_protagonist_halo())
            GLOBAL_MATCH_STATE.assign_protagonist_halo("刃", "光环B")
            self.assertEqual(GLOBAL_MATCH_STATE._role_halos_memory["刃"], ("光环B",))

            # 3. ProtagonistSelectStateNode 端到端防覆盖：
            #    刃已持有光环且位于最上方主角位，白厄未持有光环且在下方；节点必须将白厄拖至主角位，不可再选刃！
            node = ProtagonistSelectStateNode()
            ctx = PerceptionContext(
                resolution=(1920, 1080),
                detections=[
                    {"class_name": "slot_shop", "box": [400, 300, 680, 620], "center": (540, 460), "ocr_text": "任意光环甲"},
                    {"class_name": "slot_shop", "box": [760, 300, 1040, 620], "center": (900, 460), "ocr_text": "任意光环乙"},
                    {"class_name": "slot_front", "box": [1200, 180, 1320, 300], "center": (1260, 240), "role_name": "刃"},
                    {"class_name": "slot_front", "box": [1200, 460, 1320, 580], "center": (1260, 520), "role_name": "白厄"},
                    {"class_name": "btn_battle", "box": [1500, 900, 1750, 990], "center": (1625, 945), "ocr_text": "确认"},
                ],
            )
            res = node.step(ctx, ActionExecutor(dry_run=True))
            self.assertTrue(res.success)
            self.assertEqual(res.action_type, "protagonist_role_placed")
            self.assertIn("白厄", res.message)
            self.assertNotIn("刃", res.message)
        finally:
            GLOBAL_MATCH_STATE.reset_for_new_match()

    def test_equipment_engine_routes_exclusive_mod_to_official_character(self) -> None:
        engine = EquipmentManager()
        # 场上同时有白厄与帕姆王，背包里有帕姆王专属改件「超载能源模块」
        field_slots = [
            FieldSlotState(slot_id=0, role_name="白厄", is_occupied=True, center=(400, 500)),
            FieldSlotState(slot_id=1, role_name="帕姆王", is_occupied=True, center=(600, 500)),
        ]
        item_slots = [
            ItemSlotState(slot_id=0, item_name="超载能源模块", center=(120, 300)),
        ]
        ledger = SimpleNamespace(
            round_num=1,
            field_slots=field_slots,
            bench_slots=[],
            item_slots=item_slots,
            unassigned_items=item_slots,
        )
        actions = engine.plan_equipment_actions(ledger, require_two_frame_confirm=False)
        self.assertTrue(actions)
        # 应优先分配给官方适配的帕姆王（center=(600, 500)）而非白厄
        self.assertEqual(actions[0]["target_role"], "帕姆王")
        self.assertEqual(tuple(actions[0]["to_pos"]), (600, 500))


if __name__ == "__main__":
    unittest.main()
