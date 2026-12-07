# -*- coding: utf-8 -*-
"""回归测试：确保不认识/低置信度角色（如策略生成的特殊单位）不会被误点、误上阵、误出售或误拆装。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

AUTOCHESS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AUTOCHESS_ROOT.parent
for _p in (str(AUTOCHESS_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if sys.platform != "win32":
    import ctypes
    if not hasattr(ctypes, "windll"):
        class _DummyDll:
            def __getattr__(self, _name):
                return lambda *_a, **_k: 0
        class _DummyWindll:
            def __getattr__(self, _name):
                return _DummyDll()
        ctypes.windll = _DummyWindll()  # type: ignore[attr-defined]
    if not hasattr(ctypes, "WinDLL"):
        ctypes.WinDLL = lambda *_a, **_k: _DummyDll()  # type: ignore[attr-defined]

from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import EquipmentManager
from core.decision.mechanics.ledger_models import BenchSlotState, FieldSlotState
from core.decision.rules.combat_bid_rules import CombatBidRules
from core.decision.rules.shop_rules import _click_special_item
from core.state_machine.nodes.modal_guard import handle_low_similarity_modal_cards


class UnknownAndLowConfUnitGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = CurrencyWarPolicyEngine()
        self.ledger = BoardLedger(policy_engine=self.engine)
        self.ledger.round_num = 3
        self.ledger.current_gold = 29  # 接近 30 利息线，检验不会为了凑利息卖未知角色
        self.ledger.current_pop = 1
        self.ledger.max_capacity = 4
        self.ledger.max_bench_capacity = 8

    def test_unknown_and_low_conf_bench_units_never_clicked_deployed_or_sold(self) -> None:
        self.ledger.field_slots.append(
            FieldSlotState(slot_id=0, center=(800, 460), box=[760, 420, 840, 500], row="前排", role_name="三月七", is_occupied=True)
        )
        self.ledger.bench_slots.extend([
            BenchSlotState(slot_id=1, center=(400, 900), box=[360, 860, 440, 940], role_name="未知角色", is_occupied=True, is_placeholder=True, low_confidence=True),
            BenchSlotState(slot_id=2, center=(500, 900), box=[460, 860, 540, 940], role_name="策略特殊衍生物_XYZ", is_occupied=True, is_placeholder=True),
            BenchSlotState(slot_id=3, center=(600, 900), box=[560, 860, 640, 940], role_name="星徽盲袋", is_occupied=True, low_confidence=True),
        ])
        # 1. 不应被选为淘汰/出售对象
        evict = CombatBidRules.get_eviction_candidate(self.engine, self.ledger)
        self.assertIsNone(evict)

        # 2. 低置信度可点击物品不应在商店/装备规则里被点击
        self.assertIsNone(_click_special_item(self.engine, self.ledger.bench_slots, "test {}"))
        eq_mgr = EquipmentManager(policy_engine=self.engine)
        self.assertIsNone(eq_mgr.plan_equipment_actions(self.ledger, policy_engine=self.engine))

        # 3. 战斗整备竞价：即便人口未满且接近利息线，也不应点击、上阵或出售未知/低置信度备战角色
        ctx = SimpleNamespace(detections=[], resolution=(1920, 1080), extra_info={})
        bid = CombatBidRules.evaluate_combat_action_bidding(self.engine, self.ledger, ctx, eq_mgr)
        self.assertNotIn(
            bid.get("action_type"),
            ("click_item", "unit_deployment", "bench_cleanup_sell", "role_replacement_sell"),
            f"不应操作未知或低置信度备战角色，实际返回: {bid}",
        )

    def test_single_stray_low_sim_card_without_confirm_not_clicked_in_combat(self) -> None:
        class _DummyExecutor:
            def __init__(self) -> None:
                self.clicks = 0

            def click(self, *args, **kwargs):
                self.clicks += 1
                return True

        node = SimpleNamespace(policy_engine=self.engine, board_ledger=self.ledger, equipment_mgr=None)
        ctx = SimpleNamespace(
            detections=[{"class_name": "slot_shop", "is_empty": False, "similarity": 0.25, "center": (900, 500), "box": [860, 460, 940, 540], "name": "unknown"}],
            resolution=(1920, 1080),
            extra_info={},
        )
        exe = _DummyExecutor()
        res = handle_low_similarity_modal_cards(node, ctx, exe, is_shop_mode=False)
        self.assertIsNone(res)
        self.assertEqual(exe.clicks, 0)

    def test_peipei_special_entity_unmovable_unsellable_and_equip_locked(self) -> None:
        from core.decision.equipment_reforge_engine import EquipmentReforgeEngine, ReforgeActionType
        from core.decision.mechanics.traits import get_trait_registry
        from core.state_machine.nodes.protagonist_node import _is_special_protagonist_excluded

        treg = get_trait_registry()
        for token in ("佩佩", "pp", "奇遇伙伴·佩佩", "三月兔", "syt", "杨叔", "ys"):
            self.assertTrue(treg.is_special_entity(token), f"{token} should be special entity")
            self.assertTrue(treg.is_protected_from_sell(token), f"{token} should be protected from sell")
            self.assertTrue(treg.is_unmovable(token), f"{token} should be unmovable")
            self.assertTrue(treg.is_equipment_locked(token), f"{token} should have locked equipment")
            self.assertTrue(_is_special_protagonist_excluded(token), f"{token} must be excluded from protagonist slot")

        # 装备管理器不得给佩佩或未知角色穿戴装备/消耗品
        eq_mgr = EquipmentManager(policy_engine=self.engine)
        self.assertFalse(eq_mgr.can_equip_item_on_role("高周波电锯", "佩佩"))
        self.assertFalse(eq_mgr.can_equip_item_on_role("高周波电锯", "pp"))
        self.assertFalse(eq_mgr.can_use_consumable_on_role("拆装扳手", "佩佩"))
        self.assertFalse(eq_mgr.can_use_consumable_on_role("拆装扳手", "未知角色"))

        # 拆装扳手绝不拆佩佩/三月兔/未知角色身上的装备
        reforge = EquipmentReforgeEngine(item_recipes={})
        dec = reforge.plan_reforge_and_detachment(
            bag_items=[{"item_name": "拆装扳手"}],
            field_units=[
                {"slot_id": 0, "role_name": "阿格莱雅", "equipped_items": []},
                {"slot_id": 1, "role_name": "佩佩", "equipped_items": ["高周波电锯"]},
                {"slot_id": 2, "role_name": "三月兔", "equipped_items": ["高周波电锯"]},
                {"slot_id": 3, "role_name": "完全不认识的角色XYZ", "equipped_items": ["高周波电锯"]},
            ],
            main_carry_name="阿格莱雅",
            desired_completed_items=["高周波电锯"],
        )
        self.assertEqual(dec.action_type, ReforgeActionType.NONE)

        # 棋盘上的佩佩/未知角色不得被替换、换位或出售
        self.ledger.field_slots.extend([
            FieldSlotState(slot_id=0, center=(800, 460), box=[760, 420, 840, 500], row="前排", role_name="佩佩", is_occupied=True),
            FieldSlotState(slot_id=1, center=(920, 460), box=[880, 420, 960, 500], row="前排", role_name="未知角色XYZ", is_occupied=True),
        ])
        self.ledger.bench_slots.append(
            BenchSlotState(slot_id=0, center=(400, 900), box=[360, 860, 440, 940], role_name="佩佩", is_occupied=True)
        )
        self.assertIsNone(CombatBidRules.get_eviction_candidate(self.engine, self.ledger))
        ctx = SimpleNamespace(detections=[], resolution=(1920, 1080), extra_info={})
        bid = CombatBidRules.evaluate_combat_action_bidding(self.engine, self.ledger, ctx, eq_mgr)
        self.assertNotIn(bid.get("role_name"), ("佩佩", "pp", "未知角色XYZ"))

    def test_agent_bridge_guards_peipei_and_unrecognized_shop_ocr_hint(self) -> None:
        from core.agent_bridge.runtime import CurrencyWarsBridge
        import numpy as np

        rt = CurrencyWarsBridge(dry_run=True)
        rt._handle_targets = {
            "back:0": {"handle": "back:0", "name": "佩佩", "occupied": True, "center": [600, 620], "box": [560, 580, 640, 660], "items": ["高周波电锯"]},
            "front:0": {"handle": "front:0", "name": "阿格莱雅", "occupied": True, "center": [800, 460], "box": [760, 420, 840, 500], "items": []},
            "bench:0": {"handle": "bench:0", "name": "", "occupied": False, "center": [400, 900], "box": [360, 860, 440, 940], "items": []},
            "bag:0": {"handle": "bag:0", "name": "拆装扳手", "center": [1780, 400], "box": [1750, 370, 1810, 430]},
            "protagonist:0": {"handle": "protagonist:0", "name": "", "occupied": False, "center": [960, 480], "box": [920, 440, 1000, 520]},
        }
        self.assertEqual(rt.execute("sell", {"handle": "back:0"})["reason"], "protected_unit")
        self.assertEqual(rt.execute("retract", {"from": "back:0", "to": "bench:0"})["reason"], "unmovable_unit")
        self.assertEqual(rt.execute("swap", {"a": "back:0", "b": "front:0"})["reason"], "unmovable_unit")
        self.assertEqual(rt.execute("set_protagonist", {"from": "back:0"})["reason"], "unmovable_unit")
        self.assertEqual(rt.execute("equip", {"from": "bag:0", "to": "back:0"})["reason"], "equipment_locked_unit")

        # 未执行 OCR 且存在无法辨认的 slot_shop 时，compact 快照保留其 box 并输出 hud.shop_ocr_hint
        fake_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        fake_report = {
            "detections": [
                {"class_name": "btn_refresh", "box": [120, 820, 240, 880], "center": (180, 850), "confidence": 0.95},
                {"class_name": "btn_buy_exp", "box": [120, 900, 240, 960], "center": (180, 930), "confidence": 0.95},
                {"class_name": "slot_shop", "box": [300, 840, 480, 1020], "center": (390, 930), "name": "unknown", "is_empty": False, "similarity": 0.22},
                {"class_name": "slot_shop", "box": [500, 840, 680, 1020], "center": (590, 930), "name": "阿格莱雅", "is_empty": False, "similarity": 0.96},
            ],
            "extra_info": {"resolution": (1920, 1080)},
        }
        snap = rt.observe(frame_override=fake_frame, report_override=fake_report, run_ocr=False, compact=True)
        self.assertTrue(snap.get("ok"))
        shop_items = snap.get("shop") or []
        self.assertEqual(len(shop_items), 2)
        self.assertTrue(shop_items[0].get("needs_ocr"))
        self.assertEqual(shop_items[0].get("box"), [300, 840, 480, 1020])
        self.assertNotIn("box", shop_items[1])
        hint = (snap.get("hud") or {}).get("shop_ocr_hint")
        self.assertIsInstance(hint, dict)
        self.assertEqual(len(hint.get("slots") or []), 1)
        self.assertFalse(hint.get("run_ocr"))

    def test_deep_metric_lazy_init_when_arcface_ready(self) -> None:
        from unittest.mock import patch
        import threading
        from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher

        lock = threading.RLock()
        owner = SimpleNamespace(
            enable_metric=True, use_arcface=True, gallery_dir=str(REPO_ROOT / "YOLO" / "deep_metric" / "gallery"),
            device="cpu", backbone_type="dinov2", cpu_threads=2, metric_engine=None, arcface_classifier=None,
            _get_cache_lock=lambda: lock,
        )
        fake_arc = SimpleNamespace(num_classes=180)
        built = {"count": 0}
        def _fake_build(_o):
            built["count"] += 1
            return SimpleNamespace(gallery=SimpleNamespace(categories=("characters_high", "characters_low")))
        with patch.object(SlotMetricMatcher, "_init_arcface_classifier", side_effect=lambda o: setattr(o, "arcface_classifier", fake_arc)):
            with patch.object(SlotMetricMatcher, "_build_deep_metric_engine", side_effect=_fake_build):
                SlotMetricMatcher.init_metric_engine(owner)
                self.assertIsNone(owner.metric_engine)
                self.assertTrue(getattr(owner, "_metric_engine_lazy_pending", False))
                self.assertEqual(built["count"], 0)
                eng = SlotMetricMatcher.ensure_metric_engine(owner)
                self.assertIsNotNone(eng)
                self.assertEqual(built["count"], 1)


if __name__ == "__main__":
    unittest.main()
