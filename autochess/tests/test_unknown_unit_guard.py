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


if __name__ == "__main__":
    unittest.main()
