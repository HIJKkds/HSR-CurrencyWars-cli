# -*- coding: utf-8 -*-
"""共享测试基类：干跑上下文与台账构造（自旧 test_system_integration.py 迁移）。"""
from __future__ import annotations

import unittest
from typing import Any, Dict, List, Optional

import numpy as np


class LedgerCase(unittest.TestCase):
    """决策/台账类用例基类：提供空上下文与带空位的台账"""

    @staticmethod
    def _ctx():
        from core.state_machine.context import PerceptionContext
        return PerceptionContext(resolution=(1920, 1080))

    @staticmethod
    def _ledger_with_vacancy():
        from core.decision.board_ledger import BoardLedger, FieldSlotState
        ledger = BoardLedger()
        ledger.round_num = 1
        ledger.current_gold = 10
        ledger.current_pop = 2
        ledger.max_capacity = 6
        ledger.round_shop_opened = True
        ledger.field_slots.append(FieldSlotState(slot_id=0, role_name="丹恒", is_occupied=True, center=(300, 400), row="前排"))
        ledger.field_slots.append(FieldSlotState(slot_id=1, role_name="三月七", is_occupied=True, center=(400, 400), row="后排"))
        ledger.field_slots.append(FieldSlotState(slot_id=2, role_name="", is_occupied=False, center=(500, 400), row="前排"))
        return ledger


class DryRunCase(unittest.TestCase):
    """全链路干跑基类：装配 policy / ledger / equipment / executor / state_machine"""

    def setUp(self) -> None:
        from core.infra.action import ActionExecutor, ClickMode
        from core.state_machine.arbiter import build_currency_war_state_machine
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.decision.board_ledger import BoardLedger
        from core.decision.equipment_engine import EquipmentManager

        self.policy_engine = CurrencyWarPolicyEngine()
        self.board_ledger = BoardLedger()
        self.equipment_mgr = EquipmentManager()
        self.executor = ActionExecutor(dry_run=True, default_mode=ClickMode.PHYSICAL)
        self.sm = build_currency_war_state_machine(
            dry_run=True,
            policy_engine=self.policy_engine,
            board_ledger=self.board_ledger,
            equipment_mgr=self.equipment_mgr,
            confidence_threshold=0.30,
            max_l1_diff_threshold=999,
            min_stable_consecutive_frames=1,
        )
        self.dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    def _build_context(self, detections: List[Dict[str, Any]], ocr_tokens: Optional[List[Dict[str, Any]]] = None) -> Any:
        from core.state_machine.context import PerceptionContext
        self.sm.reset_history()
        return PerceptionContext(
            frame=self.dummy_frame,
            resolution=(1920, 1080),
            detections=detections,
            ocr_tokens=ocr_tokens or [],
            is_stable=True,
        )
