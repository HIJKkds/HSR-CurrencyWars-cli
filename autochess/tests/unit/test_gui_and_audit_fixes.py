# -*- coding: utf-8 -*-
"""
tests/unit/test_gui_and_audit_fixes.py - 桌面端 API 遥测、阵容码与审计修复回归测试
"""
from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from api.engine_service import EngineService
from api.event_bus import EventBus
from api.game_detector import GameProcessDetector
from api.schemas import GameProcessStatus
from api.season_service import SeasonDataService
from core.decision.mechanics.ledger_models import BenchSlotState, FieldSlotState
from core.season.repository import get_data_repository
from core.state_machine._session.modifier_engine import compile_runtime_modifiers
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.nodes.boss_preview_node import _resolve_boss_name
from core.state_machine.nodes.modals.base import click_safe_exit


class TestDesktopApiAndAuditFixes(unittest.TestCase):
    def _make_engine_service(self) -> EngineService:
        root = Path(__file__).resolve().parents[2]
        bus = EventBus()
        detector = GameProcessDetector(
            event_bus=bus,
            custom_probe=lambda: GameProcessStatus(detected=False, message="mock"),
        )
        season = SeasonDataService(project_root=root, event_bus=bus)
        return EngineService(
            event_bus=bus,
            game_detector=detector,
            season_service=season,
            project_root=root,
        )

    def test_lineup_codec_roundtrip_uses_official_hsr47_format(self) -> None:
        svc = self._make_engine_service()
        encoded = svc.encode_lineup(["飞霄", "知更鸟", "砂金"])
        self.assertTrue(encoded["code"].startswith("HSR47:"), encoded["code"])
        self.assertEqual(encoded["heroes"], ["飞霄", "知更鸟", "砂金"])

        decoded = svc.decode_lineup(encoded["code"])
        self.assertTrue(decoded["valid"])
        self.assertIsInstance(decoded["data"], dict)
        self.assertEqual(decoded["data"]["carry"], "飞霄")
        self.assertEqual(decoded["data"]["formation"]["front"], ["飞霄", "知更鸟", "砂金"])

    def test_runner_status_and_state_sync_extracts_items_cap_and_round(self) -> None:
        svc = self._make_engine_service()
        fake_ledger = SimpleNamespace(
            current_gold=42,
            round_num=9,
            current_pop=3,
            max_capacity=7,
            streak=4,
            current_stage="2-3",
            field_slots=[
                FieldSlotState(
                    slot_id=0,
                    role_name="飞霄",
                    is_occupied=True,
                    equipped_items=["反重力皮靴", "无尽战刃"],
                )
            ],
            bench_slots=[
                BenchSlotState(
                    slot_id=0,
                    role_name="砂金",
                    is_occupied=True,
                    equipped_items=["光速螺旋桨"],
                )
            ],
        )
        svc._runner = SimpleNamespace(board_ledger=fake_ledger)

        # Calling status callback alone (same phase tick) must still sync full telemetry
        svc._on_runner_status_change(
            {"current_state": "SHOP_DECISION", "last_action_desc": "购买飞霄", "gold": 40}
        )
        ms = svc.get_match_state()
        self.assertEqual(ms.round, 9)
        self.assertEqual(ms.level, 7)
        self.assertEqual(ms.board_cap, 7)
        self.assertEqual(ms.gold, 40)
        self.assertEqual(ms.interest, 4)
        self.assertEqual(ms.streak, 4)
        self.assertEqual(len(ms.field_units), 1)
        self.assertEqual(ms.field_units[0].items, ["反重力皮靴", "无尽战刃"])
        self.assertEqual(len(ms.bench_units), 1)
        self.assertEqual(ms.bench_units[0].items, ["光速螺旋桨"])

    def test_hud_payload_exposes_partner_name_and_three_plane_bosses(self) -> None:
        """悬浮面板数据链路：奇遇伙伴 + 三位面 Boss OCR 模糊查表 -> GLOBAL_MATCH_STATE -> MatchState payload。"""
        boss_db = get_data_repository().get_json("bwiki_bosses.json", default={})
        competitors = boss_db.get("competitors", [])
        self.assertEqual(_resolve_boss_name("一位面 可可莉亚 凛冬", competitors), "可可利亚")
        self.assertEqual(_resolve_boss_name("二位面 史瓦梦", competitors), "史瓦罗")
        self.assertEqual(_resolve_boss_name("三位面 丰饶玄麾", competitors), "丰饶玄鹿")

        GLOBAL_MATCH_STATE.reset_for_new_match("test_hud_payload_setup")
        try:
            ctx = PerceptionContext(
                resolution=(1920, 1080),
                detections=[
                    {"class_name": "slot_partner", "box": [40, 180, 260, 260], "ocr_text": "三月兔"},
                    {"class_name": "slot_shop", "box": [260, 140, 594, 923], "center": (427, 531), "ocr_text": "可可莉亚"},
                    {"class_name": "slot_shop", "box": [780, 140, 1114, 923], "center": (947, 531), "ocr_text": "史瓦罗"},
                    {"class_name": "slot_shop", "box": [1300, 140, 1634, 923], "center": (1467, 531), "ocr_text": "丰饶玄鹿"},
                    {"class_name": "num_stage", "box": [860, 20, 960, 60], "ocr_text": "2-3"},
                ],
            )
            GLOBAL_MATCH_STATE.update_from_perception(ctx)
            self.assertIsNotNone(GLOBAL_MATCH_STATE.partner)
            self.assertEqual(GLOBAL_MATCH_STATE.partner.name, "三月兔")
            self.assertEqual(GLOBAL_MATCH_STATE.match_bosses, ("可可利亚", "史瓦罗", "丰饶玄鹿"))
            self.assertEqual(GLOBAL_MATCH_STATE.current_boss, "史瓦罗")

            svc = self._make_engine_service()
            with svc._lock:
                payload = svc._sync_match_state_locked()
            self.assertEqual(payload["partner_name"], "三月兔")
            self.assertEqual(payload["match_bosses"], ["可可利亚", "史瓦罗", "丰饶玄鹿"])
            self.assertEqual(payload["current_boss"], "史瓦罗")
        finally:
            GLOBAL_MATCH_STATE.reset_for_new_match("test_hud_payload_teardown")

    def test_recognizer_cached_and_released_on_shutdown(self) -> None:
        svc = self._make_engine_service()
        mock_rec = MagicMock()
        with patch("core.perception.recognizer.LiveGameRecognizer", return_value=mock_rec) as cls_mock:
            r1 = svc._get_recognizer()
            r2 = svc._get_recognizer()
            self.assertIs(r1, r2)
            self.assertEqual(cls_mock.call_count, 1)

        svc.shutdown()
        mock_rec.release.assert_called_once()
        self.assertIsNone(svc._recognizer)

    def test_modifier_engine_honors_min_spend_gold_floor_override(self) -> None:
        fake_cfg = {
            "environment_modifiers": {
                "自定义节流环境": {
                    "interest_cap_delta": 10,
                    "min_spend_gold_floor": 70,
                    "buy_exp_weight_mult": 1.0,
                    "reroll_cost_override": None,
                    "cost_tier_bonus": {},
                    "bond_bonus": {},
                }
            },
            "strategy_modifiers": {
                "自定义冲刺策略": {
                    "interest_cap_delta": 0,
                    "min_spend_gold_floor": 20,
                    "buy_exp_weight_mult": 1.0,
                    "reroll_cost_override": None,
                    "cost_tier_bonus": {},
                    "bond_bonus": {},
                }
            },
        }
        rm_default = compile_runtime_modifiers({}, cfg=fake_cfg)
        self.assertEqual(rm_default.min_spend_gold_floor, 50)

        rm_env = compile_runtime_modifiers(
            {"investment_environments": ["自定义节流环境"]},
            cfg=fake_cfg,
        )
        self.assertEqual(rm_env.min_spend_gold_floor, 70)
        self.assertEqual(rm_env.interest_cap, 60)

        rm_both = compile_runtime_modifiers(
            {
                "investment_environments": ["自定义节流环境"],
                "investment_strategies": ["自定义冲刺策略"],
            },
            cfg=fake_cfg,
        )
        self.assertEqual(rm_both.min_spend_gold_floor, 20)

    def test_click_safe_exit_reads_ui_settings(self) -> None:
        executor = MagicMock()
        executor.click_box.return_value = True
        ctx = PerceptionContext(resolution=(1920, 1080), detections=[])
        with patch("core.state_machine.nodes.modals.base.click_target", return_value=True) as mock_click:
            ok = click_safe_exit(executor, ctx)
            self.assertTrue(ok)
            target = mock_click.call_args.args[1]
            # GLOBAL_SETTINGS.ui.bench_zone_sell_left is (0.0475, 0.85) -> (91, 918)
            self.assertEqual(target["center"], (91, 918))

    def test_action_executor_passive_foreground_guard_and_scancode_fix(self) -> None:
        from core.infra.action import ActionExecutor, KEYEVENTF_SCANCODE, KEYEVENTF_KEYUP
        from core.state_machine.subtasks.interaction import click_target, drag_safe

        exe = ActionExecutor(dry_run=False, use_clip_cursor=False, require_foreground=True)

        # 1. 非游戏窗口置顶时，严禁抢占焦点，且 click/click_box/drag/press_key/park_cursor 全部跳过
        with patch.object(exe, "get_game_hwnd", return_value=12345), \
             patch.object(exe, "is_game_foreground", return_value=False), \
             patch.object(exe, "focus_window") as mock_focus, \
             patch.object(ActionExecutor, "check_kill_switch", staticmethod(lambda: None)), \
             patch.object(ActionExecutor, "_send_inputs") as mock_send:
            r_click = exe.click(500, 500, is_capture_coords=True)
            r_box = exe.click_box([100, 100, 200, 200])
            r_drag = exe.drag(100, 100, 300, 300, is_capture_coords=True)
            r_key = exe.press_key(0x56)
            exe.park_cursor_safely()

            self.assertTrue(r_click.get("skipped"))
            self.assertEqual(r_click.get("reason"), "foreground_mismatch")
            self.assertTrue(r_box.get("skipped"))
            self.assertTrue(r_drag.get("skipped"))
            self.assertTrue(r_key.get("skipped"))
            mock_focus.assert_not_called()
            mock_send.assert_not_called()

            # interaction.py 包装层收到 skipped=True 时必须返回 False
            self.assertFalse(click_target(exe, {"box": [100, 100, 200, 200]}))
            self.assertFalse(drag_safe(exe, (100, 100), (300, 300)))

        # 2. 游戏窗口置顶时，press_key 使用 KEYEVENTF_SCANCODE 且 wVk 严格置 0
        sent_inputs = []
        with patch.object(exe, "get_game_hwnd", return_value=12345), \
             patch.object(exe, "is_game_foreground", return_value=True), \
             patch.object(ActionExecutor, "check_kill_switch", staticmethod(lambda: None)), \
             patch.object(ActionExecutor, "_send_inputs", side_effect=lambda ins: (sent_inputs.extend(ins), len(ins))[1]), \
             patch.object(exe, "_sleep", return_value=None):
            rec = exe.press_key(0x56)
            self.assertFalse(rec.get("skipped"))
            self.assertEqual(len(sent_inputs), 2)
            self.assertEqual(int(sent_inputs[0].u.ki.wVk), 0)
            self.assertTrue(bool(int(sent_inputs[0].u.ki.dwFlags) & KEYEVENTF_SCANCODE))
            self.assertEqual(int(sent_inputs[1].u.ki.wVk), 0)
            self.assertTrue(bool(int(sent_inputs[1].u.ki.dwFlags) & (KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP)))

    def test_game_detector_closed_event_and_shutdown_api(self) -> None:
        from fastapi.testclient import TestClient
        from api.server import create_app

        bus = EventBus()
        closed_events = []
        bus.add_hook("game.closed", lambda evt: closed_events.append(evt))

        states = iter([
            GameProcessStatus(
                detected=True,
                process_running=True,
                window_found=True,
                is_foreground=True,
                is_admin=True,
                pid=4321,
                hwnd=9999,
                width=1920,
                height=1080,
                client_x=100,
                client_y=50,
                checked_at=1.0,
            ),
            GameProcessStatus(
                detected=False,
                process_running=False,
                window_found=False,
                is_foreground=False,
                is_admin=True,
                checked_at=2.0,
            ),
        ])
        detector = GameProcessDetector(event_bus=bus, custom_probe=lambda: next(states))
        st1 = detector.detect(emit_if_changed=True)
        self.assertTrue(st1.is_foreground)
        self.assertEqual((st1.client_x, st1.client_y), (100, 50))
        self.assertEqual(len(closed_events), 0)

        st2 = detector.detect(emit_if_changed=True)
        self.assertFalse(st2.detected)
        self.assertEqual(len(closed_events), 1)

        root = Path(__file__).resolve().parents[2]
        app = create_app(
            project_root=root,
            custom_game_probe=lambda: GameProcessStatus(detected=False, message="mock", checked_at=1.0),
            enable_watcher=False,
        )
        with TestClient(app) as client:
            r_focus = client.post("/api/v1/system/focus-main")
            self.assertEqual(r_focus.status_code, 200)
            self.assertTrue(r_focus.json()["ok"])
            r = client.post("/api/v1/system/shutdown")
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.json()["ok"])


if __name__ == "__main__":
    unittest.main()
