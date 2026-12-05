# -*- coding: utf-8 -*-
"""Regression tests for quantitative match quota (MatchQuotaTracker, Runner auto-pause, Agent Bridge)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

AUTOCHESS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AUTOCHESS_ROOT.parent
for _p in (str(AUTOCHESS_ROOT), str(REPO_ROOT), str(REPO_ROOT / "YOLO")):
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

from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.match_quota import MatchQuotaTracker, find_lobby_start_button


def _ctx_lobby(text: str = "开始货币战争", cls: str = "btn_battle") -> PerceptionContext:
    return PerceptionContext(
        detections=[{"class_name": cls, "box": [1200, 880, 1560, 960], "ocr_text": text}],
        all_ocr_text=text,
    )


def _ctx_in_match(text: str = "出战") -> PerceptionContext:
    return PerceptionContext(
        detections=[{"class_name": "btn_battle", "box": [1500, 880, 1720, 960], "ocr_text": text}],
        all_ocr_text=text,
    )


class TestMatchQuotaTracker(unittest.TestCase):
    def test_find_lobby_start_button_whitelist_and_exclusions(self):
        # Whitelist keywords match
        for kw in ("开始货币战争", "开始博弈", "标准博弈", "超频博弈", "开启对局"):
            self.assertIsNotNone(find_lobby_start_button(_ctx_lobby(kw)), f"Expected match for {kw}")
        # In-match battle / action / settlement advance buttons must NOT match
        for excluded in ("出战", "行动中", "返回货币战争", "下一步", "继续", ""):
            self.assertIsNone(find_lobby_start_button(_ctx_lobby(excluded)), f"Expected exclusion for {excluded}")

    def test_lobby_start_n1_exempts_first_and_pauses_on_second(self):
        q = MatchQuotaTracker(target_matches=1)
        # Program start already counts match #1
        self.assertEqual(q.matches_started, 1)
        self.assertFalse(q.quota_reached)

        # Frame 1..3 at lobby: first lobby rising edge is exempted (no double-count)
        for _ in range(3):
            snap = q.observe(_ctx_lobby("开始货币战争"), state_id=StateID.LOBBY.value)
            self.assertEqual(snap["matches_started"], 1)
            self.assertFalse(snap["quota_reached"])

        # Enter match #1
        snap = q.observe(_ctx_in_match("出战"), state_id=StateID.SHOP_DECISION.value)
        self.assertEqual(snap["matches_started"], 1)
        self.assertFalse(snap["quota_reached"])

        # Return to lobby after match #1 -> (n+1)-th detection triggers quota_reached
        snap = q.observe(_ctx_lobby("开始货币战争"), state_id=StateID.LOBBY.value)
        self.assertTrue(snap["quota_reached"])
        self.assertEqual(snap["matches_started"], 1)

    def test_lobby_start_n2_counts_accurately_with_debounce(self):
        q = MatchQuotaTracker(target_matches=2)
        # Match 1 lobby (exempted) + debounce
        q.observe(_ctx_lobby("开始货币战争"), state_id=StateID.LOBBY.value)
        q.observe(_ctx_lobby("开始货币战争"), state_id=StateID.LOBBY.value)
        self.assertEqual(q.matches_started, 1)
        self.assertFalse(q.quota_reached)

        # Play match 1 -> back to lobby -> starts match 2
        q.observe(_ctx_in_match(), state_id=StateID.SHOP_DECISION.value)
        snap = q.observe(_ctx_lobby("标准博弈"), state_id=StateID.LOBBY.value)
        self.assertEqual(snap["matches_started"], 2)
        self.assertFalse(snap["quota_reached"])
        # Multi-frame debounce on match 2 lobby must NOT trigger quota_reached
        snap2 = q.observe(_ctx_lobby("标准博弈"), state_id=StateID.LOBBY.value)
        self.assertEqual(snap2["matches_started"], 2)
        self.assertFalse(snap2["quota_reached"])

        # Play match 2 -> back to lobby -> 3rd lobby detection reaches quota
        q.observe(_ctx_in_match(), state_id=StateID.COMBAT.value)
        snap3 = q.observe(_ctx_lobby("开始货币战争"), state_id=StateID.LOBBY.value)
        self.assertTrue(snap3["quota_reached"])
        self.assertEqual(snap3["matches_started"], 2)

    def test_mid_match_start_consumes_initial_exemption(self):
        # n = 1 started mid-match: returning to lobby after current match stops immediately
        q1 = MatchQuotaTracker(target_matches=1)
        q1.observe(_ctx_in_match(), state_id=StateID.SHOP_DECISION.value)
        self.assertEqual(q1.matches_started, 1)
        snap = q1.observe(_ctx_lobby("开始货币战争"), state_id=StateID.LOBBY.value)
        self.assertTrue(snap["quota_reached"])
        self.assertEqual(snap["matches_started"], 1)

        # n = 2 started mid-match: returning to lobby starts match 2, next return stops
        q2 = MatchQuotaTracker(target_matches=2)
        q2.observe(_ctx_in_match(), state_id=StateID.SHOP_DECISION.value)
        s2 = q2.observe(_ctx_lobby("开始货币战争"), state_id=StateID.LOBBY.value)
        self.assertEqual(s2["matches_started"], 2)
        self.assertFalse(s2["quota_reached"])
        q2.observe(_ctx_in_match(), state_id=StateID.SHOP_DECISION.value)
        s3 = q2.observe(_ctx_lobby("开始货币战争"), state_id=StateID.LOBBY.value)
        self.assertTrue(s3["quota_reached"])
        self.assertEqual(s3["matches_started"], 2)

    def test_unlimited_zero_never_reaches_quota(self):
        q = MatchQuotaTracker(target_matches=0)
        q.observe(_ctx_lobby("开始货币战争"), state_id=StateID.LOBBY.value)
        for expected in (2, 3, 4):
            q.observe(_ctx_in_match(), state_id=StateID.SHOP_DECISION.value)
            snap = q.observe(_ctx_lobby("开始货币战争"), state_id=StateID.LOBBY.value)
            self.assertEqual(snap["matches_started"], expected)
            self.assertFalse(snap["quota_reached"])

    def test_lobby_single_frame_flicker_with_note_state_does_not_false_trigger(self):
        # Reproduce P2: while waiting in lobby, a single-frame OCR/YOLO miss + note_state(LOBBY/UNKNOWN)
        # must preserve leave_frames=2 debounce and NOT trigger a false rising edge or premature pause.
        q = MatchQuotaTracker(target_matches=1, leave_frames=2)
        empty_ctx = PerceptionContext(detections=[], all_ocr_text="")

        # Tick 1: lobby visible (first lobby exempted) + post-step note_state(LOBBY)
        snap1 = q.observe(_ctx_lobby("开始货币战争"), state_id=StateID.LOBBY.value)
        q.note_state(StateID.LOBBY.value)
        self.assertEqual(snap1["matches_started"], 1)
        self.assertFalse(snap1["quota_reached"])

        # Tick 2: single-frame OCR/YOLO flicker (button missed) + post-step note_state(UNKNOWN)
        snap2 = q.observe(empty_ctx, state_id=StateID.UNKNOWN.value)
        q.note_state(StateID.UNKNOWN.value)
        self.assertFalse(snap2["quota_reached"])

        # Tick 3: lobby button reappears -> must still be debounced (no false pause, no double count)
        snap3 = q.observe(_ctx_lobby("开始货币战争"), state_id=StateID.LOBBY.value)
        q.note_state(StateID.LOBBY.value)
        self.assertEqual(snap3["matches_started"], 1)
        self.assertFalse(snap3["quota_reached"])

        # Tick 4: actually enter in-match -> note_state consumes lobby edge immediately
        q.note_state(StateID.SHOP_DECISION.value)
        # Tick 5: return to lobby after match #1 -> now triggers quota_reached
        snap5 = q.observe(_ctx_lobby("开始货币战争"), state_id=StateID.LOBBY.value)
        self.assertTrue(snap5["quota_reached"])
        self.assertEqual(snap5["matches_started"], 1)

    def test_reset_starts_fresh_batch(self):
        q = MatchQuotaTracker(target_matches=1)
        q.observe(_ctx_in_match(), state_id=StateID.SHOP_DECISION.value)
        q.observe(_ctx_lobby("开始货币战争"), state_id=StateID.LOBBY.value)
        self.assertTrue(q.quota_reached)

        # Simulate manual resume after quota auto-pause
        q.reset()
        self.assertFalse(q.quota_reached)
        self.assertEqual(q.matches_started, 1)
        # First lobby frame after resume is exempted so the new match can start
        snap = q.observe(_ctx_lobby("开始货币战争"), state_id=StateID.LOBBY.value)
        self.assertFalse(snap["quota_reached"])
        self.assertEqual(snap["matches_started"], 1)


class TestAgentBridgeMatchQuota(unittest.TestCase):
    def test_bridge_configure_status_lite_projection_and_battle_guard(self):
        from core.agent_bridge.protocol import LITE_OBSERVE_FIELDS, project_snapshot_dict
        from core.agent_bridge.runtime import CurrencyWarsBridge

        bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
        try:
            # Invalid target_matches rejected
            bad_bool = bridge.configure(target_matches=True)
            self.assertFalse(bad_bool["ok"])
            self.assertEqual(bad_bool["reason"], "invalid_params")
            bad_neg = bridge.configure(target_matches=-1)
            self.assertFalse(bad_neg["ok"])

            # Valid target_matches=1 reflected in status (both full and lite)
            st = bridge.configure(target_matches=1)
            self.assertTrue(st["ok"])
            self.assertEqual(st["match_quota"]["target_matches"], 1)
            self.assertEqual(st["match_quota"]["matches_started"], 1)
            self.assertFalse(st["match_quota"]["quota_reached"])
            st_lite = bridge.status(lite=True)
            self.assertEqual(st_lite["match_quota"]["target_matches"], 1)

            # LITE_OBSERVE_FIELDS includes hud.match_quota
            self.assertIn("hud.match_quota", LITE_OBSERVE_FIELDS)
            projected = project_snapshot_dict(
                {"ok": True, "state": {"id": "lobby", "score": 0.9}, "hud": {"match_quota": st["match_quota"]}},
                LITE_OBSERVE_FIELDS,
            )
            self.assertEqual(projected["hud"]["match_quota"]["target_matches"], 1)

            # Trigger quota_reached via mid-match -> lobby
            bridge.match_quota.observe(_ctx_in_match(), state_id=StateID.SHOP_DECISION.value)
            lobby_ctx = _ctx_lobby("开始货币战争")
            bridge.match_quota.observe(lobby_ctx, state_id=StateID.LOBBY.value)
            self.assertTrue(bridge.match_quota.quota_reached)

            # _act_battle must block lobby start button with reason="match_quota_reached"
            bridge._last_ctx = lobby_ctx
            bridge._last_snapshot = {"hud": {"in_action": False, "match_quota": bridge.match_quota.snapshot()}}
            bridge._handle_targets = {"btn:battle": {"box": [1200, 880, 1560, 960], "center": [1380, 920], "ocr": "开始货币战争"}}
            res = bridge._act_battle({}, True)
            self.assertFalse(res.ok)
            self.assertTrue(res.skipped)
            self.assertEqual(res.reason, "match_quota_reached")

            # Normal in-match combat battle button must NOT be blocked by lobby quota check
            bridge._last_ctx = _ctx_in_match("出战")
            bridge._handle_targets = {"btn:battle": {"box": [1500, 880, 1720, 960], "center": [1610, 920], "ocr": "出战"}}
            res_combat = bridge._act_battle({}, True)
            self.assertTrue(res_combat.ok)
        finally:
            bridge.close()



class TestRunnerMatchQuotaIntegration(unittest.TestCase):
    def test_runner_resume_resets_quota_when_reached(self):
        import threading
        from core.state_machine.runner import CurrencyWarGameRunner

        # Construct bare runner instance without heavy YOLO/WGC startup
        runner = object.__new__(CurrencyWarGameRunner)
        runner._lifecycle_lock = threading.RLock()
        runner._pause_event = threading.Event()
        runner._pause_event.clear()  # paused
        runner._is_paused = True
        runner._is_running = True
        runner.on_log = lambda _msg: None
        runner.match_quota = MatchQuotaTracker(target_matches=1)

        # Drive quota to reached
        runner.match_quota.observe(_ctx_in_match(), state_id=StateID.SHOP_DECISION.value)
        runner.match_quota.observe(_ctx_lobby("开始货币战争"), state_id=StateID.LOBBY.value)
        self.assertTrue(runner.match_quota.quota_reached)

        # Resume after quota pause must reset counter for a fresh batch of n matches
        runner.resume()
        self.assertFalse(runner.match_quota.quota_reached)
        self.assertEqual(runner.match_quota.matches_started, 1)
        self.assertEqual(runner.match_quota.target_matches, 1)
        self.assertTrue(runner._pause_event.is_set())

if __name__ == "__main__":
    unittest.main()
