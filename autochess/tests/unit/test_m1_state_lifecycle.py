# -*- coding: utf-8 -*-
"""M1 Feature 2 tests: GLOBAL_MATCH_STATE lifecycle, LOBBY scoring, Dialogue PartnerRecord fix, Runner HP & interactive UI."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from core.infra.action import ActionExecutor
from core.state_machine.arbiter import build_currency_war_state_machine
from core.state_machine.base import ActionResult, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE, PartnerRecord
from core.state_machine.nodes.combat_node import LobbyStateNode
from core.state_machine.runner import CurrencyWarGameRunner
from core.state_machine.scorer import MultiModalScorer
from core.state_machine.session_store import MatchSessionStore


class _FakeCapture:
    is_running = False

    def start(self):
        return False

    def stop(self):
        return None

    def capture_single_frame(self, timeout=0.5):
        return np.zeros((1080, 1920, 3), dtype=np.uint8)


class _SpyStateMachine:
    def __init__(self, step_cb=None):
        self.current_state = StateID.UNKNOWN
        self.last_best_score = 0.9
        self.nodes = {}
        self.session_store = None
        self.telemetry_collector = None
        self.step_calls = 0
        self.history_resets = 0
        self.step_cb = step_cb

    def get_state(self, sid):
        return self.nodes.get(sid)

    def reset_history(self):
        self.history_resets += 1

    def step(self, ctx, executor=None):
        self.step_calls += 1
        self.current_state = StateID.COMBAT
        if self.step_cb:
            return self.step_cb(ctx, executor)
        return ActionResult(success=True, action_type="combat_started", message="出战")


class TestM1StateLifecycle(unittest.TestCase):
    def setUp(self):
        GLOBAL_MATCH_STATE.reset_for_new_match("test_setup")

    def tearDown(self):
        GLOBAL_MATCH_STATE.reset_for_new_match("test_teardown")

    def test_lobby_scorer_and_node_safe_isolation(self):
        # 1) Bare btn_battle with NO OCR -> SETTLEMENT (preserves test_state_1), NOT LOBBY
        bare_ctx = PerceptionContext(
            detections=[{"class_name": "btn_battle", "box": [800, 800, 1000, 900], "center": (900, 850)}]
        )
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.LOBBY, bare_ctx)), 0.0)
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.SETTLEMENT, bare_ctx)), 0.90)

        # 2) Explicit start/lobby screen -> LOBBY >= 0.90 and SETTLEMENT == 0.0
        lobby_ctx = PerceptionContext(
            detections=[
                {"class_name": "btn_battle", "box": [800, 800, 1040, 900], "center": (920, 850), "ocr_text": "开始游戏"}
            ]
        )
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.LOBBY, lobby_ctx)), 0.90)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.SETTLEMENT, lobby_ctx)), 0.0)

        # 3) LobbyStateNode resets GLOBAL_MATCH_STATE on boardless start screen without advancing round
        GLOBAL_MATCH_STATE.mark_match_ended("stage_3_7_final_battle")
        GLOBAL_MATCH_STATE.set_partner("绯绯狐", "feifeihu_1", "绯绯狐1号")
        old_mid = GLOBAL_MATCH_STATE.match_id
        node = LobbyStateNode()
        start_round = node.board_ledger.round_num
        res = node.step(lobby_ctx, ActionExecutor(dry_run=True))
        self.assertTrue(res.success)
        self.assertEqual(res.action_type, "lobby_ready")
        self.assertNotEqual(GLOBAL_MATCH_STATE.match_id, old_mid)
        self.assertIsNone(GLOBAL_MATCH_STATE.partner)
        self.assertEqual(node.board_ledger.round_num, start_round)

    def test_end_to_end_slot_partner_to_policy_modifiers_via_arbiter(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdb = Path(tmpdir) / "partner_variants.json"
            pdb.write_text(
                json.dumps(
                    {
                        "by_variant_id": {
                            "sanyuetu_2": {
                                "partner_name": "三月兔",
                                "display_label": "三月兔·买经验+1",
                                "effect_keywords": ["三月兔", "购买经验"],
                            }
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            orig_db = GLOBAL_MATCH_STATE._partner_db_path
            GLOBAL_MATCH_STATE._partner_db_path = pdb
            GLOBAL_MATCH_STATE._partner_db_mtime = -1.0
            store = None
            try:
                store = MatchSessionStore(session_dir=tmpdir)
                store.start_new_match()
                sm = build_currency_war_state_machine(dry_run=True, session_store=store)
                ctx = PerceptionContext(
                    detections=[
                        {"class_name": "slot_partner", "box": [200, 120, 500, 420], "ocr_text": "三月兔 购买经验"},
                        {"class_name": "num_hp", "box": [20, 20, 90, 60], "ocr_text": "92"},
                        {"class_name": "num_stage", "box": [120, 20, 200, 55], "ocr_text": "1-1"},
                    ]
                )
                sm.step(ctx, ActionExecutor(dry_run=True))
                self.assertEqual(GLOBAL_MATCH_STATE.hp, 92)
                self.assertEqual(GLOBAL_MATCH_STATE.stage, "1-1")
                self.assertIsNotNone(GLOBAL_MATCH_STATE.partner)
                self.assertEqual(GLOBAL_MATCH_STATE.partner.name, "三月兔")
                rm = sm.policy_engine.runtime_modifiers
                self.assertIsNotNone(rm)
                self.assertEqual(rm.interest_cap, 50)
                self.assertEqual(rm.min_spend_gold_floor, 50)
                self.assertAlmostEqual(rm.buy_exp_weight_mult, 1.0, places=4)
            finally:
                if store is not None:
                    store.close()
                GLOBAL_MATCH_STATE._partner_db_path = orig_db
                GLOBAL_MATCH_STATE._partner_db_mtime = -1.0

    def test_match_reset_after_end_and_not_mid_match(self):
        GLOBAL_MATCH_STATE.set_partner("汪汪丹", "wangwangdan_1", "汪汪丹·单次败北保底")
        GLOBAL_MATCH_STATE.set_investment_environment("红钻贵族")
        mid1 = GLOBAL_MATCH_STATE.match_id

        # Mid-match 1-1 update must NOT reset partner/environment
        GLOBAL_MATCH_STATE.update_from_perception(
            PerceptionContext(detections=[{"class_name": "num_stage", "ocr_text": "1-1"}])
        )
        self.assertEqual(GLOBAL_MATCH_STATE.match_id, mid1)
        self.assertEqual(GLOBAL_MATCH_STATE.investment_environment, "红钻贵族")

        # Mark ended at 3-7, then new match slot_partner triggers clean reset
        GLOBAL_MATCH_STATE.mark_match_ended("stage_3_7_final_battle")
        self.assertTrue(GLOBAL_MATCH_STATE.is_match_ended)

        with tempfile.TemporaryDirectory() as tmpdir:
            pdb = Path(tmpdir) / "partner_variants.json"
            pdb.write_text(
                json.dumps(
                    {
                        "by_variant_id": {
                            "feifeihu_1": {
                                "partner_name": "绯绯狐",
                                "display_label": "绯绯狐1号",
                                "effect_keywords": ["金币"],
                            }
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            orig_db = GLOBAL_MATCH_STATE._partner_db_path
            GLOBAL_MATCH_STATE._partner_db_path = pdb
            GLOBAL_MATCH_STATE._partner_db_mtime = -1.0
            try:
                GLOBAL_MATCH_STATE.update_from_perception(
                    PerceptionContext(
                        detections=[{"class_name": "slot_partner", "ocr_text": "绯绯狐 金币"}]
                    )
                )
                self.assertNotEqual(GLOBAL_MATCH_STATE.match_id, mid1)
                self.assertFalse(GLOBAL_MATCH_STATE.is_match_ended)
                self.assertIsNone(GLOBAL_MATCH_STATE.investment_environment)
                self.assertEqual(GLOBAL_MATCH_STATE.partner.variant_id, "feifeihu_1")
            finally:
                GLOBAL_MATCH_STATE._partner_db_path = orig_db
                GLOBAL_MATCH_STATE._partner_db_mtime = -1.0

    def test_runner_interactive_ui_15_classes_and_zero_hp_status(self):
        statuses = []
        done = threading.Event()
        frames = [
            {
                "detections": [
                    {"class_name": "slot_partner", "box": [100, 100, 300, 300], "ocr_text": "开局伙伴"},
                    {"class_name": "num_hp", "box": [10, 10, 80, 50], "ocr_text": "0"},
                ],
                "ocr_results": [],
                "resolution": (1920, 1080),
                "extra_info": {"hp": 0, "stage_code": "2-1"},
            }
        ]

        class _FakeRec:
            def capture_frame(self, prefer_game=True, allow_desktop_fallback=True):
                return np.zeros((1080, 1920, 3), dtype=np.uint8), "fake", 0.0

            def recognize(self, frame):
                return frames[0]

        sm = _SpyStateMachine()
        with tempfile.TemporaryDirectory() as tmpdir:
            store = MatchSessionStore(session_dir=tmpdir)
            store.start_new_match()

            def _on_status(st):
                statuses.append(st)
                done.set()

            runner = CurrencyWarGameRunner(
                recognizer=_FakeRec(),
                state_machine=sm,
                executor=ActionExecutor(dry_run=True),
                dry_run=True,
                on_status_change=_on_status,
                session_store=store,
            )
            runner.capture_device = _FakeCapture()
            runner.start()
            done.wait(timeout=3.0)
            runner.stop()

        # slot_partner 已移出状态判别与交互门禁，仅做被动信息收集
        self.assertEqual(sm.step_calls, 0, "slot_partner should be passive info-only")
        self.assertTrue(statuses)
        self.assertEqual(statuses[0]["hp"], 0, "0 HP must NOT be coerced to 100")
        self.assertEqual(statuses[0]["stage"], "2-1")

    def test_session_store_sync_resets_hp_and_stage_on_match_change(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = MatchSessionStore(session_dir=tmpdir)
            store.start_new_match()

            GLOBAL_MATCH_STATE.update_hp(0)
            GLOBAL_MATCH_STATE.update_stage("3-7")
            GLOBAL_MATCH_STATE.mark_match_ended("stage_3_7_final_battle")
            store.sync_from_match_state(GLOBAL_MATCH_STATE)
            self.assertEqual(store.get_state().get("hp"), 0)
            self.assertEqual(store.get_state().get("stage"), "3-7")

            GLOBAL_MATCH_STATE.reset_for_new_match("new_match")
            store.sync_from_match_state(GLOBAL_MATCH_STATE)
            st = store.get_state()
            self.assertIsNone(st.get("hp"))
            self.assertEqual(st.get("stage"), "")
            ms_min = store.get_minimal_state()
            self.assertEqual(ms_min.round_id[0], 1)
            store.close()

    def test_settlement_ignores_passive_15class_hud_but_blocks_modal_and_shop(self):
        passive_ctx = PerceptionContext(
            detections=[
                {"class_name": "btn_battle", "conf": 0.90, "box": [800, 800, 1000, 900], "center": (900, 850)},
                {"class_name": "num_hp", "conf": 0.90, "box": [20, 20, 90, 60]},
                {"class_name": "num_stage", "conf": 0.90, "box": [120, 20, 200, 55]},
                {"class_name": "slot_partner", "conf": 0.90, "box": [40, 200, 120, 280]},
                {"class_name": "btn_auto_battle", "conf": 0.90, "box": [1750, 20, 1880, 70]},
            ]
        )
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.SETTLEMENT, passive_ctx)), 0.90)

        special_shop_ctx = PerceptionContext(
            detections=[
                {"class_name": "btn_battle", "conf": 0.90, "box": [800, 800, 1000, 900], "center": (900, 850)},
                {"class_name": "slot_special_shop", "conf": 0.90, "box": [400, 200, 800, 600]},
            ]
        )
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.SETTLEMENT, special_shop_ctx)), 0.0)

    def test_ended_match_stage_1_1_and_runner_restart_cleanup_and_auto_battle_guard(self):
        # 1) GLOBAL_MATCH_STATE ended at 3-7 / hp=0 -> new frame with num_stage=1-1, num_hp=100 resets cleanly
        GLOBAL_MATCH_STATE.set_investment_environment("红钻贵族")
        GLOBAL_MATCH_STATE.update_stage("3-7")
        GLOBAL_MATCH_STATE.update_hp(0)
        GLOBAL_MATCH_STATE.mark_match_ended("stage_3_7_final_battle")
        mid_old = GLOBAL_MATCH_STATE.match_id

        GLOBAL_MATCH_STATE.update_from_perception(
            PerceptionContext(
                detections=[
                    {"class_name": "num_stage", "box": [120, 20, 200, 55], "ocr_text": "1-1"},
                    {"class_name": "num_hp", "box": [20, 20, 90, 60], "ocr_text": "100"},
                ]
            )
        )
        self.assertNotEqual(GLOBAL_MATCH_STATE.match_id, mid_old)
        self.assertFalse(GLOBAL_MATCH_STATE.is_match_ended)
        self.assertIsNone(GLOBAL_MATCH_STATE.investment_environment)
        self.assertEqual(GLOBAL_MATCH_STATE.hp, 100)
        self.assertEqual(GLOBAL_MATCH_STATE.stage, "1-1")

        # 2) Runner.start() on ended match cleans board_ledger, policy_engine & session_store
        GLOBAL_MATCH_STATE.mark_match_ended("defeated_hp_zero")
        sm = build_currency_war_state_machine(dry_run=True)
        bl = sm.board_ledger
        pe = sm.policy_engine
        bl.round_num = 18
        bl.record_temporary_bond("流萤", "巡海游侠")
        pe.sync_empowered_synergy_roles({"巡海游侠": {"流萤"}})

        statuses = []
        done = threading.Event()

        class _AutoBattleRec:
            def capture_frame(self, prefer_game=True, allow_desktop_fallback=True):
                return np.zeros((1080, 1920, 3), dtype=np.uint8), "fake", 0.0

            def recognize(self, frame):
                return {
                    "detections": [{"class_name": "btn_auto_battle", "conf": 0.9, "box": [1750, 20, 1880, 70]}],
                    "ocr_results": [],
                    "resolution": (1920, 1080),
                    "extra_info": {},
                }

        with tempfile.TemporaryDirectory() as tmpdir:
            store = MatchSessionStore(session_dir=tmpdir)
            store.start_new_match()
            logs = []

            def _on_status(st):
                statuses.append(st)
                done.set()

            runner = CurrencyWarGameRunner(
                recognizer=_AutoBattleRec(),
                state_machine=sm,
                executor=ActionExecutor(dry_run=True),
                dry_run=True,
                on_log=logs.append,
                on_status_change=_on_status,
                session_store=store,
            )
            runner.capture_device = _FakeCapture()
            runner.start()
            self.assertEqual(bl.round_num, 1)
            self.assertEqual(bl.get_empowered_synergy_roles(), {})
            self.assertEqual(pe._empowered_synergy_roles, {})
            done.wait(timeout=3.0)
            runner.stop()

        self.assertTrue(statuses)
        self.assertIn("按键 V", statuses[0]["last_action_desc"])
        self.assertFalse(any("未匹配到高置信度对局状态" in m for m in logs))

    def test_round_advance_idempotency_on_combat_and_settlement(self):
        """同一回合内连续点击出战 / 连续结算确认绝不重复 +1 回合。"""
        from core.decision.board_ledger import BoardLedger

        ledger = BoardLedger()
        self.assertEqual(ledger.round_num, 1)

        # 同一回合内连续点击出战按钮：仅首次推进回合 1 -> 2
        self.assertTrue(ledger.advance_round_on_combat())
        self.assertEqual(ledger.round_num, 2)
        self.assertFalse(ledger.advance_round_on_combat())
        self.assertEqual(ledger.round_num, 2)

        # 随后进入结算界面点击确认（含多页连续点击）：解锁回合锁但绝不重复 +1
        self.assertFalse(ledger.on_settlement_confirmed())
        self.assertEqual(ledger.round_num, 2)
        self.assertFalse(ledger.on_settlement_confirmed())
        self.assertEqual(ledger.round_num, 2)

        # 下一回合再次点击出战：正常推进 2 -> 3
        self.assertTrue(ledger.advance_round_on_combat())
        self.assertEqual(ledger.round_num, 3)

    def test_armament_box_node_prefers_carry_top_equipment_by_pinyin_alias(self):
        """兵装箱节点能解析拼音代号（fzlpx）并优先选择场上主 C 的 Top 推荐成装。"""
        from core.decision.board_ledger import BoardLedger
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.state_machine.nodes.armament_node import ArmamentBoxStateNode

        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "奇兽花园"
        ledger = BoardLedger()
        ledger.update_field_slot(0, role_name="阿格莱雅", star=2, is_occupied=True)
        arm_node = ArmamentBoxStateNode(policy_engine=pe, board_ledger=ledger)
        arm_ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_item", "name": "拳套", "box": [400, 400, 500, 500], "center": (450, 450)},
                {"class_name": "slot_item", "name": "fzlpx", "box": [700, 400, 800, 500], "center": (750, 450)},
                {"class_name": "btn_battle", "box": [850, 800, 1050, 860], "center": (950, 830), "ocr_text": "确认选择"},
            ]
        )
        exe = ActionExecutor(dry_run=True)
        res = arm_node.step(arm_ctx, exe)
        self.assertTrue(res.success)
        # fzlpx (反重力皮靴) 是阿格莱雅的 Top 推荐成装，评分显著高于普通散件拳套
        self.assertIn("反重力皮靴", res.message)

    def test_partner_record_injection_into_match_state_and_session_store(self):
        rec = PartnerRecord(name="绯绯狐", variant_id="feifeihu_1", display_label="绯绯狐1号")
        with tempfile.TemporaryDirectory() as tmpdir:
            store = MatchSessionStore(session_dir=tmpdir)
            store2 = None
            try:
                store.start_new_match()

                # 1) ctx.extra_info["assigned_partner"] = PartnerRecord -> update_from_perception preserves fields
                ctx = PerceptionContext(extra_info={"assigned_partner": rec})
                changed = GLOBAL_MATCH_STATE.update_from_perception(ctx)
                self.assertTrue(changed)
                self.assertIsInstance(GLOBAL_MATCH_STATE.partner, PartnerRecord)
                self.assertEqual(GLOBAL_MATCH_STATE.partner.name, "绯绯狐")
                self.assertEqual(GLOBAL_MATCH_STATE.partner.variant_id, "feifeihu_1")
                self.assertEqual(GLOBAL_MATCH_STATE.partner.display_label, "绯绯狐1号")
                self.assertNotIn("PartnerRecord(", GLOBAL_MATCH_STATE.partner.name)

                store.sync_from_match_state(GLOBAL_MATCH_STATE)
                st1 = store.get_state()
                self.assertEqual(st1["assigned_partner"], "绯绯狐1号")
                self.assertEqual(st1["partner"]["name"], "绯绯狐")

                # 2) session_store.update_context(assigned_partner=PartnerRecord(...)) persists without TypeError
                store2 = MatchSessionStore(session_dir=Path(tmpdir) / "s2")
                store2.start_new_match()
                st2 = store2.update_context(assigned_partner=rec)
                self.assertEqual(st2["assigned_partner"], "绯绯狐")
                self.assertEqual(st2["partner"]["variant_id"], "feifeihu_1")

                # 3) ctx.extra_info["assigned_partner"] = dict -> update_from_perception preserves fields
                GLOBAL_MATCH_STATE.reset_for_new_match("dict_partner_test")
                changed_dict = GLOBAL_MATCH_STATE.update_from_perception(
                    PerceptionContext(extra_info={"assigned_partner": rec.to_dict()})
                )
                self.assertTrue(changed_dict)
                self.assertEqual(GLOBAL_MATCH_STATE.partner, rec)
            finally:
                store.close()
                if store2 is not None:
                    store2.close()

    def test_session_store_partner_dict_overwrite_backfill_and_event_safety(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            # 1) update_context(assigned_partner=<dict>) coerces assigned_partner to str and populates partner dict
            s_dict = MatchSessionStore(session_dir=base / "dict_ap")
            s_dict.start_new_match()
            st_dict = s_dict.update_context(
                assigned_partner={
                    "name": "三月兔",
                    "variant_id": "sanyuetu_2",
                    "display_label": "三月兔·买经验+1",
                }
            )
            self.assertIsInstance(st_dict["assigned_partner"], str)
            self.assertEqual(st_dict["assigned_partner"], "三月兔")
            self.assertEqual(st_dict["partner"]["variant_id"], "sanyuetu_2")
            self.assertEqual(s_dict.get_minimal_state().assigned_partner_id, "三月兔")
            self.assertNotIn("{", s_dict.get_minimal_state().assigned_partner_id)

            # 2) Sequential overwrite refreshes self._state["partner"] cleanly;
            #    string label overwrite clears stale partner from previous distinct partner
            s_over = MatchSessionStore(session_dir=base / "overwrite")
            s_over.start_new_match()
            s_over.update_context(
                assigned_partner=PartnerRecord("三月兔", "sanyuetu_2", "三月兔·买经验+1")
            )
            st_over = s_over.update_context(
                assigned_partner=PartnerRecord("汪汪丹", "wangwangdan_1", "汪汪丹·单次败北保底")
            )
            self.assertEqual(st_over["assigned_partner"], "汪汪丹")
            self.assertEqual(st_over["partner"]["name"], "汪汪丹")
            self.assertEqual(st_over["partner"]["variant_id"], "wangwangdan_1")

            st_str = s_over.update_context(assigned_partner="绯绯狐")
            self.assertEqual(st_str["assigned_partner"], "绯绯狐")
            self.assertIsNone(st_str.get("partner"))

            # 3) update_context(partner=PartnerRecord(...)) without assigned_partner backfills assigned_partner
            s_p = MatchSessionStore(session_dir=base / "partner_only")
            s_p.start_new_match()
            st_p = s_p.update_context(partner=PartnerRecord("汪汪丹", "wangwangdan_1", "汪汪丹·单次败北保底"))
            self.assertEqual(st_p["assigned_partner"], "汪汪丹")
            self.assertEqual(s_p.get_minimal_state().assigned_partner_id, "汪汪丹")

            # 4) start_new_match(assigned_partner=PartnerRecord(...)), record_event JSON safety, & restore_to_runtime
            s_ev = MatchSessionStore(session_dir=base / "events_and_start")
            st_init = s_ev.start_new_match(
                assigned_partner=PartnerRecord("三月兔", "sanyuetu_2", "三月兔·买经验+1")
            )
            self.assertEqual(st_init["assigned_partner"], "三月兔")
            self.assertEqual(st_init["partner"]["variant_id"], "sanyuetu_2")

            s_ev.record_event(
                "partner_assigned",
                {"partner": PartnerRecord("汪汪丹", "wangwangdan_1", "汪汪丹·单次败北保底")},
            )
            st_after_ev = s_ev.get_state()
            self.assertEqual(st_after_ev["assigned_partner"], "汪汪丹")
            self.assertEqual(st_after_ev["partner"]["variant_id"], "wangwangdan_1")
            ev_lines = s_ev.events_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(ev_lines), 1)
            parsed_ev = json.loads(ev_lines[0])
            self.assertEqual(parsed_ev["payload"]["partner"]["name"], "汪汪丹")

            # Legacy persisted snapshot with dict in assigned_partner restores cleanly
            s_restore = MatchSessionStore(session_dir=base / "restore_dict")
            ok = s_restore.restore_to_runtime(
                snapshot={
                    "match_id": "m_legacy",
                    "status": "in_progress",
                    "assigned_partner": {
                        "name": "三月兔",
                        "variant_id": "sanyuetu_2",
                        "display_label": "三月兔·买经验+1",
                    },
                }
            )
            self.assertTrue(ok)
            self.assertEqual(s_restore.get_minimal_state().assigned_partner_id, "三月兔")
            for _st in (s_dict, s_over, s_p, s_ev, s_restore):
                _st.close()


if __name__ == "__main__":
    unittest.main()
