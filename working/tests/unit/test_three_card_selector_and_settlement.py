# -*- coding: utf-8 -*-
"""Unit tests for core/state_machine/nodes/three_card_selector.py and settlement_node.py."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from core.settings import GLOBAL_SETTINGS
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes import three_card_selector as tcs
from core.state_machine.nodes.settlement_node import SettlementStateNode
from tests.support.fakes import FakeExecutor


class _StubMatcher:
    def __init__(self, table, default_conf=0.0):
        self._table = dict(table)
        self._default_conf = default_conf

    def match(self, raw_text: str, tokens=None):
        for key, (info, conf) in self._table.items():
            if key in (raw_text or ""):
                return dict(info), float(conf)
        return None, float(self._default_conf)


def _make_card(x: int, text: str) -> dict:
    return {
        "class_name": "slot_shop",
        "box": [x, 200, x + 200, 600],
        "center": (x + 100, 400),
        "ocr_text": text,
    }


def _make_confirm(text: str = "确认", box=None, center=None) -> dict:
    return {
        "class_name": "btn_confirm",
        "box": [860, 880, 1060, 940] if box is None else box,
        "center": (960, 910) if center is None else center,
        "ocr_text": text,
    }


class TestThreeCardSelector:
    def test_refresh_tracker_reset_and_synergy_scoring(self):
        tracker = tcs.ThreeCardRefreshTracker()
        tracker["strat_refresh_count"] = 2
        tracker["strat_refreshed_cols"].add(1)
        tracker["in_strat_flow"] = True
        node = SimpleNamespace(refresh_tracker=tracker)
        tcs._reset_three_card_refresh_state(node)
        assert tracker["strat_refresh_count"] == 0
        assert tracker["strat_refreshed_cols"] == set()
        assert tracker["in_strat_flow"] is False

        score, tags = tcs._calc_strat_synergy(
            "开拓银轨 姬子·启行 追击",
            active_roles={"姬子·启行"},
            main_bond="开拓银轨",
            sec_bonds=["追击"],
        )
        expected = (
            GLOBAL_SETTINGS.strategy.role_synergy_score
            + GLOBAL_SETTINGS.strategy.main_bond_synergy_score
            + GLOBAL_SETTINGS.strategy.sec_bond_synergy_score
        )
        assert pytest.approx(score) == expected
        assert len(tags) == 3

    def test_impact_penalty_bond_bias_and_conflict(self, monkeypatch):
        # Stub InvestmentSpecialHandler and GLOBAL_MATCH_STATE
        rule_conflict = SimpleNamespace(
            rule_id="strat_raise_cap",
            title="理财上限",
            bond_biases={"其他羁绊": 1.0},
            override_patch={"interest_cap_override": 100},
            behavior_flags={},
        )
        cur_assess = SimpleNamespace(
            override_patch=SimpleNamespace(interest_cap_override=0, combat_bidding_overrides={}),
            behavior_flags={"no_interest": True},
        )
        fake_handler = SimpleNamespace(
            match_rule=lambda ident, source_type=None: rule_conflict if "理财" in ident else None,
            assess=lambda environments=(), strategies=(): cur_assess,
        )
        monkeypatch.setattr(
            "core.decision.investment_special_handler.get_investment_special_handler",
            lambda: fake_handler,
        )
        import core.state_machine.match_state as ms_mod

        monkeypatch.setattr(
            ms_mod,
            "GLOBAL_MATCH_STATE",
            SimpleNamespace(
                investment_environments=["零利息环境"],
                investment_environment="零利息环境",
                investment_strategies=[],
            ),
        )

        penalty, tags = tcs._calc_strat_impact_penalty(
            "strat_raise_cap", "理财上限", main_bond="开拓银轨", sec_bonds=[]
        )
        assert penalty == -65.0  # -25 bond bias + -40 conflict
        assert any("-25" in t for t in tags)
        assert any("-40" in t for t in tags)

    def test_execute_three_card_select_ranking_model_wishlist_and_conflict(self, monkeypatch):
        env_m = _StubMatcher({})
        strat_m = _StubMatcher({
            "冲突卡": ({"title": "冲突卡", "content_id": "c_conflict", "tier": "T0", "weight": 110.0}, 0.9),
            "普通卡": ({"title": "普通卡", "content_id": "c_plain", "tier": "T1", "weight": 80.0}, 0.9),
            "心愿卡": ({"title": "心愿卡", "content_id": "c_wish", "tier": "T1", "weight": 75.0}, 0.9),
        })
        monkeypatch.setattr(tcs, "_get_dual_matchers", lambda *a, **kw: (env_m, strat_m))
        monkeypatch.setattr(
            tcs,
            "_calc_strat_impact_penalty",
            lambda s_id, s_title, *_a: (-40.0, ["冲突(-40)"]) if s_title == "冲突卡" else (0.0, []),
        )
        monkeypatch.setattr(
            "core.state_machine.session_store.expand_environment_identifiers",
            lambda xs: list(xs or ()),
        )
        monkeypatch.setattr(
            "core.state_machine.session_store.expand_strategy_identifiers",
            lambda xs: list(xs or ()),
        )
        monkeypatch.setattr(
            "core.decision.lineup_model_scorer.collect_live_match_context",
            lambda _pe: {"stage_plane": 1, "environment": "", "strategies": (), "items": ()},
        )
        import core.state_machine.match_state as ms_mod

        monkeypatch.setattr(ms_mod, "GLOBAL_MATCH_STATE", SimpleNamespace(add_investment_strategy=lambda _s: None))

        # 心愿卡: 75 + 20(ONNX) + wishlist_bonus > 冲突卡(110 - 40 = 70) and 普通卡(80)
        model_scorer = SimpleNamespace(
            has_guides=True,
            score_investment_strategy=lambda title, *_a, **_kw: (20.0, ["模型加分"]) if title == "心愿卡" else (0.0, []),
        )
        policy_engine = SimpleNamespace(
            main_bond="开拓银轨",
            secondary_bonds=[],
            client_override_environments=[],
            client_override_strategies=["心愿卡"],
            lineup_model_scorer=model_scorer,
        )
        board_ledger = SimpleNamespace(get_all_active_units=lambda: [])
        node = SimpleNamespace(
            matcher=None,
            policy_engine=policy_engine,
            board_ledger=board_ledger,
            refresh_tracker=tcs.ThreeCardRefreshTracker(),
        )
        cards = [_make_card(200, "冲突卡"), _make_card(600, "普通卡"), _make_card(1000, "心愿卡")]
        confirm = _make_confirm("确认")
        ctx = PerceptionContext(
            frame=np.zeros((1080, 1920, 3), dtype=np.uint8),
            resolution=(1920, 1080),
            detections=cards + [confirm],
        )
        exe = FakeExecutor()
        res = tcs._execute_three_card_select(node, ctx, exe, prefer_mode="strategy")
        assert res.success is True
        assert res.action_type == "strategy_selected"
        assert "心愿卡" in res.message
        # Should click 心愿卡 box [1000, 200, 1200, 600] and confirm box [860, 880, 1060, 940]
        assert [1000, 200, 1200, 600] in exe.box_clicks
        assert [860, 880, 1060, 940] in exe.box_clicks

    def test_execute_three_card_select_empty_fallback_idle(self, monkeypatch):
        monkeypatch.setattr(tcs, "_get_dual_matchers", lambda *a, **kw: (_StubMatcher({}), _StubMatcher({})))
        node = SimpleNamespace(matcher=None, policy_engine=None, board_ledger=None, refresh_tracker=tcs.ThreeCardRefreshTracker())
        ctx = PerceptionContext(resolution=(1920, 1080), detections=[])
        exe = FakeExecutor()
        res = tcs._execute_three_card_select(node, ctx, exe, prefer_mode="environment")
        assert res.success is True
        assert res.action_type == "env_idle"
        assert exe.clicks == []


class TestSettlementStateNode:
    def test_settlement_idle_and_skip_battle_start_button(self):
        node = SettlementStateNode()
        exe = FakeExecutor()
        ctx_empty = PerceptionContext(resolution=(1920, 1080), detections=[])
        res_idle = node.step(ctx_empty, exe)
        assert res_idle.success is True and res_idle.action_type == "settlement_idle"

        ctx_battle = PerceptionContext(
            resolution=(1920, 1080),
            detections=[_make_confirm("出战")],
        )
        res_battle = node.step(ctx_battle, exe)
        assert res_battle.success is True and res_battle.action_type == "settlement_idle"
        assert exe.clicks == []

    def test_settlement_round_confirm_records_telemetry_without_full_reset(self, monkeypatch):
        import core.state_machine.match_state as ms_mod

        monkeypatch.setattr(
            ms_mod,
            "GLOBAL_MATCH_STATE",
            SimpleNamespace(hp=75, stage="1-3", update_from_perception=lambda _c: None, mark_match_ended=lambda _r: None),
        )
        recorded = []
        telemetry = SimpleNamespace(record_round_snapshot=lambda **kw: recorded.append(kw))
        ledger_calls = []
        ledger = SimpleNamespace(
            round_num=3,
            current_gold=18,
            current_pop=4,
            on_settlement_confirmed=lambda: ledger_calls.append("round_confirmed"),
            reset_for_new_match=lambda: ledger_calls.append("full_reset"),
        )
        node = SettlementStateNode(board_ledger=ledger, telemetry_collector=telemetry)
        ctx = PerceptionContext(
            resolution=(1920, 1080),
            detections=[_make_confirm("继续")],
            ocr_tokens=[{"text": "胜利", "box": [100, 100, 200, 140]}],
        )
        ctx.all_ocr_text = "胜利"
        exe = FakeExecutor()
        res = node.step(ctx, exe)
        assert res.success is True and res.action_type == "settlement_confirmed"
        assert exe.box_clicks == [[860, 880, 1060, 940]]
        assert len(recorded) == 1 and recorded[0]["won"] is True and recorded[0]["player_hp"] == 75
        assert ledger_calls == ["round_confirmed"]

    def test_settlement_full_match_end_triggers_reset_hooks_and_tea_break_guard(self, monkeypatch):
        import core.state_machine.match_state as ms_mod

        ended_reasons = []
        monkeypatch.setattr(
            ms_mod,
            "GLOBAL_MATCH_STATE",
            SimpleNamespace(
                hp=0,
                stage="2-4",
                update_from_perception=lambda _c: None,
                mark_match_ended=lambda reason: ended_reasons.append(reason),
            ),
        )
        ledger_calls = []
        ledger = SimpleNamespace(
            round_num=8,
            current_gold=0,
            current_pop=5,
            on_settlement_confirmed=lambda: ledger_calls.append("round_confirmed"),
            reset_for_new_match=lambda: ledger_calls.append("full_reset"),
        )
        tracker = tcs.ThreeCardRefreshTracker()
        tracker["env_refresh_count"] = 1
        node = SettlementStateNode(board_ledger=ledger, refresh_tracker=tracker)
        ctx_end = PerceptionContext(
            resolution=(1920, 1080),
            detections=[_make_confirm("返回大厅")],
        )
        exe = FakeExecutor()
        res_end = node.step(ctx_end, exe)
        assert res_end.success is True and res_end.action_type == "settlement_confirmed"
        assert ended_reasons == ["settlement_full_match_end"]
        assert ledger_calls == ["full_reset"]
        assert tracker["env_refresh_count"] == 0

        # Tea break keyword suppresses full match reset even if stage/text would look like end
        ended_reasons.clear()
        ledger_calls.clear()
        ctx_tea = PerceptionContext(
            resolution=(1920, 1080),
            detections=[_make_confirm("离开")],
            ocr_tokens=[{"text": "幕间茶歇", "box": [100, 100, 220, 140]}],
        )
        ctx_tea.all_ocr_text = "幕间茶歇"
        res_tea = node.step(ctx_tea, exe)
        assert res_tea.success is True
        assert ended_reasons == []
        assert ledger_calls == ["round_confirmed"]

    def test_settlement_click_failed_returns_false(self):
        node = SettlementStateNode()
        ctx_bad = PerceptionContext(
            resolution=(1920, 1080),
            detections=[{"class_name": "btn_confirm", "box": [], "center": None, "ocr_text": "确认"}],
        )
        res = node.step(ctx_bad, FakeExecutor())
        assert res.success is False and res.action_type == "settlement_click_failed"
