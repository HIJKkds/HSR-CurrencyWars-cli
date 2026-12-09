# -*- coding: utf-8 -*-
"""Unit tests for v4 mid-layer I/O contracts, serialized action decoding, and minimal runner shell."""
from __future__ import annotations

from core.decision.unified_v3_guard import UNIFIED_ACTION_DIM
from core.state_machine.base import ActionResult, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.runner import CurrencyWarGameRunner
from core.state_machine.v4_interface import (
    V4Action,
    V4Observation,
    dispatch_v4_action,
    serialize_v4_observation,
)


def _sample_prep_ctx() -> PerceptionContext:
    return PerceptionContext(
        resolution=(1920, 1080),
        detections=[
            {"class_name": "slot_front", "box": [600, 520, 740, 680], "center": (670, 600), "role_name": "白厄", "star": 2, "conf": 0.95},
            {"class_name": "slot_shop", "box": [400, 900, 560, 1050], "center": (480, 975), "role_name": "海瑟音", "conf": 0.92},
            {"class_name": "btn_refresh", "box": [120, 990, 260, 1060], "center": (190, 1025), "conf": 0.96},
            {"class_name": "btn_battle", "box": [1720, 900, 1880, 990], "center": (1800, 945), "conf": 0.97},
        ],
        extra_info={"gold": 12, "current_pop": 1, "max_pop": 4, "level": 4, "hp": 88, "stage": "1-3"},
    )


def test_v4_observation_serialization_contract() -> None:
    ctx = _sample_prep_ctx()
    obs = serialize_v4_observation(ctx, StateID.SHOP_DECISION)
    assert isinstance(obs, V4Observation)
    assert obs.state_id == "SHOP_DECISION"
    assert obs.gold == 12
    assert obs.level == 4
    assert obs.hp == 88
    assert len(obs.action_mask) == UNIFIED_ACTION_DIM
    assert all(v in (0, 1) for v in obs.action_mask)
    d = obs.to_dict()
    assert d["state_id"] == "SHOP_DECISION"
    assert d["gold"] == 12


def test_v4_action_decode_and_noop_dispatch() -> None:
    act = V4Action.from_action_id(0, confidence=0.87, reason="unit_test")
    assert act.action_id == 0
    assert act.confidence == 0.87
    assert act.to_dict()["reason"] == "unit_test"

    ctx = _sample_prep_ctx()
    res = dispatch_v4_action(None, ctx=ctx, state_id=StateID.SHOP_DECISION, executor=None)
    assert isinstance(res, ActionResult)
    assert res.success is False
    assert res.action_type == "v4_noop"


def test_v4_runner_step_once_invokes_policy_and_lifecycle() -> None:
    seen: list[V4Observation] = []

    def _mock_policy(obs: V4Observation) -> V4Action:
        seen.append(obs)
        return V4Action(action_id=-1, action_type="noop", reason="mock_hold")

    runner = CurrencyWarGameRunner(policy_fn=_mock_policy)
    ctx = _sample_prep_ctx()
    res = runner.step_once(ctx)
    assert isinstance(res, ActionResult)
    assert len(seen) == 1
    assert seen[0].gold == 12
    assert res.action_type == "v4_noop"

    # Without policy_fn, runner safely idles
    runner.set_policy_fn(None)
    idle = runner.step_once(ctx)
    assert idle.success is False
    assert idle.action_type == "v4_idle"
    runner.stop()
