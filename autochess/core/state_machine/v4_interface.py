# -*- coding: utf-8 -*-
"""v4 model input/output contract and serialized action dispatcher (zero hardcoded rules)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

from core.decision.unified_v3_guard import (
    UNIFIED_ACTION_DIM,
    build_unified_affordance_mask,
    decode_unified_action,
)
from core.state_machine.base import ActionResult, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.unified_v3_bridge import (
    UnifiedPolicyV3LiveBridge,
    build_live_v3_observation,
)


@dataclass
class V4Observation:
    """Serialized state snapshot fed into v4 policy models."""

    state_id: str
    affordance: str
    stage: str = "1-1"
    plane: int = 1
    gold: int = 0
    level: int = 3
    exp: int = 0
    hp: int = 100
    current_pop: int = 0
    max_pop: int = 3
    field_units: List[Dict[str, Any]] = field(default_factory=list)
    bench_units: List[Dict[str, Any]] = field(default_factory=list)
    shop_slots: List[Dict[str, Any]] = field(default_factory=list)
    bag_items: List[str] = field(default_factory=list)
    modal_options: List[Dict[str, Any]] = field(default_factory=list)
    match_bosses: List[str] = field(default_factory=list)
    enemy_affixes: List[str] = field(default_factory=list)
    action_mask: List[int] = field(default_factory=lambda: [0] * UNIFIED_ACTION_DIM)
    raw_obs: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class V4Action:
    """Serialized action command emitted by a v4 policy model."""

    action_id: int = -1
    action_type: str = "noop"
    params: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    reason: str = ""

    @classmethod
    def from_action_id(cls, action_id: int, *, confidence: float = 1.0, reason: str = "") -> "V4Action":
        decoded = decode_unified_action(int(action_id))
        act_type = str(decoded.get("type") or "noop")
        params = {k: v for k, v in decoded.items() if k != "type"}
        return cls(
            action_id=int(action_id),
            action_type=act_type,
            params=params,
            confidence=float(confidence),
            reason=str(reason or ""),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class V4PolicyProtocol(Protocol):
    """Minimal callable interface implemented by v4 models (ONNX / PyTorch / remote RPC)."""

    def select_action(self, obs: V4Observation) -> Optional[V4Action]: ...


V4PolicyFn = Callable[[V4Observation], Optional[V4Action]]


def serialize_v4_observation(
    ctx: PerceptionContext,
    state_id: StateID,
    *,
    board_ledger: Any = None,
    match_state: Any = None,
) -> V4Observation:
    """Serialize upstream perception + board ledger into a clean v4 model input object."""
    raw_res = build_live_v3_observation(
        ctx,
        state_id,
        board_ledger=board_ledger,
        match_state=match_state,
    )
    raw = raw_res[0] if isinstance(raw_res, tuple) else raw_res
    mask_arr = build_unified_affordance_mask(raw)
    mask_list = [int(bool(x)) for x in mask_arr]
    return V4Observation(
        state_id=state_id.name if isinstance(state_id, StateID) else str(state_id),
        affordance=str(raw.get("affordance") or "board_prep"),
        stage=str(raw.get("stage_id") or raw.get("stage") or "1-1"),
        plane=int(raw.get("plane") or 1),
        gold=int(raw.get("gold") or 0),
        level=int(raw.get("level") or 3),
        exp=int(raw.get("exp") or 0),
        hp=int(raw.get("hp") or 100),
        current_pop=int(raw.get("current_pop") or 0),
        max_pop=int(raw.get("max_pop") or 3),
        field_units=list(raw.get("field_units") or ()),
        bench_units=list(raw.get("bench_units") or ()),
        shop_slots=list(raw.get("shop_slots") or ()),
        bag_items=list(raw.get("bag_items") or ()),
        modal_options=list(raw.get("modal_options") or ()),
        match_bosses=list(raw.get("match_bosses") or ()),
        enemy_affixes=list(raw.get("enemy_affixes") or ()),
        action_mask=mask_list,
        raw_obs=raw,
    )


def dispatch_v4_action(
    action: Optional[V4Action],
    *,
    ctx: PerceptionContext,
    state_id: StateID,
    executor: Any,
    bridge: Optional[UnifiedPolicyV3LiveBridge] = None,
    board_ledger: Any = None,
) -> ActionResult:
    """Execute a serialized V4Action against the live game UI via the low-level bridge."""
    if action is None or action.action_type in ("", "noop"):
        return ActionResult(success=False, action_type="v4_noop", message="no_action")
    active_bridge = bridge or UnifiedPolicyV3LiveBridge()
    res = active_bridge.try_execute_live(
        ctx,
        state_id,
        executor,
        board_ledger=board_ledger,
    )
    if res is not None:
        return res
    return ActionResult(
        success=False,
        action_type=f"v4_{action.action_type}",
        message="bridge_unavailable_or_masked",
    )


__all__ = [
    "V4Action",
    "V4Observation",
    "V4PolicyFn",
    "V4PolicyProtocol",
    "dispatch_v4_action",
    "serialize_v4_observation",
]
