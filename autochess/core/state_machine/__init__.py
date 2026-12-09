# -*- coding: utf-8 -*-
"""Minimal v4 state observation, scoring, runner shell, and serialized UI helpers."""
from core.state_machine._scorer import FeatureWeightConfig, ScorerResult, StateSignature, is_boss_preview_card
from core.state_machine._session.store import MatchSessionStore
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.match_quota import MatchQuotaTracker
from core.state_machine.match_state import (
    GLOBAL_MATCH_STATE, FieldCharacterRecord, MatchRuntimeState, PartnerRecord,
)
from core.state_machine.runner import CurrencyWarGameRunner
from core.state_machine.scorer import MultiModalScorer
from core.state_machine.ui_helpers import (
    extract_enemy_affixes_from_ctx, extract_match_bosses_from_ctx,
    find_modal_confirm_button, resolve_card_option_text, resolve_sell_anchor,
)
from core.state_machine.v4_interface import (
    V4Action, V4Observation, V4PolicyFn, V4PolicyProtocol,
    dispatch_v4_action, serialize_v4_observation,
)

__all__ = [
    "ActionResult", "BaseStateNode", "CurrencyWarGameRunner", "FeatureWeightConfig",
    "FieldCharacterRecord", "GLOBAL_MATCH_STATE", "MatchQuotaTracker", "MatchRuntimeState",
    "MatchSessionStore", "MultiModalScorer", "PartnerRecord", "PerceptionContext",
    "ScorerResult", "StateID", "StateSignature", "V4Action", "V4Observation",
    "V4PolicyFn", "V4PolicyProtocol", "dispatch_v4_action", "extract_enemy_affixes_from_ctx",
    "extract_match_bosses_from_ctx", "find_modal_confirm_button", "is_boss_preview_card",
    "resolve_card_option_text", "resolve_sell_anchor", "serialize_v4_observation",
]
