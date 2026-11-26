# -*- coding: utf-8 -*-
"""
core/state_machine/_scorer/__init__.py - 状态打分器内部子包
"""
from core.state_machine._scorer.legacy_compat import (
    DEFAULT_STATE_SIGNATURES,
    evaluate_legacy_signature,
)
from core.state_machine._scorer.state_rules import (
    STATE_RULE_DISPATCH,
    STATE_SIGNAL_SPECS,
    StateEvalContext,
    StateEvalSpec,
    evaluate_state_from_table,
)
from core.state_machine._scorer.types import (
    ALL_TARGET_CLASSES,
    FeatureWeightConfig,
    ScorerResult,
    StateSignature,
    _compute_weighted_score,
    _count_detection_classes,
    _extract_card_text,
    _get_cached_all_texts,
    is_boss_preview_card,
)

__all__ = [
    "ALL_TARGET_CLASSES",
    "FeatureWeightConfig",
    "StateSignature",
    "ScorerResult",
    "DEFAULT_STATE_SIGNATURES",
    "STATE_SIGNAL_SPECS",
    "STATE_RULE_DISPATCH",
    "StateEvalContext",
    "StateEvalSpec",
    "evaluate_legacy_signature",
    "evaluate_state_from_table",
    "_count_detection_classes",
    "_extract_card_text",
    "_compute_weighted_score",
    "_get_cached_all_texts",
    "is_boss_preview_card",
]
