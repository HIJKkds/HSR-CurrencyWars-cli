# -*- coding: utf-8 -*-
"""
core/state_machine/_scorer/legacy_compat.py - 静态 StateSignature 与向后兼容评估接口
"""
from __future__ import annotations

from typing import Dict, Optional

from core.state_machine._scorer.types import (
    FeatureWeightConfig,
    ScorerResult,
    StateSignature,
    _count_detection_classes,
)
from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext

DEFAULT_STATE_SIGNATURES: Dict[StateID, StateSignature] = {
    StateID.SETTLEMENT: StateSignature(
        required_classes={"btn_battle": (1, 2)},
        forbidden_classes=[
            "slot_shop", "slot_bench", "slot_front", "slot_item",
            "num_gold", "num_pop", "btn_buy_exp", "btn_refresh", "drop_mineral",
        ],
    ),
    StateID.TEA_BREAK: StateSignature(
        required_classes={"slot_partner": (1, 2)},
        forbidden_classes=[
            "slot_front", "slot_bench", "btn_refresh", "btn_buy_exp",
            "num_pop", "drop_mineral",
        ],
    ),
    StateID.BOSS_PREVIEW: StateSignature(
        forbidden_classes=[
            "slot_bench", "slot_front", "num_gold", "num_pop",
            "btn_buy_exp", "btn_refresh",
        ],
    ),
    StateID.ENV_SELECT: StateSignature(
        required_classes={"slot_shop": (2, 4)},
        forbidden_classes=[
            "slot_bench", "slot_front", "num_gold", "num_pop",
            "btn_buy_exp", "slot_item", "drop_mineral",
        ],
        expected_card_count=3,
        card_class_name="slot_shop",
        max_refresh_buttons=1,
    ),
    StateID.STRATEGY_SELECT: StateSignature(
        required_classes={"slot_shop": (2, 4)},
        forbidden_classes=[
            "slot_bench", "slot_front", "num_gold", "num_pop",
            "btn_buy_exp", "slot_item", "drop_mineral",
        ],
        expected_card_count=3,
        card_class_name="slot_shop",
        min_refresh_buttons=0,
        max_refresh_buttons=3,
    ),
    StateID.SHOP_DECISION: StateSignature(
        required_classes={
            "slot_shop": (2, 5),
            "slot_bench": (5, 10),
            "btn_battle": (1, 2),
            "btn_refresh": (1, 1),
        },
        expected_card_count=5,
        card_class_name="slot_shop",
        min_refresh_buttons=1,
        max_refresh_buttons=1,
    ),
    StateID.SPECIAL_MULTI_SELECT: StateSignature(
        required_classes={
            "slot_shop": (2, 5),
            "slot_bench": (4, 10),
            "btn_battle": (1, 2),
        },
        forbidden_classes=["btn_refresh"],
        expected_card_count=4,
        card_class_name="slot_shop",
        min_refresh_buttons=0,
        max_refresh_buttons=0,
    ),
    StateID.SUPPLY: StateSignature(
        required_classes={"slot_item": (1, 10)},
        forbidden_classes=["slot_bench", "slot_front", "num_pop", "btn_buy_exp"],
        expected_card_count=5,
        card_class_name="slot_shop",
    ),
    StateID.ARMAMENT_BOX: StateSignature(
        required_classes={"slot_item": (2, 6)},
        forbidden_classes=["slot_front", "slot_bench", "num_pop", "btn_buy_exp"],
        expected_card_count=4,
        card_class_name="slot_item",
    ),
    StateID.COMBAT: StateSignature(
        required_classes={
            "slot_bench": (4, 10),
            "btn_battle": (1, 2),
        },
        forbidden_classes=["slot_shop"],
    ),
    StateID.ENCOUNTER: StateSignature(
        required_classes={"slot_shop": (2, 2)},
        forbidden_classes=[
            "slot_bench", "slot_front", "num_gold", "num_pop",
            "btn_buy_exp", "slot_item",
        ],
        expected_card_count=2,
        card_class_name="slot_shop",
    ),
    StateID.PROTAGONIST_SELECT: StateSignature(
        required_classes={
            "slot_shop": (2, 2),
            "btn_refresh": (0, 2),
            "slot_front": (1, 12),
            "num_gold": (1, 2),
            "btn_battle": (1, 2),
        },
        forbidden_classes=["slot_bench", "num_pop", "btn_buy_exp"],
        expected_card_count=2,
        card_class_name="slot_shop",
        min_refresh_buttons=0,
        max_refresh_buttons=2,
        keywords=["主角光环", "主角选择"],
    ),
}


def evaluate_legacy_signature(
    ctx: PerceptionContext,
    sig: StateSignature,
    weights: Optional[FeatureWeightConfig] = None,
) -> ScorerResult:
    """兼容旧版静态 StateSignature 的打分接口。"""
    if not ctx or not ctx.detections:
        return ScorerResult.make(0.0)

    extra = ctx.extra_info if hasattr(ctx, "extra_info") and isinstance(ctx.extra_info, dict) else None
    counts = extra.get("_cached_counts") if extra is not None else None
    if counts is None:
        counts = _count_detection_classes(ctx.detections)
        if extra is not None:
            extra["_cached_counts"] = counts

    if any(counts.get(forb, 0) > 0 for forb in sig.forbidden_classes):
        return ScorerResult.make(0.0, penalty=1.0)

    refresh_c = counts.get("btn_refresh", 0)
    if sig.min_refresh_buttons is not None and refresh_c < sig.min_refresh_buttons:
        return ScorerResult.make(0.0, penalty=1.0)
    if sig.max_refresh_buttons is not None and refresh_c > sig.max_refresh_buttons:
        return ScorerResult.make(0.0, penalty=1.0)

    for req_cls, (min_c, max_c) in sig.required_classes.items():
        if not (min_c <= counts.get(req_cls, 0) <= max_c):
            return ScorerResult.make(0.0, penalty=1.0)

    layout_score = 1.0
    if sig.card_class_name:
        unique_cards = (
            ctx.get_unique_cards(sig.card_class_name)
            if hasattr(ctx, "get_unique_cards")
            else [d for d in ctx.detections if d.get("class_name") == sig.card_class_name]
        )
        n_cards = len(unique_cards)
        if sig.expected_card_count > 0:
            if n_cards == sig.expected_card_count:
                layout_score = 1.0
            elif n_cards > 0:
                layout_score = max(0.0, 1.0 - abs(n_cards - sig.expected_card_count) * 0.3)
            else:
                return ScorerResult.make(0.0, penalty=1.0)

    w_yolo = weights.w_yolo if weights else 0.5
    w_layout = weights.w_layout if weights else 0.5
    confidence = max(0.0, min(1.0, w_yolo * 1.0 + w_layout * layout_score))
    return ScorerResult.make(confidence, yolo_score=1.0, layout_score=layout_score)


__all__ = [
    "DEFAULT_STATE_SIGNATURES",
    "evaluate_legacy_signature",
]
