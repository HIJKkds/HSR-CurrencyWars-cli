# -*- coding: utf-8 -*-
"""
core/state_machine/scorer.py - 纯 YOLO 几何特征正交状态打分器门面

内部已表驱动拆分至 `core/state_machine/_scorer/`，本文件保留 `MultiModalScorer` 及全部历史导出 100% 兼容。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.season.fuzzy_matcher import extract_stage_code, load_stage_schedule
from core.state_machine._scorer import (
    ALL_TARGET_CLASSES,
    DEFAULT_STATE_SIGNATURES,
    FeatureWeightConfig,
    ScorerResult,
    StateEvalContext,
    StateSignature,
    _compute_weighted_score,
    _count_detection_classes,
    _extract_card_text,
    _get_cached_all_texts,
    evaluate_legacy_signature,
    evaluate_state_from_table,
    is_boss_preview_card,
)
from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext

_SHOP_CONTENT_CHECK_STATES = frozenset({
    StateID.SETTLEMENT,
    StateID.ENV_SELECT,
    StateID.STRATEGY_SELECT,
    StateID.ENCOUNTER,
    StateID.PROTAGONIST_SELECT,
    StateID.SPECIAL_MULTI_SELECT,
})


class MultiModalScorer:
    """纯 YOLO 几何特征静态查表状态打分器门面"""

    @classmethod
    def _is_valid_shop_card(
        cls,
        d: Dict[str, Any],
        ctx: PerceptionContext,
        has_btn_battle: Optional[bool] = None,
    ) -> bool:
        """判定一张 slot_shop 是否为真实有效卡牌（而非结算层误检框）"""
        if has_btn_battle is None:
            has_btn_battle = (
                any(det.get("class_name") == "btn_battle" for det in (ctx.detections or []))
                if ctx and ctx.detections
                else False
            )

        sim = d.get("similarity")
        if sim is None:
            m = d.get("match")
            if isinstance(m, dict):
                sim = m.get("similarity")
        sim_val = float(sim or 0.0)
        if sim_val > 1.0:
            sim_val /= 100.0

        conf = float(d.get("conf", d.get("confidence", 1.0 if ("similarity" in d or "match" in d) else 0.0)))
        is_empty = bool(d.get("is_empty", False))
        if not is_empty and sim_val >= 0.40 and conf >= 0.35:
            return True

        card_text = _extract_card_text(d, ctx)
        if len(card_text) >= 2:
            return True

        frame = getattr(ctx, "frame", None) if ctx else None
        if frame is None and not has_btn_battle:
            return True

        return False

    @classmethod
    def _has_valid_shop_card_content(
        cls,
        ctx: PerceptionContext,
        shop_dets: List[Dict[str, Any]],
        *,
        force_ocr: bool = False,
    ) -> bool:
        """检查是否存在真实有效的 shop 卡牌内容，必要时按需补齐 OCR（特殊多选状态始终执行 slot_shop OCR）。"""
        if not shop_dets:
            return False

        counts = _count_detection_classes(ctx.detections) if ctx and ctx.detections else {}
        if force_ocr or (counts.get("slot_bench", 0) == 0 and counts.get("slot_front", 0) == 0):
            if getattr(ctx, "frame", None) is not None:
                if not getattr(ctx, "extra_info", None) or not ctx.extra_info.get("_shop_ocr_extracted"):
                    needs_ocr = False
                    for d in shop_dets:
                        ocr_val = d.get("ocr")
                        has_text = (
                            (isinstance(ocr_val, dict) and bool(str(ocr_val.get("raw_text") or "").strip()))
                            or (isinstance(ocr_val, str) and bool(ocr_val.strip()))
                            or bool(str(d.get("ocr_text") or "").strip())
                            or bool(str(d.get("text") or "").strip())
                        )
                        if not has_text:
                            needs_ocr = True
                            break
                    if needs_ocr:
                        try:
                            from core.state_machine.nodes import _extract_slot_ocr_if_needed

                            _extract_slot_ocr_if_needed(shop_dets, ctx, force_full_det=force_ocr)
                        except Exception:
                            pass
                        if hasattr(ctx, "extra_info") and isinstance(ctx.extra_info, dict):
                            ctx.extra_info["_shop_ocr_extracted"] = True

        has_btn_battle = counts.get("btn_battle", 0) > 0
        return any(cls._is_valid_shop_card(d, ctx, has_btn_battle) for d in shop_dets)

    @staticmethod
    def evaluate(
        ctx: PerceptionContext,
        sig: StateSignature,
        weights: Optional[FeatureWeightConfig] = None,
    ) -> ScorerResult:
        """保留向后兼容静态签名评估接口"""
        return evaluate_legacy_signature(ctx, sig, weights=weights)

    @classmethod
    def evaluate_state(
        cls,
        state_id: StateID,
        ctx: PerceptionContext,
        weights: Optional[FeatureWeightConfig] = None,
    ) -> ScorerResult:
        w_cfg = weights if weights is not None else FeatureWeightConfig()
        zero_res = ScorerResult.make(0.0, penalty=float(getattr(w_cfg, "w_exclusion", 1.0)))
        if not ctx or not ctx.detections:
            return ScorerResult.make(0.0)

        extra = ctx.extra_info if hasattr(ctx, "extra_info") and isinstance(ctx.extra_info, dict) else {}
        counts = extra.get("_cached_counts")
        if counts is None:
            counts = _count_detection_classes(ctx.detections)
            extra["_cached_counts"] = counts

        res = getattr(ctx, "resolution", (1920, 1080))
        sw = float(res[0]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[0] > 0 else 1920.0
        sh = float(res[1]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[1] > 0 else 1080.0

        shop_count = extra.get("_cached_shop_count")
        if shop_count is None:
            unique_shop = (
                list(ctx.get_unique_cards("slot_shop"))
                if hasattr(ctx, "get_unique_cards")
                else [d for d in ctx.detections if d.get("class_name") == "slot_shop"]
            )
            non_boss_shop = [d for d in unique_shop if not is_boss_preview_card(d, sw, sh)]
            shop_count = len(non_boss_shop)
            extra["_cached_shop_count"] = shop_count
            extra["_cached_shop_count_filtered"] = True
            extra["_cached_non_boss_shop_cards"] = tuple(non_boss_shop)

        raw_shop_count = counts.get("slot_shop", 0)

        has_valid_shop = False
        if state_id in _SHOP_CONTENT_CHECK_STATES:
            force_special_ocr = (
                state_id == StateID.SPECIAL_MULTI_SELECT
                and counts.get("btn_refresh", 0) == 0
                and (2 <= shop_count <= 5 or 2 <= raw_shop_count <= 5)
            )
            has_valid_shop_cached = extra.get("_cached_has_valid_shop")
            if has_valid_shop_cached is None or (force_special_ocr and not extra.get("_shop_ocr_extracted")):
                shop_dets = [
                    d for d in ctx.detections
                    if d.get("class_name") == "slot_shop" and not is_boss_preview_card(d, sw, sh)
                ]
                has_valid_shop = cls._has_valid_shop_card_content(
                    ctx, shop_dets, force_ocr=force_special_ocr
                )
                extra["_cached_has_valid_shop"] = has_valid_shop
            else:
                has_valid_shop = bool(has_valid_shop_cached)

        eval_ctx = StateEvalContext(
            ctx=ctx,
            extra=extra,
            counts=counts,
            shop_count=shop_count,
            raw_shop_count=raw_shop_count,
            has_valid_shop=has_valid_shop,
            weights=weights,
            w_cfg=w_cfg,
            zero_res=zero_res,
            is_valid_shop_card_fn=cls._is_valid_shop_card,
            stage_schedule_loader=lambda: load_stage_schedule(),
        )
        return evaluate_state_from_table(state_id, eval_ctx)


__all__ = [
    "ALL_TARGET_CLASSES",
    "FeatureWeightConfig",
    "StateSignature",
    "ScorerResult",
    "MultiModalScorer",
    "DEFAULT_STATE_SIGNATURES",
    "extract_stage_code",
    "load_stage_schedule",
    "_extract_card_text",
    "_count_detection_classes",
    "_compute_weighted_score",
    "_get_cached_all_texts",
]
