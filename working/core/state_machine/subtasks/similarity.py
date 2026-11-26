# -*- coding: utf-8 -*-
"""
core/state_machine/subtasks/similarity.py - 卡槽图像相似度换算与低相似度门禁
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from core.settings import GLOBAL_SETTINGS


def get_card_similarity(card: Dict[str, Any]) -> float:
    """提取卡槽匹配相似度，统一换算为 0.0 ~ 100.0 的百分比数值"""
    if not isinstance(card, dict):
        return 0.0
    sim = card.get("similarity")
    if sim is None:
        m = card.get("match")
        if isinstance(m, dict):
            sim = m.get("similarity")
    if sim is None:
        sim = 0.0
    try:
        sim_val = float(sim)
    except (ValueError, TypeError):
        sim_val = 0.0
    if 0.0 < sim_val <= 1.0:
        sim_val = sim_val * 100.0
    return sim_val


def is_low_similarity_card(card: Dict[str, Any], threshold: Optional[float] = None) -> bool:
    """判断卡槽是否属于低相似度候选卡槽（相似度低于指定阈值，默认从 settings 读取）"""
    if not isinstance(card, dict) or card.get("is_empty", False):
        return False
    name = card.get("name") or card.get("raw_label") or ""
    if "empty" in str(name).lower() or "空" in str(name):
        return False
    th = threshold if threshold is not None else GLOBAL_SETTINGS.shop.low_similarity_threshold
    return get_card_similarity(card) < th


__all__ = ["get_card_similarity", "is_low_similarity_card"]
