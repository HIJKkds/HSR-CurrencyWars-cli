from __future__ import annotations
from typing import Any, Dict, Optional
from core.settings import GLOBAL_SETTINGS
def get_card_similarity(card: Dict[str, Any]) -> float:
    if not isinstance(card, dict): return 0.0
    sim = card.get("similarity")
    if sim is None:
        match = card.get("match")
        sim = match.get("similarity") if isinstance(match, dict) else None
    try: sim_val = float(sim) if sim is not None else 0.0
    except (ValueError, TypeError): sim_val = 0.0
    return sim_val * 100.0 if 0.0 < sim_val <= 1.0 else sim_val
def is_low_similarity_card(card: Dict[str, Any], threshold: Optional[float] = None) -> bool:
    if not isinstance(card, dict) or card.get("is_empty", False): return False
    name = card.get("name") or card.get("raw_label") or ""
    if "empty" in str(name).lower() or "空" in str(name): return False
    th = threshold if threshold is not None else GLOBAL_SETTINGS.shop.low_similarity_threshold; return get_card_similarity(card) < th
__all__ = ["get_card_similarity", "is_low_similarity_card"]
