from __future__ import annotations
import threading
from typing import Any, Dict, Iterator, List, Optional, Tuple
from core.season.repository import get_data_repository
_ALIAS_CACHE_LOCK = threading.Lock(); _ENV_STRAT_ALIAS_CACHE: Optional[Dict[str, Dict[str, Tuple[str, ...]]]] = None
_SOURCES: Dict[str, Tuple[str, ...]] = {"env": ("investment_environment_weights.json",), "strategy": ("investment_strategy_weights.json", "sr_wiki_investment_strategies.json"),}
def _iter_weight_rows(raw: Any) -> Iterator[Tuple[Any, Any]]:
    if isinstance(raw, dict) and isinstance(raw.get("by_title"), dict):
        for title, info in raw["by_title"].items(): yield title, (info.get("content_id") if isinstance(info, dict) else "")
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict): yield item.get("title"), item.get("content_id")
def _build_alias_map(filenames: Tuple[str, ...]) -> Dict[str, Tuple[str, ...]]:
    repo = get_data_repository(); alias_map: Dict[str, List[str]] = {}
    for fname in filenames:
        if not repo.exists(fname): continue
        raw = repo.get_json(fname, default = None)
        if raw is None: continue
        for title, content_id in _iter_weight_rows(raw):
            for a, b in ((title, content_id), (content_id, title)):
                sa = str(a or "").strip()
                if not sa: continue
                bucket = alias_map.setdefault(sa, [sa]); sb = str(b or "").strip()
                if sb and sb not in bucket: bucket.append(sb)
    return {k: tuple(v) for k, v in alias_map.items()}
def _load_env_strat_alias_maps() -> Dict[str, Dict[str, Tuple[str, ...]]]:
    maps = {kind: _build_alias_map(files) for kind, files in _SOURCES.items()}
    try:
        from core.season.manager import get_season_manager
        mgr = get_season_manager()
        for card_cfg in getattr(getattr(mgr, "manifest", None), "strategy_cards", {}).values():
            cid = str(getattr(card_cfg, "card_id", "") or "").strip(); title = str(getattr(card_cfg, "name", "") or "").strip()
            ctype = str(getattr(card_cfg, "card_type", "") or "").upper(); target = maps["env"] if ctype == "ENVIRONMENT" else maps["strategy"]
            if title and cid and cid != title:
                for a, b in ((title, cid), (cid, title)):
                    cur = list(target.get(a, (a,)))
                    if a not in cur: cur.insert(0, a)
                    if b not in cur: cur.append(b)
                    target[a] = tuple(cur)
    except Exception: pass
    return {"env": maps["env"], "strategy": maps["strategy"]}
def _get_env_strat_alias_maps() -> Dict[str, Dict[str, Tuple[str, ...]]]:
    global _ENV_STRAT_ALIAS_CACHE; cached = _ENV_STRAT_ALIAS_CACHE
    if cached is not None: return cached
    with _ALIAS_CACHE_LOCK:
        if _ENV_STRAT_ALIAS_CACHE is None: _ENV_STRAT_ALIAS_CACHE = _load_env_strat_alias_maps()
        return _ENV_STRAT_ALIAS_CACHE
def _expand_identifiers(kind: str, raw_ids: Any) -> Tuple[str, ...]:
    maps = _get_env_strat_alias_maps().get(kind, {}); out: List[str] = []
    seen = set()
    for item in raw_ids or ():
        s = str(item or "").strip()
        if not s: continue
        for cand in maps.get(s, (s,)):
            if cand and cand not in seen: seen.add(cand); out.append(cand)
    return tuple(out)
def expand_environment_identifiers(raw_ids: Any) -> Tuple[str, ...]: return _expand_identifiers("env", raw_ids)
def expand_strategy_identifiers(raw_ids: Any) -> Tuple[str, ...]: return _expand_identifiers("strategy", raw_ids)
__all__ = ["_load_env_strat_alias_maps", "_get_env_strat_alias_maps", "expand_environment_identifiers", "expand_strategy_identifiers",]
