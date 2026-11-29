# -*- coding: utf-8 -*-
"""
core/state_machine/_session/alias_expander.py - 投资环境与策略 content_id <-> title 双向别名扩展器
"""
from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Tuple

from core.season.repository import get_data_repository

_ALIAS_CACHE_LOCK = threading.Lock()
_ENV_STRAT_ALIAS_CACHE: Optional[Dict[str, Dict[str, Tuple[str, ...]]]] = None


def _load_env_strat_alias_maps() -> Dict[str, Dict[str, Tuple[str, ...]]]:
    """通过 DataRepository 加载并缓存 投资环境 / 投资策略 的 content_id <-> title 双向别名映射表"""
    repo = get_data_repository()

    def _build_map(filenames: Tuple[str, ...]) -> Dict[str, Tuple[str, ...]]:
        alias_map: Dict[str, List[str]] = {}

        def _link(a: str, b: str) -> None:
            sa = str(a or "").strip()
            sb = str(b or "").strip()
            if not sa:
                return
            bucket = alias_map.setdefault(sa, [sa])
            if sa not in bucket:
                bucket.append(sa)
            if sb and sb not in bucket:
                bucket.append(sb)

        for fname in filenames:
            if not repo.exists(fname):
                continue
            raw = repo.get_json(fname, default=None)
            if raw is None:
                continue
            if isinstance(raw, dict) and isinstance(raw.get("by_title"), dict):
                for title, info in raw["by_title"].items():
                    t_clean = str(title or "").strip()
                    cid = (
                        str(info.get("content_id") or "").strip()
                        if isinstance(info, dict)
                        else ""
                    )
                    if t_clean:
                        _link(t_clean, cid)
                    if cid:
                        _link(cid, t_clean)
            elif isinstance(raw, list):
                for item in raw:
                    if not isinstance(item, dict):
                        continue
                    t_clean = str(item.get("title") or "").strip()
                    cid = str(item.get("content_id") or "").strip()
                    if t_clean:
                        _link(t_clean, cid)
                    if cid:
                        _link(cid, t_clean)
            break
        return {k: tuple(v) for k, v in alias_map.items()}

    env_map = _build_map(("investment_environment_weights.json",))
    strat_map = _build_map(("investment_strategy_weights.json", "sr_wiki_investment_strategies.json"))
    try:
        from core.season.manager import get_season_manager

        mgr = get_season_manager()
        for card_cfg in getattr(getattr(mgr, "manifest", None), "strategy_cards", {}).values():
            cid = str(getattr(card_cfg, "card_id", "") or "").strip()
            title = str(getattr(card_cfg, "name", "") or "").strip()
            ctype = str(getattr(card_cfg, "card_type", "") or "").upper()
            target = env_map if ctype == "ENVIRONMENT" else strat_map
            if title and cid and cid != title:
                for a, b in ((title, cid), (cid, title)):
                    cur = list(target.get(a, (a,)))
                    if a not in cur:
                        cur.insert(0, a)
                    if b not in cur:
                        cur.append(b)
                    target[a] = tuple(cur)
    except Exception:
        pass
    return {
        "env": env_map,
        "strategy": strat_map,
    }


def _get_env_strat_alias_maps() -> Dict[str, Dict[str, Tuple[str, ...]]]:
    global _ENV_STRAT_ALIAS_CACHE
    cached = _ENV_STRAT_ALIAS_CACHE
    if cached is not None:
        return cached
    with _ALIAS_CACHE_LOCK:
        if _ENV_STRAT_ALIAS_CACHE is None:
            _ENV_STRAT_ALIAS_CACHE = _load_env_strat_alias_maps()
        return _ENV_STRAT_ALIAS_CACHE


def _expand_identifiers(kind: str, raw_ids: Any) -> Tuple[str, ...]:
    maps = _get_env_strat_alias_maps().get(kind, {})
    out: List[str] = []
    seen = set()
    for item in raw_ids or ():
        s = str(item or "").strip()
        if not s:
            continue
        for cand in maps.get(s, (s,)):
            if cand and cand not in seen:
                seen.add(cand)
                out.append(cand)
    return tuple(out)


def expand_environment_identifiers(raw_ids: Any) -> Tuple[str, ...]:
    """将投资环境标识符列表扩展为包含原始值及对应的 content_id / title 别名元组"""
    return _expand_identifiers("env", raw_ids)


def expand_strategy_identifiers(raw_ids: Any) -> Tuple[str, ...]:
    """将投资策略标识符列表扩展为包含原始值及对应的 content_id / title 别名元组"""
    return _expand_identifiers("strategy", raw_ids)


__all__ = [
    "_load_env_strat_alias_maps",
    "_get_env_strat_alias_maps",
    "expand_environment_identifiers",
    "expand_strategy_identifiers",
]
