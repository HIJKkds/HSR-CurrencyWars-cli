# -*- coding: utf-8 -*-
"""
core/season/_manager/resolver.py - 角色与装备规范名解析及有界缓存辅助
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

_STRIP_SUFFIX_RE = re.compile(r"(_v\d+|_low|_high|-card|\.png|\.jpg)$", re.IGNORECASE)
_RESOLVE_CACHE_MAX = 4096


def resolve_canonical_name(
    raw_label_or_text: str,
    canonical_map: Dict[str, Any],
    alias_map: Dict[str, str],
    sorted_keys: Optional[List[str]] = None,
) -> str:
    if not raw_label_or_text:
        return ""
    clean = raw_label_or_text.strip()
    if clean in canonical_map:
        return clean

    lower_clean = clean.lower()
    if lower_clean in alias_map:
        return alias_map[lower_clean]

    stripped = _STRIP_SUFFIX_RE.sub("", lower_clean)
    if stripped in alias_map:
        return alias_map[stripped]

    if len(clean) >= 2:
        keys_iter = (
            sorted_keys
            if sorted_keys is not None
            else sorted(canonical_map.keys(), key=len, reverse=True)
        )
        for item_name in keys_iter:
            if len(item_name) >= 2 and (item_name in clean or clean in item_name):
                return item_name

    return clean


def cached_resolve(
    host: Any,
    cache_attr: str,
    raw: str,
    canonical_map: Dict[str, Any],
    alias_map: Dict[str, str],
    sorted_keys: Optional[List[str]] = None,
    max_size: int = _RESOLVE_CACHE_MAX,
) -> str:
    """名字解析结果采用实例级有界缓存（输入字符串 -> 结果）。"""
    cache = getattr(host, cache_attr, None)
    if cache is None:
        cache = {}
        setattr(host, cache_attr, cache)
    key = raw or ""
    if key in cache:
        return cache[key]
    result = resolve_canonical_name(raw, canonical_map, alias_map, sorted_keys=sorted_keys)
    if len(cache) >= max_size:
        cache.clear()
    cache[key] = result
    return result
