# -*- coding: utf-8 -*-
"""Dual-shape (dict / attribute object) read + coercion helpers shared by core.decision rules.

obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default) - one call.
"""
from __future__ import annotations

from typing import Any, Iterable, List, Mapping, Optional, Tuple

_MISSING = object()


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None: return default
    value = obj.get(key, _MISSING) if isinstance(obj, dict) else getattr(obj, key, _MISSING)
    return default if value is _MISSING else value


def _has(obj: Any, key: str) -> bool: return _get(obj, key, _MISSING) is not _MISSING


def _first(obj: Any, *keys: str, default: Any = None) -> Any:
    if obj is None: return default
    for key in keys:
        value = _get(obj, key)
        if value: return value
    return default


def _int(value: Any, default: int = 0) -> int:
    try: return int(value)
    except (TypeError, ValueError): return default


def _float(value: Any, default: float = 0.0) -> float:
    try: return float(value)
    except (TypeError, ValueError): return default


def _as_list(value: Any) -> List[Any]:
    if value is None: return []
    if isinstance(value, list): return value
    if isinstance(value, (tuple, set, frozenset)): return list(value)
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)): return list(value)
    return [value]


def _str(value: Any, default: str = "") -> str: return default if value is None else str(value)


def _strip(value: Any) -> str: return str(value).strip() if value is not None else ""


def _dict(value: Any) -> dict: return value if isinstance(value, dict) else {}


def _mapping(value: Any) -> Mapping[str, Any]: return value if isinstance(value, Mapping) else {}


def _str_tuple(raw: Any) -> Tuple[str, ...]:
    if raw is None: return ()
    items: Iterable[Any] = (raw,) if isinstance(raw, str) else (raw if isinstance(raw, (list, tuple, set, frozenset)) else (raw,))
    return tuple(text for text in ((str(i).strip() if i is not None else "") for i in items) if text)


def _int_tuple(raw: Any) -> Tuple[int, ...]:
    if raw is None: return ()
    items: Iterable[Any] = (raw,) if isinstance(raw, (int, float, str, bytes)) else raw
    out: List[int] = []
    for item in items:
        try: out.append(int(item))
        except (TypeError, ValueError): continue
    return tuple(out)


def _opt_int(raw: Any) -> Optional[int]:
    if raw is None or raw == "": return None
    try: return int(raw)
    except (TypeError, ValueError): return None


def _opt_float(raw: Any) -> Optional[float]:
    if raw is None or raw == "": return None
    try: return float(raw)
    except (TypeError, ValueError): return None


def _call(obj: Any, name: str, *args: Any, default: Any = None) -> Any:
    fn = getattr(obj, name, None) if obj is not None else None
    return fn(*args) if callable(fn) else default


__all__ = ["_MISSING", "_get", "_has", "_first", "_int", "_float", "_as_list", "_str", "_strip", "_dict", "_mapping",
           "_str_tuple", "_int_tuple", "_opt_int", "_opt_float", "_call"]
