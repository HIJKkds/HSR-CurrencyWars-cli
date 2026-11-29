# -*- coding: utf-8 -*-
"""
core/decision/mechanics/_repo.py - Unified read-only data repository adapter.

Routes all data/config reads through `core.season.repository.get_data_repository`.
The former `_FallbackDataRepository` mtime_ns-cached bootstrap shim (and its
`_FALLBACK_LOCK` / `_FALLBACK_REPOS` registry) was removed because `core.season.repository`
is now unconditionally importable during parallel bootstrap and isolated unit tests.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union


def fetch_data_repository(data_dir: Optional[Union[str, Path]] = None) -> Any:
    """Return the shared DataRepository via `core.season.repository.get_data_repository`."""
    from core.season.repository import get_data_repository

    if data_dir is None:
        return get_data_repository()
    return get_data_repository(data_dir)


__all__ = ["fetch_data_repository"]
