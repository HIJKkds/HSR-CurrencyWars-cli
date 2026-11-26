# -*- coding: utf-8 -*-
"""
core/decision/mechanics/_repo.py - Unified read-only data repository adapter.

Strictly routes all data/config reads through `core.season.repository.get_data_repository`
when available, with an mtime_ns-cached fallback only if the repository module is not yet
importable during parallel bootstrap or isolated unit tests.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import yaml

from core.infra.config import get_data_dir

_FALLBACK_LOCK = threading.RLock()
_FALLBACK_REPOS: Dict[str, "_FallbackDataRepository"] = {}


class _FallbackDataRepository:
    """Minimal mtime_ns-cached reader mirroring DataRepository's public contract."""

    def __init__(self, data_dir: Optional[Union[str, Path]] = None) -> None:
        self.data_dir: Path = Path(data_dir) if data_dir is not None else get_data_dir()
        self._lock = threading.RLock()
        self._cache: Dict[str, Tuple[int, Any]] = {}

    def _resolve_path(self, rel_path: str) -> Path:
        p = Path(rel_path)
        return p if p.is_absolute() else (self.data_dir / p)

    def get_json(self, rel_path: str, default: Any = None) -> Any:
        target = self._resolve_path(rel_path)
        key = f"json:{target}"
        try:
            mtime_ns = os.stat(target).st_mtime_ns
        except OSError:
            return default
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None and cached[0] == mtime_ns:
                return cached[1]
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            return default
        with self._lock:
            self._cache[key] = (mtime_ns, data)
        return data

    def get_yaml(self, rel_path: str, default: Any = None) -> Any:
        target = self._resolve_path(rel_path)
        key = f"yaml:{target}"
        try:
            mtime_ns = os.stat(target).st_mtime_ns
        except OSError:
            return default
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None and cached[0] == mtime_ns:
                return cached[1]
        try:
            data = yaml.safe_load(target.read_text(encoding="utf-8"))
            if data is None:
                data = default
        except Exception:
            return default
        with self._lock:
            self._cache[key] = (mtime_ns, data)
        return data

    def get_season_rules(self) -> Dict[str, Any]:
        data = self.get_yaml("season_rules.yaml", default={})
        return dict(data) if isinstance(data, dict) else {}

    def get_ui_keywords(self, section: Optional[str] = None) -> Dict[str, Any]:
        data = self.get_yaml("ui_keywords.yaml", default={})
        if not isinstance(data, dict):
            return {}
        if section is not None:
            sec = data.get(section)
            return dict(sec) if isinstance(sec, dict) else {}
        return dict(data)

    def get_weights(self, name: str) -> Dict[str, Any]:
        clean = str(name or "").strip()
        if not clean:
            return {}
        rel = clean if clean.endswith(".json") else (
            clean if clean.endswith("_weights") else f"{clean}_weights"
        )
        if not rel.endswith(".json"):
            rel = f"{rel}.json"
        data = self.get_json(rel, default={})
        return dict(data) if isinstance(data, dict) else {}

    def invalidate(self, rel_path: Optional[str] = None) -> None:
        with self._lock:
            if rel_path is None:
                self._cache.clear()
                return
            target = str(self._resolve_path(rel_path))
            for k in list(self._cache.keys()):
                if k.endswith(f":{target}"):
                    self._cache.pop(k, None)


def fetch_data_repository(data_dir: Optional[Union[str, Path]] = None) -> Any:
    """Return the shared DataRepository via `core.season.repository.get_data_repository`."""
    try:
        from core.season.repository import get_data_repository

        if data_dir is None:
            return get_data_repository()
        return get_data_repository(data_dir)
    except ImportError:
        key = str(Path(data_dir).resolve()) if data_dir is not None else "__default__"
        with _FALLBACK_LOCK:
            repo = _FALLBACK_REPOS.get(key)
            if repo is None:
                repo = _FallbackDataRepository(data_dir=data_dir)
                _FALLBACK_REPOS[key] = repo
            return repo


__all__ = ["fetch_data_repository"]
