# -*- coding: utf-8 -*-
"""
core/season/repository.py - Layer ① 唯一数据与配置仓储 (SSOT DataRepository)

设计特性：
1. 线程安全 `threading.RLock()` + `os.stat(path).st_mtime_ns` 热加载只读缓存；
2. 文件未变更时零磁盘读取与零反序列化，返回防御性副本避免调用方污染缓存；
3. 统一托管 JSON、YAML、`season_rules.yaml`、`ui_keywords.yaml` 与各类 weights JSON。
"""
from __future__ import annotations

import copy
import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

from core.infra.config import get_data_dir

logger = logging.getLogger("DataRepository")

# 权重名简写 -> 标准权重文件名映射
_WEIGHT_NAME_ALIASES: Dict[str, str] = {
    "equipment": "equipment_weights.json",
    "equipment_weights": "equipment_weights.json",
    "environment": "investment_environment_weights.json",
    "investment_environment": "investment_environment_weights.json",
    "investment_environment_weights": "investment_environment_weights.json",
    "strategy": "investment_strategy_weights.json",
    "investment_strategy": "investment_strategy_weights.json",
    "investment_strategy_weights": "investment_strategy_weights.json",
    "protagonist_halo": "protagonist_halo_weights.json",
    "protagonist_halo_weights": "protagonist_halo_weights.json",
    "halo": "protagonist_halo_weights.json",
    "special_multi_select": "special_multi_select_weights.json",
    "special_multi_select_weights": "special_multi_select_weights.json",
    "dreamweave": "dreamweave_weights.json",
    "dreamweave_weights": "dreamweave_weights.json",
    "chimera": "chimera_garden_weights.json",
    "chimera_garden": "chimera_garden_weights.json",
    "chimera_garden_weights": "chimera_garden_weights.json",
    "tea_break": "tea_break_weights.json",
    "tea_break_weights": "tea_break_weights.json",
}


def _fast_copy(obj: Any) -> Any:
    """针对 JSON/YAML 基础原语与容器的高速防御性深拷贝。"""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {k: _fast_copy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_fast_copy(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_fast_copy(v) for v in obj)
    return copy.deepcopy(obj)


@dataclass(frozen=True)
class _CacheEntry:
    mtime_ns: int
    size: int
    data: Any


class DataRepository:
    """线程安全、基于 mtime_ns 的 SSOT 数据与配置只读仓储。"""

    def __init__(self, data_dir: Optional[Union[str, Path]] = None) -> None:
        base = Path(data_dir) if data_dir is not None else Path(get_data_dir())
        self._data_dir = base.resolve()
        self._lock = threading.RLock()
        self._cache: Dict[str, _CacheEntry] = {}

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    def resolve_path(self, rel_path: Union[str, Path]) -> Path:
        """解析相对 data_dir 的路径；若传入绝对路径则原样归一化返回。"""
        p = Path(rel_path)
        if p.is_absolute():
            return p.resolve()
        return (self._data_dir / p).resolve()

    def exists(self, rel_path: Union[str, Path]) -> bool:
        return self.resolve_path(rel_path).is_file()

    def get_mtime_ns(self, rel_path: Union[str, Path]) -> Optional[int]:
        path = self.resolve_path(rel_path)
        try:
            return os.stat(path).st_mtime_ns
        except OSError:
            return None

    def _cache_key(self, kind: str, path: Path) -> str:
        return f"{kind}:{path}"

    def _load_cached(
        self,
        kind: str,
        rel_path: Union[str, Path],
        parser: Any,
        default: Any,
    ) -> Any:
        path = self.resolve_path(rel_path)
        key = self._cache_key(kind, path)

        try:
            st = os.stat(path)
        except OSError:
            with self._lock:
                self._cache.pop(key, None)
            return _fast_copy(default)

        mtime_ns = st.st_mtime_ns
        size = st.st_size

        with self._lock:
            entry = self._cache.get(key)
            if entry is not None and entry.mtime_ns == mtime_ns and entry.size == size:
                return _fast_copy(entry.data)

        try:
            with open(path, "r", encoding="utf-8") as f:
                raw_text = f.read()
            parsed = parser(raw_text)
        except Exception as exc:
            logger.warning("读取配置 %s 失败: %s", path, exc)
            return _fast_copy(default)

        if parsed is None:
            parsed = _fast_copy(default)

        with self._lock:
            self._cache[key] = _CacheEntry(
                mtime_ns=mtime_ns,
                size=size,
                data=parsed,
            )
            return _fast_copy(parsed)

    def get_json(self, rel_path: str, default: Any = None) -> Any:
        """按 mtime_ns 缓存读取 JSON 文件并返回防御性副本。"""
        return self._load_cached("json", rel_path, json.loads, default)

    def get_yaml(self, rel_path: str, default: Any = None) -> Any:
        """按 mtime_ns 缓存读取 YAML 文件并返回防御性副本。"""
        return self._load_cached("yaml", rel_path, yaml.safe_load, default)

    def get_season_rules(self) -> Dict[str, Any]:
        """读取 data/season_rules.yaml 唯一真源配置。"""
        data = self.get_yaml("season_rules.yaml", default={})
        return data if isinstance(data, dict) else {}

    def get_protagonist_halo_rules(self) -> Dict[str, Any]:
        """读取 data/protagonist_halo_rules.yaml 主角光环声明式规则表。"""
        data = self.get_yaml("protagonist_halo_rules.yaml", default={})
        return data if isinstance(data, dict) else {}

    def get_partner_rules(self) -> Dict[str, Any]:
        """读取 data/partner_rules.yaml 奇遇伙伴声明式规则表。"""
        data = self.get_yaml("partner_rules.yaml", default={})
        return data if isinstance(data, dict) else {}

    def get_ui_keywords(self, section: Optional[str] = None) -> Dict[str, Any]:
        """读取 data/ui_keywords.yaml；指定 section 时返回对应分组字典。"""
        data = self.get_yaml("ui_keywords.yaml", default={})
        if not isinstance(data, dict):
            return {}
        if section is None:
            return data
        sub = data.get(str(section).strip())
        return sub if isinstance(sub, dict) else {}

    def get_weights(self, name: str) -> Dict[str, Any]:
        """按权重文件名或简名加载对应的 weights JSON 字典。"""
        clean = str(name or "").strip()
        if not clean:
            return {}

        candidates = []
        mapped = _WEIGHT_NAME_ALIASES.get(clean)
        if mapped:
            candidates.append(mapped)
        if clean.endswith(".json"):
            candidates.append(clean)
        else:
            if not clean.endswith("_weights"):
                candidates.append(f"{clean}_weights.json")
            candidates.append(f"{clean}.json")

        seen = set()
        for rel in candidates:
            if rel in seen:
                continue
            seen.add(rel)
            if self.exists(rel):
                loaded = self.get_json(rel, default={})
                return loaded if isinstance(loaded, dict) else {}

        # 若均不存在，按首选文件名返回空字典
        loaded = self.get_json(candidates[0], default={})
        return loaded if isinstance(loaded, dict) else {}

    def invalidate(self, rel_path: Optional[str] = None) -> None:
        """使指定相对路径（或全部）缓存失效。"""
        with self._lock:
            if rel_path is None:
                self._cache.clear()
                return
            path = self.resolve_path(rel_path)
            target_suffix = f":{path}"
            for k in [key for key in self._cache if key.endswith(target_suffix)]:
                self._cache.pop(k, None)


_REPO_LOCK = threading.RLock()
_DEFAULT_REPO: Optional[DataRepository] = None
_REPOS_BY_DIR: Dict[Path, DataRepository] = {}


def get_data_repository(
    data_dir: Optional[Union[str, Path]] = None,
) -> DataRepository:
    """获取线程安全的 DataRepository 单例（指定 data_dir 时按规范化目录缓存实例）。"""
    global _DEFAULT_REPO
    with _REPO_LOCK:
        if data_dir is None:
            if _DEFAULT_REPO is None:
                default_dir = Path(get_data_dir()).resolve()
                _DEFAULT_REPO = _REPOS_BY_DIR.get(default_dir) or DataRepository(default_dir)
                _REPOS_BY_DIR[default_dir] = _DEFAULT_REPO
            return _DEFAULT_REPO

        resolved = Path(data_dir).resolve()
        if _DEFAULT_REPO is not None and _DEFAULT_REPO.data_dir == resolved:
            return _DEFAULT_REPO
        repo = _REPOS_BY_DIR.get(resolved)
        if repo is None:
            repo = DataRepository(resolved)
            _REPOS_BY_DIR[resolved] = repo
        return repo


__all__ = [
    "DataRepository",
    "get_data_repository",
]
