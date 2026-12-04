"""core/season/repository.py - Layer ① 唯一数据与配置仓储 (SSOT DataRepository)
线程安全 mtime_ns 缓存 + 一次性只读冻结视图 + 依赖签名派生索引缓存 + 精准失效。
"""
from __future__ import annotations
import copy, json, logging, os, re, threading
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union
import yaml
from core.infra.config import get_data_dir
logger = logging.getLogger("DataRepository")
_WEIGHT_NAME_ALIASES: Dict[str, str] = {
    "equipment": "equipment_weights.json", "equipment_weights": "equipment_weights.json",
    "environment": "investment_environment_weights.json", "investment_environment": "investment_environment_weights.json",
    "investment_environment_weights": "investment_environment_weights.json",
    "strategy": "investment_strategy_weights.json", "investment_strategy": "investment_strategy_weights.json",
    "investment_strategy_weights": "investment_strategy_weights.json",
    "protagonist_halo": "protagonist_halo_weights.json", "protagonist_halo_weights": "protagonist_halo_weights.json",
    "halo": "protagonist_halo_weights.json",
    "special_multi_select": "special_multi_select_weights.json", "special_multi_select_weights": "special_multi_select_weights.json",
    "dreamweave": "dreamweave_weights.json", "dreamweave_weights": "dreamweave_weights.json",
    "chimera": "chimera_garden_weights.json", "chimera_garden": "chimera_garden_weights.json",
    "chimera_garden_weights": "chimera_garden_weights.json",
    "tea_break": "tea_break_weights.json", "tea_break_weights": "tea_break_weights.json"}
_EMPTY_MAP: Mapping[str, Any] = MappingProxyType({})
_EMBLEM_SUFFIX_FALLBACK = "星徽"
_EMBLEM_GRANT_RE = re.compile(r"加入【([^】]+)】")
def _fast_copy(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)): return obj
    if isinstance(obj, Mapping): return {k: _fast_copy(v) for k, v in obj.items()}
    if isinstance(obj, list): return [_fast_copy(v) for v in obj]
    if isinstance(obj, tuple): return tuple(_fast_copy(v) for v in obj)
    return copy.deepcopy(obj)
def _freeze_readonly(obj: Any) -> Any:
    """递归冻结为不可变只读视图（仅在文件首次加载/热重载时执行一次）。"""
    if obj is None or isinstance(obj, (bool, int, float, str, bytes, frozenset)): return obj
    if isinstance(obj, MappingProxyType): return obj
    if isinstance(obj, Mapping): return MappingProxyType({k: _freeze_readonly(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)): return tuple(_freeze_readonly(v) for v in obj)
    if isinstance(obj, set): return frozenset(_freeze_readonly(v) for v in obj)
    return obj
@dataclass(frozen=True)
class _CacheEntry:
    mtime_ns: int; size: int; data: Any; readonly: Any; version: int
@dataclass(frozen=True)
class _DerivedEntry:
    dep_sig: Tuple[Tuple[Optional[int], Optional[int]], ...]; generation: int; value: Any; deps: Tuple[str, ...] = ()
class DataRepository:
    """线程安全、基于 mtime_ns 的 SSOT 数据与配置只读仓储。"""
    def __init__(self, data_dir: Optional[Union[str, Path]] = None) -> None: self._data_dir = (Path(data_dir) if data_dir is not None else Path(get_data_dir())).resolve(); self._lock = threading.RLock(); self._cache: Dict[str, _CacheEntry] = {}; self._derived: Dict[str, _DerivedEntry] = {}; self._generation: int = 0
    @property
    def data_dir(self) -> Path: return self._data_dir
    @property
    def generation(self) -> int: return self._generation
    def resolve_path(self, rel_path: Union[str, Path]) -> Path: p = Path(rel_path); return p.resolve() if p.is_absolute() else (self._data_dir / p).resolve()
    def exists(self, rel_path: Union[str, Path]) -> bool: return self.resolve_path(rel_path).is_file()
    def get_mtime_ns(self, rel_path: Union[str, Path]) -> Optional[int]:
        try: return os.stat(self.resolve_path(rel_path)).st_mtime_ns
        except OSError: return None
    def _cache_key(self, kind: str, path: Path) -> str: return f"{kind}:{path}"
    def _dep_path(self, rel_path: Union[str, Path]) -> Path: p = Path(rel_path); return p if p.is_absolute() else (self._data_dir / p)
    def _stat_signature(self, rel_path: Union[str, Path]) -> Tuple[Optional[int], Optional[int]]:
        try: st = os.stat(self._dep_path(rel_path))
        except OSError: return (None, None)
        return (st.st_mtime_ns, st.st_size)
    def _dep_identity(self, rel_path: Union[str, Path]) -> str: return str(self._dep_path(rel_path))
    def _load_cached(self, kind: str, rel_path: Union[str, Path], parser: Any, default: Any, *, borrow: bool = False) -> Any:
        """按 mtime_ns + size 缓存解析结果；borrow=True 直接返回只读不可变视图。"""
        path = self.resolve_path(rel_path); key = f"{kind}:{path}"
        try: st = os.stat(path); mtime_ns, size = st.st_mtime_ns, st.st_size
        except OSError:
            with self._lock: self._cache.pop(key, None)
            return _freeze_readonly(default) if borrow else _fast_copy(default)
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None and entry.mtime_ns == mtime_ns and entry.size == size: return entry.readonly if borrow else _fast_copy(entry.data)
        try:
            with open(path, "r", encoding="utf-8") as f: parsed = parser(f.read())
        except Exception as exc: logger.warning("读取配置 %s 失败: %s", path, exc); return _freeze_readonly(default) if borrow else _fast_copy(default)
        if parsed is None: parsed = _fast_copy(default)
        readonly = _freeze_readonly(parsed)
        with self._lock: self._cache[key] = _CacheEntry(mtime_ns, size, parsed, readonly, self._generation); return readonly if borrow else _fast_copy(parsed)
    def get_json(self, rel_path: str, default: Any = None, *, borrow: bool = False) -> Any: return self._load_cached("json", rel_path, json.loads, default, borrow=borrow)
    def get_yaml(self, rel_path: str, default: Any = None, *, borrow: bool = False) -> Any: return self._load_cached("yaml", rel_path, yaml.safe_load, default, borrow=borrow)
    def _yaml_dict(self, rel_path: str) -> Dict[str, Any]: data = self.get_yaml(rel_path, default={}); return data if isinstance(data, dict) else {}
    def get_season_rules(self, *, borrow: bool = False) -> Any: data = self.get_yaml("season_rules.yaml", default={}, borrow=borrow); return (data if isinstance(data, Mapping) else _EMPTY_MAP) if borrow else (data if isinstance(data, dict) else {})
    def get_protagonist_halo_rules(self) -> Dict[str, Any]: return self._yaml_dict("protagonist_halo_rules.yaml")
    def get_partner_rules(self) -> Dict[str, Any]: return self._yaml_dict("partner_rules.yaml")
    def get_ui_keywords(self, section: Optional[str] = None, *, borrow: bool = False) -> Any:
        data = self.get_yaml("ui_keywords.yaml", default={}, borrow=borrow)
        if not isinstance(data, Mapping): return _EMPTY_MAP if borrow else {}
        if section is None: return data
        sub = data.get(str(section).strip()); return sub if isinstance(sub, Mapping) else (_EMPTY_MAP if borrow else {})
    def get_weights(self, name: str, *, borrow: bool = False) -> Any:
        """按权重文件名或简名加载对应 weights JSON 字典。"""
        clean = str(name or "").strip()
        if not clean: return _EMPTY_MAP if borrow else {}
        candidates = []; mapped = _WEIGHT_NAME_ALIASES.get(clean)
        if mapped: candidates.append(mapped)
        if clean.endswith(".json"): candidates.append(clean)
        else:
            if not clean.endswith("_weights"): candidates.append(f"{clean}_weights.json")
            candidates.append(f"{clean}.json")
        rel = next((r for r in dict.fromkeys(candidates) if self.exists(r)), candidates[0]); loaded = self.get_json(rel, default={}, borrow=borrow); return (loaded if isinstance(loaded, Mapping) else _EMPTY_MAP) if borrow else (loaded if isinstance(loaded, dict) else {})
    def get_derived(self, cache_key: str, dep_paths: Sequence[str] = (), builder: Optional[Callable[["DataRepository"], Any]] = None) -> Any:
        """缓存不可变衍生对象：依赖签名 + generation 决定是否重建。"""
        key = str(cache_key)
        if builder is None: raise ValueError("get_derived() 必须提供 builder 可调用对象")
        deps = tuple(str(p) for p in (dep_paths or ())); dep_sig = tuple(self._stat_signature(p) for p in deps); dep_ids = tuple(self._dep_identity(p) for p in deps)
        with self._lock:
            entry = self._derived.get(key)
            if entry is not None and entry.generation == self._generation and entry.dep_sig == dep_sig: return entry.value
            generation = self._generation
        value = _freeze_readonly(builder(self))
        with self._lock: self._derived[key] = _DerivedEntry(dep_sig=dep_sig, generation=generation, value=value, deps=dep_ids)
        return value
    def invalidate_derived(self, cache_key: Optional[str] = None) -> None:
        with self._lock:
            if cache_key is None: self._derived.clear()
            else: self._derived.pop(str(cache_key), None)
    def get_emblem_suffix(self) -> str:
        """预编译「星徽」后缀文案（ui_keywords.yaml:three_card_and_modal.emblem_suffix）。"""
        def _build(repo: "DataRepository") -> str:
            try: section = repo.get_ui_keywords("three_card_and_modal", borrow=True); raw = section.get("emblem_suffix") if isinstance(section, Mapping) else None
            except Exception: raw = None
            return str(raw or "").strip() or _EMBLEM_SUFFIX_FALLBACK
        return str(self.get_derived("emblem_suffix", ("ui_keywords.yaml",), _build))
    def get_emblem_grant_map(self) -> Mapping[str, str]:
        """预编译 equipment_synthesis_tree.json 星徽 -> 赋予羁绊映射（不可变只读 Mapping）。"""
        def _build(repo: "DataRepository") -> Dict[str, str]:
            out: Dict[str, str] = {}
            try: tree = repo.get_json("equipment_synthesis_tree.json", default={}, borrow=True); emb_tbl = tree.get("emblems") if isinstance(tree, Mapping) else None
            except Exception: emb_tbl = None
            if isinstance(emb_tbl, Mapping):
                for eq_key, meta in emb_tbl.items():
                    eq_name = str(eq_key or "").strip()
                    if not eq_name or not isinstance(meta, Mapping): continue
                    granted = str(meta.get("granted_bond") or "").strip()
                    if not granted:
                        m = _EMBLEM_GRANT_RE.search(str(meta.get("description") or ""))
                        if m: granted = m.group(1).strip()
                    if granted: out[eq_name] = granted
            return out
        result = self.get_derived("emblem_grant_map", ("equipment_synthesis_tree.json",), _build); return result if isinstance(result, Mapping) else _EMPTY_MAP
    def invalidate(self, rel_path: Optional[str] = None) -> None:
        """rel_path=None 全量失效；否则精准淘汰该文件缓存与其真正依赖的派生索引。"""
        with self._lock:
            if rel_path is None: self._generation += 1; self._derived.clear(); self._cache.clear(); return
            target_suffix = f":{self.resolve_path(rel_path)}"
            for k in [key for key in self._cache if key.endswith(target_suffix)]: self._cache.pop(k, None)
            dep_id = self._dep_identity(rel_path)
            for k in [key for key, entry in self._derived.items() if dep_id in entry.deps]: self._derived.pop(k, None)
_REPO_LOCK = threading.RLock()
_DEFAULT_REPO: Optional[DataRepository] = None
_REPOS_BY_DIR: Dict[Path, DataRepository] = {}
def get_data_repository(data_dir: Optional[Union[str, Path]] = None) -> DataRepository:
    """获取线程安全的 DataRepository 单例（指定 data_dir 时按规范化目录缓存实例）。"""
    global _DEFAULT_REPO
    with _REPO_LOCK:
        if data_dir is None:
            if _DEFAULT_REPO is None: default_dir = Path(get_data_dir()).resolve(); _DEFAULT_REPO = _REPOS_BY_DIR.get(default_dir) or DataRepository(default_dir); _REPOS_BY_DIR[default_dir] = _DEFAULT_REPO
            return _DEFAULT_REPO
        resolved = Path(data_dir).resolve()
        if _DEFAULT_REPO is not None and _DEFAULT_REPO.data_dir == resolved: return _DEFAULT_REPO
        repo = _REPOS_BY_DIR.get(resolved)
        if repo is None: repo = _REPOS_BY_DIR[resolved] = DataRepository(resolved)
        return repo
__all__ = ["DataRepository", "get_data_repository"]
