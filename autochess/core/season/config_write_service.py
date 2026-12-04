"""core/season/config_write_service.py - 全仓唯一配置写入门禁（原子写入 + ETag 乐观锁 + SSOT 红线 + 版本化备份 + 别名统一写者）"""
from __future__ import annotations
import copy, hashlib, json, logging, shutil, threading, time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import yaml
from core.infra.atomic_io import atomic_write_text
from core.infra.config import get_data_dir
logger = logging.getLogger("ConfigWriteService")
PathLike = Union[str, Path]
PROTECTED_CLASSIFICATION_FILES: Tuple[str, ...] = ("role_classifications.json", "bond_classifications.json", "user_special_rule_notes.json")
STATIC_ENTITY_FILES: Tuple[str, ...] = ("characters.json", "bonds.json", "bond_tiers.json", "equipment.json", "equipment_synthesis_tree.json", "equipment_codex_official.json", "boss_counters.json")
STATIC_ENTITY_PREFIXES: Tuple[str, ...] = ("bwiki_", "sr_wiki_")
ALIAS_FILENAME = "character_alias.json"
class ConfigWriteError(RuntimeError, ValueError):
    """配置写入被拒绝（结构性违约；同时是 ValueError 以便上层统一映射 400）"""
class ETagMismatchError(ConfigWriteError):
    """乐观锁校验失败：磁盘内容已被其它写者修改"""
class ProtectedFileError(ConfigWriteError, PermissionError):
    """受保护文件被无授权写入"""
class StaticEntityError(ConfigWriteError, PermissionError):
    """SSOT 静态实体文件被整文件覆盖尝试"""
def _sha256_text(text: str) -> str: return hashlib.sha256(text.encode("utf-8")).hexdigest()
def _sha256_bytes(data: bytes) -> str: return hashlib.sha256(data).hexdigest()
def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)): return False
    try: f = float(value)
    except (TypeError, ValueError): return False
    return f == f and f not in (float("inf"), float("-inf"))
def _normalize_weight(value: Any) -> Union[int, float]:
    f = float(value); return int(f) if f.is_integer() else f
def _merge_entries(container: List[Any], incoming: Sequence[Mapping[str, Any]], key_fields: Sequence[str], weight_fields: Sequence[str], strict: bool) -> Tuple[int, int, List[str]]:
    """白名单数值权重原地合并：返回 (updated, skipped, changed_fields)。"""
    index: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for entry in container:
        if not isinstance(entry, dict): continue
        for kf in key_fields:
            raw = entry.get(kf)
            if isinstance(raw, str) and raw.strip(): index[(kf, raw.strip())] = entry
    updated = skipped = 0; touched: set = set(); changed_fields: List[str] = []
    for item in incoming:
        if not isinstance(item, Mapping):
            if strict: raise ConfigWriteError("权重条目必须是 JSON 对象")
            continue
        target_entry = matched_key = None
        for kf in key_fields:
            raw = item.get(kf)
            if isinstance(raw, str) and raw.strip() and (kf, raw.strip()) in index: target_entry, matched_key = index[(kf, raw.strip())], (kf, raw.strip()); break
        if target_entry is None or matched_key in touched: skipped += 1; continue
        touched.add(matched_key); changed = False
        for wf in weight_fields:
            if wf not in item: continue
            value = item[wf]
            if not _is_finite_number(value):
                if strict: raise ConfigWriteError(f"字段 {wf} 必须是有限数值（收到 {value!r}）")
                continue
            normalized = _normalize_weight(value)
            if target_entry.get(wf) != normalized:
                target_entry[wf] = normalized; changed = True
                if wf not in changed_fields: changed_fields.append(wf)
        if changed: updated += 1
    return updated, skipped, changed_fields
@dataclass(frozen=True)
class WriteResult:
    """一次受管写入的结果快照"""
    path: Path; rel_path: str; etag: str; bytes_written: int; backup_path: Optional[Path] = None; mirror_paths: Tuple[Path, ...] = ()
    def to_dict(self) -> Dict[str, Any]:
        return {"path": str(self.path), "rel_path": self.rel_path, "etag": self.etag, "bytes_written": self.bytes_written, "backup_path": str(self.backup_path) if self.backup_path else None, "mirror_paths": [str(p) for p in self.mirror_paths]}
@dataclass(frozen=True)
class MergeResult:
    """一次原地数值权重合并的结果快照"""
    path: Path; rel_path: str; updated: int; skipped: int; entity_count: int; etag: str; changed_fields: Tuple[str, ...] = (); backup_path: Optional[Path] = None; mirror_paths: Tuple[Path, ...] = ()
    def to_dict(self) -> Dict[str, Any]:
        return {"path": str(self.path), "rel_path": self.rel_path, "updated": self.updated, "skipped": self.skipped,
                "entity_count": self.entity_count, "etag": self.etag, "changed_fields": list(self.changed_fields),
                "backup_path": str(self.backup_path) if self.backup_path else None, "mirror_paths": [str(p) for p in self.mirror_paths]}
class ConfigWriteService:
    """线程安全的唯一配置写入门禁。"""
    def __init__(self, data_dir: Optional[PathLike] = None, *, backup_dir: Optional[PathLike] = None, backup_keep: int = 5, repository: Any = None) -> None:
        self._data_dir = (Path(data_dir) if data_dir is not None else Path(get_data_dir())).resolve(); self._backup_dir = Path(backup_dir).resolve() if backup_dir is not None else (self._data_dir / ".backups"); self._backup_keep = max(1, int(backup_keep)); self._lock = threading.RLock(); self._repository = repository
    @property
    def data_dir(self) -> Path: return self._data_dir
    @property
    def backup_dir(self) -> Path: return self._backup_dir
    def resolve(self, target: PathLike) -> Path: p = Path(target); return p.resolve() if p.is_absolute() else (self._data_dir / p).resolve()
    def rel_path_of(self, target: PathLike) -> str:
        path = self.resolve(target)
        try: return path.relative_to(self._data_dir).as_posix()
        except ValueError: return path.name
    def is_managed(self, target: PathLike) -> bool:
        try: self.resolve(target).relative_to(self._data_dir); return True
        except ValueError: return False
    @staticmethod
    def _is_protected_classification(filename: str) -> bool: return filename in PROTECTED_CLASSIFICATION_FILES
    @staticmethod
    def _is_static_entity(filename: str) -> bool: return filename in STATIC_ENTITY_FILES or any(filename.startswith(p) for p in STATIC_ENTITY_PREFIXES)
    def compute_etag(self, target: PathLike) -> Optional[str]:
        """返回目标文件当前内容的 SHA-256；文件不存在返回 None。"""
        try: return _sha256_bytes(self.resolve(target).read_bytes())
        except OSError: return None
    def _assert_etag(self, path: Path, expected_etag: Optional[str]) -> None:
        if expected_etag is None: return
        current = self.compute_etag(path)
        if current != str(expected_etag).strip().lower(): raise ETagMismatchError(f"ETag 乐观锁校验失败: {path.name} 期望 {expected_etag} 实际 {current}（文件已被其它写者修改）")
    def _sorted_backups(self, filename: str) -> List[Path]:
        try: return sorted(self._backup_dir.glob(f"{filename}.*.bak"), key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
        except OSError: return []
    def list_backups(self, filename: str) -> List[Path]:
        """列出某文件当前保留的版本化备份（新→旧）。"""
        return self._sorted_backups(filename)
    def _prune_backups(self, filename: str) -> None:
        for stale in self._sorted_backups(filename)[self._backup_keep :]:
            try: stale.unlink()
            except OSError: pass
    def _backup_target(self, path: Path) -> Optional[Path]:
        """写前滚动时间戳备份到 data/.backups/，并按保留份数裁剪。"""
        if not path.is_file(): return None
        self._backup_dir.mkdir(parents=True, exist_ok=True); stamp = time.strftime("%Y%m%dT%H%M%S", time.localtime()) + f"-{time.time_ns() % 1_000_000:06d}"; backup_path = self._backup_dir / f"{path.name}.{stamp}.bak"
        try: shutil.copy2(path, backup_path)
        except OSError as exc: logger.warning("配置备份失败 (%s): %s", backup_path, exc); return None
        self._prune_backups(path.name); return backup_path
    def _invalidate(self, rel_path: str) -> None:
        repo = self._repository
        if repo is None:
            try:
                from core.season.repository import get_data_repository
                repo = get_data_repository(self._data_dir)
            except Exception as exc: logger.debug("仓储解析失败，跳过缓存失效: %s", exc); return
        try: repo.invalidate(rel_path)
        except Exception as exc: logger.warning("缓存失效失败 (%s): %s", rel_path, exc)
    def _guard(self, path: Path, *, allow_protected_classification: bool, allow_static_entity: bool) -> None:
        name = path.name
        if not allow_protected_classification and self._is_protected_classification(name): raise ProtectedFileError(f"受保护分类库 {name} 默认只读：如确需覆写请显式传 allow_protected_classification=True")
        if not allow_static_entity and self._is_static_entity(name): raise StaticEntityError(f"SSOT 静态实体文件 {name} 严禁整文件覆盖：请改用 merge_entity_numeric_weights() 原地合并数值权重")
    def _write_text_internal(self, target: Path, text: str, *, expected_etag: Optional[str] = None, allow_protected_classification: bool = False, allow_static_entity: bool = False, backup: bool = True, managed_guard: bool = True) -> Tuple[str, Optional[Path]]:
        """内部原子写入：守卫 → 备份 → fsync 原子替换 → 仓储失效。"""
        if managed_guard: self._guard(target, allow_protected_classification=allow_protected_classification, allow_static_entity=allow_static_entity)
        self._assert_etag(target, expected_etag); backup_path = self._backup_target(target) if backup else None; atomic_write_text(target, text); etag = _sha256_text(text)
        if self.is_managed(target): self._invalidate(self.rel_path_of(target))
        return etag, backup_path
    @staticmethod
    def _serialize_json(data: Any, *, indent: Optional[int] = 2, ensure_ascii: bool = False, trailing_newline: bool = True) -> str: text = json.dumps(data, ensure_ascii=ensure_ascii, indent=indent); return text + "\n" if trailing_newline else text
    def _iter_mirrors(self, path: Path, mirror_dirs: Optional[Sequence[PathLike]]):
        for mirror in mirror_dirs or ():
            if mirror is None: continue
            mdir = Path(mirror)
            try:
                if mdir.resolve() == path.parent: continue
            except OSError: pass
            yield mdir
    def write_json(self, target: PathLike, data: Any, *, indent: Optional[int] = 2, ensure_ascii: bool = False,
                   trailing_newline: bool = True, expected_etag: Optional[str] = None,
                   allow_protected_classification: bool = False, allow_static_entity: bool = False,
                   mirror_dirs: Optional[Sequence[PathLike]] = None, mirror_data: Optional[Any] = None) -> WriteResult:
        """原子写入 JSON 配置（唯一合法入口），可选显式镜像目录列表。"""
        with self._lock:
            path = self.resolve(target); text = self._serialize_json(data, indent=indent, ensure_ascii=ensure_ascii, trailing_newline=trailing_newline)
            etag, backup_path = self._write_text_internal(path, text, expected_etag=expected_etag, allow_protected_classification=allow_protected_classification, allow_static_entity=allow_static_entity)
            mirrors: List[Path] = []
            for mdir in self._iter_mirrors(path, mirror_dirs):
                mpath = (mdir / path.name) if mdir.is_dir() or not mdir.suffix else Path(mdir)
                mtext = text if mirror_data is None else self._serialize_json( mirror_data, indent=indent, ensure_ascii=ensure_ascii, trailing_newline=trailing_newline)
                self._write_text_internal(mpath, mtext, allow_protected_classification=allow_protected_classification, allow_static_entity=allow_static_entity)
                mirrors.append(mpath)
            return WriteResult(path=path, rel_path=self.rel_path_of(path), etag=etag, bytes_written=len(text.encode("utf-8")), backup_path=backup_path, mirror_paths=tuple(mirrors))
    def write_yaml(self, target: PathLike, data: Any, *, expected_etag: Optional[str] = None, allow_protected_classification: bool = False, allow_static_entity: bool = False, mirror_dirs: Optional[Sequence[PathLike]] = None) -> WriteResult:
        """原子写入 YAML 配置（序列化后回读自检，杜绝非法 YAML 落盘）。"""
        with self._lock:
            path = self.resolve(target); text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False)
            if yaml.safe_load(text) is None and data is not None: raise ConfigWriteError(f"YAML 序列化自检失败: {path.name}")
            etag, backup_path = self._write_text_internal(path, text, expected_etag=expected_etag, allow_protected_classification=allow_protected_classification, allow_static_entity=allow_static_entity)
            mirrors: List[Path] = []
            for mdir in self._iter_mirrors(path, mirror_dirs):
                mpath = mdir / path.name
                self._write_text_internal(mpath, text, allow_protected_classification=allow_protected_classification, allow_static_entity=allow_static_entity)
                mirrors.append(mpath)
            return WriteResult(path=path, rel_path=self.rel_path_of(path), etag=etag, bytes_written=len(text.encode("utf-8")), backup_path=backup_path, mirror_paths=tuple(mirrors))
    @staticmethod
    def _extract_container(doc: Any, filename: str) -> List[Any]:
        if isinstance(doc, list): return doc
        if isinstance(doc, dict):
            for key in ("characters", "bonds", "items", "data"):
                if isinstance(doc.get(key), list): return doc[key]
        raise ConfigWriteError(f"{filename} 不是受支持的 SSOT 实体结构")
    def merge_entity_numeric_weights(self, target: PathLike, incoming: Sequence[Mapping[str, Any]], *,
                                     key_fields: Sequence[str] = ("id", "name"),
                                     weight_fields: Sequence[str] = ("base_score", "weight", "score"),
                                     expected_etag: Optional[str] = None,
                                     mirror_dirs: Optional[Sequence[PathLike]] = None) -> MergeResult:
        """严格原地合并白名单数值权重字段（绝不新增/删除实体、绝不改动结构字段）。"""
        if isinstance(incoming, (str, bytes)) or not isinstance(incoming, Sequence): raise ConfigWriteError("待合并权重条目必须是 JSON 数组")
        with self._lock:
            path = self.resolve(target)
            if not path.is_file(): raise ConfigWriteError(f"目标 SSOT 文件不存在: {path}")
            self._assert_etag(path, expected_etag)
            try: doc = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc: raise ConfigWriteError(f"读取 SSOT 失败 ({path.name}): {exc}") from exc
            container = self._extract_container(doc, path.name); before, original_count = copy.deepcopy(container), len(container); updated, skipped, changed_fields = _merge_entries(container, incoming, key_fields, weight_fields, True); self._assert_structure_preserved(path.name, before, container, weight_fields)
            if updated == 0 and skipped == 0:
                return MergeResult(path=path, rel_path=self.rel_path_of(path), updated=0, skipped=0, entity_count=original_count, etag=self.compute_etag(path) or _sha256_text(self._serialize_json(doc)))
            etag, backup_path = self._write_text_internal(path, self._serialize_json(doc), allow_static_entity=True); mirrors: List[Path] = []
            for mdir in self._iter_mirrors(path, mirror_dirs):
                mpath = mdir / path.name
                if not mpath.is_file(): continue
                mdoc = json.loads(mpath.read_text(encoding="utf-8"))
                if self._merge_into_container(self._extract_container(mdoc, mpath.name), incoming, key_fields, weight_fields) <= 0: continue
                self._write_text_internal(mpath, self._serialize_json(mdoc), allow_static_entity=True); mirrors.append(mpath)
            return MergeResult(path=path, rel_path=self.rel_path_of(path), updated=updated, skipped=skipped, entity_count=original_count, etag=etag, changed_fields=tuple(changed_fields), backup_path=backup_path, mirror_paths=tuple(mirrors))
    @staticmethod
    def _merge_into_container(container: List[Any], incoming: Sequence[Mapping[str, Any]], key_fields: Sequence[str], weight_fields: Sequence[str]) -> int:
        return _merge_entries(container, incoming, key_fields, weight_fields, False)[0]
    @staticmethod
    def _assert_structure_preserved(filename: str, before: Sequence[Any], after: Sequence[Any], weight_fields: Sequence[str]) -> None:
        """合并后硬校验：实体数不下降、必填结构字段不缺失、非权重字段零漂移。"""
        if len(after) < len(before): raise ConfigWriteError(f"{filename} 合并后实体数下降（{len(before)} -> {len(after)}），已拒绝落盘")
        weight_set = set(weight_fields)
        for idx, (old, new) in enumerate(zip(before, after)):
            if not isinstance(old, dict) or not isinstance(new, dict):
                if old != new: raise ConfigWriteError(f"{filename} 第 {idx + 1} 条实体类型被篡改，已拒绝落盘")
                continue
            missing = set(old.keys()) - set(new.keys())
            if missing: raise ConfigWriteError(f"{filename} 第 {idx + 1} 条实体缺失必填字段 {sorted(missing)}，已拒绝落盘")
            for key, value in old.items():
                if key in weight_set: continue
                if new.get(key) != value: raise ConfigWriteError(f"{filename} 第 {idx + 1} 条实体非权重字段 {key!r} 发生漂移，已拒绝落盘")
    def read_aliases(self, target: PathLike = ALIAS_FILENAME) -> Dict[str, str]:
        try: raw = json.loads(self.resolve(target).read_text(encoding="utf-8"))
        except Exception: return {}
        return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
    def upsert_aliases(self, updates: Mapping[str, str], *, remove: Iterable[str] = (),
                       gallery_path: Optional[PathLike] = None, mirror_dirs: Optional[Sequence[PathLike]] = None,
                       sort: bool = True, replace: bool = False, expected_etag: Optional[str] = None,
                       target: PathLike = ALIAS_FILENAME) -> Dict[str, Any]:
        """统一维护别名映射：data/character_alias.json + 可选 gallery 图鉴别名（消除三写者分裂）。"""
        if not isinstance(updates, Mapping): raise ConfigWriteError("别名更新必须是 {别名: 标准名} 映射对象")
        clean: Dict[str, str] = {}
        for key, value in updates.items():
            k, v = str(key or "").strip(), str(value or "").strip()
            if not k or not v: raise ConfigWriteError("别名与目标名称均不能为空")
            clean[k] = v
        remove_set = {str(x).strip() for x in remove if str(x).strip()}
        with self._lock:
            merged: Dict[str, str] = {} if replace else self.read_aliases(target); merged.update(clean)
            for key in remove_set: merged.pop(key, None)
            if sort: merged = dict(sorted(merged.items(), key=lambda kv: (kv[1], kv[0].lower())))
            result = self.write_json(target, merged, expected_etag=expected_etag, mirror_dirs=mirror_dirs); gallery_written: Optional[Path] = None
            if gallery_path is not None: gpath = self.resolve(gallery_path); self._write_text_internal(gpath, self._serialize_json(merged), managed_guard=False, backup=False); gallery_written = gpath
            return {"aliases": merged, "count": len(merged), "written": result.to_dict(), "gallery_path": str(gallery_written) if gallery_written else None}
_SERVICE_LOCK = threading.RLock()
_SERVICES: Dict[Path, ConfigWriteService] = {}
def get_config_write_service(data_dir: Optional[PathLike] = None) -> ConfigWriteService:
    """获取按规范化 data_dir 缓存的唯一写服务单例。"""
    key = (Path(data_dir) if data_dir is not None else Path(get_data_dir())).resolve()
    with _SERVICE_LOCK:
        service = _SERVICES.get(key)
        if service is None: _SERVICES[key] = service = ConfigWriteService(key)
        return service
def reset_config_write_services() -> None:
    """清空写服务注册表（仅测试/热重载使用）。"""
    global _SERVICES
    with _SERVICE_LOCK: _SERVICES = {}
__all__ = [
    "ALIAS_FILENAME", "ConfigWriteError", "ConfigWriteService", "ETagMismatchError", "MergeResult",
    "PROTECTED_CLASSIFICATION_FILES", "ProtectedFileError", "STATIC_ENTITY_FILES", "STATIC_ENTITY_PREFIXES",
    "StaticEntityError", "WriteResult", "get_config_write_service", "reset_config_write_services"]
