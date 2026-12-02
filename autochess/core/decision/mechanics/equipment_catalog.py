# -*- coding: utf-8 -*-
"""
core/decision/mechanics/equipment_catalog.py - Generic equipment catalog, synthesis recipes,
and preference index powered by DataRepository (zero per-call file open(), zero role/item hardcoding).
"""
from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import AbstractSet, Any, Dict, FrozenSet, List, Optional, Set, Tuple

from core.decision.mechanics._repo import fetch_data_repository
from core.infra.config import get_data_dir
from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("EquipmentCatalog")

_NORM_SEPARATORS_RE = re.compile(r"[\u00b7&\u30fb\s]+")
_ITEM_TOKEN_SPLIT_RE = re.compile(r"[\s_\-.()\uff08\uff09/\[\]\u3010\u3011]+")
_ITEM_SUFFIX_STRIP_RE = re.compile(r"(_v\d+|_\d+|-\d+|\.png|\.jpg)$", re.IGNORECASE)
_EMPTY_MARKERS: Tuple[str, ...] = ("empty", "\u7a7a")


def normalize_equip_name(name: Any) -> str:
    if name is None:
        return ""
    return _NORM_SEPARATORS_RE.sub("", str(name)).strip().lower()


def _is_empty_label(name: str) -> bool:
    clean = str(name or "").strip().lower()
    if not clean:
        return True
    return any(tok in clean for tok in _EMPTY_MARKERS)


def matches_item_set(item_name: str, target_set: AbstractSet[str]) -> bool:
    if not item_name or not target_set:
        return False
    raw = str(item_name).strip()
    clean = raw.lower()
    if raw in target_set or clean in target_set:
        return True
    stripped = _ITEM_SUFFIX_STRIP_RE.sub("", clean)
    if stripped and stripped in target_set:
        return True
    tokens = [tok for tok in _ITEM_TOKEN_SPLIT_RE.split(stripped) if tok]
    if any(tok in target_set for tok in tokens):
        return True
    for tok in tokens:
        if tok.isascii():
            alpha_head = tok.rstrip("0123456789")
            if alpha_head and alpha_head in target_set:
                return True
    return False


def _get_item_classification_cfg() -> Dict[str, Any]:
    try:
        rules = fetch_data_repository().get_season_rules()
        if isinstance(rules, dict):
            sec = rules.get("item_classification")
            if isinstance(sec, dict):
                return sec
    except Exception:
        pass
    return {}


def _wearable_override_items() -> FrozenSet[str]:
    """season_rules.yaml item_classification.wearable_overrides：

    黄金大饭店菜品等「装备栏内可穿戴、但图鉴归类为消耗品」的物品必须显式声明为可穿戴装备，
    否则会被错误地按消耗品/功能道具分流，导致反复拖拽无法识别或永不穿戴。
    """
    raw = _get_item_classification_cfg().get("wearable_overrides")
    if not isinstance(raw, (list, tuple, set)):
        return frozenset()
    return frozenset(str(x).strip() for x in raw if str(x).strip())


def _match_classified_table(
    item_name: str,
    table: Any,
) -> Optional[Tuple[str, Dict[str, Any]]]:
    if not item_name or not isinstance(table, dict):
        return None
    raw = str(item_name).strip()
    if not raw:
        return None
    lower = raw.lower()
    stripped = _ITEM_SUFFIX_STRIP_RE.sub("", lower)
    norm_raw = normalize_equip_name(raw)
    norm_stripped = normalize_equip_name(stripped)

    if raw in table and isinstance(table[raw], dict):
        return raw, table[raw]

    for canon_name, spec in table.items():
        if not isinstance(spec, dict):
            continue
        ckey = str(canon_name or "").strip()
        if not ckey:
            continue
        c_norm = normalize_equip_name(ckey)
        if lower == ckey.lower() or stripped == ckey.lower() or (norm_raw and norm_raw == c_norm) or (norm_stripped and norm_stripped == c_norm):
            return ckey, spec
        aliases = spec.get("aliases") or ()
        if isinstance(aliases, (list, tuple, set)):
            for al in aliases:
                als = str(al or "").strip()
                if not als:
                    continue
                al_l = als.lower()
                if raw == als or lower == al_l or stripped == al_l or (norm_raw and norm_raw == normalize_equip_name(als)):
                    return ckey, spec
    return None


def is_functional_item(item_name: str) -> bool:
    """Return True if the item belongs to ignored/functional tool items."""
    if matches_item_set(item_name, GLOBAL_SETTINGS.equipment.ignored_tool_items):
        return True
    extra = _get_item_classification_cfg().get("extra_tool_items")
    if isinstance(extra, (list, tuple, set)) and extra:
        return matches_item_set(item_name, frozenset(str(x).strip() for x in extra if x))
    return False


def is_clickable_special_item(item_name: str) -> bool:
    """Return True if the item belongs to clickable special boxes/pouches."""
    if matches_item_set(item_name, GLOBAL_SETTINGS.equipment.clickable_special_items):
        return True
    extra = _get_item_classification_cfg().get("extra_clickable_boxes")
    if isinstance(extra, (list, tuple, set)) and extra:
        return matches_item_set(item_name, frozenset(str(x).strip() for x in extra if x))
    return False


def get_consumable_constraints(item_name: str) -> Optional[Dict[str, Any]]:
    """Return target-role constraint specification for a consumable item, or None."""
    if not item_name or _is_empty_label(item_name):
        return None
    table = _get_item_classification_cfg().get("consumable_items")
    matched = _match_classified_table(item_name, table)
    if matched is not None:
        canon_name, spec = matched
        out = dict(spec)
        out["canonical_name"] = canon_name
        return out
    return None


def get_equipment_role_constraints(item_name: str) -> Optional[Dict[str, Any]]:
    """Return role-restriction metadata for wearable equipment (e.g. exclusive modules), or None."""
    if not item_name or _is_empty_label(item_name):
        return None
    table = _get_item_classification_cfg().get("equipment_role_constraints")
    matched = _match_classified_table(item_name, table)
    if matched is not None:
        canon_name, spec = matched
        out = dict(spec)
        out["canonical_name"] = canon_name
        return out
    return None


def is_consumable_item(item_name: str) -> bool:
    """Return True if the item is a consumable (projector, token, aura, etc.), distinct from wearable gear."""
    if not item_name or _is_empty_label(item_name):
        return False
    if is_functional_item(item_name) or is_clickable_special_item(item_name):
        return False
    # 显式可穿戴覆盖（黄金大饭店菜品等）优先于消耗品判定
    if matches_item_set(item_name, _wearable_override_items()):
        return False
    if matches_item_set(item_name, getattr(GLOBAL_SETTINGS.equipment, "consumable_items", frozenset())):
        return True
    return get_consumable_constraints(item_name) is not None


def get_item_kind(item_name: str) -> str:
    """Classify a bag/item label into 'equipment', 'consumable', 'clickable_box', 'tool', or 'unknown'."""
    if not item_name or _is_empty_label(item_name):
        return "unknown"
    if is_functional_item(item_name):
        return "tool"
    if is_clickable_special_item(item_name):
        return "clickable_box"
    if is_consumable_item(item_name):
        return "consumable"
    return "equipment"


def is_wearable_equipment(item_name: str) -> bool:
    """Return True if a non-empty slot_item is true wearable equipment (excludes tools, boxes, and consumables)."""
    if not item_name or _is_empty_label(item_name):
        return False
    # 显式可穿戴覆盖优先：菜品等图鉴归类为消耗品但实际占用装备栏
    if matches_item_set(item_name, _wearable_override_items()):
        return True
    return not (
        is_functional_item(item_name)
        or is_clickable_special_item(item_name)
        or is_consumable_item(item_name)
    )


def is_basic_equipment(item_name: str) -> bool:
    """Return True if item is a basic component (season assets first, settings fallback)."""
    if not item_name or _is_empty_label(item_name):
        return False
    if is_functional_item(item_name) or is_clickable_special_item(item_name) or is_consumable_item(item_name):
        return False
    clean = item_name.strip()
    if not clean:
        return False
    try:
        from core.season.manager import get_season_manager

        mgr = get_season_manager()
        if mgr and mgr.get_equipment(clean):
            return bool(mgr.is_basic_equipment(clean))
    except Exception:
        pass
    basic_set = GLOBAL_SETTINGS.equipment.basic_equipment_names
    return clean in basic_set or clean.lower() in basic_set


def is_non_basic_equipment(item_name: str) -> bool:
    """Return True if item is a wearable non-basic equipment/emblem item (excludes consumables/tools/boxes)."""
    if not item_name or _is_empty_label(item_name):
        return False
    clean = item_name.strip()
    if not clean:
        return False
    if is_functional_item(clean) or is_clickable_special_item(clean) or is_consumable_item(clean):
        return False
    try:
        from core.season.manager import get_season_manager

        mgr = get_season_manager()
        if mgr and mgr.get_equipment(clean):
            return bool(mgr.is_advanced_equipment(clean) or mgr.is_emblem(clean))
    except Exception:
        pass
    return not is_basic_equipment(clean)


class EquipmentCatalog:
    """
    Thread-safe static & runtime-override equipment catalog powered by DataRepository.
    """

    def __init__(self, data_path: Optional[str] = None) -> None:
        self._lock = threading.RLock()
        self.data_path = data_path
        self._explicit_eq_file: Optional[Path] = None
        self._data_dir: Optional[Path] = None
        if data_path:
            custom_p = Path(data_path)
            if custom_p.suffix.lower() == ".json":
                self._explicit_eq_file = custom_p
                self._data_dir = custom_p.parent
            else:
                self._data_dir = custom_p

        self.character_preferences: Dict[str, List[str]] = {}
        self.norm_char_preferences: Dict[str, List[str]] = {}
        self.sorted_char_names: List[str] = []
        self.alias_map: Dict[str, str] = {}
        self.equipment_weights: Dict[str, float] = {}
        self.norm_eq_weights: Dict[str, float] = {}
        self.basic_items: Set[str] = set()
        self.norm_basic_items: Set[str] = set()
        self.advanced_items: Set[str] = set()
        self.norm_advanced_items: Set[str] = set()
        self.synthesis_recipes: Dict[Tuple[str, str], str] = {}
        self.norm_synth_recipes: Dict[Tuple[str, str], str] = {}
        self.advanced_to_components: Dict[str, Tuple[str, str]] = {}
        self.norm_adv_to_components: Dict[str, Tuple[str, str]] = {}
        self.norm_canon_items: Dict[str, str] = {}
        self.codex_item_to_roles: Dict[str, List[str]] = {}
        self.norm_codex_item_to_roles: Dict[str, List[str]] = {}
        self.codex_role_to_items: Dict[str, List[str]] = {}
        self.norm_codex_role_to_items: Dict[str, List[str]] = {}
        self.resolve_equip_cache: Dict[str, str] = {}
        self.resolve_char_cache: Dict[str, str] = {}

        self.reload()

    def _get_repo(self) -> Any:
        return fetch_data_repository(self._data_dir)

    def _get_fallback_season_repo(self) -> Optional[Any]:
        try:
            from core.season.manager import get_season_manager

            mgr = get_season_manager()
            sdir = getattr(mgr, "season_dir", None)
            if sdir:
                candidate = Path(sdir) / "data"
                if candidate.is_dir():
                    return fetch_data_repository(candidate)
        except Exception:
            pass
        return None

    def _read_repo_json(self, rel_path: str, default: Any = None) -> Any:
        repo = self._get_repo()
        data = repo.get_json(rel_path, default=None)
        if data is not None:
            return data
        fb_repo = self._get_fallback_season_repo()
        if fb_repo is not None:
            fb_data = fb_repo.get_json(rel_path, default=None)
            if fb_data is not None:
                return fb_data
        return default

    def reload(self) -> None:
        with self._lock:
            self.character_preferences.clear()
            self.norm_char_preferences.clear()
            char_eq_data = self._read_repo_json("character_equipment.json", default=None)
            if isinstance(char_eq_data, dict):
                for char_name, val in char_eq_data.items():
                    opts: List[Any] = []
                    if isinstance(val, dict):
                        opts = val.get("optimal_advanced_equipments", [])
                    elif isinstance(val, list):
                        opts = val
                    if isinstance(opts, list):
                        clean_opts = [str(x).strip() for x in opts if x]
                        self.character_preferences[char_name] = clean_opts
                        self.norm_char_preferences[normalize_equip_name(char_name)] = clean_opts

            self.basic_items.clear()
            self.norm_basic_items.clear()
            self.advanced_items.clear()
            self.norm_advanced_items.clear()
            self.synthesis_recipes.clear()
            self.norm_synth_recipes.clear()
            self.advanced_to_components.clear()
            self.norm_adv_to_components.clear()
            self.norm_canon_items.clear()
            self.codex_item_to_roles.clear()
            self.norm_codex_item_to_roles.clear()
            self.codex_role_to_items.clear()
            self.norm_codex_role_to_items.clear()
            self.resolve_equip_cache.clear()
            self.resolve_char_cache.clear()

            tree = self._read_repo_json("equipment_synthesis_tree.json", default=None)
            if isinstance(tree, dict):
                for b_name in (tree.get("base_items") or {}).keys():
                    self.basic_items.add(b_name)
                    nb = normalize_equip_name(b_name)
                    self.norm_basic_items.add(nb)
                    if nb:
                        self.norm_canon_items[nb] = b_name
                for adv_name, adv_info in (tree.get("advanced_items") or {}).items():
                    self.advanced_items.add(adv_name)
                    na = normalize_equip_name(adv_name)
                    self.norm_advanced_items.add(na)
                    if na:
                        self.norm_canon_items[na] = adv_name
                    comps = adv_info.get("components", []) if isinstance(adv_info, dict) else []
                    if len(comps) == 2:
                        c1, c2 = comps[0], comps[1]
                        pair_key = (c1, c2) if c1 <= c2 else (c2, c1)
                        self.synthesis_recipes[pair_key] = adv_name
                        nc1, nc2 = normalize_equip_name(c1), normalize_equip_name(c2)
                        npair = (nc1, nc2) if nc1 <= nc2 else (nc2, nc1)
                        self.norm_synth_recipes[npair] = adv_name
                        self.advanced_to_components[adv_name] = (c1, c2)
                        if na:
                            self.norm_adv_to_components[na] = (c1, c2)

            if not self.basic_items:
                for b in GLOBAL_SETTINGS.equipment.basic_equipment_names:
                    self.basic_items.add(b)
                    self.norm_basic_items.add(normalize_equip_name(b))

            self.equipment_weights.clear()
            self.norm_eq_weights.clear()
            eq_rel = (
                self._explicit_eq_file.name
                if (self._explicit_eq_file and self._explicit_eq_file.exists())
                else "equipment.json"
            )
            eq_data = self._read_repo_json(eq_rel, default=None)
            if isinstance(eq_data, list):
                for item in eq_data:
                    if not isinstance(item, dict):
                        continue
                    name = item.get("name")
                    w = item.get("weight")
                    if name and w is not None:
                        try:
                            fw = float(w)
                            self.equipment_weights[name] = fw
                            self.norm_eq_weights[normalize_equip_name(name)] = fw
                        except (ValueError, TypeError):
                            pass

            w_data = self._get_repo().get_weights("equipment")
            if not w_data:
                w_data = self._read_repo_json("equipment_weights.json", default=None)
            if isinstance(w_data, dict):
                for name, w in w_data.items():
                    if name and w is not None:
                        try:
                            fw = float(w)
                            self.equipment_weights[name] = fw
                            self.norm_eq_weights[normalize_equip_name(name)] = fw
                        except (ValueError, TypeError):
                            pass

            self.alias_map.clear()
            try:
                from core.season.manager import get_season_manager

                mgr = get_season_manager()
                if mgr is not None:
                    for k, v in getattr(mgr, "_alias_to_char_name", {}).items():
                        if k and v:
                            self.alias_map[str(k).strip()] = str(v).strip()
                    for k, v in getattr(mgr, "_alias_to_equip_name", {}).items():
                        if k and v:
                            self.alias_map.setdefault(str(k).strip(), str(v).strip())
            except Exception:
                pass
            # 补充加载 character_alias.json 中的功能道具/武装箱等非角色非成装缩写（如 jmczbs/jjwzx/jywzx）
            a_data = self._read_repo_json("character_alias.json", default=None)
            if isinstance(a_data, dict):
                for k, v in a_data.items():
                    if k and v:
                        self.alias_map.setdefault(str(k).strip(), str(v).strip())

            cls_cfg = _get_item_classification_cfg()
            for tbl_key in ("consumable_items", "equipment_role_constraints"):
                tbl = cls_cfg.get(tbl_key)
                if isinstance(tbl, dict):
                    for canon_n, spec in tbl.items():
                        cn = str(canon_n or "").strip()
                        if not cn:
                            continue
                        self.norm_canon_items.setdefault(normalize_equip_name(cn), cn)
                        if isinstance(spec, dict):
                            for al in (spec.get("aliases") or ()):
                                als = str(al or "").strip()
                                if als:
                                    self.alias_map.setdefault(als, cn)
                                    self.alias_map.setdefault(als.lower(), cn)

            self.sorted_char_names = sorted(
                [c for c in self.character_preferences.keys() if len(c) >= 2],
                key=len,
                reverse=True,
            )
            for item_n in self.basic_items:
                self.norm_canon_items.setdefault(normalize_equip_name(item_n), item_n)
            for item_n in self.advanced_items:
                self.norm_canon_items.setdefault(normalize_equip_name(item_n), item_n)

            # 加载游戏内装备图鉴官方适配角色双向索引 (equipment_codex_official.json)
            codex_data = self._read_repo_json("equipment_codex_official.json", default=None)
            if isinstance(codex_data, dict):
                raw_codex_items = codex_data.get("items")
                if isinstance(raw_codex_items, dict):
                    for eq_name, rec in raw_codex_items.items():
                        clean_eq = str(eq_name or "").strip()
                        if not clean_eq or not isinstance(rec, dict):
                            continue
                        self.norm_canon_items.setdefault(normalize_equip_name(clean_eq), clean_eq)
                        roles = [
                            str(r).strip()
                            for r in (rec.get("recommended_characters") or [])
                            if r and str(r).strip()
                        ]
                        if roles:
                            self.codex_item_to_roles[clean_eq] = roles
                            self.norm_codex_item_to_roles[normalize_equip_name(clean_eq)] = roles
                            # 同步注册去特权/分级后缀后的本体映射（确保 数据拷贝仪 / 幻造巨铠 同样可查到官方推荐角色）
                            try:
                                from core.season._manager.loaders import normalize_equipment_variant_name

                                base_eq = normalize_equipment_variant_name(clean_eq)
                                if base_eq and base_eq != clean_eq:
                                    self.codex_item_to_roles.setdefault(base_eq, roles)
                                    self.norm_codex_item_to_roles.setdefault(normalize_equip_name(base_eq), roles)
                            except Exception:
                                pass
                raw_by_char = codex_data.get("by_character")
                if isinstance(raw_by_char, dict):
                    for role_name, eq_list in raw_by_char.items():
                        clean_role = str(role_name or "").strip()
                        if not clean_role or not isinstance(eq_list, list):
                            continue
                        clean_eqs = [str(x).strip() for x in eq_list if x and str(x).strip()]
                        if clean_eqs:
                            self.codex_role_to_items[clean_role] = clean_eqs
                            self.norm_codex_role_to_items[normalize_equip_name(clean_role)] = clean_eqs

    def apply_character_equipment_overrides(
        self,
        overrides: Dict[str, List[str]],
        merge: bool = True,
    ) -> None:
        with self._lock:
            self.resolve_char_cache.clear()
            if not merge:
                self.character_preferences.clear()
                self.norm_char_preferences.clear()

            if overrides:
                for char_name, items in overrides.items():
                    char_key = str(char_name).strip()
                    if not char_key:
                        continue
                    clean_opts = [str(x).strip() for x in (items or []) if x and str(x).strip()]
                    norm_char = normalize_equip_name(char_key)
                    if merge:
                        for existing_k in list(self.character_preferences.keys()):
                            if existing_k != char_key and normalize_equip_name(existing_k) == norm_char:
                                del self.character_preferences[existing_k]
                    self.character_preferences[char_key] = clean_opts
                    self.norm_char_preferences[norm_char] = clean_opts

            self.sorted_char_names = sorted(
                [c for c in self.character_preferences.keys() if len(c) >= 2],
                key=len,
                reverse=True,
            )

    def resolve_equipment_name(
        self,
        item_name: str = "",
        *,
        raw_label_or_text: Optional[str] = None,
    ) -> str:
        raw = raw_label_or_text if raw_label_or_text is not None else item_name
        if not raw:
            return ""
        clean = str(raw).strip()
        if not clean or clean.lower() == "empty":
            return ""
        with self._lock:
            cached = self.resolve_equip_cache.get(clean)
            if cached is not None:
                return cached

            res = self.alias_map.get(clean)
            if res is None:
                lower_clean = clean.lower()
                stripped_ver = re.sub(r"_v\d+$", "", lower_clean)
                res = self.alias_map.get(lower_clean) or self.alias_map.get(stripped_ver)
                if res is None:
                    try:
                        from core.season.manager import resolve_alias

                        mgr_res = resolve_alias(clean, kind="equipment")
                        if mgr_res and mgr_res != clean:
                            res = mgr_res
                    except Exception:
                        pass
                if res is None:
                    if clean in self.basic_items or clean in self.advanced_items:
                        res = clean
                    else:
                        res = self.norm_canon_items.get(normalize_equip_name(clean), clean)
            try:
                from core.season.manager import resolve_alias

                res = resolve_alias(res, kind="equipment") or res
            except Exception:
                pass
            if len(self.resolve_equip_cache) >= 4096:
                self.resolve_equip_cache.clear()
            self.resolve_equip_cache[clean] = res
            return res

    def resolve_character_name(
        self,
        role_name: str = "",
        policy: Optional[Any] = None,
        *,
        raw_label_or_text: Optional[str] = None,
        default_policy: Optional[Any] = None,
    ) -> str:
        raw = raw_label_or_text if raw_label_or_text is not None else role_name
        if not raw:
            return ""
        with self._lock:
            if raw in self.character_preferences:
                return raw
            use_cache = policy is None or policy is default_policy
            if use_cache:
                cached = self.resolve_char_cache.get(raw)
                if cached is not None:
                    return cached

            result = ""
            norm = normalize_equip_name(raw)
            for char_name in self.character_preferences:
                if normalize_equip_name(char_name) == norm:
                    result = char_name
                    break
            if not result:
                pe = policy or default_policy
                res = ""
                if pe and hasattr(pe, "resolve_role_name"):
                    res = pe.resolve_role_name(raw)
                else:
                    try:
                        from core.season.manager import resolve_alias

                        res = resolve_alias(raw, kind="character")
                    except Exception:
                        res = ""
                if res and res in self.character_preferences:
                    result = res
                elif res:
                    norm_res = normalize_equip_name(res)
                    for char_name in self.character_preferences:
                        if normalize_equip_name(char_name) == norm_res:
                            result = char_name
                            break
            if not result:
                candidates = (
                    self.sorted_char_names
                    if self.sorted_char_names
                    else sorted(
                        [c for c in self.character_preferences if len(c) >= 2],
                        key=len,
                        reverse=True,
                    )
                )
                for char_name in candidates:
                    if char_name in raw:
                        result = char_name
                        break
                if not result:
                    for char_name in candidates:
                        if raw in char_name:
                            result = char_name
                            break
            if not result:
                result = raw
            if use_cache:
                if len(self.resolve_char_cache) >= 4096:
                    self.resolve_char_cache.clear()
                self.resolve_char_cache[raw] = result
            return result

    def get_character_optimal_equipments(self, role_name: str, policy: Optional[Any] = None) -> List[str]:
        resolved = self.resolve_character_name(role_name, default_policy=policy)
        with self._lock:
            if resolved in self.character_preferences:
                return list(self.character_preferences[resolved])
            norm = normalize_equip_name(role_name)
            if norm in self.norm_char_preferences:
                return list(self.norm_char_preferences[norm])
            return []

    def get_official_recommended_roles(self, item_name: str) -> List[str]:
        """Return official in-game codex recommended roles for an equipment item."""
        if not item_name or item_name == "empty":
            return []
        clean = str(item_name).strip()
        resolved = self.resolve_equipment_name(clean) or clean
        base_variant = clean
        try:
            from core.season._manager.loaders import normalize_equipment_variant_name

            base_variant = normalize_equipment_variant_name(clean)
        except Exception:
            pass
        with self._lock:
            for cand in (clean, resolved, base_variant):
                if not cand:
                    continue
                if cand in self.codex_item_to_roles:
                    return list(self.codex_item_to_roles[cand])
                nc = normalize_equip_name(cand)
                if nc in self.norm_codex_item_to_roles:
                    return list(self.norm_codex_item_to_roles[nc])
        return []

    def get_official_recommended_items(self, role_name: str, policy: Optional[Any] = None) -> List[str]:
        """返回角色在游戏内官方图鉴中的适配装备列表（含进阶装、特权装、星徽与专属改件）。"""
        if not role_name:
            return []
        resolved = self.resolve_character_name(role_name, default_policy=policy)
        with self._lock:
            for cand in (resolved, str(role_name).strip()):
                if cand in self.codex_role_to_items:
                    return list(self.codex_role_to_items[cand])
                nc = normalize_equip_name(cand)
                if nc in self.norm_codex_role_to_items:
                    return list(self.norm_codex_role_to_items[nc])
        return []

    def is_official_recommended_for(
        self,
        item_name: str,
        role_name: str,
        policy: Optional[Any] = None,
    ) -> bool:
        """判断装备是否在游戏内官方图鉴中被标记为该角色的适配装备。"""
        roles = self.get_official_recommended_roles(item_name)
        if not roles:
            return False
        resolved_role = self.resolve_character_name(role_name, default_policy=policy)
        target_norms = {normalize_equip_name(role_name), normalize_equip_name(resolved_role)}
        return any(normalize_equip_name(r) in target_norms for r in roles)

    def get_equipment_weight(self, item_name: str) -> float:
        if not item_name:
            return 1.0
        resolved = self.resolve_equipment_name(item_name) or item_name
        with self._lock:
            for cand in (resolved, item_name):
                if cand in self.equipment_weights:
                    return self.equipment_weights[cand]
                norm = normalize_equip_name(cand)
                if norm in self.norm_eq_weights:
                    return self.norm_eq_weights[norm]
        try:
            from core.season.manager import get_season_manager

            mgr = get_season_manager()
            if mgr:
                eq = mgr.get_equipment(resolved) or mgr.get_equipment(item_name)
                if eq and eq.weight is not None:
                    return float(eq.weight)
        except Exception:
            pass
        return 1.0

    def is_basic_item(self, item_name: str) -> bool:
        if not item_name or item_name == "empty":
            return False
        clean = item_name.strip()
        with self._lock:
            if clean in self.basic_items or normalize_equip_name(clean) in self.norm_basic_items:
                return True
        return is_basic_equipment(clean)

    def is_advanced_equipment(self, item_name: str) -> bool:
        if not item_name or item_name == "empty":
            return False
        clean = item_name.strip()
        with self._lock:
            if clean in self.advanced_items or normalize_equip_name(clean) in self.norm_advanced_items:
                return True
        return is_non_basic_equipment(clean)

    def get_advanced_item_components(self, adv_name: str) -> Optional[Tuple[str, str]]:
        if not adv_name:
            return None
        with self._lock:
            direct = self.advanced_to_components.get(adv_name)
            if direct is not None:
                return direct
            return self.norm_adv_to_components.get(normalize_equip_name(adv_name))

    def synthesize_items(self, comp1: str, comp2: str) -> Optional[str]:
        if not comp1 or not comp2:
            return None
        s1, s2 = comp1.strip(), comp2.strip()
        pair = (s1, s2) if s1 <= s2 else (s2, s1)
        with self._lock:
            direct = self.synthesis_recipes.get(pair)
            if direct is not None:
                return direct
            n1, n2 = normalize_equip_name(s1), normalize_equip_name(s2)
            npair = (n1, n2) if n1 <= n2 else (n2, n1)
            return self.norm_synth_recipes.get(npair)

    def get_recipe_map(self) -> Dict[str, Tuple[str, str]]:
        with self._lock:
            return dict(self.advanced_to_components)

    def load_recipe_map(self) -> Dict[str, Tuple[str, str]]:
        """Load advanced item -> (comp1, comp2) recipe mapping from DataRepository."""
        tree = self._read_repo_json("equipment_synthesis_tree.json", default=None)
        recipes: Dict[str, Tuple[str, str]] = {}
        if isinstance(tree, dict):
            for adv_name, adv_info in (tree.get("advanced_items") or {}).items():
                comps = adv_info.get("components", []) if isinstance(adv_info, dict) else []
                if isinstance(comps, list) and len(comps) == 2:
                    recipes[str(adv_name)] = (str(comps[0]), str(comps[1]))
        return recipes

    def calculate_item_score(self, item_name: str) -> float:
        if not item_name or item_name == "empty" or is_functional_item(item_name):
            return 0.0
        return self.get_equipment_weight(item_name) * GLOBAL_SETTINGS.equipment.default_item_score

    def _target_data_dirs(self) -> List[Path]:
        base = self._data_dir or get_data_dir()
        dirs = [base]
        try:
            from core.season.manager import get_season_manager

            sdir = getattr(get_season_manager(), "season_dir", None)
            if sdir:
                cand = Path(sdir) / "data"
                if cand.is_dir() and cand not in dirs:
                    dirs.append(cand)
        except Exception:
            pass
        return dirs

    def save_character_preferences(self, data: Dict[str, Any]) -> bool:
        try:
            payload = json.dumps(data, ensure_ascii=False, indent=2)
            for folder in self._target_data_dirs():
                if folder.exists():
                    target = folder / "character_equipment.json"
                    target.write_text(payload, encoding="utf-8")
                    fetch_data_repository(folder).invalidate("character_equipment.json")
            self.reload()
            return True
        except Exception as exc:
            logger.error("Failed to save character_equipment.json: %s", exc)
            return False

    def save_equipment_weights(self, weights: Dict[str, float]) -> bool:
        try:
            for folder in self._target_data_dirs():
                repo = fetch_data_repository(folder)
                eq_path = folder / "equipment.json"
                if eq_path.exists():
                    eq_list = repo.get_json("equipment.json", default=[])
                    if isinstance(eq_list, list):
                        for item in eq_list:
                            if isinstance(item, dict):
                                name = item.get("name")
                                if name in weights:
                                    item["weight"] = float(weights[name])
                        eq_path.write_text(
                            json.dumps(eq_list, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                        repo.invalidate("equipment.json")

                wp = folder / "equipment_weights.json"
                try:
                    cur_w = repo.get_json("equipment_weights.json", default={})
                    if not isinstance(cur_w, dict):
                        cur_w = {}
                    for k, v in weights.items():
                        cur_w[k] = float(v)
                    wp.write_text(
                        json.dumps(cur_w, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    repo.invalidate("equipment_weights.json")
                except Exception as exc_w:
                    logger.warning("Failed to sync equipment_weights.json (%s): %s", wp, exc_w)

            self.reload()
            return True
        except Exception as exc:
            logger.error("Failed to save equipment weights: %s", exc)
            return False


__all__ = [
    "EquipmentCatalog",
    "normalize_equip_name",
    "matches_item_set",
    "get_item_kind",
    "is_functional_item",
    "is_clickable_special_item",
    "is_consumable_item",
    "get_consumable_constraints",
    "get_equipment_role_constraints",
    "is_wearable_equipment",
    "is_basic_equipment",
    "is_non_basic_equipment",
]
