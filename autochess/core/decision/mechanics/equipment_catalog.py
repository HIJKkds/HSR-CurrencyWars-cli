# -*- coding: utf-8 -*-
"""core/decision/mechanics/equipment_catalog.py - equipment catalog, synthesis recipes, preference/alias/codex index."""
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
_NORM_RE = re.compile(r"[\u00b7&\u30fb\s]+")
_TOK_RE = re.compile(r"[\s_\-.()\uff08\uff09/\[\]\u3010\u3011]+")
_SUFFIX_RE = re.compile(r"(_v\d+|_\d+|-\d+|\.png|\.jpg)$", re.IGNORECASE)
_EMPTY_MARKERS: Tuple[str, ...] = ("empty", "\u7a7a")
_CLS_TABLES = ("consumable_items", "equipment_role_constraints")
_DICT_ATTRS = ("character_preferences", "norm_char_preferences", "alias_map", "equipment_weights", "norm_eq_weights", "synthesis_recipes", "norm_synth_recipes", "advanced_to_components",
              "norm_adv_to_components", "norm_canon_items", "codex_item_to_roles", "norm_codex_item_to_roles", "codex_role_to_items", "norm_codex_role_to_items", "resolve_equip_cache",
              "resolve_char_cache")
_SET_ATTRS = ("basic_items", "norm_basic_items", "advanced_items", "norm_advanced_items")


def normalize_equip_name(name: Any) -> str:
    return "" if name is None else _NORM_RE.sub("", str(name)).strip().lower()


def _is_empty_label(name: str) -> bool:
    clean = str(name or "").strip().lower()
    return not clean or any(tok in clean for tok in _EMPTY_MARKERS)


def matches_item_set(item_name: str, target_set: AbstractSet[str]) -> bool:
    if not item_name or not target_set: return False
    raw = str(item_name).strip()
    clean = raw.lower()
    if raw in target_set or clean in target_set: return True
    stripped = _SUFFIX_RE.sub("", clean)
    if stripped and stripped in target_set: return True
    tokens = [tok for tok in _TOK_RE.split(stripped) if tok]
    if any(tok in target_set for tok in tokens): return True
    return any(h and h in target_set for h in (t.rstrip("0123456789") for t in tokens if t.isascii()))


def _sorted_roles(names: Any) -> List[str]:
    return sorted([c for c in names if len(c) >= 2], key=len, reverse=True)


def _resolve_alias(name: Any, kind: str) -> Any:
    try:
        from core.season.manager import resolve_alias
        return resolve_alias(name, kind=kind)
    except Exception: return ""


def _cls_cfg() -> Dict[str, Any]:
    try:
        rules = fetch_data_repository().get_season_rules()
        sec = rules.get("item_classification") if isinstance(rules, dict) else None
        return sec if isinstance(sec, dict) else {}
    except Exception: return {}


_get_item_classification_cfg = _cls_cfg


def _cfg_names(cfg: Optional[Dict[str, Any]], key: str) -> FrozenSet[str]:
    raw = (cfg if isinstance(cfg, dict) else _cls_cfg()).get(key)
    if not isinstance(raw, (list, tuple, set)): return frozenset()
    return frozenset(str(x).strip() for x in raw if str(x).strip())


def _wearable_override_items() -> FrozenSet[str]:
    return _cfg_names(None, "wearable_overrides")


def _permanent_functional_tools(cfg: Optional[Dict[str, Any]] = None) -> FrozenSet[str]:
    return frozenset(t for tok in _cfg_names(cfg, "permanent_functional_tools") for t in (tok, tok.lower()))


def _extra_hit(item_name: str, key: str, cfg: Dict[str, Any]) -> bool:
    extra = cfg.get(key)
    if not isinstance(extra, (list, tuple, set)) or not extra: return False
    return matches_item_set(item_name, frozenset(str(x).strip() for x in extra if x))


def _match_classified_table(item_name: str, table: Any) -> Optional[Tuple[str, Dict[str, Any]]]:
    raw = str(item_name or "").strip()
    if not raw or not isinstance(table, dict): return None
    lower = raw.lower()
    stripped = _SUFFIX_RE.sub("", lower)
    norm_raw, norm_stripped = normalize_equip_name(raw), normalize_equip_name(stripped)
    if raw in table and isinstance(table[raw], dict): return raw, table[raw]
    for canon_name, spec in table.items():
        if not isinstance(spec, dict): continue
        ckey = str(canon_name or "").strip()
        if not ckey: continue
        c_low, c_norm = ckey.lower(), normalize_equip_name(ckey)
        if lower == c_low or stripped == c_low or (norm_raw and norm_raw == c_norm) or (norm_stripped and norm_stripped == c_norm): return ckey, spec
        aliases = spec.get("aliases") or ()
        if isinstance(aliases, (list, tuple, set)):
            for al in aliases:
                als = str(al or "").strip()
                if als and (raw == als or lower == als.lower() or stripped == als.lower() or (norm_raw and norm_raw == normalize_equip_name(als))): return ckey, spec
    return None


def _table_spec(item_name: str, key: str) -> Optional[Dict[str, Any]]:
    if not item_name or _is_empty_label(item_name): return None
    matched = _match_classified_table(item_name, _cls_cfg().get(key))
    if matched is None: return None
    return {**matched[1], "canonical_name": matched[0]}


def is_functional_item(item_name: str) -> bool:
    cfg = _cls_cfg()
    return (matches_item_set(item_name, _permanent_functional_tools(cfg))
            or matches_item_set(item_name, GLOBAL_SETTINGS.equipment.ignored_tool_items)
            or _extra_hit(item_name, "extra_tool_items", cfg))


def is_clickable_special_item(item_name: str) -> bool:
    return (matches_item_set(item_name, GLOBAL_SETTINGS.equipment.clickable_special_items)
            or _extra_hit(item_name, "extra_clickable_boxes", _cls_cfg()))


def get_consumable_constraints(item_name: str) -> Optional[Dict[str, Any]]:
    return _table_spec(item_name, "consumable_items")


def get_equipment_role_constraints(item_name: str) -> Optional[Dict[str, Any]]:
    spec = _table_spec(item_name, "equipment_role_constraints")
    if spec is not None: return spec
    if not item_name or _is_empty_label(item_name): return None
    cat_table = _cls_cfg().get("equipment_category_role_constraints")
    if not isinstance(cat_table, dict) or not cat_table: return None
    clean = str(item_name).strip()
    mgr = _season_probe(clean)
    eq = mgr.get_equipment(clean) if mgr is not None else None
    cat = str(getattr(eq, "category", "") or "").strip() if eq is not None else ""
    if cat and isinstance(cat_table.get(cat), dict):
        return {**cat_table[cat], "canonical_name": str(getattr(eq, "name", "") or clean), "category": cat}
    return None


def is_consumable_item(item_name: str) -> bool:
    if not item_name or _is_empty_label(item_name): return False
    if is_functional_item(item_name) or is_clickable_special_item(item_name): return False
    if matches_item_set(item_name, _wearable_override_items()): return False
    if matches_item_set(item_name, getattr(GLOBAL_SETTINGS.equipment, "consumable_items", frozenset())): return True
    return _table_spec(item_name, "consumable_items") is not None


def get_item_kind(item_name: str) -> str:
    if not item_name or _is_empty_label(item_name): return "unknown"
    if is_functional_item(item_name): return "tool"
    if is_clickable_special_item(item_name): return "clickable_box"
    return "consumable" if is_consumable_item(item_name) else "equipment"


def _wearable_candidate(item_name: str) -> bool:
    if not item_name or _is_empty_label(item_name): return False
    return not (is_functional_item(item_name) or is_clickable_special_item(item_name) or is_consumable_item(item_name))


def is_wearable_equipment(item_name: str) -> bool:
    if not item_name or _is_empty_label(item_name): return False
    return True if matches_item_set(item_name, _wearable_override_items()) else _wearable_candidate(item_name)


def _season_probe(clean: str) -> Any:
    try:
        from core.season.manager import get_season_manager
        mgr = get_season_manager()
        return mgr if (mgr and mgr.get_equipment(clean)) else None
    except Exception: return None


def is_basic_equipment(item_name: str) -> bool:
    if not _wearable_candidate(item_name): return False
    clean = item_name.strip()
    mgr = _season_probe(clean)
    if mgr is not None: return bool(mgr.is_basic_equipment(clean))
    basic_set = GLOBAL_SETTINGS.equipment.basic_equipment_names
    return clean in basic_set or clean.lower() in basic_set


def is_non_basic_equipment(item_name: str) -> bool:
    if not _wearable_candidate(item_name): return False
    clean = item_name.strip()
    mgr = _season_probe(clean)
    return bool(mgr.is_advanced_equipment(clean) or mgr.is_emblem(clean)) if mgr is not None else not is_basic_equipment(clean)


class EquipmentCatalog:
    def __init__(self, data_path: Optional[str] = None) -> None:
        self._lock = threading.RLock()
        self.data_path = data_path
        self._explicit_eq_file: Optional[Path] = None
        self._data_dir: Optional[Path] = None
        if data_path:
            p = Path(data_path)
            self._explicit_eq_file = p if p.suffix.lower() == ".json" else None
            self._data_dir = p.parent if self._explicit_eq_file is not None else p
        for attr in _DICT_ATTRS: setattr(self, attr, {})
        for attr in _SET_ATTRS: setattr(self, attr, set())
        self.sorted_char_names: List[str] = []
        self.reload()

    def _get_repo(self) -> Any:
        return fetch_data_repository(self._data_dir)

    def _get_fallback_season_repo(self) -> Optional[Any]:
        try:
            from core.season.manager import get_season_manager
            sdir = getattr(get_season_manager(), "season_dir", None)
            cand = Path(sdir) / "data" if sdir else None
            return fetch_data_repository(cand) if (cand is not None and cand.is_dir()) else None
        except Exception: return None

    def _read_repo_json(self, rel_path: str, default: Any = None) -> Any:
        data = self._get_repo().get_json(rel_path, default=None)
        if data is not None: return data
        fb = self._get_fallback_season_repo()
        fb_data = fb.get_json(rel_path, default=None) if fb is not None else None
        return fb_data if fb_data is not None else default

    def reload(self) -> None:
        with self._lock:
            for attr in _DICT_ATTRS + _SET_ATTRS: getattr(self, attr).clear()
            self._load_preferences()
            self._load_synthesis_tree()
            self._load_weights()
            self._load_aliases()
            self._load_classification_tables()
            self.sorted_char_names = _sorted_roles(self.character_preferences)
            for name in (*self.basic_items, *self.advanced_items): self.norm_canon_items.setdefault(normalize_equip_name(name), name)
            self._load_codex()

    def _load_preferences(self) -> None:
        data = self._read_repo_json("character_equipment.json", default=None)
        for char_name, val in (data.items() if isinstance(data, dict) else ()):
            opts = val.get("optimal_advanced_equipments", []) if isinstance(val, dict) else (val if isinstance(val, list) else [])
            if isinstance(opts, list):
                clean = [str(x).strip() for x in opts if x]
                self.character_preferences[char_name] = clean
                self.norm_char_preferences[normalize_equip_name(char_name)] = clean

    def _load_synthesis_tree(self) -> None:
        tree = self._read_repo_json("equipment_synthesis_tree.json", default=None)
        tree = tree if isinstance(tree, dict) else {}
        for b in (tree.get("base_items") or {}):
            self.basic_items.add(b)
            nb = normalize_equip_name(b)
            self.norm_basic_items.add(nb)
            if nb: self.norm_canon_items[nb] = b
        for adv_name, adv_info in (tree.get("advanced_items") or {}).items():
            self.advanced_items.add(adv_name)
            na = normalize_equip_name(adv_name)
            self.norm_advanced_items.add(na)
            if na: self.norm_canon_items[na] = adv_name
            comps = adv_info.get("components", []) if isinstance(adv_info, dict) else []
            if len(comps) == 2:
                c1, c2 = comps[0], comps[1]
                nc1, nc2 = normalize_equip_name(c1), normalize_equip_name(c2)
                self.synthesis_recipes[(c1, c2) if c1 <= c2 else (c2, c1)] = adv_name
                self.norm_synth_recipes[(nc1, nc2) if nc1 <= nc2 else (nc2, nc1)] = adv_name
                self.advanced_to_components[adv_name] = (c1, c2)
                if na: self.norm_adv_to_components[na] = (c1, c2)
        if not self.basic_items:
            for b in GLOBAL_SETTINGS.equipment.basic_equipment_names:
                self.basic_items.add(b)
                self.norm_basic_items.add(normalize_equip_name(b))

    def _index_weights(self, pairs: Any) -> None:
        for name, w in pairs:
            if name and w is not None:
                try:
                    fw = float(w)
                except (ValueError, TypeError): continue
                self.equipment_weights[name] = fw
                self.norm_eq_weights[normalize_equip_name(name)] = fw

    def _load_weights(self) -> None:
        eq_rel = self._explicit_eq_file.name if (self._explicit_eq_file and self._explicit_eq_file.exists()) else "equipment.json"
        eq_data = self._read_repo_json(eq_rel, default=None)
        self._index_weights([(i.get("name"), i.get("weight")) for i in eq_data if isinstance(i, dict)] if isinstance(eq_data, list) else ())
        w_data = self._get_repo().get_weights("equipment") or self._read_repo_json("equipment_weights.json", default=None)
        self._index_weights(w_data.items() if isinstance(w_data, dict) else ())

    def _load_aliases(self) -> None:
        try:
            from core.season.manager import get_season_manager
            mgr = get_season_manager()
            if mgr is not None:
                for k, v in getattr(mgr, "_alias_to_char_name", {}).items():
                    if k and v: self.alias_map[str(k).strip()] = str(v).strip()
                for k, v in getattr(mgr, "_alias_to_equip_name", {}).items():
                    if k and v: self.alias_map.setdefault(str(k).strip(), str(v).strip())
        except Exception: pass
        a_data = self._read_repo_json("character_alias.json", default=None)
        if isinstance(a_data, dict):
            for k, v in a_data.items():
                if k and v: self.alias_map.setdefault(str(k).strip(), str(v).strip())

    def _load_classification_tables(self) -> None:
        cls_cfg = _cls_cfg()
        for tbl_key in _CLS_TABLES:
            tbl = cls_cfg.get(tbl_key)
            if not isinstance(tbl, dict): continue
            for canon_n, spec in tbl.items():
                cn = str(canon_n or "").strip()
                if not cn: continue
                self.norm_canon_items.setdefault(normalize_equip_name(cn), cn)
                for al in ((spec.get("aliases") or ()) if isinstance(spec, dict) else ()):
                    als = str(al or "").strip()
                    if als:
                        self.alias_map.setdefault(als, cn)
                        self.alias_map.setdefault(als.lower(), cn)

    def _load_codex(self) -> None:
        data = self._read_repo_json("equipment_codex_official.json", default=None)
        if not isinstance(data, dict): return
        items = data.get("items")
        if isinstance(items, dict):
            for eq_name, rec in items.items():
                clean = str(eq_name or "").strip()
                if not clean or not isinstance(rec, dict): continue
                self.norm_canon_items.setdefault(normalize_equip_name(clean), clean)
                roles = [str(r).strip() for r in (rec.get("recommended_characters") or []) if r and str(r).strip()]
                if not roles: continue
                self.codex_item_to_roles[clean] = roles
                self.norm_codex_item_to_roles[normalize_equip_name(clean)] = roles
                try:
                    from core.season._manager.loaders import normalize_equipment_variant_name
                    base_eq = normalize_equipment_variant_name(clean)
                    if base_eq and base_eq != clean:
                        self.codex_item_to_roles.setdefault(base_eq, roles)
                        self.norm_codex_item_to_roles.setdefault(normalize_equip_name(base_eq), roles)
                except Exception: pass
        by_char = data.get("by_character")
        if isinstance(by_char, dict):
            for role_name, eq_list in by_char.items():
                clean_role = str(role_name or "").strip()
                if not clean_role or not isinstance(eq_list, list): continue
                clean_eqs = [str(x).strip() for x in eq_list if x and str(x).strip()]
                if clean_eqs:
                    self.codex_role_to_items[clean_role] = clean_eqs
                    self.norm_codex_role_to_items[normalize_equip_name(clean_role)] = clean_eqs

    def apply_character_equipment_overrides(self, overrides: Dict[str, List[str]], merge: bool = True) -> None:
        with self._lock:
            self.resolve_char_cache.clear()
            if not merge:
                self.character_preferences.clear()
                self.norm_char_preferences.clear()
            for char_name, items in (overrides or {}).items():
                char_key = str(char_name).strip()
                if not char_key: continue
                clean = [str(x).strip() for x in (items or []) if x and str(x).strip()]
                norm_char = normalize_equip_name(char_key)
                if merge:
                    for existing in [k for k in self.character_preferences if k != char_key and normalize_equip_name(k) == norm_char]: del self.character_preferences[existing]
                self.character_preferences[char_key] = clean
                self.norm_char_preferences[norm_char] = clean
            self.sorted_char_names = _sorted_roles(self.character_preferences)

    def _probe(self, cands: Any, exact: Dict, norm: Dict) -> Any:
        with self._lock:
            for cand in cands:
                if not cand: continue
                if cand in exact: return exact[cand]
                key = normalize_equip_name(cand)
                if key in norm: return norm[key]
        return None

    def resolve_equipment_name(self, item_name: str = "", *, raw_label_or_text: Optional[str] = None) -> str:
        raw = raw_label_or_text if raw_label_or_text is not None else item_name
        if not raw: return ""
        clean = str(raw).strip()
        if not clean or clean.lower() == "empty": return ""
        with self._lock:
            if clean in self.resolve_equip_cache: return self.resolve_equip_cache[clean]
            res = self.alias_map.get(clean)
            if res is None: res = self.alias_map.get(clean.lower()) or self.alias_map.get(re.sub(r"_v\d+$", "", clean.lower()))
            if res is None:
                mgr_res = _resolve_alias(clean, "equipment")
                if mgr_res and mgr_res != clean: res = mgr_res
            if res is None: res = clean if (clean in self.basic_items or clean in self.advanced_items) else self.norm_canon_items.get(normalize_equip_name(clean), clean)
            res = _resolve_alias(res, "equipment") or res
            if len(self.resolve_equip_cache) >= 4096: self.resolve_equip_cache.clear()
            self.resolve_equip_cache[clean] = res
            return res

    def match_known_equipment(self, text: str = "") -> str:
        """Return canonical equipment name ONLY when text matches a known season equipment; empty string otherwise."""
        clean = str(text or "").strip()
        if len(clean) < 2 or clean.lower() == "empty":
            return ""
        cand = self.resolve_equipment_name(clean)
        if not cand:
            return ""
        norm_cand = normalize_equip_name(cand)
        with self._lock:
            if (
                cand in self.basic_items
                or cand in self.advanced_items
                or cand in self.equipment_weights
                or cand in self.codex_item_to_roles
                or norm_cand in self.norm_canon_items
                or norm_cand in self.norm_basic_items
                or norm_cand in self.norm_advanced_items
                or norm_cand in self.norm_eq_weights
            ):
                return cand
        try:
            from core.season.manager import get_season_manager
            mgr = get_season_manager()
            if mgr is not None and (mgr.get_equipment(cand) is not None or mgr.get_equipment(clean) is not None):
                return cand
        except Exception:
            pass
        return ""

    def _norm_role_match(self, value: Any) -> str:
        norm = normalize_equip_name(value)
        return next((c for c in self.character_preferences if normalize_equip_name(c) == norm), "")

    def resolve_character_name(self, role_name: str = "", policy: Optional[Any] = None, *,
                               raw_label_or_text: Optional[str] = None, default_policy: Optional[Any] = None) -> str:
        raw = raw_label_or_text if raw_label_or_text is not None else role_name
        if not raw: return ""
        with self._lock:
            if raw in self.character_preferences: return raw
            use_cache = policy is None or policy is default_policy
            if use_cache and raw in self.resolve_char_cache: return self.resolve_char_cache[raw]
            result = self._norm_role_match(raw)
            if not result:
                pe = policy or default_policy
                res = pe.resolve_role_name(raw) if (pe is not None and hasattr(pe, "resolve_role_name")) else _resolve_alias(raw, "character")
                if res: result = res if res in self.character_preferences else self._norm_role_match(res)
            candidates = self.sorted_char_names or _sorted_roles(self.character_preferences)
            if not result: result = next((c for c in candidates if c in raw), "")
            if not result: result = next((c for c in candidates if raw in c), "")
            if not result: result = raw
            if use_cache:
                if len(self.resolve_char_cache) >= 4096: self.resolve_char_cache.clear()
                self.resolve_char_cache[raw] = result
            return result

    def get_character_optimal_equipments(self, role_name: str, policy: Optional[Any] = None) -> List[str]:
        resolved = self.resolve_character_name(role_name, default_policy=policy)
        with self._lock:
            if resolved in self.character_preferences: return list(self.character_preferences[resolved])
            return list(self.norm_char_preferences.get(normalize_equip_name(role_name), ()))

    def get_official_recommended_roles(self, item_name: str) -> List[str]:
        if not item_name or item_name == "empty": return []
        clean = str(item_name).strip()
        hit = self._probe((clean, self.resolve_equipment_name(clean) or clean, _variant_name(clean)),
                          self.codex_item_to_roles, self.norm_codex_item_to_roles)
        return list(hit) if hit else []

    def get_official_recommended_items(self, role_name: str, policy: Optional[Any] = None) -> List[str]:
        if not role_name: return []
        hit = self._probe((self.resolve_character_name(role_name, default_policy=policy), str(role_name).strip()),
                          self.codex_role_to_items, self.norm_codex_role_to_items)
        return list(hit) if hit else []

    def is_official_recommended_for(self, item_name: str, role_name: str, policy: Optional[Any] = None) -> bool:
        roles = self.get_official_recommended_roles(item_name)
        if not roles: return False
        resolved = self.resolve_character_name(role_name, default_policy=policy)
        target_norms = {normalize_equip_name(role_name), normalize_equip_name(resolved)}
        return any(normalize_equip_name(r) in target_norms for r in roles)

    def get_equipment_weight(self, item_name: str) -> float:
        if not item_name: return 1.0
        resolved = self.resolve_equipment_name(item_name) or item_name
        for cand in (resolved, item_name):
            hit = self._probe((cand,), self.equipment_weights, self.norm_eq_weights)
            if hit is not None: return hit
        try:
            from core.season.manager import get_season_manager
            mgr = get_season_manager()
            if mgr:
                eq = mgr.get_equipment(resolved) or mgr.get_equipment(item_name)
                if eq and eq.weight is not None: return float(eq.weight)
        except Exception: pass
        return 1.0

    def _indexed(self, item_name: str, exact: Set[str], norm: Set[str]) -> bool:
        with self._lock: return item_name in exact or normalize_equip_name(item_name) in norm

    def is_basic_item(self, item_name: str) -> bool:
        if not item_name or item_name == "empty": return False
        clean = item_name.strip()
        return self._indexed(clean, self.basic_items, self.norm_basic_items) or is_basic_equipment(clean)

    def is_advanced_equipment(self, item_name: str) -> bool:
        if not item_name or item_name == "empty": return False
        clean = item_name.strip()
        return self._indexed(clean, self.advanced_items, self.norm_advanced_items) or is_non_basic_equipment(clean)

    def get_advanced_item_components(self, adv_name: str) -> Optional[Tuple[str, str]]:
        if not adv_name: return None
        with self._lock:
            direct = self.advanced_to_components.get(adv_name)
            return direct if direct is not None else self.norm_adv_to_components.get(normalize_equip_name(adv_name))

    def synthesize_items(self, comp1: str, comp2: str) -> Optional[str]:
        if not comp1 or not comp2: return None
        s1, s2 = comp1.strip(), comp2.strip()
        with self._lock:
            direct = self.synthesis_recipes.get((s1, s2) if s1 <= s2 else (s2, s1))
            if direct is not None: return direct
            n1, n2 = normalize_equip_name(s1), normalize_equip_name(s2)
            return self.norm_synth_recipes.get((n1, n2) if n1 <= n2 else (n2, n1))

    def get_recipe_map(self) -> Dict[str, Tuple[str, str]]:
        with self._lock: return dict(self.advanced_to_components)

    def load_recipe_map(self) -> Dict[str, Tuple[str, str]]:
        tree = self._read_repo_json("equipment_synthesis_tree.json", default=None)
        recipes: Dict[str, Tuple[str, str]] = {}
        for adv_name, adv_info in ((tree.get("advanced_items") or {}) if isinstance(tree, dict) else {}).items():
            comps = adv_info.get("components", []) if isinstance(adv_info, dict) else []
            if isinstance(comps, list) and len(comps) == 2: recipes[str(adv_name)] = (str(comps[0]), str(comps[1]))
        return recipes

    def calculate_item_score(self, item_name: str) -> float:
        if not item_name or item_name == "empty" or is_functional_item(item_name): return 0.0
        return self.get_equipment_weight(item_name) * GLOBAL_SETTINGS.equipment.default_item_score

    def _target_data_dirs(self) -> List[Path]:
        dirs = [self._data_dir or get_data_dir()]
        try:
            from core.season.manager import get_season_manager
            sdir = getattr(get_season_manager(), "season_dir", None)
            if sdir:
                cand = Path(sdir) / "data"
                if cand.is_dir() and cand not in dirs: dirs.append(cand)
        except Exception: pass
        return dirs

    def save_character_preferences(self, data: Dict[str, Any]) -> bool:
        try:
            payload = json.dumps(data, ensure_ascii=False, indent=2)
            for folder in self._target_data_dirs():
                if folder.exists():
                    (folder / "character_equipment.json").write_text(payload, encoding="utf-8")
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
                            if isinstance(item, dict) and item.get("name") in weights: item["weight"] = float(weights[item.get("name")])
                        eq_path.write_text(json.dumps(eq_list, ensure_ascii=False, indent=2), encoding="utf-8")
                        repo.invalidate("equipment.json")
                try:
                    cur = repo.get_json("equipment_weights.json", default={})
                    cur = cur if isinstance(cur, dict) else {}
                    cur.update({k: float(v) for k, v in weights.items()})
                    (folder / "equipment_weights.json").write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
                    repo.invalidate("equipment_weights.json")
                except Exception as exc_w: logger.warning("Failed to sync equipment_weights.json: %s", exc_w)
            self.reload()
            return True
        except Exception as exc:
            logger.error("Failed to save equipment weights: %s", exc)
            return False


def _variant_name(clean: str) -> Any:
    try:
        from core.season._manager.loaders import normalize_equipment_variant_name
        return normalize_equipment_variant_name(clean)
    except Exception: return clean


__all__ = ["EquipmentCatalog", "normalize_equip_name", "matches_item_set", "get_item_kind", "is_functional_item", "is_clickable_special_item", "is_consumable_item", "get_consumable_constraints",
          "get_equipment_role_constraints", "is_wearable_equipment", "is_basic_equipment", "is_non_basic_equipment"]
