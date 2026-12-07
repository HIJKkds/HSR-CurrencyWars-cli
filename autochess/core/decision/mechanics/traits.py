# -*- coding: utf-8 -*-
"""
core/decision/mechanics/traits.py - Generic unit trait, star level, and population mechanics.

Zero hardcoded role, equipment, bond, or mode names: all season-specific special
traits (special entities, twin population groups, excluded/default role lists,
hero root mappings, and equivalence groups) are driven from `season_rules.yaml`
via `DataRepository`.
"""
from __future__ import annotations

import enum
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from core.decision.mechanics._repo import fetch_data_repository


class StarLevel(enum.IntEnum):
    """Generic star tier enumeration for board units."""

    STAR_1 = 1
    STAR_2 = 2
    STAR_3 = 3
    STAR_4 = 4
    NON_STAR = 0  # Special entities / summons without standard star upgrades


@dataclass(frozen=True)
class UnitTraitSpec:
    """Configuration-driven metadata specification for a special unit trait."""

    role_name: str
    canonical_id: str = ""
    aliases: Tuple[str, ...] = ()
    keywords: Tuple[str, ...] = ()
    is_special_entity: bool = False
    protected_from_sell: bool = False
    unmovable: bool = False
    equipment_locked: bool = False
    bypass_star_roi: bool = False
    non_star: bool = False
    wildcard_synergy: str = ""
    wildcard_bonus: int = 0
    exclusive_items: FrozenSet[str] = field(default_factory=frozenset)
    tier_thresholds: Tuple[Tuple[int, int], ...] = ()
    default_tier: int = 1
    extra: Dict[str, Any] = field(default_factory=dict)

    def matches_name(self, candidate: str) -> bool:
        clean = str(candidate or "").strip()
        if not clean:
            return False
        low = clean.lower()
        if clean == self.role_name or low == self.role_name.lower():
            return True
        if self.canonical_id and low == self.canonical_id.lower():
            return True
        for alias in self.aliases:
            if clean == alias or low == alias.lower():
                return True
        for kw in self.keywords:
            if kw and kw in clean:
                return True
        return False

    def calculate_tier(self, team_total_stars: int) -> int:
        stars = int(team_total_stars or 0)
        for min_stars, tier_val in sorted(self.tier_thresholds, key=lambda x: x[0], reverse=True):
            if stars >= min_stars:
                return tier_val
        return self.default_tier


def _clean_str_tuple(raw: Any) -> Tuple[str, ...]:
    if isinstance(raw, str):
        s = raw.strip()
        return (s,) if s else ()
    if isinstance(raw, (list, tuple, set, frozenset)):
        return tuple(str(x).strip() for x in raw if str(x).strip())
    return ()


def _parse_tier_thresholds(raw: Any) -> Tuple[Tuple[int, int], ...]:
    pairs: List[Tuple[int, int]] = []
    if isinstance(raw, dict):
        for k, v in raw.items():
            try:
                pairs.append((int(k), int(v)))
            except (TypeError, ValueError):
                continue
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                try:
                    pairs.append((int(item[0]), int(item[1])))
                except (TypeError, ValueError):
                    continue
            elif isinstance(item, dict):
                try:
                    min_s = int(item.get("min_stars", item.get("stars", 0)))
                    t_val = int(item.get("tier", 1))
                    pairs.append((min_s, t_val))
                except (TypeError, ValueError):
                    continue
    pairs.sort(key=lambda x: x[0], reverse=True)
    return tuple(pairs)


class TraitRegistry:
    """Configuration-driven registry built from `season_rules.yaml` via DataRepository."""

    def __init__(self, season_rules: Optional[Dict[str, Any]] = None) -> None:
        self._lock = threading.RLock()
        self._role_traits: Dict[str, UnitTraitSpec] = {}
        self._ordered_specs: Tuple[UnitTraitSpec, ...] = ()
        self._twin_unit_groups: Tuple[Tuple[str, ...], ...] = ()
        self._twin_alias_to_group: Dict[str, int] = {}
        self._ranger_excluded_roles: FrozenSet[str] = frozenset()
        self._dreamweave_default_roles: Tuple[str, ...] = ()
        self._hero_root_mapping: Dict[str, str] = {}
        self._same_hero_equiv_groups: Tuple[FrozenSet[str], ...] = ()
        self._source_rules_id: Optional[int] = None
        self.reload(season_rules)

    def _ensure_fresh(self) -> None:
        if self._source_rules_id is None:
            return
        try:
            rules = fetch_data_repository().get_season_rules()
            if isinstance(rules, dict) and id(rules) != self._source_rules_id:
                self.reload(None)
        except Exception:
            pass

    def reload(self, season_rules: Optional[Dict[str, Any]] = None) -> None:
        if season_rules is None:
            try:
                rules = fetch_data_repository().get_season_rules()
            except Exception:
                rules = {}
            self._source_rules_id = id(rules) if isinstance(rules, dict) else None
        else:
            rules = season_rules if isinstance(season_rules, dict) else {}
            self._source_rules_id = None

        specs: List[UnitTraitSpec] = []
        raw_traits = rules.get("role_traits")
        if isinstance(raw_traits, dict):
            for role_key, cfg in raw_traits.items():
                if not isinstance(cfg, dict):
                    continue
                r_name = str(cfg.get("role_name") or role_key or "").strip()
                if not r_name:
                    continue
                specs.append(self._build_spec(r_name, cfg))
        elif isinstance(raw_traits, list):
            for cfg in raw_traits:
                if not isinstance(cfg, dict):
                    continue
                r_name = str(cfg.get("role_name") or cfg.get("name") or "").strip()
                if not r_name:
                    continue
                specs.append(self._build_spec(r_name, cfg))

        twin_groups: List[Tuple[str, ...]] = []
        twin_map: Dict[str, int] = {}
        for idx, raw_grp in enumerate(rules.get("twin_unit_groups") or ()):
            members = _clean_str_tuple(raw_grp)
            if not members:
                continue
            grp_idx = len(twin_groups)
            twin_groups.append(members)
            for member in members:
                twin_map[member] = grp_idx
                compact = "".join(ch for ch in member if ch.isalnum() or ord(ch) > 127)
                if compact:
                    twin_map[compact] = grp_idx

        ranger_excl = frozenset(_clean_str_tuple(rules.get("ranger_excluded_roles")))
        dream_defaults = _clean_str_tuple(rules.get("dreamweave_default_roles"))

        root_map: Dict[str, str] = {}
        raw_root = rules.get("hero_root_mapping")
        if isinstance(raw_root, dict):
            for k, v in raw_root.items():
                ks = str(k or "").strip()
                vs = str(v or "").strip()
                if ks and vs:
                    root_map[ks] = vs

        equiv_groups: List[FrozenSet[str]] = []
        for raw_grp in rules.get("same_hero_equiv_groups") or ():
            items = {str(x).strip().lower() for x in (raw_grp or ()) if str(x).strip()}
            raw_items = {str(x).strip() for x in (raw_grp or ()) if str(x).strip()}
            combined = frozenset(items | raw_items)
            if combined:
                equiv_groups.append(combined)

        with self._lock:
            self._ordered_specs = tuple(specs)
            self._role_traits = {sp.role_name: sp for sp in specs}
            self._twin_unit_groups = tuple(twin_groups)
            self._twin_alias_to_group = twin_map
            self._ranger_excluded_roles = ranger_excl
            self._dreamweave_default_roles = dream_defaults
            self._hero_root_mapping = root_map
            self._same_hero_equiv_groups = tuple(equiv_groups)

    @staticmethod
    def _build_spec(role_name: str, cfg: Dict[str, Any]) -> UnitTraitSpec:
        known_keys = {
            "role_name",
            "name",
            "canonical_id",
            "aliases",
            "keywords",
            "is_special_entity",
            "protected_from_sell",
            "unmovable",
            "equipment_locked",
            "bypass_star_roi",
            "non_star",
            "wildcard_synergy",
            "wildcard_bonus",
            "exclusive_items",
            "tier_thresholds",
            "default_tier",
        }
        is_special = bool(cfg.get("is_special_entity", False))
        protected_sell = bool(cfg.get("protected_from_sell", is_special))
        default_locked = bool(is_special and protected_sell)
        thresholds = _parse_tier_thresholds(cfg.get("tier_thresholds"))
        try:
            default_tier = int(cfg.get("default_tier", 4 if thresholds else 1))
        except (TypeError, ValueError):
            default_tier = 4 if thresholds else 1
        try:
            wildcard_bonus = int(cfg.get("wildcard_bonus", 1 if cfg.get("wildcard_synergy") else 0))
        except (TypeError, ValueError):
            wildcard_bonus = 0
        extra = {k: v for k, v in cfg.items() if k not in known_keys}
        return UnitTraitSpec(
            role_name=role_name,
            canonical_id=str(cfg.get("canonical_id") or "").strip(),
            aliases=_clean_str_tuple(cfg.get("aliases")),
            keywords=_clean_str_tuple(cfg.get("keywords")),
            is_special_entity=is_special,
            protected_from_sell=protected_sell,
            unmovable=bool(cfg.get("unmovable", default_locked)),
            equipment_locked=bool(cfg.get("equipment_locked", default_locked)),
            bypass_star_roi=bool(cfg.get("bypass_star_roi", is_special)),
            non_star=bool(cfg.get("non_star", is_special)),
            wildcard_synergy=str(cfg.get("wildcard_synergy") or "").strip(),
            wildcard_bonus=max(0, wildcard_bonus),
            exclusive_items=frozenset(_clean_str_tuple(cfg.get("exclusive_items"))),
            tier_thresholds=thresholds,
            default_tier=default_tier,
            extra=extra,
        )

    def get_trait(self, role_name: str) -> Optional[UnitTraitSpec]:
        self._ensure_fresh()
        clean = str(role_name or "").strip()
        if not clean:
            return None
        with self._lock:
            direct = self._role_traits.get(clean)
            if direct is not None:
                return direct
            for spec in self._ordered_specs:
                if spec.matches_name(clean):
                    return spec
            return None

    def get_default_special_entity(self) -> Optional[UnitTraitSpec]:
        self._ensure_fresh()
        with self._lock:
            for spec in self._ordered_specs:
                if spec.is_special_entity:
                    return spec
            return None

    def is_special_entity(self, role_name: str, *, flag: bool = False) -> bool:
        if flag:
            return True
        spec = self.get_trait(role_name)
        return bool(spec and spec.is_special_entity)

    def is_protected_from_sell(self, role_name: str, *, is_special: bool = False) -> bool:
        spec = self.get_trait(role_name)
        if spec is not None:
            return bool(spec.protected_from_sell)
        return bool(is_special)

    def is_unmovable(self, role_name: str, *, is_special: bool = False) -> bool:
        spec = self.get_trait(role_name)
        if spec is not None:
            return bool(spec.unmovable or (spec.is_special_entity and spec.protected_from_sell))
        return bool(is_special)

    def is_equipment_locked(self, role_name: str, *, is_special: bool = False) -> bool:
        spec = self.get_trait(role_name)
        if spec is not None:
            return bool(spec.equipment_locked or (spec.is_special_entity and spec.protected_from_sell))
        return bool(is_special)

    def calculate_special_tier(self, team_total_stars: int, role_name: str = "") -> int:
        spec = self.get_trait(role_name) if role_name else self.get_default_special_entity()
        if spec is not None and spec.tier_thresholds:
            return spec.calculate_tier(team_total_stars)
        stars = int(team_total_stars or 0)
        if stars >= 18:
            return 7
        if stars >= 12:
            return 5
        return spec.default_tier if spec is not None and spec.default_tier > 1 else 4

    def get_wildcard_bonuses_for_role(self, role_name: str) -> Dict[str, int]:
        spec = self.get_trait(role_name)
        if spec is not None and spec.wildcard_synergy and spec.wildcard_bonus > 0:
            return {spec.wildcard_synergy: spec.wildcard_bonus}
        return {}

    def get_twin_unit_groups(self) -> Tuple[Tuple[str, ...], ...]:
        self._ensure_fresh()
        with self._lock:
            return self._twin_unit_groups

    def get_twin_group_id(self, role_name: str) -> Optional[int]:
        self._ensure_fresh()
        clean = str(role_name or "").strip()
        if not clean:
            return None
        with self._lock:
            gid = self._twin_alias_to_group.get(clean)
            if gid is not None:
                return gid
            compact = "".join(ch for ch in clean if ch.isalnum() or ord(ch) > 127)
            return self._twin_alias_to_group.get(compact)

    def count_effective_population(
        self,
        field_slots: Sequence[Any],
        unit_pop_costs: Optional[Dict[str, int]] = None,
    ) -> int:
        """Count effective occupied board population, deduplicating twin unit groups
        and honoring rule-driven per-unit population costs (e.g. 2-pop halos)."""
        seen_twin_groups: Set[int] = set()
        pop = 0
        for slot in field_slots:
            if isinstance(slot, dict):
                is_occ = bool(slot.get("is_occupied", False))
                rname = str(slot.get("role_name") or "").strip()
            else:
                is_occ = bool(getattr(slot, "is_occupied", False))
                rname = str(getattr(slot, "role_name", "") or "").strip()
            if not is_occ or not rname:
                continue
            grp = self.get_twin_group_id(rname)
            if grp is not None:
                if grp in seen_twin_groups:
                    continue
                seen_twin_groups.add(grp)
            unit_cost = 1
            if unit_pop_costs:
                raw_cost = unit_pop_costs.get(rname)
                if raw_cost is not None:
                    try:
                        unit_cost = max(1, int(raw_cost))
                    except (TypeError, ValueError):
                        unit_cost = 1
            pop += unit_cost
        return pop

    def get_ranger_excluded_roles(self) -> FrozenSet[str]:
        self._ensure_fresh()
        with self._lock:
            return self._ranger_excluded_roles

    def get_dreamweave_default_roles(self) -> Tuple[str, ...]:
        self._ensure_fresh()
        with self._lock:
            return self._dreamweave_default_roles

    def get_hero_root_mapping(self) -> Dict[str, str]:
        self._ensure_fresh()
        with self._lock:
            return dict(self._hero_root_mapping)

    def get_same_hero_equiv_groups(self) -> Tuple[FrozenSet[str], ...]:
        self._ensure_fresh()
        with self._lock:
            return self._same_hero_equiv_groups


_REGISTRY_LOCK = threading.Lock()
_DEFAULT_TRAIT_REGISTRY: Optional[TraitRegistry] = None


def get_trait_registry() -> TraitRegistry:
    """Return the process-wide thread-safe TraitRegistry singleton."""
    global _DEFAULT_TRAIT_REGISTRY
    reg = _DEFAULT_TRAIT_REGISTRY
    if reg is not None:
        return reg
    with _REGISTRY_LOCK:
        if _DEFAULT_TRAIT_REGISTRY is None:
            _DEFAULT_TRAIT_REGISTRY = TraitRegistry()
        return _DEFAULT_TRAIT_REGISTRY


class _SpecialEntityTraitMeta(type):
    """Dynamic property provider reading special-entity metadata from TraitRegistry."""

    @property
    def ROLE_NAME(cls) -> str:
        spec = get_trait_registry().get_default_special_entity()
        return spec.role_name if spec is not None else ""

    @property
    def AHA(cls) -> str:
        return cls.ROLE_NAME

    @property
    def CANONICAL_ID(cls) -> str:
        spec = get_trait_registry().get_default_special_entity()
        return spec.canonical_id if spec is not None else ""

    @property
    def EXCLUSIVE_ITEMS(cls) -> FrozenSet[str]:
        spec = get_trait_registry().get_default_special_entity()
        return spec.exclusive_items if spec is not None else frozenset()


class SpecialEntityTrait(metaclass=_SpecialEntityTraitMeta):
    """Configuration-backed metadata contract and tier calculator for special entities."""

    IS_SPECIAL: bool = True
    PROTECTED_FROM_SELL: bool = True
    BYPASS_STAR_ROI: bool = True

    @classmethod
    def is_special(cls, role_name: str, *, flag: bool = False) -> bool:
        return get_trait_registry().is_special_entity(role_name, flag=flag)

    @classmethod
    def calculate_tier(cls, team_total_stars: int, role_name: str = "") -> int:
        return get_trait_registry().calculate_special_tier(team_total_stars, role_name=role_name)

    @classmethod
    def calculate_aha_tier(cls, team_total_stars: int) -> int:
        return cls.calculate_tier(team_total_stars)


__all__ = [
    "StarLevel",
    "UnitTraitSpec",
    "TraitRegistry",
    "SpecialEntityTrait",
    "get_trait_registry",
]
