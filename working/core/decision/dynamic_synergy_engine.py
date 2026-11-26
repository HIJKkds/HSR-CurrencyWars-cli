# -*- coding: utf-8 -*-
"""
core/decision/dynamic_synergy_engine.py - 工业级动态羁绊反应式计算引擎

设计特性与核心算法：
1. 四级唯一性去重算法（hero_root_mapping 由 DataRepository / TraitRegistry 驱动）；
2. 装备转职星徽与特殊实体通配符（由 TraitRegistry 配置驱动，零硬编码中文角色集）；
3. 动态断点匹配与品质判定；
4. 观察者事件总线 (BoardStateEventBus)。
"""
from __future__ import annotations

import logging
import re
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from core.decision.mechanics.traits import get_trait_registry
from core.season.dynamic_schema import (
    ActiveSynergyState,
    StaticChampionData,
    StaticSynergyDefinition,
    SynergyTierQuality,
)
from core.season.repository import get_data_repository

logger = logging.getLogger("DynamicSynergyEngine")

_RE_EMBLEM_BOND_DESC = re.compile(r"加入【([^】]+)】")


def _load_default_equip_emblem_map(
    static_bonds: Optional[Dict[str, StaticSynergyDefinition]] = None,
) -> Dict[str, str]:
    """从 DataRepository 加载默认星徽 -> 羁绊名映射（优先读取 equipment_synthesis_tree.json[\"emblems\"]，兜底已知羁绊 + \"星徽\"）。"""
    emblem_map: Dict[str, str] = {}
    try:
        repo = get_data_repository()
        tree = repo.get_json("equipment_synthesis_tree.json", default={})
        if isinstance(tree, dict) and isinstance(tree.get("emblems"), dict):
            for eq_key, meta in tree["emblems"].items():
                eq_name = str(eq_key or "").strip()
                if not eq_name:
                    continue
                bond_name = ""
                if isinstance(meta, dict):
                    bond_name = str(meta.get("granted_bond") or "").strip()
                    if not bond_name:
                        m = _RE_EMBLEM_BOND_DESC.search(str(meta.get("description") or ""))
                        if m:
                            bond_name = m.group(1).strip()
                if not bond_name and eq_name.endswith("星徽") and len(eq_name) > 2:
                    bond_name = eq_name[:-2].strip()
                if bond_name:
                    emblem_map[eq_name] = bond_name
    except Exception as exc:
        logger.debug("加载默认星徽映射失败，将回退羁绊名推断: %s", exc)

    if static_bonds:
        for b_name in static_bonds.keys():
            bn = str(b_name or "").strip()
            if bn:
                emblem_map.setdefault(f"{bn}星徽", bn)
    return emblem_map


def _load_hero_root_mapping() -> Dict[str, str]:
    """从 TraitRegistry / DataRepository 动态加载跨形态英雄根映射表（回退 SeasonAssetManager）"""
    try:
        mapping = get_trait_registry().get_hero_root_mapping()
        if mapping:
            return dict(mapping)
    except Exception:
        pass
    try:
        from core.season.manager import get_season_manager

        mapping = get_season_manager().get_hero_root_mapping()
        if mapping:
            return dict(mapping)
    except Exception as exc:
        logger.warning(f"从 SeasonAssetManager 加载英雄根映射表失败，使用空映射回退: {exc}")
    return {}


_HERO_ROOT_MAPPING: Dict[str, str] = _load_hero_root_mapping()


class BoardStateEventBus:
    """观察者模式反应式事件总线：将台账突变实时广播至羁绊引擎与外部策略订阅者"""

    def __init__(self, engine: DynamicSynergyEngine) -> None:
        self.engine = engine
        self._subscribers: List[Callable[[Dict[str, ActiveSynergyState]], None]] = []
        self._lock = threading.RLock()

    def subscribe(self, callback: Callable[[Dict[str, ActiveSynergyState]], None]) -> None:
        with self._lock:
            if callback not in self._subscribers:
                self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[Dict[str, ActiveSynergyState]], None]) -> None:
        with self._lock:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

    def on_board_changed(
        self,
        field_slots: List[Any],
        empowered_synergy_roles: Optional[Dict[str, Iterable[str]]] = None,
    ) -> Dict[str, ActiveSynergyState]:
        """台账发生突变时触发：重新计算全场羁绊并通知所有订阅者"""
        active_states = self.engine.evaluate_board(
            field_slots, empowered_synergy_roles=empowered_synergy_roles
        )
        with self._lock:
            subs = list(self._subscribers)
        for sub in subs:
            try:
                sub(active_states)
            except Exception as e:
                logger.error(f"EventBus 订阅者回调异常: {e}", exc_info=True)
        return active_states


class DynamicSynergyEngine:
    """工业级反应式动态羁绊计算引擎"""

    def __init__(
        self,
        static_bonds: Dict[str, StaticSynergyDefinition],
        static_champions: Dict[str, StaticChampionData],
        equip_emblem_map: Optional[Dict[str, str]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self.static_bonds: Dict[str, StaticSynergyDefinition] = dict(static_bonds)
        self.static_champions: Dict[str, StaticChampionData] = dict(static_champions)
        self.equip_emblem_map: Dict[str, str] = (
            dict(equip_emblem_map)
            if equip_emblem_map is not None
            else _load_default_equip_emblem_map(self.static_bonds)
        )
        loaded_root_map = _load_hero_root_mapping()
        self._hero_root_map: Dict[str, str] = dict(loaded_root_map if loaded_root_map else _HERO_ROOT_MAPPING)
        self._active_synergies: Dict[str, ActiveSynergyState] = {}
        self._wildcards: Dict[str, int] = {}
        self._empowered_synergy_roles: Dict[str, Set[str]] = {}
        self._rule_clear_roles: Set[str] = set()
        self._rule_double_emblemable_roles: Set[str] = set()
        self._sorted_bps: Dict[str, List[int]] = {
            b_name: sorted(s_def.breakpoints) for b_name, s_def in self.static_bonds.items()
        }
        self._equip_valid_emblems: Dict[str, str] = {
            eq_name: b_name for eq_name, b_name in self.equip_emblem_map.items() if b_name in self.static_bonds
        }
        self._champ_valid_bonds: Dict[str, List[str]] = {
            c_name: [b for b in cfg.bonds if b in self.static_bonds]
            for c_name, cfg in self.static_champions.items()
            if cfg.bonds
        }
        self._tier_bonus_cache: Dict[Tuple[str, int], Tuple[SynergyTierQuality, Dict[str, float]]] = {}
        for b_name, s_def in self.static_bonds.items():
            for t_lvl, t_def in s_def.tier_definitions.items():
                bonuses: Dict[str, float] = {}
                for b in t_def.stat_bonuses:
                    bonuses[b.property_type] = bonuses.get(b.property_type, 0.0) + b.value
                self._tier_bonus_cache[(b_name, t_lvl)] = (t_def.quality, bonuses)
        self._zero_state_cache: Dict[str, ActiveSynergyState] = {
            b_name: ActiveSynergyState(
                synergy_id=s_def.synergy_id,
                name=b_name,
                distinct_champions=[],
                emblem_holders=[],
                wildcard_count=0,
                total_effective_count=0,
                active_tier_level=0,
                quality=SynergyTierQuality.NONE,
                deficit_to_next=(self._sorted_bps[b_name][0] if self._sorted_bps[b_name] else None),
                aggregated_bonuses={},
            )
            for b_name, s_def in self.static_bonds.items()
        }

    def register_hero_root(self, alias_name: str, root_name: str) -> None:
        """动态注册英雄别名根映射"""
        with self._lock:
            self._hero_root_map[alias_name.strip()] = root_name.strip()

    def get_hero_root_id(self, role_name: str) -> str:
        """根据角色名获取其规范根标识"""
        clean = (role_name or "").strip()
        return self._hero_root_map.get(clean, clean)

    def set_wildcard_bonus(self, synergy_name: str, count: int) -> None:
        """设置羁绊通配符增量"""
        with self._lock:
            self._wildcards[synergy_name] = max(0, int(count))

    def set_empowered_synergy_roles(
        self,
        empowered: Optional[Dict[str, Iterable[str]]],
    ) -> None:
        """设置局内临时赋予羁绊"""
        with self._lock:
            cleaned: Dict[str, Set[str]] = {}
            if isinstance(empowered, dict):
                for b_name, roles in empowered.items():
                    b = str(b_name or "").strip()
                    if not b or not roles:
                        continue
                    rset = {str(r).strip() for r in roles if str(r).strip()}
                    if rset:
                        cleaned[b] = rset
            self._empowered_synergy_roles = cleaned

    def set_rule_overrides(
        self,
        *,
        clear_roles: Iterable[str] = (),
        double_emblemable_roles: Iterable[str] = (),
    ) -> None:
        """同步统一规则总线的羁绊清空与可转职羁绊双倍计数覆盖（零中文规则名硬编码）。"""
        with self._lock:
            self._rule_clear_roles = {str(r).strip() for r in (clear_roles or ()) if str(r).strip()}
            self._rule_double_emblemable_roles = {
                str(r).strip() for r in (double_emblemable_roles or ()) if str(r).strip()
            }

    def evaluate_board(
        self,
        field_slots: List[Any],
        empowered_synergy_roles: Optional[Dict[str, Iterable[str]]] = None,
    ) -> Dict[str, ActiveSynergyState]:
        """全量对齐计算战场上的全部动态羁绊状态"""
        trait_reg = get_trait_registry()
        with self._lock:
            hero_root_map = self._hero_root_map
            static_bonds = self.static_bonds
            static_champions = self.static_champions
            champ_valid_bonds = self._champ_valid_bonds
            valid_emblems = self._equip_valid_emblems if self._equip_valid_emblems or not self.equip_emblem_map else self.equip_emblem_map
            emblemable_bonds = frozenset(valid_emblems.values())
            clear_roles = self._rule_clear_roles
            double_roles = self._rule_double_emblemable_roles
            wildcards = self._wildcards
            zero_cache = self._zero_state_cache
            eff_empowered = (
                empowered_synergy_roles
                if empowered_synergy_roles is not None
                else self._empowered_synergy_roles
            )

            distinct_units: Dict[str, Tuple[str, int, List[str]]] = {}
            trait_wildcards: Dict[str, int] = {}
            for slot in field_slots:
                if isinstance(slot, dict):
                    if not slot.get("is_occupied", False) or slot.get("is_placeholder", False):
                        continue
                    r_name = str(slot.get("role_name") or "").strip()
                    raw_star = slot.get("star", 1)
                    items_raw = slot.get("equipped_items")
                    is_spec = bool(slot.get("is_special_entity", False))
                else:
                    if not getattr(slot, "is_occupied", False) or getattr(slot, "is_placeholder", False):
                        continue
                    r_name = str(getattr(slot, "role_name", "") or "").strip()
                    raw_star = getattr(slot, "star", 1)
                    items_raw = getattr(slot, "equipped_items", None)
                    is_spec = bool(getattr(slot, "is_special_entity", False))

                if not r_name or r_name.lower() in ("empty", "空", "unknown"):
                    continue

                star = int(raw_star) if raw_star is not None else 1
                root_id = hero_root_map.get(r_name, r_name)

                for syn_name, bonus_cnt in (
                    trait_reg.get_wildcard_bonuses_for_role(r_name)
                    or trait_reg.get_wildcard_bonuses_for_role(root_id)
                ).items():
                    if bonus_cnt > trait_wildcards.get(syn_name, 0):
                        trait_wildcards[syn_name] = bonus_cnt

                items = list(items_raw) if items_raw else []
                prev = distinct_units.get(root_id)
                if prev is None:
                    distinct_units[root_id] = (r_name, star, items)
                else:
                    prev_raw, prev_star, prev_items = prev
                    new_star = star if star > prev_star else prev_star
                    if items:
                        if prev_items:
                            new_items = list(dict.fromkeys(prev_items + items))
                        else:
                            new_items = list(dict.fromkeys(items)) if len(items) > 1 else items
                    else:
                        new_items = prev_items
                    distinct_units[root_id] = (r_name if star > prev_star else prev_raw, new_star, new_items)

            distinct_map: Dict[str, Set[str]] = {}
            emblem_map: Dict[str, List[str]] = {}
            rule_extra_counts: Dict[str, int] = {}

            for root_id, (raw_name, _star, items) in distinct_units.items():
                is_cleared = bool(clear_roles and (raw_name in clear_roles or root_id in clear_roles))
                is_doubled = bool(
                    not is_cleared
                    and double_roles
                    and (raw_name in double_roles or root_id in double_roles)
                )
                bonds_list = champ_valid_bonds.get(raw_name) or champ_valid_bonds.get(root_id)
                if bonds_list is None:
                    cfg = static_champions.get(raw_name) or static_champions.get(root_id)
                    if cfg and cfg.bonds:
                        bonds_list = [b for b in cfg.bonds if b in static_bonds]
                        champ_valid_bonds[raw_name if raw_name in static_champions else root_id] = bonds_list
                if bonds_list and not is_cleared:
                    for b_name in bonds_list:
                        s = distinct_map.get(b_name)
                        if s is None:
                            distinct_map[b_name] = {root_id}
                        else:
                            s.add(root_id)
                        if is_doubled and b_name in emblemable_bonds:
                            rule_extra_counts[b_name] = rule_extra_counts.get(b_name, 0) + 1

                if items:
                    for it in items:
                        clean_it = str(it or "").strip()
                        granted = valid_emblems.get(clean_it)
                        if granted and granted in static_bonds:
                            s = distinct_map.get(granted)
                            if s is None or root_id not in s:
                                if s is None:
                                    distinct_map[granted] = {root_id}
                                else:
                                    s.add(root_id)
                                emblem_map.setdefault(granted, []).append(raw_name)

            if eff_empowered and distinct_units:
                for b_name, role_iter in eff_empowered.items():
                    if b_name not in static_bonds or not role_iter:
                        continue
                    for r in role_iter:
                        clean_r = str(r or "").strip()
                        if not clean_r:
                            continue
                        r_root = hero_root_map.get(clean_r, clean_r)
                        matched_root: Optional[str] = None
                        if r_root in distinct_units:
                            matched_root = r_root
                        elif clean_r in distinct_units:
                            matched_root = clean_r
                        else:
                            for uid, (raw_u, _st, _items) in distinct_units.items():
                                if raw_u == clean_r:
                                    matched_root = uid
                                    break
                        if matched_root is not None:
                            distinct_map.setdefault(b_name, set()).add(matched_root)

            new_states: Dict[str, ActiveSynergyState] = {}
            for b_name, static_def in static_bonds.items():
                char_set = distinct_map.get(b_name)
                wildcard = wildcards.get(b_name, 0)
                if wildcard == 0:
                    wildcard = trait_wildcards.get(b_name, 0)
                extra_cnt = rule_extra_counts.get(b_name, 0)
                if not char_set and wildcard == 0 and extra_cnt == 0:
                    zero_st = zero_cache.get(b_name)
                    if zero_st is not None:
                        new_states[b_name] = zero_st
                        continue
                chars = sorted(char_set) if char_set else []
                emblems = sorted(emblem_map[b_name]) if b_name in emblem_map else []
                tot = len(chars) + wildcard + extra_cnt
                tier, quality, deficit, bonuses = self._resolve_tier_and_bonuses(static_def, tot)

                new_states[b_name] = ActiveSynergyState.model_construct(
                    synergy_id=static_def.synergy_id,
                    name=b_name,
                    distinct_champions=chars,
                    emblem_holders=emblems,
                    wildcard_count=wildcard,
                    total_effective_count=tot,
                    active_tier_level=tier,
                    quality=quality,
                    deficit_to_next=deficit,
                    aggregated_bonuses=bonuses,
                )

            self._active_synergies = new_states
            return dict(self._active_synergies)

    def _resolve_tier_and_bonuses(
        self,
        static_def: StaticSynergyDefinition,
        count: int,
    ) -> Tuple[int, SynergyTierQuality, Optional[int], Dict[str, float]]:
        b_name = static_def.name
        breakpoints = self._sorted_bps.get(b_name) or sorted(static_def.breakpoints)
        if not breakpoints or count < breakpoints[0]:
            deficit = (breakpoints[0] - count) if breakpoints else None
            return 0, SynergyTierQuality.NONE, deficit, {}

        matched_tier = 0
        for idx, bp in enumerate(breakpoints, start=1):
            if count >= bp:
                matched_tier = idx
            else:
                break

        deficit = (breakpoints[matched_tier] - count) if matched_tier < len(breakpoints) else 0
        cached_tb = self._tier_bonus_cache.get((b_name, matched_tier))
        if cached_tb is not None:
            return matched_tier, cached_tb[0], deficit, cached_tb[1]

        tier_def = static_def.tier_definitions.get(matched_tier)
        if not tier_def:
            q_map = {1: SynergyTierQuality.BRONZE, 2: SynergyTierQuality.SILVER, 3: SynergyTierQuality.GOLD}
            quality = q_map.get(matched_tier, SynergyTierQuality.PRISMATIC)
            return matched_tier, quality, deficit, {}

        bonuses: Dict[str, float] = {}
        for b in tier_def.stat_bonuses:
            bonuses[b.property_type] = bonuses.get(b.property_type, 0.0) + b.value
        self._tier_bonus_cache[(b_name, matched_tier)] = (tier_def.quality, bonuses)
        return matched_tier, tier_def.quality, deficit, bonuses

    def get_active_synergies(self) -> Dict[str, ActiveSynergyState]:
        with self._lock:
            return dict(self._active_synergies)

    def evaluate(
        self,
        field_slots: List[Any],
        empowered_synergy_roles: Optional[Dict[str, Iterable[str]]] = None,
    ) -> Dict[str, ActiveSynergyState]:
        """evaluate_board 的统一兼容别名"""
        return self.evaluate_board(field_slots, empowered_synergy_roles=empowered_synergy_roles)


__all__ = [
    "BoardStateEventBus",
    "DynamicSynergyEngine",
    "_HERO_ROOT_MAPPING",
]
