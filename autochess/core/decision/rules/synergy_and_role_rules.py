# -*- coding: utf-8 -*-
"""
core/decision/rules/synergy_and_role_rules.py - Layer III synergy derivation,
role scoring, support qualification, and economy-willingness business rules.
"""
from __future__ import annotations

import inspect
import logging
import random
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from core.decision.economy_willingness import (
    check_gold_intention as _global_check_gold_intention,
    get_spend_willingness as _global_get_spend_willingness,
)
from core.decision.mechanics._repo import fetch_data_repository
from core.decision.mechanics.equipment_catalog import (
    is_clickable_special_item,
    is_functional_item,
)
from core.decision.mechanics.traits import get_trait_registry
from core.settings import GLOBAL_SETTINGS, extract_slot_role_name

logger = logging.getLogger("SynergyAndRoleRules")

_SUFFIX_RE = re.compile(r"(_v\d+|_low|_high|-card|\.png|\.jpg)$", re.IGNORECASE)
_NAME_SEPARATORS_RE = re.compile(r"[·•&・\s]+")

_NON_CHARACTER_LABELS = frozenset({
    "jb", "金币", "empty", "empty1", "empty2", "empty3", "empty4", "empty5", "空", "limao",
})

# 单主 C 强锁定：唯一主 C 稳定核心加权 / 无关外部纯主 C 温和压制
# （同体系内带主 C 定位的协战/凑羁绊角色完全正常买、正常上，绝不受压制）
LOCKED_PRIMARY_CARRY_SCORE_BONUS: float = 18.0
UNRELATED_EXTERNAL_CARRY_SCORE_PENALTY: float = 10.0


def normalize_name_key(name: Any) -> str:
    """Normalize character/bond name key by stripping separators and lowercasing."""
    if name is None:
        return ""
    return _NAME_SEPARATORS_RE.sub("", str(name)).strip().lower()


_NON_CHARACTER_LABEL_KEYS = frozenset(normalize_name_key(x) for x in _NON_CHARACTER_LABELS)


def is_special_protected_unit(unit: Any, role_name: str = "") -> bool:
    """Return True if unit is a protected special entity forbidden from sell."""
    raw = str(role_name or extract_slot_role_name(unit) or "").strip()
    if not raw:
        return False
    return get_trait_registry().is_protected_from_sell(raw)


def get_effective_role_bonds(
    role_name: str,
    *,
    base_bonds: Sequence[str],
    empowered_synergy_roles: Optional[Dict[str, Iterable[str]]] = None,
    raw_input: str = "",
    resolve_role_fn: Optional[Callable[[str], str]] = None,
    equipped_emblems: Optional[Dict[str, Iterable[str]]] = None,
) -> List[str]:
    """Compute effective bonds for a role by merging base bonds, empowered bonds, and equipped emblems.

    Shared across `derive_main_bond`, `calculate_role_score`,
    `evaluate_personalized_role_score` (`bond_bonus`), and `is_qualified_support`.
    """
    bonds: List[str] = []
    seen: Set[str] = set()
    for b in base_bonds or ():
        bs = str(b or "").strip()
        if bs and bs not in seen:
            seen.add(bs)
            bonds.append(bs)

    clean_std = str(role_name or "").strip()
    clean_raw = str(raw_input or "").strip()
    if resolve_role_fn is not None and clean_std:
        resolved_std = resolve_role_fn(clean_std) or clean_std
    else:
        resolved_std = clean_std

    if empowered_synergy_roles:
        for b_name, rset in empowered_synergy_roles.items():
            b_clean = str(b_name or "").strip()
            if not b_clean or b_clean in seen or not rset:
                continue
            matched = (
                (clean_std and clean_std in rset)
                or (resolved_std and resolved_std in rset)
                or (clean_raw and clean_raw in rset)
            )
            if not matched and resolve_role_fn is not None and resolved_std:
                matched = any((resolve_role_fn(str(r)) or str(r).strip()) == resolved_std for r in rset)
            if matched:
                seen.add(b_clean)
                bonds.append(b_clean)

    # 同步纳入场上角色当前穿戴星徽对应的羁绊（如佩戴 "追击星徽" 视为拥有 "追击" 羁绊）
    emblem_suffix = "星徽"
    try:
        kw_sec = fetch_data_repository().get_ui_keywords("three_card_and_modal")
        if isinstance(kw_sec, dict) and kw_sec.get("emblem_suffix"):
            emblem_suffix = str(kw_sec["emblem_suffix"]).strip() or "星徽"
    except Exception:
        pass

    role_emblems: List[str] = []
    em_source = equipped_emblems
    fc_source: Optional[Dict[str, Any]] = None
    if em_source is None:
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            em_source = getattr(GLOBAL_MATCH_STATE, "equipped_emblems", None)
            fc_source = getattr(GLOBAL_MATCH_STATE, "field_characters", None)
        except Exception:
            em_source = None

    def _matches_role_key(k: str) -> bool:
        ks = str(k or "").strip()
        if not ks:
            return False
        if ks in (clean_std, resolved_std, clean_raw):
            return True
        if resolve_role_fn is not None and resolved_std:
            return (resolve_role_fn(ks) or ks) == resolved_std
        return False

    if isinstance(em_source, Mapping):
        for rk, em_val in em_source.items():
            if not em_val:
                continue
            if _matches_role_key(str(rk)):
                if isinstance(em_val, str):
                    role_emblems.append(em_val.strip())
                else:
                    role_emblems.extend(str(e).strip() for e in em_val if e)
            else:
                # GLOBAL_MATCH_STATE.equipped_emblems stores {emblem_name: (role_name, ...)}
                holders = (em_val,) if isinstance(em_val, str) else em_val
                if any(_matches_role_key(str(holder)) for holder in holders if holder):
                    em_key = str(rk or "").strip()
                    if em_key:
                        role_emblems.append(em_key)

    if isinstance(fc_source, Mapping):
        for rk, rec in fc_source.items():
            if not _matches_role_key(str(rk)):
                continue
            equips = rec.get("equipments") if isinstance(rec, Mapping) else getattr(rec, "equipments", ())
            for eq in equips or ():
                if eq:
                    role_emblems.append(str(eq).strip())

    # 同步对齐 equipment_synthesis_tree.json["emblems"] 与 "<羁绊>星徽" 后缀规则
    emblem_grant_map: Dict[str, str] = {}
    try:
        tree = fetch_data_repository().get_json("equipment_synthesis_tree.json", default={})
        emb_tbl = tree.get("emblems") if isinstance(tree, dict) else None
        if isinstance(emb_tbl, dict):
            for eq_key, meta in emb_tbl.items():
                eq_name = str(eq_key or "").strip()
                if not eq_name:
                    continue
                gb = str(meta.get("granted_bond") or "").strip() if isinstance(meta, dict) else ""
                if not gb and isinstance(meta, dict):
                    desc = str(meta.get("description") or "")
                    m = re.search(r"加入【([^】]+)】", desc)
                    if m:
                        gb = m.group(1).strip()
                if gb:
                    emblem_grant_map[eq_name] = gb
    except Exception:
        pass

    for em in role_emblems:
        bond_name = emblem_grant_map.get(em, "")
        if not bond_name and emblem_suffix and em.endswith(emblem_suffix):
            bond_name = em[: -len(emblem_suffix)].strip()
        if bond_name and bond_name not in ("阵营", "流派") and bond_name not in seen:
            seen.add(bond_name)
            bonds.append(bond_name)

    return bonds


class SynergyAndRoleRules:
    """Business rules for character weight loading, synergy derivation, and role scoring."""

    @staticmethod
    def load_same_hero_equiv_groups() -> Tuple[frozenset[str], ...]:
        reg_groups = get_trait_registry().get_same_hero_equiv_groups()
        if reg_groups:
            return reg_groups
        try:
            from core.season.manager import get_season_manager

            groups = get_season_manager().get_same_hero_equiv_groups()
            if groups:
                return groups
        except Exception as exc:
            logger.warning(f"从 SeasonAssetManager 加载同名英雄等价组失败: {exc}")
        return ()

    @staticmethod
    def load_default_high_cost_support_roles(settings: Any = None) -> Set[str]:
        cfg = settings or GLOBAL_SETTINGS
        roles: Set[str] = {
            str(r).strip()
            for r in (getattr(cfg.bench, "high_cost_support_roles", ()) or ())
            if str(r).strip()
        }
        try:
            rules = fetch_data_repository().get_season_rules()
            for r in (rules.get("high_cost_support_roles") or ()):
                s = str(r).strip()
                if s:
                    roles.add(s)
        except Exception:
            pass
        try:
            from core.season.manager import get_season_manager

            for r in get_season_manager().get_high_cost_support_roles():
                s = str(r).strip()
                if s:
                    roles.add(s)
        except Exception:
            pass
        return roles

    @classmethod
    def load_data_weights(cls, engine: Any, settings: Any = None) -> None:
        cfg = settings or GLOBAL_SETTINGS
        loaded_equiv_groups = cls.load_same_hero_equiv_groups()
        if loaded_equiv_groups:
            engine._same_hero_equiv_groups = loaded_equiv_groups

        repo = fetch_data_repository(getattr(engine, "data_path", None))
        engine._alias_map.clear()

        raw_alias = repo.get_json("character_alias.json", default=None)
        if isinstance(raw_alias, dict):
            for k, v in raw_alias.items():
                engine._alias_map[str(k).strip().lower()] = str(v).strip()

        char_data = repo.get_json("characters.json", default=None)
        if char_data and isinstance(char_data, (dict, list)):
            chars = char_data.get("characters", char_data.values()) if isinstance(char_data, dict) else char_data
            for c in chars:
                if not isinstance(c, dict) or not c.get("name", "").strip():
                    continue
                name = c["name"].strip()
                cost = int(c.get("cost", 1))
                engine._char_base_scores[name] = float(
                    c.get("base_score")
                    if c.get("base_score") is not None
                    else cfg.bench.cost_to_base_score.get(cost, cfg.bench.default_base_score)
                )
                engine._char_costs[name] = cost
                engine._char_positions[name] = c.get("position", "前后排")
                if not hasattr(engine, "_char_tags") or not isinstance(engine._char_tags, dict):
                    engine._char_tags = {}
                engine._char_tags[name] = [str(t).strip() for t in (c.get("tags") or []) if str(t).strip()]
                engine._norm_char_map[normalize_name_key(name)] = name

                cid = str(c.get("id") or "").strip().lower()
                if cid:
                    engine._alias_map[cid] = name
                engine._alias_map[name.lower()] = name
                for al in c.get("aliases", []):
                    engine._alias_map[str(al).strip().lower()] = name

                b_list: List[str] = [
                    (mb.get("name", "") if isinstance(mb, dict) else str(mb))
                    for mb in c.get("multi_bonds", [])
                    if (mb.get("name", "") if isinstance(mb, dict) else str(mb))
                ]
                sb = c.get("single_bond")
                if sb:
                    sbn = sb.get("name", "") if isinstance(sb, dict) else str(sb)
                    if sbn:
                        b_list.append(sbn)
                engine._char_bonds[name] = b_list
                engine._char_bonds_set[name] = frozenset(b_list)

        bonds_data = repo.get_json("bonds.json", default=None)
        bond_members_acc: Dict[str, Set[str]] = {}
        if bonds_data and isinstance(bonds_data, list):
            for b in bonds_data:
                if not isinstance(b, dict):
                    continue
                bname = b.get("name", "").strip()
                if bname:
                    engine._bond_base_weights[bname] = float(b.get("base_weight", 1.0))
                    mset = bond_members_acc.setdefault(bname, set())
                    for mem in (b.get("characters") or ()):
                        mn = (mem.get("name", "") if isinstance(mem, dict) else str(mem)).strip()
                        if mn:
                            mset.add(mn)
        for cname, blist in engine._char_bonds.items():
            for bn in blist:
                if bn:
                    bond_members_acc.setdefault(bn, set()).add(cname)
        engine._bond_members = {k: frozenset(v) for k, v in bond_members_acc.items()}

        # 加载角色职责分类（主c / 辅助 / 生存，不互斥）；若文件未配置则按 characters.json tags 回退
        valid_role_types = ("主c", "辅助", "生存")
        role_cls_map: Dict[str, Tuple[str, ...]] = {}
        rc_data = repo.get_json("role_classifications.json", default=None)
        raw_rc = rc_data.get("roles") if isinstance(rc_data, dict) else None
        if isinstance(raw_rc, dict):
            for rname, tlist in raw_rc.items():
                rn = str(rname or "").strip()
                if not rn or not isinstance(tlist, list):
                    continue
                cleaned = tuple(dict.fromkeys(str(t).strip() for t in tlist if str(t).strip() in valid_role_types))
                role_cls_map[rn] = cleaned
        for cname, tags in (getattr(engine, "_char_tags", {}) or {}).items():
            if cname in role_cls_map:
                continue
            inferred: List[str] = []
            if "输出" in tags:
                inferred.append("主c")
            if "辅助" in tags:
                inferred.append("辅助")
            if "治疗" in tags or "护盾" in tags:
                inferred.append("生存")
            role_cls_map[cname] = tuple(inferred)
        engine._char_role_types = role_cls_map

        # 加载羁绊定位分类（主攻 / 辅助 / 陷阱，不互斥）
        valid_bond_types = ("主攻", "辅助", "陷阱")
        bond_cls_map: Dict[str, Tuple[str, ...]] = {}
        bc_data = repo.get_json("bond_classifications.json", default=None)
        raw_bc = bc_data.get("bonds") if isinstance(bc_data, dict) else None
        if isinstance(raw_bc, dict):
            for bname, tlist in raw_bc.items():
                bn = str(bname or "").strip()
                if not bn or not isinstance(tlist, list):
                    continue
                cleaned = tuple(dict.fromkeys(str(t).strip() for t in tlist if str(t).strip() in valid_bond_types))
                bond_cls_map[bn] = cleaned
        engine._bond_types = bond_cls_map

    @staticmethod
    def resolve_role_name(engine: Any, raw_input: Any) -> str:
        if not raw_input or str(raw_input).strip() in ("", "empty"):
            return ""
        clean = str(raw_input).strip()
        cached = engine._resolve_cache.get(clean)
        if cached is not None:
            return cached
        result = SynergyAndRoleRules.resolve_role_name_uncached(engine, clean)
        if len(engine._resolve_cache) >= 4096:
            engine._resolve_cache.clear()
        engine._resolve_cache[clean] = result
        return result

    @staticmethod
    def resolve_role_name_uncached(engine: Any, clean: str) -> str:
        if clean in engine._char_base_scores or clean in engine._char_bonds:
            return clean
        lower_clean = clean.lower()

        def _fix_alias(val: str) -> str:
            if val in engine._char_base_scores:
                return val
            fixed = engine._norm_char_map.get(normalize_name_key(val))
            return fixed or val

        mapped = engine._alias_map.get(lower_clean)
        if mapped:
            return _fix_alias(mapped)
        stripped = _SUFFIX_RE.sub("", lower_clean)
        mapped = engine._alias_map.get(stripped)
        if mapped:
            return _fix_alias(mapped)
        fixed = engine._norm_char_map.get(normalize_name_key(clean))
        if fixed:
            return fixed
        if len(clean) >= 2:
            clean_key = normalize_name_key(clean)
            for char_name in engine._char_base_scores:
                char_key = normalize_name_key(char_name)
                if len(char_key) >= 2 and (char_key in clean_key or clean_key in char_key):
                    return char_name
        return clean

    @staticmethod
    def is_non_character_label(name: Any) -> bool:
        key = normalize_name_key(name)
        return key in _NON_CHARACTER_LABEL_KEYS or "empty" in key

    @staticmethod
    def get_same_character_keys(engine: Any, name: Any) -> Set[str]:
        raw = str(name or "").strip()
        if not raw or raw.lower() == "empty":
            return set()
        cached = engine._same_char_keys_cache.get(raw)
        if cached is not None:
            return set(cached)
        std = engine.resolve_role_name(raw)
        keys: Set[str] = {
            raw,
            raw.lower(),
            normalize_name_key(raw),
            std,
            std.lower(),
            normalize_name_key(std),
        }
        keys.discard("")
        for grp in engine._same_hero_equiv_groups:
            grp_expanded: Set[str] = set()
            for member in grp:
                ms = str(member or "").strip()
                if not ms:
                    continue
                grp_expanded.add(ms)
                grp_expanded.add(ms.lower())
                nk = normalize_name_key(ms)
                if nk:
                    grp_expanded.add(nk)
            if keys & grp_expanded:
                keys |= grp_expanded
        if len(engine._same_char_keys_cache) >= 4096:
            engine._same_char_keys_cache.clear()
        engine._same_char_keys_cache[raw] = frozenset(keys)
        return keys

    @staticmethod
    def is_known_character(engine: Any, name: str) -> bool:
        if not name:
            return False
        raw = str(name).strip()
        if not raw or raw == "empty":
            return False
        cached = engine._known_char_cache.get(raw)
        if cached is not None:
            return cached
        if SynergyAndRoleRules.is_non_character_label(raw):
            res = False
        else:
            clean = raw.lower()
            if "empty" in clean or "空" in clean:
                res = False
            elif is_clickable_special_item(raw) or is_functional_item(raw):
                res = False
            else:
                std_name = engine.resolve_role_name(raw)
                res = std_name in engine._char_base_scores or clean in engine._char_base_scores
        if len(engine._known_char_cache) >= 4096:
            engine._known_char_cache.clear()
        engine._known_char_cache[raw] = res
        return res

    @staticmethod
    def is_placeholder_unit(engine: Any, unit: Any) -> bool:
        if not unit:
            return False
        if getattr(unit, "is_placeholder", False):
            return True
        if isinstance(unit, dict) and unit.get("is_placeholder", False):
            return True
        raw_name = extract_slot_role_name(unit)
        if not raw_name or raw_name == "empty":
            return False
        if raw_name in ("unknown", "placeholder"):
            return True
        return not engine.is_known_character(raw_name)

    @staticmethod
    def get_character_role_types(engine: Any, role_name: str) -> Tuple[str, ...]:
        """获取角色的职责分类标签（不互斥：主c / 辅助 / 生存）。"""
        raw = str(role_name or "").strip()
        if not raw or raw == "empty":
            return ()
        resolved = engine.resolve_role_name(raw) or raw
        rmap = getattr(engine, "_char_role_types", None) or {}
        if resolved in rmap:
            return tuple(rmap[resolved])
        if raw in rmap:
            return tuple(rmap[raw])
        return ()

    @staticmethod
    def get_missing_lineup_role_types(
        engine: Any,
        units: Sequence[Any],
        settings: Any = None,
    ) -> Tuple[str, ...]:
        """检查当前阵容缺少哪些必需职责类型（默认需同时存在：主c、辅助、生存）。"""
        cfg = settings or GLOBAL_SETTINGS
        required = tuple(getattr(cfg.bench, "required_lineup_role_types", ("主c", "辅助", "生存")) or ())
        if not required:
            return ()
        present: Set[str] = set()
        for u in units or ():
            if engine.is_placeholder_unit(u):
                continue
            raw_n = engine._extract_unit_raw_name(u)
            if not raw_n or raw_n == "empty":
                continue
            for rt in SynergyAndRoleRules.get_character_role_types(engine, raw_n):
                present.add(rt)
        return tuple(rt for rt in required if rt not in present)

    @staticmethod
    def get_bond_types(engine: Any, bond_name: str) -> Tuple[str, ...]:
        """获取羁绊的定位分类标签（不互斥：主攻 / 辅助 / 陷阱）。"""
        bn = str(bond_name or "").strip()
        if not bn:
            return ()
        bmap = getattr(engine, "_bond_types", None) or {}
        return tuple(bmap.get(bn, ()))

    @staticmethod
    def is_trap_bond(engine: Any, bond_name: str) -> bool:
        return "陷阱" in SynergyAndRoleRules.get_bond_types(engine, bond_name)

    @staticmethod
    def get_offensive_bonds(engine: Any, settings: Any = None) -> List[str]:
        """获取可作为每局主要羁绊的【主攻】羁绊列表（严格排除【陷阱】羁绊）。"""
        cfg = settings or GLOBAL_SETTINGS
        bmap = getattr(engine, "_bond_types", None) or {}
        offensive = [
            bn for bn, types in bmap.items()
            if "主攻" in types and "陷阱" not in types and engine.get_bond_base_weight(bn) > 0
        ]
        if offensive:
            ordered_cand = list(getattr(cfg.bench, "candidate_main_bonds", ()) or ())
            off_set = set(offensive)
            result = [b for b in ordered_cand if b in off_set]
            for b in offensive:
                if b not in result:
                    result.append(b)
            return result
        return [
            b for b in (getattr(cfg.bench, "candidate_main_bonds", ()) or ())
            if not SynergyAndRoleRules.is_trap_bond(engine, b) and engine.get_bond_base_weight(b) > 0
        ]

    @staticmethod
    def get_support_bonds(engine: Any) -> List[str]:
        """获取全部非【陷阱】的【辅助】羁绊列表（供软性加权多辅助羁绊池使用）。"""
        bmap = getattr(engine, "_bond_types", None) or {}
        return [
            bn for bn, types in bmap.items()
            if "辅助" in types and "陷阱" not in types and engine.get_bond_base_weight(bn) > 0
        ]

    @staticmethod
    def get_overlapping_support_bonds(engine: Any, main_bond: Optional[str] = None) -> List[str]:
        """获取与指定主要羁绊存在角色交叉的【辅助】羁绊列表（排除主羁绊自身与【陷阱】羁绊）。"""
        mb = str(main_bond if main_bond is not None else getattr(engine, "main_bond", "") or "").strip()
        if not mb:
            return []
        bond_members = getattr(engine, "_bond_members", None) or {}
        mb_members = bond_members.get(mb, frozenset())
        if not mb_members:
            return []
        bmap = getattr(engine, "_bond_types", None) or {}
        res: List[str] = []
        for bn, types in bmap.items():
            if bn == mb or "辅助" not in types or "陷阱" in types:
                continue
            if engine.get_bond_base_weight(bn) <= 0:
                continue
            if mb_members & bond_members.get(bn, frozenset()):
                res.append(bn)
        return res

    @staticmethod
    def roll_main_bond(engine: Any, candidates: Optional[Sequence[str]] = None, settings: Any = None) -> str:
        cfg = settings or GLOBAL_SETTINGS
        if candidates is not None:
            raw_pool = list(candidates)
            non_trap = [b for b in raw_pool if not SynergyAndRoleRules.is_trap_bond(engine, b)]
            off_only = [b for b in non_trap if "主攻" in SynergyAndRoleRules.get_bond_types(engine, b)]
            pool = off_only or non_trap or raw_pool
        else:
            pool = SynergyAndRoleRules.get_offensive_bonds(engine, settings=cfg)
        if not pool:
            return ""
        weights = [max(0.0, engine.get_bond_base_weight(b)) for b in pool]
        chosen = random.choices(pool, weights=weights, k=1)[0] if sum(weights) > 0 else random.choice(pool)
        engine.main_bond = chosen
        return chosen

    @staticmethod
    def derive_main_bond(
        engine: Any,
        field_units: Optional[Sequence[Any]] = None,
        bench_units: Optional[Sequence[Any]] = None,
        settings: Any = None,
    ) -> str:
        cfg = settings or GLOBAL_SETTINGS
        # 记录当前场上实时羁绊去重人数（供星神★阿哈在场上触发【欢愉 >= 2】时自动提权至 130）
        live_field_bond_counts: Dict[str, int] = {}
        seen_field_chars: Set[str] = set()
        for u in field_units or []:
            raw_n = engine._extract_unit_raw_name(u)
            if not raw_n or raw_n == "empty" or not engine.is_known_character(raw_n) or engine.is_placeholder_unit(u):
                continue
            std_n = engine.resolve_role_name(raw_n)
            if std_n in seen_field_chars:
                continue
            seen_field_chars.add(std_n)
            for b in engine._get_effective_role_bonds(std_n, raw_input=raw_n):
                live_field_bond_counts[b] = live_field_bond_counts.get(b, 0) + 1
        if engine._active_synergies and field_units:
            for b_name, syn_state in engine._active_synergies.items():
                emblems = getattr(syn_state, "emblem_holders", None) or (
                    syn_state.get("emblem_holders", []) if isinstance(syn_state, dict) else []
                )
                wildcard = int(
                    getattr(syn_state, "wildcard_count", 0)
                    if not isinstance(syn_state, dict)
                    else (syn_state.get("wildcard_count", 0) or 0)
                )
                extra_cnt = len(emblems) + max(0, wildcard)
                if extra_cnt > 0:
                    live_field_bond_counts[b_name] = live_field_bond_counts.get(b_name, 0) + extra_cnt
        engine._live_field_bond_counts = live_field_bond_counts

        if engine.client_override_bonds:
            sorted_overrides = sorted(
                str(b).strip() for b in engine.client_override_bonds if str(b).strip()
            )
            valid_overrides = [
                b for b in sorted_overrides if not SynergyAndRoleRules.is_trap_bond(engine, b)
            ]
            if valid_overrides:
                engine.main_bond = valid_overrides[0]
                engine.roll_secondary_bond(field_units or [], auto_commit=True)
                return engine.main_bond

        # 仅从【主攻】羁绊中推导每局主要羁绊（排除【陷阱】与纯【辅助】羁绊）
        candidate_bonds = SynergyAndRoleRules.get_offensive_bonds(engine, settings=cfg)
        if not candidate_bonds:
            candidate_bonds = list(cfg.bench.candidate_main_bonds)
        candidates_score: Dict[str, float] = {b: 0.0 for b in candidate_bonds}
        counted_root_keys: Set[str] = set()

        for units, weight in (
            (field_units or [], cfg.bench.field_bond_weight),
            (bench_units or [], cfg.bench.bench_bond_weight),
        ):
            for u in units:
                raw_name = engine._extract_unit_raw_name(u)
                if not raw_name or raw_name == "empty" or not engine.is_known_character(raw_name) or engine.is_placeholder_unit(u):
                    continue
                std_name = engine.resolve_role_name(raw_name)
                same_keys = engine._get_same_character_keys(std_name)
                if std_name in counted_root_keys or (same_keys & counted_root_keys):
                    continue
                counted_root_keys.add(std_name)
                counted_root_keys |= same_keys
                for b in engine._get_effective_role_bonds(std_name, raw_input=raw_name):
                    if b in candidates_score:
                        candidates_score[b] += weight

        if engine._active_synergies and field_units:
            field_w = float(cfg.bench.field_bond_weight)
            for b_name, syn_state in engine._active_synergies.items():
                if b_name not in candidates_score:
                    continue
                emblems = getattr(syn_state, "emblem_holders", None) or (
                    syn_state.get("emblem_holders", []) if isinstance(syn_state, dict) else []
                )
                wildcard = int(
                    getattr(syn_state, "wildcard_count", 0)
                    if not isinstance(syn_state, dict)
                    else (syn_state.get("wildcard_count", 0) or 0)
                )
                extra_cnt = len(emblems) + max(0, wildcard)
                if extra_cnt > 0:
                    candidates_score[b_name] += extra_cnt * field_w

        # 接入统一规则总线（概念股/星徽套组/羁绊策略的 bond_biases & preferred_main_bond）
        amr = getattr(engine, "active_match_rules", None)
        ov = getattr(engine, "special_overrides", None)
        combat_ov = (getattr(ov, "combat_bidding_overrides", None) or {}) if ov is not None else {}
        rule_bond_biases = (
            getattr(amr, "bond_biases", None)
            if amr is not None and getattr(amr, "bond_biases", None)
            else combat_ov.get("bond_biases")
        )
        if isinstance(rule_bond_biases, dict):
            for b_name, bias_val in rule_bond_biases.items():
                if b_name in candidates_score:
                    try:
                        bv = float(bias_val)
                    except (TypeError, ValueError):
                        continue
                    # 正负偏置统一按权重计入：负偏置同样压低候选羁绊，
                    # 避免环境声明「避免某羁绊」在主羁绊推导时被静默丢弃
                    candidates_score[b_name] += bv / 30.0
        rule_flags = (
            getattr(amr, "behavior_flags", None)
            if amr is not None and getattr(amr, "behavior_flags", None)
            else combat_ov.get("investment_behavior_flags")
        )
        if isinstance(rule_flags, dict):
            pref_mb = str(rule_flags.get("preferred_main_bond") or "").strip()
            if pref_mb and pref_mb in candidates_score and candidates_score[pref_mb] < 1.5:
                candidates_score[pref_mb] = max(candidates_score[pref_mb], 1.5)

        # 记录本次调用 suggest_dual_bonds 之前是否已有沉淀的锁定主 C（防止首帧冷启动被未拥有的猜测主 C 覆盖真实棋盘羁绊）
        pre_locked_carry = ""
        carry_getter_pre = getattr(engine, "get_locked_primary_carry", None)
        if callable(carry_getter_pre):
            try:
                pre_locked_carry = str(carry_getter_pre() or "").strip()
            except Exception:
                pre_locked_carry = ""
        if not pre_locked_carry:
            cm_pre = getattr(engine, "lineup_commitment", None)
            if cm_pre is not None and hasattr(cm_pre, "get_locked_primary_carry"):
                try:
                    pre_locked_carry = str(cm_pre.get_locked_primary_carry() or "").strip()
                except Exception:
                    pre_locked_carry = ""

        # 接入阵容推理模型（结合三阶段官方攻略与开局条件动态定阵 / 平滑转阵，严格尊重主攻与陷阱羁绊约束）
        model_suggestion = None
        scorer = getattr(engine, "lineup_model_scorer", None)
        if scorer is not None and hasattr(scorer, "suggest_dual_bonds") and getattr(scorer, "has_guides", False):
            try:
                from core.decision.lineup_model_scorer import collect_live_match_context

                mctx = collect_live_match_context(engine)
                emblem_counts: Dict[str, int] = {}
                if engine._active_synergies:
                    for b_name, syn_state in engine._active_synergies.items():
                        emblems = getattr(syn_state, "emblem_holders", None) or (
                            syn_state.get("emblem_holders", []) if isinstance(syn_state, dict) else []
                        )
                        wildcard = int(
                            getattr(syn_state, "wildcard_count", 0)
                            if not isinstance(syn_state, dict)
                            else (syn_state.get("wildcard_count", 0) or 0)
                        )
                        extra_cnt = len(emblems) + max(0, wildcard)
                        if extra_cnt > 0 and b_name in candidates_score:
                            emblem_counts[b_name] = extra_cnt
                suggest_kwargs: Dict[str, Any] = {
                    "board_roles": field_units or [],
                    "bench_roles": bench_units or [],
                    "stage_plane": mctx["stage_plane"],
                    "environment": mctx["environment"],
                    "strategies": mctx["strategies"],
                    "items": mctx["items"],
                    "offensive_bonds": candidate_bonds,
                    "overlapping_support_fn": lambda mb: SynergyAndRoleRules.get_overlapping_support_bonds(engine, main_bond=mb),
                }
                try:
                    sig = inspect.signature(scorer.suggest_dual_bonds)
                    if "emblem_counts" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        suggest_kwargs["emblem_counts"] = emblem_counts
                except (TypeError, ValueError):
                    pass
                model_suggestion = scorer.suggest_dual_bonds(**suggest_kwargs)
                if isinstance(model_suggestion, dict):
                    engine.active_guide_summary = dict(model_suggestion)
                    commitment = getattr(engine, "lineup_commitment", None)
                    if commitment is not None and hasattr(commitment, "as_summary"):
                        try:
                            engine.active_guide_summary.update(commitment.as_summary())
                        except Exception:
                            pass
                    sug_mb = str(model_suggestion.get("main_bond") or "").strip()
                    sug_conf = float(model_suggestion.get("confidence") or 0.0)
                    if sug_mb and sug_mb in candidates_score and sug_conf >= 0.25:
                        # 克制融合 + 防抖滞回：
                        # - 若尚未锁定主羁绊，或有明确开局环境/策略信号，模型强介入定阵；
                        # - 若已锁定有效主羁绊且棋盘仅有 1 名角色（board_max <= 1.25 且无强反证），不因单卡攻略偏好反复抖动切阵。
                        board_max = max(candidates_score.values()) if candidates_score else 0.0
                        has_committed_mb = bool(engine.main_bond and engine.main_bond in candidates_score)
                        has_opening_signal = bool(mctx["environment"] or mctx["strategies"])
                        model_bias = min(1.35, max(0.35, sug_conf * 1.1))
                        if (not has_committed_mb) or has_opening_signal or sug_mb == engine.main_bond:
                            if board_max <= 1.25 or has_opening_signal:
                                candidates_score[sug_mb] += model_bias
                            else:
                                candidates_score[sug_mb] += min(0.45, model_bias * 0.4)
                        elif board_max > 1.25:
                            candidates_score[sug_mb] += min(0.45, model_bias * 0.4)
            except Exception:
                model_suggestion = None

        # 叠加位面首领机制克制软偏置（仅当本局已识别到首领时生效，无首领时严格零增量）
        try:
            from core.decision.boss_counter import evaluate_match_boss_plan

            boss_plan = evaluate_match_boss_plan(current_plane=0, data_path=getattr(engine, "data_path", None))
            if boss_plan.has_active_bosses:
                board_max_b = max(candidates_score.values(), default=0.0)
                for b in candidate_bonds:
                    b_adj = boss_plan.get_bond_adjustment(b)
                    if b_adj > 0.0:
                        if candidates_score.get(b, 0.0) > 0.0:
                            candidates_score[b] = candidates_score.get(b, 0.0) + min(1.35, b_adj * 0.11)
                        elif board_max_b <= 1.0 and b_adj >= 6.0:
                            candidates_score[b] = candidates_score.get(b, 0.0) + min(0.85, b_adj * 0.07)
                    elif b_adj < 0.0 and candidates_score.get(b, 0.0) > 0.0:
                        candidates_score[b] = max(0.0, candidates_score[b] + max(-1.0, b_adj * 0.10))
        except Exception:
            pass

        # 若本局已锁定唯一主 C，主羁绊必须从该主 C 身上的有效主攻羁绊中择优（防止“主 C=景元，主羁绊=欢愉”分裂）
        locked_carry = ""
        carry_getter = getattr(engine, "get_locked_primary_carry", None)
        if callable(carry_getter):
            try:
                locked_carry = str(carry_getter() or "").strip()
            except Exception:
                locked_carry = ""
        if not locked_carry:
            commitment = getattr(engine, "lineup_commitment", None)
            if commitment is not None and hasattr(commitment, "get_locked_primary_carry"):
                try:
                    locked_carry = str(commitment.get_locked_primary_carry() or "").strip()
                except Exception:
                    locked_carry = ""
        if locked_carry and engine.is_known_character(locked_carry):
            std_carry = engine.resolve_role_name(locked_carry) or locked_carry
            carry_keys = engine._get_same_character_keys(std_carry)
            carry_owned = bool((std_carry in counted_root_keys) or (carry_keys & counted_root_keys))
            carry_established = bool(pre_locked_carry)
            if carry_owned or carry_established:
                carry_eff_bonds = engine._get_effective_role_bonds(std_carry, raw_input=locked_carry)
                carry_off_bonds = [b for b in carry_eff_bonds if b in candidates_score]
            else:
                carry_off_bonds = []
            if carry_off_bonds:
                commitment = getattr(engine, "lineup_commitment", None)
                locked_mb = ""
                if commitment is not None and hasattr(commitment, "get_locked_main_bond"):
                    try:
                        locked_mb = str(commitment.get_locked_main_bond() or "").strip()
                    except Exception:
                        locked_mb = ""
                carry_scores = {b: candidates_score.get(b, 0.0) for b in carry_off_bonds}
                max_carry_c = max(carry_scores.values())
                if max_carry_c > 0.0:
                    tied = [b for b, c in carry_scores.items() if abs(c - max_carry_c) < 1e-6]
                    if engine.main_bond in carry_off_bonds and (max_carry_c <= 1.0 or engine.main_bond in tied):
                        chosen = engine.main_bond
                    elif locked_mb in tied:
                        chosen = locked_mb
                    elif len(tied) == 1:
                        chosen = tied[0]
                    else:
                        chosen = engine.roll_main_bond(tied)
                else:
                    if engine.main_bond in carry_off_bonds:
                        chosen = engine.main_bond
                    elif locked_mb in carry_off_bonds:
                        chosen = locked_mb
                    elif len(carry_off_bonds) == 1:
                        chosen = carry_off_bonds[0]
                    else:
                        chosen = engine.roll_main_bond(carry_off_bonds)
                engine.main_bond = chosen
                if commitment is not None and getattr(commitment, "state", None) is not None:
                    if commitment.state.locked_main_bond not in carry_off_bonds:
                        commitment.state.locked_main_bond = chosen
                engine.roll_secondary_bond(field_units or [], auto_commit=True)
                return chosen

        active_counts = {b: c for b, c in candidates_score.items() if c > 0.0}
        if active_counts:
            max_c = max(active_counts.values())
            tied = [b for b, c in active_counts.items() if abs(c - max_c) < 1e-6]
            if engine.main_bond and engine.main_bond in candidate_bonds and (max_c <= 1.0 or engine.main_bond in tied):
                chosen = engine.main_bond
            elif len(tied) == 1:
                chosen = tied[0]
            else:
                chosen = engine.roll_main_bond(tied)
            engine.main_bond = chosen
            engine.roll_secondary_bond(field_units or [], auto_commit=True)
            return chosen

        if not engine.main_bond or engine.main_bond not in candidate_bonds:
            engine.main_bond = engine.roll_main_bond(candidate_bonds)
        engine.roll_secondary_bond(field_units or [], auto_commit=True)
        return engine.main_bond

    @staticmethod
    def get_active_support_bonds(engine: Any) -> Tuple[str, ...]:
        """返回当前激活的全部非陷阱交叉【辅助】羁绊（支持不限个数，兼容旧单值 support_bond）。"""
        mb = str(getattr(engine, "main_bond", "") or "").strip()
        raw_list = list(getattr(engine, "support_bonds", None) or ())
        single = str(getattr(engine, "support_bond", "") or "").strip()
        out: List[str] = []
        seen: Set[str] = set()
        for b in raw_list + ([single] if single else []):
            bs = str(b or "").strip()
            if not bs or bs == mb or bs in seen:
                continue
            if SynergyAndRoleRules.is_trap_bond(engine, bs):
                continue
            seen.add(bs)
            out.append(bs)
        return tuple(out)

    @staticmethod
    def derive_support_bonds(
        engine: Any,
        field_characters: Sequence[Any] = (),
        bench_characters: Sequence[Any] = (),
        shop_characters: Sequence[Any] = (),
        auto_commit: bool = True,
    ) -> List[str]:
        """从全部非陷阱【辅助】羁绊中软性加权推演本局精选辅助羁绊列表（有上限，最多 Top-3）。

        选择依据（软性加权排序，精选取舍）：
        1. 排序分：场上已有角色数 (+1.0/人) + 星徽/通配计数 (+1.0) + 备战席/商店先刷出 (+0.45/人，仅作排序微调)；
        2. 与当前 `main_bond` 存在基础角色交叉给予软加分 (+0.6)；
        3. 阵容推理模型针对当前 `main_bond` 的 Top-K 官方攻略共识投票（最高 +1.5）；
        4. 精选条件（三类之一）：① 场上已形成数量 (>=1)；② 与主羁绊有交叉且模型强共识 (>=0.50)；
           ③ 首领硬克制必需的辅助羁绊。最终收敛至 Top-3，杜绝「商店刷出即算副羁绊」的泛滥条件。
        """
        mb = str(getattr(engine, "main_bond", "") or "").strip()
        if not mb:
            if auto_commit:
                engine.support_bond = ""
                engine.support_bonds = []
                engine.secondary_bonds = []
            return []

        # 候选池放宽至全部非陷阱【辅助】羁绊（不再以基础角色交集硬拦截），同时记录有交集集合用于软加分
        overlapping_set = set(SynergyAndRoleRules.get_overlapping_support_bonds(engine, main_bond=mb))
        all_support = [
            b for b in SynergyAndRoleRules.get_support_bonds(engine)
            if b != mb and not SynergyAndRoleRules.is_trap_bond(engine, b)
        ]
        eligible = all_support if all_support else list(overlapping_set)
        if not eligible:
            if auto_commit:
                engine.support_bond = ""
                engine.support_bonds = []
                engine.secondary_bonds = []
            return []

        bond_members = getattr(engine, "_bond_members", None) or {}
        mb_members = bond_members.get(mb, frozenset())

        board_counts: Dict[str, int] = {b: 0 for b in eligible}
        bench_shop_counts: Dict[str, int] = {b: 0 for b in eligible}
        seen_chars: Set[str] = set()
        for c in field_characters or []:
            if engine.is_placeholder_unit(c):
                continue
            raw_name = engine._extract_unit_raw_name(c)
            if not raw_name or raw_name == "empty":
                continue
            canon = engine.resolve_role_name(raw_name)
            if canon in seen_chars:
                continue
            seen_chars.add(canon)
            for b in engine._get_effective_role_bonds(canon, raw_input=raw_name):
                if b in board_counts:
                    board_counts[b] += 1

        # 统计备战席与商店先刷出的非陷阱辅助羁绊
        seen_extra: Set[str] = set()
        for c in list(bench_characters or ()) + list(shop_characters or ()):
            if engine.is_placeholder_unit(c):
                continue
            raw_name = engine._extract_unit_raw_name(c)
            if not raw_name or raw_name == "empty":
                continue
            canon = engine.resolve_role_name(raw_name)
            if canon in seen_chars or canon in seen_extra:
                continue
            seen_extra.add(canon)
            for b in engine._get_effective_role_bonds(canon, raw_input=raw_name):
                if b in bench_shop_counts:
                    bench_shop_counts[b] += 1

        # 融合星徽 / 实时激活羁绊加成（例如场上有小小巨人星徽时计入）
        if getattr(engine, "_active_synergies", None) and field_characters:
            for b_name, syn_state in engine._active_synergies.items():
                if b_name not in board_counts:
                    continue
                emblems = getattr(syn_state, "emblem_holders", None) or (
                    syn_state.get("emblem_holders", []) if isinstance(syn_state, dict) else []
                )
                wildcard = int(
                    getattr(syn_state, "wildcard_count", 0)
                    if not isinstance(syn_state, dict)
                    else (syn_state.get("wildcard_count", 0) or 0)
                )
                extra_cnt = len(emblems) + max(0, wildcard)
                if extra_cnt > 0:
                    board_counts[b_name] += extra_cnt

        # 接入阵容推理模型：针对当前已选 main_bond 查询 Top-K 官方攻略推荐的全部非陷阱辅助羁绊共识分
        model_sup_votes: Dict[str, float] = {}
        scorer = getattr(engine, "lineup_model_scorer", None)
        if scorer is not None and hasattr(scorer, "suggest_support_bonds_for_main") and getattr(scorer, "has_guides", False):
            try:
                from core.decision.lineup_model_scorer import collect_live_match_context

                mctx = collect_live_match_context(engine)
                model_sup_votes = scorer.suggest_support_bonds_for_main(
                    mb,
                    owned_roles=list(field_characters or ()) + list(bench_characters or ()),
                    stage_plane=mctx["stage_plane"],
                    environment=mctx["environment"],
                    strategies=mctx["strategies"],
                    items=mctx["items"],
                    eligible_supports=eligible,
                )
            except Exception:
                model_sup_votes = {}

        cur_sup = str(getattr(engine, "support_bond", "") or "").strip()

        boss_plan_sup = None
        try:
            from core.decision.boss_counter import evaluate_match_boss_plan

            boss_plan_sup = evaluate_match_boss_plan(current_plane=0, data_path=getattr(engine, "data_path", None))
        except Exception:
            boss_plan_sup = None

        def _boss_sup_bonus(b: str) -> float:
            if boss_plan_sup is None or not boss_plan_sup.has_active_bosses:
                return 0.0
            return boss_plan_sup.get_bond_adjustment(b) * 0.15

        def _soft_rank_score(b: str) -> float:
            overlap_soft = 0.60 if b in overlapping_set else 0.0
            return (
                float(board_counts.get(b, 0)) * 1.0
                + float(bench_shop_counts.get(b, 0)) * 0.45
                + min(1.5, float(model_sup_votes.get(b, 0.0)))
                + overlap_soft
                + _boss_sup_bonus(b)
            )

        ranked = sorted(
            eligible,
            key=lambda b: (
                _soft_rank_score(b),
                float(board_counts.get(b, 0)),
                1 if b in overlapping_set else 0,
                float(model_sup_votes.get(b, 0.0)),
                len(mb_members & bond_members.get(b, frozenset())),
                engine.get_bond_base_weight(b),
                1 if b == cur_sup else 0,
            ),
            reverse=True,
        )

        # 收敛副羁绊：删除「备战席/商店刷出即算副羁绊」的泛滥条件，仅保留三类精选——
        # ① 场上已形成数量 (>=1)；② 与主羁绊有基础交集且阵容模型强共识 (>=0.50)；
        # ③ 首领硬克制必需的辅助羁绊。最终收敛至 Top-3，杜绝一局挂满 9 个副羁绊白拿加分。
        chosen_list = [
            b for b in ranked
            if (
                board_counts.get(b, 0) >= 1
                or (b in overlapping_set and float(model_sup_votes.get(b, 0.0)) >= 0.50)
                or (boss_plan_sup is not None and boss_plan_sup.get_bond_adjustment(b) >= 6.0)
            )
        ]
        if not chosen_list:
            chosen_list = [ranked[0]]
        chosen_list = chosen_list[:3]

        if auto_commit:
            engine.support_bonds = list(chosen_list)
            engine.support_bond = chosen_list[0]
            engine.secondary_bonds = list(chosen_list)
        return chosen_list

    @staticmethod
    def derive_support_bond(
        engine: Any,
        field_characters: Sequence[Any] = (),
        auto_commit: bool = True,
    ) -> str:
        """向后兼容入口：返回首选辅助羁绊，同时提交全部不限个数的 `support_bonds`。"""
        chosen_list = SynergyAndRoleRules.derive_support_bonds(
            engine,
            field_characters=field_characters,
            auto_commit=auto_commit,
        )
        return chosen_list[0] if chosen_list else ""

    @staticmethod
    def roll_secondary_bond(
        engine: Any,
        field_characters: Sequence[Any] = (),
        auto_commit: bool = True,
    ) -> List[str]:
        return SynergyAndRoleRules.derive_support_bonds(
            engine,
            field_characters=field_characters,
            auto_commit=auto_commit,
        )

    @staticmethod
    def get_effective_bond_weight(engine: Any, bond_name: str, settings: Any = None) -> float:
        cfg = settings or GLOBAL_SETTINGS
        if not bond_name:
            return 1.0
        if bond_name in engine.client_override_bonds:
            return cfg.bench.client_override_bond_weight

        base_w = engine._bond_base_weights.get(bond_name, 1.0)
        return round(float(base_w), 4)

    @staticmethod
    def get_main_bond_carries(
        engine: Any,
        bond_name: Optional[str] = None,
        settings: Any = None,
    ) -> Tuple[str, ...]:
        """获取指定主羁绊（默认 engine.main_bond）对应的核心主 C 角色列表。"""
        cfg = settings or GLOBAL_SETTINGS
        target_bond = str(
            bond_name if bond_name is not None else getattr(engine, "main_bond", "") or ""
        ).strip()
        if not target_bond:
            return ()

        # 1. 优先查 Settings / season_rules.yaml 外置显式配置
        cfg_map = getattr(cfg.bench, "bond_main_carries", None)
        if isinstance(cfg_map, Mapping) and target_bond in cfg_map:
            raw_list = cfg_map.get(target_bond) or ()
            cleaned = tuple(dict.fromkeys(str(r).strip() for r in raw_list if str(r).strip()))
            if cleaned:
                return cleaned

        try:
            rules = fetch_data_repository(getattr(engine, "data_path", None)).get_season_rules()
            bmc = rules.get("bond_main_carries") if isinstance(rules, dict) else None
            if isinstance(bmc, dict) and target_bond in bmc and isinstance(bmc[target_bond], list):
                cleaned = tuple(dict.fromkeys(str(r).strip() for r in bmc[target_bond] if str(r).strip()))
                if cleaned:
                    return cleaned
        except Exception:
            pass

        # 2. 兜底动态推算：该羁绊下非特殊实体的最高费「输出」标签角色（无输出标签则取最高费成员）
        trait_reg = get_trait_registry()
        char_bonds = getattr(engine, "_char_bonds", {}) or {}
        char_costs = getattr(engine, "_char_costs", {}) or {}
        char_tags = getattr(engine, "_char_tags", {}) or {}
        dps_members: List[Tuple[int, str]] = []
        all_members: List[Tuple[int, str]] = []
        for cname, blist in char_bonds.items():
            if target_bond not in (blist or ()):
                continue
            if trait_reg.is_protected_from_sell(cname):
                continue
            cost_val = int(char_costs.get(cname, 0) or 0)
            all_members.append((cost_val, cname))
            tags = char_tags.get(cname) or ()
            if "输出" in tags:
                dps_members.append((cost_val, cname))

        pool = dps_members if dps_members else all_members
        if not pool:
            return ()
        max_cost = max(c for c, _ in pool)
        return tuple(sorted(name for c, name in pool if c == max_cost))

    @staticmethod
    def is_main_bond_carry(engine: Any, role_name: str, settings: Any = None) -> bool:
        """判定角色是否为当前主羁绊的核心主 C。"""
        if not getattr(engine, "main_bond", ""):
            return False
        raw = str(role_name or "").strip()
        if not raw or raw == "empty":
            return False
        resolved = engine.resolve_role_name(raw) or raw
        if not resolved:
            return False
        carries = SynergyAndRoleRules.get_main_bond_carries(engine, engine.main_bond, settings=settings)
        if not carries:
            return False
        res_norm = normalize_name_key(resolved)
        for c_name in carries:
            c_res = engine.resolve_role_name(c_name) or c_name
            if resolved == c_res or (res_norm and res_norm == normalize_name_key(c_res)):
                return True
        return False

    @staticmethod
    def calculate_role_score(engine: Any, role_name: str, settings: Any = None) -> float:
        core_score, explicit_bonus = SynergyAndRoleRules._calculate_role_score_parts(
            engine, role_name, settings=settings
        )
        if core_score <= 0.0 and explicit_bonus <= 0.0:
            return 0.0
        return round(max(0.0, core_score + explicit_bonus), 4)

    @staticmethod
    def _calculate_role_score_parts(
        engine: Any, role_name: str, settings: Any = None
    ) -> Tuple[float, float]:
        cfg = settings or GLOBAL_SETTINGS
        raw_input = str(role_name or "").strip()
        resolved = engine.resolve_role_name(raw_input)
        if not resolved or resolved == "empty":
            return (0.0, 0.0)
        if engine._is_role_forbidden_override(raw_input, resolved):
            return (0.0, 0.0)

        base_score = engine._char_base_scores.get(resolved, cfg.bench.default_base_score)
        # 星神★阿哈（虚照）按普通角色处理；仅当场上触发【欢愉】羁绊（欢愉角色数 >= 2）时将其权重分拉至 130
        if resolved == "星神★阿哈":
            live_counts = getattr(engine, "_live_field_bond_counts", None) or {}
            elation_cnt = int(live_counts.get("欢愉", 0) or 0)
            if elation_cnt < 2 and getattr(engine, "_active_synergies", None):
                syn_el = engine._active_synergies.get("欢愉")
                if syn_el is not None:
                    elation_cnt = max(
                        elation_cnt,
                        int(
                            getattr(syn_el, "count", 0)
                            if not isinstance(syn_el, dict)
                            else (syn_el.get("count", 0) or 0)
                        ),
                    )
            if elation_cnt >= 2:
                base_score = max(float(base_score), 130.0)
        bonds = engine._get_effective_role_bonds(resolved, raw_input=raw_input)
        has_main_bond = bool(engine.main_bond and engine.main_bond in bonds)
        has_override_bond = bool(engine.client_override_bonds and any(b in engine.client_override_bonds for b in bonds))

        product = 1.0
        for b in bonds:
            w = engine.get_effective_bond_weight(b)
            if w > 0:
                if has_main_bond and b != engine.main_bond and w < 1.0:
                    w = 1.0
                product *= w

        if not has_main_bond and not has_override_bond and engine.main_bond:
            product = min(product, 1.8)

        final_score = base_score * product
        # 羁绊适度加权（不夸张）：主要【主攻】羁绊(+35) + 任意激活的交叉【辅助】羁绊(+25，多辅助命中仅记一次防止膨胀)；其余角色按权重分判定
        if has_main_bond:
            final_score += float(getattr(cfg.bench, "main_bond_role_bonus", 35.0))
        active_support_bonds = SynergyAndRoleRules.get_active_support_bonds(engine)
        if active_support_bonds and any(b in active_support_bonds for b in bonds):
            final_score += float(getattr(cfg.bench, "support_bond_role_bonus", 25.0))
        if SynergyAndRoleRules.is_main_bond_carry(engine, resolved, settings=cfg):
            final_score += float(getattr(cfg.bench, "main_bond_carry_bonus", 65.0))
        explicit_override_bonus = 0.0
        if resolved in engine.client_override_characters or raw_input in engine.client_override_characters:
            explicit_override_bonus += float(cfg.bench.client_override_char_bonus)

        # 本局位面首领机制克制软调权（仅当 GLOBAL_MATCH_STATE.match_bosses 非空时生效）
        try:
            from core.decision.boss_counter import evaluate_match_boss_plan

            boss_plan_r = evaluate_match_boss_plan(current_plane=0, data_path=getattr(engine, "data_path", None))
            if boss_plan_r.has_active_bosses:
                final_score += boss_plan_r.get_role_adjustment(resolved)
                if boss_plan_r.need_healer and "治疗" in bonds:
                    final_score += 8.0
        except Exception:
            pass

        ov = engine.special_overrides
        if ov is not None:
            mults = getattr(ov, "role_score_multipliers", None) or {}
            m_val = mults.get(resolved)
            if m_val is None and raw_input and raw_input != resolved:
                m_val = mults.get(raw_input)
            if m_val is not None:
                final_score *= float(m_val)

            bonuses = getattr(ov, "role_score_bonuses", None) or {}
            b_val = bonuses.get(resolved)
            if b_val is None and raw_input and raw_input != resolved:
                b_val = bonuses.get(raw_input)
            if b_val is not None:
                final_score += float(b_val)

            if engine._is_role_preferred_override(raw_input, resolved):
                explicit_override_bonus += 200.0

        # 消费统一规则总线的 bond_biases（多羁绊卡取 max 避免无限累加）与 cost_tier_bonuses
        amr = getattr(engine, "active_match_rules", None)
        combat_ov = (getattr(ov, "combat_bidding_overrides", None) or {}) if ov is not None else {}
        rule_bond_biases = (
            getattr(amr, "bond_biases", None)
            if amr is not None and getattr(amr, "bond_biases", None)
            else combat_ov.get("bond_biases")
        )
        if isinstance(rule_bond_biases, dict) and bonds:
            matched_biases: List[float] = []
            for b in bonds:
                if b in rule_bond_biases:
                    try:
                        matched_biases.append(float(rule_bond_biases[b]))
                    except (TypeError, ValueError):
                        pass
            if matched_biases:
                final_score += max(matched_biases)

        rule_cost_bonuses = (
            getattr(amr, "cost_tier_bonuses", None)
            if amr is not None and getattr(amr, "cost_tier_bonuses", None)
            else combat_ov.get("cost_tier_bonuses")
        )
        if isinstance(rule_cost_bonuses, dict):
            unit_cost = int(engine._char_costs.get(resolved, 0) or 0)
            if unit_cost > 0:
                c_bonus = rule_cost_bonuses.get(unit_cost, rule_cost_bonuses.get(str(unit_cost)))
                if c_bonus is not None:
                    try:
                        final_score += float(c_bonus)
                    except (TypeError, ValueError):
                        pass

        return (max(0.0, float(final_score)), float(explicit_override_bonus))

    @staticmethod
    def is_designated_high_cost_support(engine: Any, role_name: str, settings: Any = None) -> bool:
        cfg = settings or GLOBAL_SETTINGS
        raw_input = str(role_name or "").strip()
        if not raw_input or raw_input == "empty":
            return False

        configured: Set[str] = {
            str(r).strip() for r in engine.high_cost_support_roles if str(r).strip()
        }
        for r in getattr(cfg.bench, "high_cost_support_roles", ()) or ():
            s = str(r).strip()
            if s:
                configured.add(s)
        if not configured:
            return False

        std_name = engine.resolve_role_name(raw_input) or raw_input
        if raw_input in configured or std_name in configured:
            return True

        raw_norm = normalize_name_key(raw_input)
        std_norm = normalize_name_key(std_name)
        for entry in configured:
            entry_std = engine.resolve_role_name(entry) or entry
            if entry_std == std_name:
                return True
            entry_norm = normalize_name_key(entry)
            entry_std_norm = normalize_name_key(entry_std)
            if raw_norm and raw_norm in (entry_norm, entry_std_norm):
                return True
            if std_norm and std_norm in (entry_norm, entry_std_norm):
                return True
        return False

    @staticmethod
    def evaluate_personalized_role_score(
        engine: Any,
        role_name: str,
        stage: str = "mid",
        is_transition_carry: bool = False,
        settings: Any = None,
    ) -> float:
        inst_calc = getattr(engine, "__dict__", {}).get("calculate_role_score")
        if callable(inst_calc):
            core_score = float(inst_calc(role_name))
            explicit_override_bonus = 0.0
        else:
            core_score, explicit_override_bonus = SynergyAndRoleRules._calculate_role_score_parts(
                engine, role_name, settings=settings
            )
        if core_score <= 0.0 and explicit_override_bonus <= 0.0:
            return 0.0

        raw_input = str(role_name or "").strip()
        std_name = engine.resolve_role_name(raw_input)
        cost = int(engine._char_costs.get(std_name, 1) or 1)
        bonds = engine._get_effective_role_bonds(std_name, raw_input=raw_input)

        score = float(core_score)
        rm = engine.runtime_modifiers
        if rm is not None:
            cost_tier_bonus = getattr(rm, "cost_tier_bonus", None)
            if isinstance(cost_tier_bonus, dict):
                score += float(
                    cost_tier_bonus.get(cost, cost_tier_bonus.get(str(cost), 0.0)) or 0.0
                )
            bond_bonus = getattr(rm, "bond_bonus", None)
            if isinstance(bond_bonus, dict) and bonds:
                matched_rm_bonuses = [float(bond_bonus.get(b, 0.0) or 0.0) for b in bonds if b in bond_bonus]
                if matched_rm_bonuses:
                    score += max(matched_rm_bonuses)

        stage_norm = str(stage or "mid").strip().lower()
        is_designated_support = SynergyAndRoleRules.is_designated_high_cost_support(
            engine, raw_input, settings=settings
        )
        if (stage_norm == "late" or bool(getattr(rm, "suppress_reroll_below_target", False))) and rm is not None:
            support_bonus = float(getattr(rm, "high_cost_support_bonus", 0.0) or 0.0)
            if support_bonus != 0.0 and is_designated_support:
                score += support_bonus

        # 账号乘区仅作用于基础分与体系分；显式 preferred_roles / 心愿单加分置于乘区之后防压垮
        if engine.account_profile is not None:
            mult = float(
                engine.account_profile.compute_account_multiplier(
                    std_name,
                    is_transition_carry=is_transition_carry,
                    is_high_cost_support=is_designated_support,
                )
            )
            score *= mult

        score += explicit_override_bonus
        return round(max(0.0, score), 4)

    @staticmethod
    def get_lineup_commitment_score_delta(engine: Any, role_name: str) -> float:
        """单主 C 强锁定的统一评分增量：唯一主 C 稳定加权 + 无关外部纯主 C 温和压制。

        业务口径：唯一指定主 C 不代表其他带主 C 定位的角色不能上；
        只要该角色在目标核心阵容内、或与主 C/主羁绊存在羁绊交集，就绝不被压制。
        """
        raw = str(role_name or "").strip()
        if not raw or raw == "empty":
            return 0.0
        if getattr(engine, "lineup_commitment", None) is None:
            return 0.0
        getter = getattr(engine, "get_locked_primary_carry", None)
        primary = str(getter() or "").strip() if callable(getter) else ""
        if not primary:
            return 0.0
        delta = 0.0
        checker = getattr(engine, "is_locked_primary_carry", None)
        if callable(checker):
            try:
                is_primary = bool(checker(raw))
            except Exception:
                is_primary = False
        else:
            resolved = engine.resolve_role_name(raw) or raw
            is_primary = normalize_name_key(resolved) == normalize_name_key(primary)
        if is_primary:
            return LOCKED_PRIMARY_CARRY_SCORE_BONUS
        try:
            role_types = tuple(engine.get_character_role_types(raw) or ())
        except Exception:
            role_types = ()
        if "主c" not in role_types:
            return 0.0
        unrelated_checker = getattr(engine, "is_unrelated_external_carry", None)
        if callable(unrelated_checker):
            try:
                if bool(unrelated_checker(raw)):
                    delta -= UNRELATED_EXTERNAL_CARRY_SCORE_PENALTY
            except Exception:
                delta = 0.0
        return delta

    @staticmethod
    def evaluate_unified_role_score(
        engine: Any,
        role_name: str,
        *,
        stage: str = "mid",
        ml_bonus: float = 0.0,
        ml_weight: float = 1.0,
        extra_bonus: float = 0.0,
        settings: Any = None,
    ) -> float:
        """买/卖/替/主角光环统一基础评估入口，降低临界补缺卡抖动。"""
        if (
            getattr(engine, "runtime_modifiers", None) is not None
            or getattr(engine, "account_profile", None) is not None
            or getattr(engine, "tempo_mode", "auto") != "auto"
        ):
            if hasattr(engine, "evaluate_personalized_role_score"):
                base = float(engine.evaluate_personalized_role_score(role_name, stage=stage))
            else:
                base = SynergyAndRoleRules.evaluate_personalized_role_score(
                    engine, role_name, stage=stage, settings=settings
                )
        else:
            if hasattr(engine, "calculate_role_score"):
                base = float(engine.calculate_role_score(role_name))
            else:
                base = SynergyAndRoleRules.calculate_role_score(
                    engine, role_name, settings=settings
                )
        if base <= 0.0:
            return 0.0
        total = float(base) + float(extra_bonus) + float(ml_bonus) * float(ml_weight)
        total += SynergyAndRoleRules.get_lineup_commitment_score_delta(engine, role_name)
        return round(max(0.0, total), 4)

    @staticmethod
    def is_qualified_support(engine: Any, role_name: str, settings: Any = None) -> bool:
        cfg = settings or GLOBAL_SETTINGS
        if not role_name or role_name == "empty" or not engine.is_known_character(role_name):
            return False
        if engine._is_role_forbidden_override(role_name):
            return False
        bonds = engine._get_effective_role_bonds(role_name, raw_input=role_name)
        if engine.main_bond and engine.main_bond in bonds:
            return False

        score = engine._score_role_effective(role_name)
        if (
            engine.secondary_bonds
            and any(sb in bonds for sb in engine.secondary_bonds)
            and score > cfg.bench.support_secondary_score_threshold
        ):
            return True
        return score > cfg.bench.support_score_threshold

    @staticmethod
    def get_protected_support_names(
        engine: Any,
        field_units: Sequence[Any],
        bench_units: Sequence[Any],
    ) -> Set[str]:
        candidates: List[Tuple[float, str, str]] = []
        for u in list(field_units or []) + list(bench_units or []):
            if engine.is_placeholder_unit(u):
                continue
            raw_name = engine._extract_unit_raw_name(u)
            if raw_name and raw_name != "empty" and engine.is_qualified_support(raw_name):
                std_name = engine.resolve_role_name(raw_name) or raw_name
                candidates.append((engine._score_role_effective(raw_name), raw_name, std_name))

        candidates.sort(key=lambda x: x[0], reverse=True)
        protected: Set[str] = set()
        chosen_std: Set[str] = set()
        for _, raw_name, std_name in candidates:
            if std_name in chosen_std or len(chosen_std) < engine.max_support_units:
                chosen_std.add(std_name)
                protected.add(raw_name)
                protected.add(std_name)
        return protected

    @staticmethod
    def get_role_position_type(engine: Any, role_name: str) -> str:
        role_name = engine.resolve_role_name(role_name)
        if not role_name:
            return "前后排"
        raw_pos = str(engine._char_positions.get(role_name, "")).strip()
        if raw_pos in ("前后排", "前后", "FLEXIBLE", "DUAL_ROLE") or ("前" in raw_pos and "后" in raw_pos):
            return "前后排"
        if "前" in raw_pos or raw_pos == "FRONT_ONLY":
            return "前排"
        if "后" in raw_pos or raw_pos == "BACK_ONLY":
            return "后排"
        return "前后排"

    @staticmethod
    def get_spend_willingness(
        engine: Any,
        gold: int,
        field_units: Optional[Sequence[Any]] = None,
        *,
        extra_weight: float = 0.0,
        weight_multiplier: float = 1.0,
        min_gold_override: Optional[int] = None,
        interest_cap_override: Optional[int] = None,
        hp: Optional[int] = None,
        stage: Optional[str] = None,
        max_pop: Optional[int] = None,
        intent: str = "roll",
        stage_schedule: Optional[Dict[str, Any]] = None,
    ) -> float:
        eff_min_gold = min_gold_override if min_gold_override is not None else engine.get_effective_gold_floor()
        eff_int_cap = (
            interest_cap_override
            if interest_cap_override is not None
            else engine._resolve_interest_cap_override_arg()
        )
        return _global_get_spend_willingness(
            gold,
            field_units=field_units,
            main_bond=engine.main_bond,
            get_character_bonds=engine._get_effective_role_bonds,
            extract_unit_name=engine._extract_unit_raw_name,
            extra_weight=extra_weight,
            weight_multiplier=weight_multiplier,
            min_gold_override=eff_min_gold,
            interest_cap_override=eff_int_cap,
            hp=hp,
            stage=stage,
            max_pop=max_pop,
            intent=intent,
            stage_schedule=stage_schedule,
        )

    @staticmethod
    def check_gold_intention(
        engine: Any,
        gold: int,
        field_units: Optional[Sequence[Any]] = None,
        *,
        extra_weight: float = 0.0,
        weight_multiplier: float = 1.0,
        min_gold_override: Optional[int] = None,
        interest_cap_override: Optional[int] = None,
        hp: Optional[int] = None,
        stage: Optional[str] = None,
        max_pop: Optional[int] = None,
        intent: str = "roll",
        stage_schedule: Optional[Dict[str, Any]] = None,
    ) -> bool:
        eff_min_gold = min_gold_override if min_gold_override is not None else engine.get_effective_gold_floor()
        eff_int_cap = (
            interest_cap_override
            if interest_cap_override is not None
            else engine._resolve_interest_cap_override_arg()
        )
        return _global_check_gold_intention(
            gold,
            field_units=field_units,
            main_bond=engine.main_bond,
            get_character_bonds=engine._get_effective_role_bonds,
            extract_unit_name=engine._extract_unit_raw_name,
            extra_weight=extra_weight,
            weight_multiplier=weight_multiplier,
            min_gold_override=eff_min_gold,
            interest_cap_override=eff_int_cap,
            hp=hp,
            stage=stage,
            max_pop=max_pop,
            intent=intent,
            stage_schedule=stage_schedule,
        )


__all__ = [
    "SynergyAndRoleRules",
    "get_effective_role_bonds",
    "is_special_protected_unit",
    "normalize_name_key",
]
