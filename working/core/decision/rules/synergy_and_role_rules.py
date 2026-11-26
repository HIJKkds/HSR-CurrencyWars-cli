# -*- coding: utf-8 -*-
"""
core/decision/rules/synergy_and_role_rules.py - Layer III synergy derivation,
role scoring, support qualification, and economy-willingness business rules.
"""
from __future__ import annotations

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
_NAME_SEPARATORS_RE = re.compile(r"[·&・\s]+")

_NON_CHARACTER_LABELS = frozenset({
    "jb", "金币", "empty", "empty1", "empty2", "empty3", "empty4", "empty5", "空", "limao",
})


def normalize_name_key(name: Any) -> str:
    """Normalize character/bond name key by stripping separators and lowercasing."""
    if name is None:
        return ""
    return _NAME_SEPARATORS_RE.sub("", str(name)).strip().lower()


_NON_CHARACTER_LABEL_KEYS = frozenset(normalize_name_key(x) for x in _NON_CHARACTER_LABELS)


def is_special_protected_unit(unit: Any, role_name: str = "") -> bool:
    """Return True if unit is a protected special entity (e.g. 星神★阿哈) forbidden from sell."""
    if isinstance(unit, dict) and unit.get("is_special_entity"):
        return True
    if unit is not None and getattr(unit, "is_special_entity", False):
        return True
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
        if bonds_data and isinstance(bonds_data, list):
            for b in bonds_data:
                bname = b.get("name", "").strip() if isinstance(b, dict) else ""
                if bname:
                    engine._bond_base_weights[bname] = float(b.get("base_weight", 1.0))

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
            if keys & grp:
                keys |= grp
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
    def roll_main_bond(engine: Any, candidates: Optional[Sequence[str]] = None, settings: Any = None) -> str:
        cfg = settings or GLOBAL_SETTINGS
        pool = list(candidates if candidates is not None else cfg.bench.candidate_main_bonds)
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
        if engine.client_override_bonds:
            engine.main_bond = next(iter(engine.client_override_bonds))
            engine.roll_secondary_bond(field_units or [], auto_commit=True)
            return engine.main_bond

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
                    if bv > 0.0:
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
    def roll_secondary_bond(
        engine: Any,
        field_characters: Sequence[Any] = (),
        auto_commit: bool = True,
    ) -> List[str]:
        sec_counts: Dict[str, int] = {}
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
            for b in engine.get_character_bonds(raw_name):
                if b and b != engine.main_bond and engine.get_bond_base_weight(b) > 0:
                    sec_counts[b] = sec_counts.get(b, 0) + 1

        sorted_sec = sorted(
            sec_counts.keys(),
            key=lambda k: (sec_counts[k], engine.get_bond_base_weight(k)),
            reverse=True,
        )
        rolled = sorted_sec[:2]
        if auto_commit:
            engine.secondary_bonds = list(rolled)
        return rolled

    @staticmethod
    def get_effective_bond_weight(engine: Any, bond_name: str, settings: Any = None) -> float:
        cfg = settings or GLOBAL_SETTINGS
        if not bond_name:
            return 1.0
        if bond_name in engine.client_override_bonds:
            return cfg.bench.client_override_bond_weight

        base_w = engine._bond_base_weights.get(bond_name, 1.0)
        if engine.main_bond and bond_name == engine.main_bond:
            return round(base_w * cfg.bench.main_bond_multiplier, 4)
        if engine.secondary_bonds and bond_name in engine.secondary_bonds:
            return round(base_w * cfg.bench.secondary_bond_multiplier, 4)
        return round(base_w, 4)

    @staticmethod
    def calculate_role_score(engine: Any, role_name: str, settings: Any = None) -> float:
        cfg = settings or GLOBAL_SETTINGS
        raw_input = str(role_name or "").strip()
        resolved = engine.resolve_role_name(raw_input)
        if not resolved or resolved == "empty":
            return 0.0
        if engine._is_role_forbidden_override(raw_input, resolved):
            return 0.0

        base_score = engine._char_base_scores.get(resolved, cfg.bench.default_base_score)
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
        if resolved in engine.client_override_characters or raw_input in engine.client_override_characters:
            final_score += cfg.bench.client_override_char_bonus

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
                final_score += 200.0

        # 消费统一规则总线的 bond_biases 与 cost_tier_bonuses（概念股/费用体系加权）
        amr = getattr(engine, "active_match_rules", None)
        combat_ov = (getattr(ov, "combat_bidding_overrides", None) or {}) if ov is not None else {}
        rule_bond_biases = (
            getattr(amr, "bond_biases", None)
            if amr is not None and getattr(amr, "bond_biases", None)
            else combat_ov.get("bond_biases")
        )
        if isinstance(rule_bond_biases, dict) and bonds:
            for b in bonds:
                if b in rule_bond_biases:
                    try:
                        final_score += float(rule_bond_biases[b])
                    except (TypeError, ValueError):
                        pass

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

        return round(max(0.0, final_score), 4)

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
        base_score = engine.calculate_role_score(role_name)
        if base_score <= 0.0:
            return 0.0

        raw_input = str(role_name or "").strip()
        std_name = engine.resolve_role_name(raw_input)
        cost = int(engine._char_costs.get(std_name, 1) or 1)
        bonds = engine._get_effective_role_bonds(std_name, raw_input=raw_input)

        score = float(base_score)
        rm = engine.runtime_modifiers
        if rm is not None:
            cost_tier_bonus = getattr(rm, "cost_tier_bonus", None)
            if isinstance(cost_tier_bonus, dict):
                score += float(
                    cost_tier_bonus.get(cost, cost_tier_bonus.get(str(cost), 0.0)) or 0.0
                )
            bond_bonus = getattr(rm, "bond_bonus", None)
            if isinstance(bond_bonus, dict) and bonds:
                for b in bonds:
                    score += float(bond_bonus.get(b, 0.0) or 0.0)

        eff_tempo = (
            engine.tempo_mode
            if engine.tempo_mode != "auto"
            else str(getattr(rm, "tempo_mode", "auto") if rm is not None else "auto")
        )
        stage_norm = str(stage or "mid").strip().lower()
        is_designated_support = SynergyAndRoleRules.is_designated_high_cost_support(
            engine, raw_input, settings=settings
        )
        if (stage_norm == "late" or bool(getattr(rm, "suppress_reroll_below_target", False))) and rm is not None:
            support_bonus = float(getattr(rm, "high_cost_support_bonus", 0.0) or 0.0)
            if support_bonus != 0.0 and is_designated_support:
                score += support_bonus

        if engine.account_profile is not None:
            mult = float(
                engine.account_profile.compute_account_multiplier(
                    std_name,
                    is_transition_carry=is_transition_carry,
                    is_high_cost_support=is_designated_support,
                )
            )
            score *= mult

        return round(max(0.0, score), 4)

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
