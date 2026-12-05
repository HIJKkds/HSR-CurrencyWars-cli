# -*- coding: utf-8 -*-
"""Layer III synergy derivation, role scoring, support qualification and economy-willingness rules."""
from __future__ import annotations

import inspect
import logging
import random
import re
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from core.decision._duck import _get, _int
from core.decision.economy_willingness import (
    check_gold_intention as _global_check_gold_intention,
    get_spend_willingness as _global_get_spend_willingness,
)
from core.decision.mechanics._repo import fetch_data_repository
from core.decision.mechanics.equipment_catalog import is_clickable_special_item, is_functional_item
from core.decision.mechanics.traits import get_trait_registry
from core.settings import GLOBAL_SETTINGS, extract_slot_role_name

logger = logging.getLogger("SynergyAndRoleRules")

_SUFFIX_RE = re.compile(r"(_v\d+|_low|_high|-card|\.png|\.jpg)$", re.IGNORECASE); _NAME_SEPARATORS_RE = re.compile(r"[·•&・\s]+")

_NON_CHARACTER_LABELS = frozenset({ "jb", "金币", "empty", "empty1", "empty2", "empty3", "empty4", "empty5", "空", "limao", })

# 单主 C 强锁定：唯一主 C 稳定核心加权 / 无关外部纯主 C 温和压制（同体系主 C 定位角色不受压制）
LOCKED_PRIMARY_CARRY_SCORE_BONUS: float = 18.0; UNRELATED_EXTERNAL_CARRY_SCORE_PENALTY: float = 10.0

def _safe(fn: Callable[..., Any], *args: Any, default: Any = None, **kwargs: Any) -> Any:
    try: return fn(*args, **kwargs)
    except Exception: return default

#: load_data_weights() 起始必须整体清空的数据字典（避免跨赛季/重载后的脏数据残留）
_DATA_DICT_ATTRS: Tuple[str, ...] = (
    "_alias_map", "_char_base_scores", "_char_costs", "_char_positions", "_char_tags", "_char_bonds",
    "_char_bonds_set", "_bond_types", "_bond_members", "_bond_base_weights", "_norm_char_map",
    "_name_token_index", "_char_role_types", "_resolve_cache", "_same_char_keys_cache", "_known_char_cache",
    "_main_bond_roles_cache",
)

#: 含数据字典的缓存清理（dict 就地 clear，非 dict 则重建为空 dict）
def _clear_data_dicts(engine: Any) -> None:
    for attr in _DATA_DICT_ATTRS:
        current = getattr(engine, attr, None)
        if isinstance(current, dict):
            current.clear()
        else:
            setattr(engine, attr, {})

def _engine_cache_lock(engine: Any) -> Any:
    """策略引擎缓存锁（无锁对象时退化为空上下文，保持向后兼容）。"""
    lock = getattr(engine, "_cache_lock", None)
    return lock if lock is not None else nullcontext()

def normalize_name_key(name: Any) -> str:
    if name is None: return ""
    return _NAME_SEPARATORS_RE.sub("", str(name)).strip().lower()

_NON_CHARACTER_LABEL_KEYS = frozenset(normalize_name_key(x) for x in _NON_CHARACTER_LABELS)

def is_special_protected_unit(unit: Any, role_name: str = "") -> bool:
    raw = str(role_name or extract_slot_role_name(unit) or "").strip()
    if not raw: return False
    return get_trait_registry().is_protected_from_sell(raw)

@dataclass(frozen=True)
class RoleValueFacts:
    role_name: str = ""; std_name: str = ""; score: float = 0.0; buy_threshold: float = 0.0; fills_missing_roles: bool = False; is_sole_field_role_provider: bool = False
    is_locked_carry: bool = False; is_qualified_support: bool = False; is_wishlist: bool = False; has_main_bond: bool = False; has_support_bond: bool = False
    is_protected_support: bool = False; is_protected_sustain: bool = False; is_ov_protected: bool = False; is_on_field: bool = False; include_on_field: bool = True

@dataclass(frozen=True)
class RoleValueDecision:
    keep: bool = False; matched: Tuple[str, ...] = ()

# Ordered flag list: the same order feeds the matched-reason tuple (stable output).
_ROLE_VALUE_FLAGS: Tuple[str, ...] = (
    "is_locked_carry", "has_main_bond", "has_support_bond", "fills_missing_roles", "is_sole_field_role_provider",
    "is_wishlist", "is_protected_support", "is_protected_sustain", "is_ov_protected", "is_qualified_support",
)

class RoleValuePolicy:
    """The one judgement of whether a role is worth keeping / buying (shared by shop and combat prep)."""

    @staticmethod
    def evaluate(facts: RoleValueFacts) -> RoleValueDecision:
        matched: List[str] = [name for name in _ROLE_VALUE_FLAGS if bool(getattr(facts, name, False))]
        if float(facts.score or 0.0) > float(facts.buy_threshold or 0.0): matched.append("score")
        if bool(facts.include_on_field) and bool(facts.is_on_field): matched.append("on_field")
        return RoleValueDecision(keep=bool(matched), matched=tuple(matched))

    @staticmethod
    def is_worth_keeping(facts: RoleValueFacts) -> bool: return RoleValuePolicy.evaluate(facts).keep

def _collect_role_value_facts(engine: Any, role_name: Any, **overrides: Any) -> RoleValueFacts:
    raw = str(role_name or "").strip(); fields: Dict[str, Any] = {"role_name": raw, "std_name": raw}
    if raw and raw != "empty" and engine is not None:
        fields["std_name"] = _safe(engine.resolve_role_name, raw) or raw; fields["score"] = _safe(lambda: float(engine._score_role_effective(raw)), default=0.0)
        bonds = _safe(lambda: list(engine._get_effective_role_bonds(fields["std_name"] or raw, raw_input=raw)), default=[]); main_bond = str(getattr(engine, "main_bond", "") or "")
        fields["has_main_bond"] = bool(main_bond and main_bond in bonds); getter = getattr(engine, "get_active_support_bonds", None)
        support_bonds: Sequence[str] = _safe(lambda: tuple(getter() or ()), default=()) if callable(getter) else ()
        if not support_bonds:
            single = str(getattr(engine, "support_bond", "") or "").strip(); support_bonds = (single,) if single else ()
        fields["has_support_bond"] = bool(any(b in bonds for b in support_bonds)); qualifier = getattr(engine, "is_qualified_support", None)
        fields["is_qualified_support"] = bool(_safe(qualifier, raw, default=False)) if callable(qualifier) else False
    threshold = overrides.get("buy_threshold")
    if threshold is None:
        try: threshold = float(GLOBAL_SETTINGS.shop.buy_score_threshold)
        except (AttributeError, TypeError, ValueError): threshold = 0.0
    fields["buy_threshold"] = float(threshold or 0.0)
    for key, value in overrides.items():
        if value is None or key == "buy_threshold": continue
        if key in RoleValueFacts.__dataclass_fields__:
            if key in ("score", "buy_threshold"):
                fields[key] = float(value or 0.0)
            elif key in ("role_name", "std_name"):
                fields[key] = str(value)
            else: fields[key] = bool(value)
    return RoleValueFacts(**fields)

def compute_missing_role_gap_bonus(fills_missing_roles: Sequence[str], *, has_missing_sustain: bool = False, cost: int = 1, player_hp: int = 100, missing_role_bonus: float = 25.0,) -> float:
    if not fills_missing_roles: return 0.0
    bonus = float(missing_role_bonus) if float(missing_role_bonus or 0.0) > 0.0 else 0.0
    if has_missing_sustain:
        bonus += 8.0 * max(0, int(cost or 1) - 1)
        if int(player_hp if player_hp is not None else 100) < 60: bonus += 15.0
    return bonus

def evaluate_role_value_policy(engine: Any, role_name: Any, **overrides: Any) -> RoleValueDecision: return RoleValuePolicy.evaluate(_collect_role_value_facts(engine, role_name, **overrides))

def is_role_worth_keeping(engine: Any, role_name: Any, **overrides: Any) -> bool: return evaluate_role_value_policy(engine, role_name, **overrides).keep

def get_effective_role_bonds(
    role_name: str,
    *,
    base_bonds: Sequence[str],
    empowered_synergy_roles: Optional[Dict[str, Iterable[str]]] = None,
    raw_input: str = "",
    resolve_role_fn: Optional[Callable[[str], str]] = None,
    equipped_emblems: Optional[Dict[str, Iterable[str]]] = None,
) -> List[str]:
    bonds: List[str] = []; seen: Set[str] = set()
    for b in base_bonds or ():
        bs = str(b or "").strip()
        if bs and bs not in seen:
            seen.add(bs); bonds.append(bs)
    clean_std = str(role_name or "").strip(); clean_raw = str(raw_input or "").strip()
    resolved_std = (resolve_role_fn(clean_std) or clean_std) if (resolve_role_fn is not None and clean_std) else clean_std
    if empowered_synergy_roles:
        for b_name, rset in empowered_synergy_roles.items():
            b_clean = str(b_name or "").strip()
            if not b_clean or b_clean in seen or not rset: continue
            matched = bool( (clean_std and clean_std in rset) or (resolved_std and resolved_std in rset) or (clean_raw and clean_raw in rset) )
            if not matched and resolve_role_fn is not None and resolved_std: matched = any((resolve_role_fn(str(r)) or str(r).strip()) == resolved_std for r in rset)
            if matched:
                seen.add(b_clean); bonds.append(b_clean)

    def _role_key_match(key: Any) -> bool:
        ks = str(key or "").strip()
        if not ks: return False
        if ks in (clean_std, resolved_std, clean_raw): return True
        return bool(resolve_role_fn is not None and resolved_std and (resolve_role_fn(ks) or ks) == resolved_std)

    # 同步纳入场上角色当前穿戴星徽对应的羁绊（如佩戴 "追击星徽" 视为拥有 "追击" 羁绊）
    role_emblems: List[str] = []; em_source, fc_source = equipped_emblems, None
    if em_source is None:
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            em_source = getattr(GLOBAL_MATCH_STATE, "equipped_emblems", None); fc_source = getattr(GLOBAL_MATCH_STATE, "field_characters", None)
        except Exception:
            em_source = None
    if isinstance(em_source, Mapping):
        for rk, em_val in em_source.items():
            if not em_val: continue
            holders = (em_val,) if isinstance(em_val, str) else em_val
            if _role_key_match(rk):
                role_emblems.extend(str(e).strip() for e in holders if e)
            elif any(_role_key_match(h) for h in holders if h):
                # GLOBAL_MATCH_STATE.equipped_emblems stores {emblem_name: (role_name, ...)}
                em_key = str(rk or "").strip()
                if em_key: role_emblems.append(em_key)
    if isinstance(fc_source, Mapping):
        for rk, rec in fc_source.items():
            if _role_key_match(rk):
                equips = rec.get("equipments") if isinstance(rec, Mapping) else getattr(rec, "equipments", ()); role_emblems.extend(str(eq).strip() for eq in equips or () if eq)
    if not role_emblems: return bonds
    # 星徽 -> 赋予羁绊映射与「星徽」后缀统一走 DataRepository 预编译派生索引（单次 O(1) 查表）
    repo = _safe(fetch_data_repository); grant_map = _safe(repo.get_emblem_grant_map) if repo is not None else None
    emblem_grant_map: Mapping[str, str] = grant_map if isinstance(grant_map, Mapping) else {}; suffix = ""
    for em in role_emblems:
        bond_name = emblem_grant_map.get(em, "")
        if not bond_name:
            if not suffix:
                suffix = "星徽"
                if repo is not None: suffix = str(_safe(repo.get_emblem_suffix) or "").strip() or "星徽"
            if em.endswith(suffix): bond_name = em[: -len(suffix)].strip()
        if bond_name and bond_name not in ("阵营", "流派") and bond_name not in seen:
            seen.add(bond_name); bonds.append(bond_name)
    return bonds

def register_counted_role_bonds(engine: Any, role_name: Any, bonds: Iterable[str], bucket: Dict[str, Set[str]]) -> None:
    clean = str(role_name or "").strip()
    if not clean or not isinstance(bucket, dict): return
    bond_set = {str(b or "").strip() for b in (bonds or ()) if str(b or "").strip()}
    if not bond_set: return
    same_fn = getattr(engine, "_get_same_character_keys", None)
    same_keys = _safe(same_fn, clean, default=()) if callable(same_fn) else ()
    for key in {clean, normalize_name_key(clean)} | set(same_keys or ()):
        norm = normalize_name_key(key)
        if norm: bucket.setdefault(norm, set()).update(bond_set)

def count_synergy_extra_members(engine: Any, bond_name: str, syn_state: Any, counted_role_bonds: Optional[Mapping[str, Iterable[str]]] = None,) -> int:
    """星徽 + 通配符额外人数增量，绝不与角色有效羁绊双重计数（P0-2）。"""
    extra = max(0, _int(_get(syn_state, "wildcard_count", 0) or 0)); holders = [str(h or "").strip() for h in (_get(syn_state, "emblem_holders") or []) if str(h or "").strip()]
    if not holders: return extra
    counted = counted_role_bonds or {}
    if not counted: return extra + len(set(holders))
    bond = str(bond_name or "").strip()
    same_fn = getattr(engine, "_get_same_character_keys", None)
    for holder in holders:
        same_keys = _safe(same_fn, holder, default=()) if callable(same_fn) else ()
        keys = {holder, normalize_name_key(holder)} | set(same_keys or ())
        already = bool(bond) and any(
            probe and bond in (counted.get(probe) or ())
            for key in keys
            # 同时兼容「原始角色名」与「归一化角色键」两种登记口径
            for probe in (str(key or "").strip(), normalize_name_key(str(key or "").strip()))
        )
        if not already: extra += 1
    return extra

def _hook(obj: Any, name: str, *args: Any, default: Any = None) -> Any:
    fn = getattr(obj, name, None) if obj is not None else None; return _safe(fn, *args, default=default) if callable(fn) else default

def _optional_float(value: Any) -> Optional[float]:
    try: return float(value)
    except (TypeError, ValueError): return None

def _season_manager() -> Any:
    from core.season.manager import get_season_manager
    return get_season_manager()

def _boss_plan(engine: Any) -> Any:
    from core.decision.boss_counter import evaluate_match_boss_plan
    return evaluate_match_boss_plan(current_plane=0, data_path=getattr(engine, "data_path", None))

def _load_class_map(repo: Any, filename: str, key: str, valid: Sequence[str]) -> Dict[str, Tuple[str, ...]]:
    data = repo.get_json(filename, default=None); raw = data.get(key) if isinstance(data, dict) else None; out: Dict[str, Tuple[str, ...]] = {}
    for name, tlist in (raw.items() if isinstance(raw, dict) else ()):
        n = str(name or "").strip()
        if n and isinstance(tlist, list): out[n] = tuple(dict.fromkeys(str(t).strip() for t in tlist if str(t).strip() in valid))
    return out

def _unit_identity(engine: Any, unit: Any, *, require_known: bool = False) -> Optional[Tuple[str, str]]:
    raw = engine._extract_unit_raw_name(unit)
    if not raw or raw == "empty": return None
    if require_known and not engine.is_known_character(raw): return None
    if engine.is_placeholder_unit(unit): return None
    return raw, engine.resolve_role_name(raw)

def _field_bond_counts(engine: Any, field_units: Sequence[Any]) -> Tuple[Dict[str, int], Dict[str, Set[str]]]:
    """场上角色去重后的实时羁绊人数 + 「已通过有效羁绊计入」的羁绊表（供星徽去重判定复用）。"""
    counts: Dict[str, int] = {}; counted: Dict[str, Set[str]] = {}; seen: Set[str] = set()
    for u in field_units or ():
        ident = _unit_identity(engine, u, require_known=True)
        if ident is None: continue
        raw, std = ident
        if std in seen: continue
        seen.add(std); eff_bonds = engine._get_effective_role_bonds(std, raw_input=raw); register_counted_role_bonds(engine, std, eff_bonds, counted)
        for b in eff_bonds: counts[b] = counts.get(b, 0) + 1
    return counts, counted

def _score_candidate_bonds(engine: Any, field_units: Sequence[Any], bench_units: Optional[Sequence[Any]], cfg: Any, scores: Dict[str, float]) -> Tuple[Set[str], Dict[str, Set[str]]]:
    """按「场上 / 备战席」权重给候选主羁绊计分，同名英雄等价组只计一次。"""
    counted_root: Set[str] = set(); counted: Dict[str, Set[str]] = {}
    for units, weight, is_field in ((field_units or (), cfg.bench.field_bond_weight, True), (bench_units or (), cfg.bench.bench_bond_weight, False)):
        for u in units:
            ident = _unit_identity(engine, u, require_known=True)
            if ident is None: continue
            raw, std = ident; same_keys = engine._get_same_character_keys(std)
            if std in counted_root or (same_keys & counted_root): continue
            counted_root.add(std); counted_root |= same_keys; eff_bonds = engine._get_effective_role_bonds(std, raw_input=raw)
            if is_field: register_counted_role_bonds(engine, std, eff_bonds, counted)
            for b in eff_bonds:
                if b in scores: scores[b] += weight
    return counted_root, counted

def _locked_carry(engine: Any) -> str:
    val = str(_hook(engine, "get_locked_primary_carry", default="") or "").strip()
    if val: return val
    return str(_hook(getattr(engine, "lineup_commitment", None), "get_locked_primary_carry", default="") or "").strip()

def _commitment_main_bond(engine: Any) -> str: return str(_hook(getattr(engine, "lineup_commitment", None), "get_locked_main_bond", default="") or "").strip()

def _rule_lookup(amr: Any, attr: str, combat_ov: Mapping, key: str) -> Any:
    """统一规则总线取值口径：本局规则优先，特殊覆盖兜底。"""
    return (getattr(amr, attr, None) if amr is not None else None) or combat_ov.get(key)

def _max_tied(scores: Mapping[str, float]) -> Tuple[float, List[str]]:
    best = max(scores.values()); return best, [b for b, c in scores.items() if abs(c - best) < 1e-6]

def _dual_override_get(mapping: Mapping, resolved: str, raw_input: str) -> Any:
    val = mapping.get(resolved); return mapping.get(raw_input) if (val is None and raw_input and raw_input != resolved) else val

def _commit_support_bonds(engine: Any, chosen: List[str], auto_commit: bool) -> List[str]:
    if auto_commit:
        engine.support_bond = chosen[0] if chosen else ""; engine.support_bonds = list(chosen); engine.secondary_bonds = list(chosen)
    return chosen

def _willingness_kwargs(engine: Any, field_units: Optional[Sequence[Any]], extra_weight: float, weight_multiplier: float,
                        min_gold_override: Optional[int], interest_cap_override: Optional[int], hp: Optional[int],
                        stage: Optional[str], max_pop: Optional[int], intent: str, stage_schedule: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    eff_min_gold = min_gold_override if min_gold_override is not None else engine.get_effective_gold_floor()
    eff_int_cap = interest_cap_override if interest_cap_override is not None else engine._resolve_interest_cap_override_arg()
    return {
        "field_units": field_units, "main_bond": engine.main_bond,
        "get_character_bonds": engine._get_effective_role_bonds, "extract_unit_name": engine._extract_unit_raw_name,
        "extra_weight": extra_weight, "weight_multiplier": weight_multiplier,
        "min_gold_override": eff_min_gold, "interest_cap_override": eff_int_cap,
        "hp": hp, "stage": stage, "max_pop": max_pop, "intent": intent, "stage_schedule": stage_schedule,
    }

class SynergyAndRoleRules:

    @staticmethod
    def load_same_hero_equiv_groups() -> Tuple[frozenset[str], ...]:
        reg_groups = get_trait_registry().get_same_hero_equiv_groups()
        if reg_groups: return reg_groups
        try:
            groups = _season_manager().get_same_hero_equiv_groups()
            if groups: return groups
        except Exception as exc:
            logger.warning(f"从 SeasonAssetManager 加载同名英雄等价组失败: {exc}")
        return ()

    @staticmethod
    def load_default_high_cost_support_roles(settings: Any = None) -> Set[str]:
        cfg = settings or GLOBAL_SETTINGS; roles: Set[str] = {str(r).strip() for r in (getattr(cfg.bench, "high_cost_support_roles", ()) or ()) if str(r).strip()}
        season = _safe(lambda: list(fetch_data_repository().get_season_rules().get("high_cost_support_roles") or ()), default=[]); roles |= {str(r).strip() for r in season if str(r).strip()}
        manager = _safe(lambda: list(_season_manager().get_high_cost_support_roles()), default=[]); roles |= {str(r).strip() for r in manager if str(r).strip()}; return roles

    @classmethod
    def load_data_weights(cls, engine: Any, settings: Any = None) -> None:
        """加载全部角色/羁绊权重数据：起始全量清空数据字典，逐条记录容错解析。"""
        with _engine_cache_lock(engine):
            cls._load_data_weights_locked(engine, settings)

    @classmethod
    def _load_data_weights_locked(cls, engine: Any, settings: Any = None) -> None:
        cfg = settings or GLOBAL_SETTINGS
        staging = SimpleNamespace(**{attr: {} for attr in _DATA_DICT_ATTRS})
        loaded = cls.load_same_hero_equiv_groups()
        repo = fetch_data_repository(getattr(engine, "data_path", None)); raw_alias = _safe(repo.get_json, "character_alias.json", default=None)
        if isinstance(raw_alias, dict):
            for k, v in raw_alias.items():
                try: staging._alias_map[str(k).strip().lower()] = str(v).strip()
                except Exception as exc: logger.debug("跳过非法 alias 记录 %r: %s", k, exc)
        char_data = _safe(repo.get_json, "characters.json", default=None)
        if char_data and isinstance(char_data, (dict, list)):
            chars = char_data.get("characters", char_data.values()) if isinstance(char_data, dict) else char_data
            for c in chars:
                try: cls._ingest_character(staging, c, cfg)
                except Exception as exc: logger.warning("跳过非法角色记录（建议检查 characters.json）: %r | %s", c if isinstance(c, str) else type(c).__name__, exc)
        token_hits: Dict[str, Set[str]] = {}
        for canonical in staging._char_base_scores:
            tokens = [t for t in _NAME_SEPARATORS_RE.split(str(canonical)) if t]; canon_key = normalize_name_key(canonical)
            if len(tokens) < 2: continue
            for token in tokens:
                token_key = normalize_name_key(token)
                if len(token_key) >= 2 and token_key != canon_key: token_hits.setdefault(token_key, set()).add(str(canonical))
        staging._name_token_index = {k: sorted(v, key=lambda n: (len(n), n))[0] for k, v in token_hits.items()}; bonds_data = _safe(repo.get_json, "bonds.json", default=None)
        bond_members_acc: Dict[str, Set[str]] = {}
        for b in (bonds_data if isinstance(bonds_data, list) else ()) or ():
            try:
                if not isinstance(b, dict): continue
                bname = str(b.get("name", "")).strip()
                if not bname: continue
                try: staging._bond_base_weights[bname] = float(b.get("base_weight", 1.0))
                except (TypeError, ValueError) as exc: logger.debug("羁绊 %s 的 base_weight 非法，回退 1.0: %s", bname, exc)
                mset = bond_members_acc.setdefault(bname, set())
                for mem in (b.get("characters") or ()):
                    mn = (mem.get("name", "") if isinstance(mem, dict) else str(mem)).strip()
                    if mn: mset.add(mn)
            except Exception as exc: logger.warning("跳过非法羁绊记录: %s", exc)
        for cname, blist in staging._char_bonds.items():
            for bn in blist:
                if bn: bond_members_acc.setdefault(bn, set()).add(cname)
        staging._bond_members = {k: frozenset(v) for k, v in bond_members_acc.items()}; role_cls_map = _load_class_map(repo, "role_classifications.json", "roles", ("主c", "辅助", "生存"))
        for cname, tags in (getattr(staging, "_char_tags", {}) or {}).items():
            if cname in role_cls_map: continue
            inferred: List[str] = []
            if "输出" in tags: inferred.append("主c")
            if "辅助" in tags: inferred.append("辅助")
            if "治疗" in tags or "护盾" in tags: inferred.append("生存")
            role_cls_map[cname] = tuple(inferred)
        staging._char_role_types = role_cls_map; staging._bond_types = _load_class_map(repo, "bond_classifications.json", "bonds", ("主攻", "辅助", "陷阱"))
        if loaded: engine._same_hero_equiv_groups = loaded
        for attr in _DATA_DICT_ATTRS:
            setattr(engine, attr, getattr(staging, attr))

    @staticmethod
    def _ingest_character(engine: Any, record: Any, cfg: Any) -> None:
        """单条角色记录写入（任一字段非法只抛异常由调用方跳过该条，不影响其余角色）。"""
        if not isinstance(record, dict): return
        raw_name = record.get("name", "")
        name = str(raw_name or "").strip()
        if not name: return
        try: cost = int(record.get("cost", 1))
        except (TypeError, ValueError): cost = 1
        if cost < 0: cost = 1
        base = record.get("base_score")
        try: base_score = float(base) if base is not None else float(cfg.bench.cost_to_base_score.get(cost, cfg.bench.default_base_score))
        except (TypeError, ValueError): base_score = float(cfg.bench.default_base_score)
        engine._char_base_scores[name] = base_score
        engine._char_costs[name], engine._char_positions[name] = cost, str(record.get("position", "前后排") or "前后排")
        if not isinstance(getattr(engine, "_char_tags", None), dict): engine._char_tags = {}
        engine._char_tags[name] = [str(t).strip() for t in (record.get("tags") or []) if str(t).strip()]; engine._norm_char_map[normalize_name_key(name)] = name
        cid = str(record.get("id") or "").strip().lower()
        if cid: engine._alias_map[cid] = name
        engine._alias_map[name.lower()] = name
        for al in (record.get("aliases") or ()):
            alias_key = str(al).strip().lower()
            if alias_key: engine._alias_map[alias_key] = name
        b_list = [(mb.get("name", "") if isinstance(mb, dict) else str(mb)) for mb in (record.get("multi_bonds") or [])]; b_list = [b for b in b_list if b]; sb = record.get("single_bond")
        sbn = (sb.get("name", "") if isinstance(sb, dict) else str(sb)) if sb else ""
        if sbn: b_list.append(sbn)
        engine._char_bonds[name] = b_list; engine._char_bonds_set[name] = frozenset(b_list)

    @staticmethod
    def resolve_role_name(engine: Any, raw_input: Any) -> str:
        if not raw_input or str(raw_input).strip() in ("", "empty"): return ""
        clean = str(raw_input).strip(); cached = engine._resolve_cache.get(clean)
        if cached is not None: return cached
        result = SynergyAndRoleRules.resolve_role_name_uncached(engine, clean)
        with _engine_cache_lock(engine):
            if len(engine._resolve_cache) >= 4096: engine._resolve_cache = {}
            engine._resolve_cache[clean] = result
        return result

    @staticmethod
    def resolve_role_name_uncached(engine: Any, clean: str) -> str:
        if clean in engine._char_base_scores or clean in engine._char_bonds: return clean
        lower_clean = clean.lower()
        def _fix(val: str) -> str: return val if val in engine._char_base_scores else (engine._norm_char_map.get(normalize_name_key(val)) or val)
        for probe in (lower_clean, _SUFFIX_RE.sub("", lower_clean)):
            mapped = engine._alias_map.get(probe)
            if mapped: return _fix(mapped)
        fixed = engine._norm_char_map.get(normalize_name_key(clean))
        if fixed: return fixed
        clean_key = normalize_name_key(clean); token_hit = (getattr(engine, "_name_token_index", None) or {}).get(clean_key)
        if token_hit: return token_hit
        for group in getattr(engine, "_same_hero_equiv_groups", ()) or ():
            members = [str(m).strip() for m in group if str(m).strip()]
            if members and (clean_key in {k for k in map(normalize_name_key, members) if k} or clean in members): return members[0]
        return clean

    @staticmethod
    def is_non_character_label(name: Any) -> bool:
        key = normalize_name_key(name); return key in _NON_CHARACTER_LABEL_KEYS or "empty" in key

    @staticmethod
    def get_same_character_keys(engine: Any, name: Any) -> Set[str]:
        raw = str(name or "").strip()
        if not raw or raw.lower() == "empty": return set()
        cached = engine._same_char_keys_cache.get(raw)
        if cached is not None: return set(cached)
        std = engine.resolve_role_name(raw); keys: Set[str] = {raw, raw.lower(), normalize_name_key(raw), std, std.lower(), normalize_name_key(std)}; keys.discard("")
        for grp in engine._same_hero_equiv_groups:
            members = [str(m or "").strip() for m in grp]; expanded = {v for ms in members if ms for v in (ms, ms.lower(), normalize_name_key(ms)) if v}
            if keys & expanded: keys |= expanded
        with _engine_cache_lock(engine):
            if len(engine._same_char_keys_cache) >= 4096: engine._same_char_keys_cache.clear()
            engine._same_char_keys_cache[raw] = frozenset(keys)
        return keys

    @staticmethod
    def is_known_character(engine: Any, name: str) -> bool:
        if not name: return False
        raw = str(name).strip()
        if not raw or raw == "empty": return False
        cached = engine._known_char_cache.get(raw)
        if cached is not None: return cached
        if SynergyAndRoleRules.is_non_character_label(raw):
            res = False
        else:
            clean = raw.lower()
            if "empty" in clean or "空" in clean: res = False
            elif is_clickable_special_item(raw) or is_functional_item(raw): res = False
            else: res = engine.resolve_role_name(raw) in engine._char_base_scores or clean in engine._char_base_scores
        with _engine_cache_lock(engine):
            if len(engine._known_char_cache) >= 4096: engine._known_char_cache.clear()
            engine._known_char_cache[raw] = res
        return res

    @staticmethod
    def is_placeholder_unit(engine: Any, unit: Any) -> bool:
        if not unit: return False
        if _get(unit, "is_placeholder", False): return True
        raw_name = extract_slot_role_name(unit)
        if not raw_name or raw_name == "empty": return False
        if raw_name in ("unknown", "placeholder"): return True
        return not engine.is_known_character(raw_name)

    @staticmethod
    def get_character_role_types(engine: Any, role_name: str) -> Tuple[str, ...]:
        raw = str(role_name or "").strip()
        if not raw or raw == "empty": return ()
        resolved = engine.resolve_role_name(raw) or raw; rmap = getattr(engine, "_char_role_types", None) or {}
        if resolved in rmap: return tuple(rmap[resolved])
        return tuple(rmap[raw]) if raw in rmap else ()

    @staticmethod
    def get_missing_lineup_role_types(engine: Any, units: Sequence[Any], settings: Any = None) -> Tuple[str, ...]:
        cfg = settings or GLOBAL_SETTINGS; required = tuple(getattr(cfg.bench, "required_lineup_role_types", ("主c", "辅助", "生存")) or ())
        if not required: return ()
        present: Set[str] = set()
        for u in units or ():
            if engine.is_placeholder_unit(u): continue
            raw_n = engine._extract_unit_raw_name(u)
            if raw_n and raw_n != "empty": present.update(SynergyAndRoleRules.get_character_role_types(engine, raw_n))
        return tuple(rt for rt in required if rt not in present)

    @staticmethod
    def get_bond_types(engine: Any, bond_name: str) -> Tuple[str, ...]:
        bn = str(bond_name or "").strip(); return tuple((getattr(engine, "_bond_types", None) or {}).get(bn, ())) if bn else ()

    @staticmethod
    def is_trap_bond(engine: Any, bond_name: str) -> bool: return "陷阱" in SynergyAndRoleRules.get_bond_types(engine, bond_name)

    @staticmethod
    def get_offensive_bonds(engine: Any, settings: Any = None) -> List[str]:
        cfg = settings or GLOBAL_SETTINGS; bmap = getattr(engine, "_bond_types", None) or {}
        offensive = [bn for bn, types in bmap.items() if "主攻" in types and "陷阱" not in types and engine.get_bond_base_weight(bn) > 0]
        if offensive:
            ordered = list(getattr(cfg.bench, "candidate_main_bonds", ()) or ()); off_set = set(offensive); result = [b for b in ordered if b in off_set]
            result.extend(b for b in offensive if b not in result); return result
        return [b for b in (getattr(cfg.bench, "candidate_main_bonds", ()) or ()) if not SynergyAndRoleRules.is_trap_bond(engine, b) and engine.get_bond_base_weight(b) > 0]

    @staticmethod
    def get_support_bonds(engine: Any) -> List[str]:
        bmap = getattr(engine, "_bond_types", None) or {}; return [bn for bn, types in bmap.items() if "辅助" in types and "陷阱" not in types and engine.get_bond_base_weight(bn) > 0]

    @staticmethod
    def get_overlapping_support_bonds(engine: Any, main_bond: Optional[str] = None) -> List[str]:
        mb = str(main_bond if main_bond is not None else getattr(engine, "main_bond", "") or "").strip(); bond_members = getattr(engine, "_bond_members", None) or {}
        mb_members = bond_members.get(mb, frozenset()) if mb else frozenset()
        if not mb or not mb_members: return []
        res: List[str] = []
        for bn, types in (getattr(engine, "_bond_types", None) or {}).items():
            if bn == mb or "辅助" not in types or "陷阱" in types or engine.get_bond_base_weight(bn) <= 0: continue
            if mb_members & bond_members.get(bn, frozenset()): res.append(bn)
        return res

    @staticmethod
    def roll_main_bond(engine: Any, candidates: Optional[Sequence[str]] = None, settings: Any = None) -> str:
        cfg = settings or GLOBAL_SETTINGS
        if candidates is not None:
            raw_pool = list(candidates); non_trap = [b for b in raw_pool if not SynergyAndRoleRules.is_trap_bond(engine, b)]
            off_only = [b for b in non_trap if "主攻" in SynergyAndRoleRules.get_bond_types(engine, b)]; pool = off_only or non_trap or raw_pool
        else: pool = SynergyAndRoleRules.get_offensive_bonds(engine, settings=cfg)
        if not pool: return ""
        weights = [max(0.0, engine.get_bond_base_weight(b)) for b in pool]; chosen = random.choices(pool, weights=weights, k=1)[0] if sum(weights) > 0 else random.choice(pool)
        engine.main_bond = chosen; return chosen

    @staticmethod
    def derive_main_bond(engine: Any, field_units: Optional[Sequence[Any]] = None, bench_units: Optional[Sequence[Any]] = None, settings: Any = None) -> str:
        cfg = settings or GLOBAL_SETTINGS; field_units = field_units or []
        # 场上实时羁绊去重人数（供星神★阿哈在场上触发【欢愉 >= 2】时提权至 130）
        live, live_counted = _field_bond_counts(engine, field_units)
        if engine._active_synergies and field_units:
            for b_name, syn_state in engine._active_synergies.items():
                extra = count_synergy_extra_members(engine, b_name, syn_state, live_counted)
                if extra > 0: live[b_name] = live.get(b_name, 0) + extra
        engine._live_field_bond_counts = live
        if engine.client_override_bonds:
            valid = [b for b in sorted(str(b).strip() for b in engine.client_override_bonds if str(b).strip()) if not SynergyAndRoleRules.is_trap_bond(engine, b)]
            if valid:
                engine.main_bond = valid[0]; engine.roll_secondary_bond(field_units, auto_commit=True); return engine.main_bond
        cands = SynergyAndRoleRules.get_offensive_bonds(engine, settings=cfg) or list(cfg.bench.candidate_main_bonds); scores: Dict[str, float] = {b: 0.0 for b in cands}
        root_keys, counted = _score_candidate_bonds(engine, field_units, bench_units, cfg, scores)
        if engine._active_synergies and field_units:
            field_w = float(cfg.bench.field_bond_weight)
            for b_name, syn_state in engine._active_synergies.items():
                if b_name not in scores: continue
                extra = count_synergy_extra_members(engine, b_name, syn_state, counted)
                if extra > 0: scores[b_name] += extra * field_w
        # 统一规则总线（概念股 / 星徽套组 / 羁绊策略的 bond_biases & preferred_main_bond）
        amr, ov = getattr(engine, "active_match_rules", None), getattr(engine, "special_overrides", None)
        combat_ov = (getattr(ov, "combat_bidding_overrides", None) or {}) if ov is not None else {}; biases = _rule_lookup(amr, "bond_biases", combat_ov, "bond_biases")
        if isinstance(biases, Mapping):
            for b_name, bias_val in biases.items():
                if b_name not in scores: continue
                bv = _optional_float(bias_val)
                # 正负偏置统一按权重计入，避免环境声明的「避免某羁绊」被静默丢弃
                if bv is not None: scores[b_name] += bv / 30.0
        flags = _rule_lookup(amr, "behavior_flags", combat_ov, "investment_behavior_flags")
        if isinstance(flags, Mapping):
            pref = str(flags.get("preferred_main_bond") or "").strip()
            if pref and pref in scores and scores[pref] < 1.5: scores[pref] = max(scores[pref], 1.5)
        # 记录调用 suggest_dual_bonds 之前的锁定主 C（防首帧冷启动被未拥有的猜测主 C 覆盖真实棋盘羁绊）
        pre_locked = _locked_carry(engine); scorer = getattr(engine, "lineup_model_scorer", None)
        if scorer is not None and hasattr(scorer, "suggest_dual_bonds") and getattr(scorer, "has_guides", False):
            try:
                from core.decision.lineup_model_scorer import collect_live_match_context
                mctx = collect_live_match_context(engine); emblem_counts: Dict[str, int] = {}
                if engine._active_synergies:
                    for b_name, syn_state in engine._active_synergies.items():
                        extra = count_synergy_extra_members(engine, b_name, syn_state, counted)
                        if extra > 0 and b_name in scores: emblem_counts[b_name] = extra
                suggest_kwargs: Dict[str, Any] = {
                    "board_roles": field_units, "bench_roles": bench_units or [],
                    "stage_plane": mctx["stage_plane"], "environment": mctx["environment"],
                    "strategies": mctx["strategies"], "items": mctx["items"], "offensive_bonds": cands,
                    "overlapping_support_fn": lambda mb: SynergyAndRoleRules.get_overlapping_support_bonds(engine, main_bond=mb),
                }
                try:
                    sig = inspect.signature(scorer.suggest_dual_bonds)
                    if "emblem_counts" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()): suggest_kwargs["emblem_counts"] = emblem_counts
                except (TypeError, ValueError):
                    pass
                suggestion = scorer.suggest_dual_bonds(**suggest_kwargs)
                if isinstance(suggestion, dict):
                    engine.active_guide_summary = dict(suggestion); commitment = getattr(engine, "lineup_commitment", None)
                    if commitment is not None and hasattr(commitment, "as_summary"):
                        try: engine.active_guide_summary.update(commitment.as_summary())
                        except Exception: pass
                    sug_mb = str(suggestion.get("main_bond") or "").strip(); sug_conf = float(suggestion.get("confidence") or 0.0)
                    if sug_mb and sug_mb in scores and sug_conf >= 0.25:
                        # 克制融合 + 防抖滞回：已锁定有效主羁绊且棋盘仅 1 名角色时不因单卡攻略偏好反复切阵
                        board_max = max(scores.values()) if scores else 0.0; has_committed = bool(engine.main_bond and engine.main_bond in scores)
                        has_signal = bool(mctx["environment"] or mctx["strategies"]); model_bias = min(1.35, max(0.35, sug_conf * 1.1))
                        if (not has_committed) or has_signal or sug_mb == engine.main_bond:
                            scores[sug_mb] += model_bias if (board_max <= 1.25 or has_signal) else min(0.45, model_bias * 0.4)
                        elif board_max > 1.25: scores[sug_mb] += min(0.45, model_bias * 0.4)
            except Exception:
                pass
        # 位面首领机制克制软偏置（无首领时严格零增量）
        try:
            plan = _boss_plan(engine)
            if plan.has_active_bosses:
                top = max(scores.values(), default=0.0)
                for b in cands:
                    adj = plan.get_bond_adjustment(b)
                    if adj > 0.0:
                        if scores.get(b, 0.0) > 0.0: scores[b] = scores.get(b, 0.0) + min(1.35, adj * 0.11)
                        elif top <= 1.0 and adj >= 6.0: scores[b] = scores.get(b, 0.0) + min(0.85, adj * 0.07)
                    elif adj < 0.0 and scores.get(b, 0.0) > 0.0: scores[b] = max(0.0, scores[b] + max(-1.0, adj * 0.10))
        except Exception:
            pass
        # 若已锁定唯一主 C，主羁绊必须从该主 C 身上的有效主攻羁绊中择优（防「主 C=景元，主羁绊=欢愉」分裂）
        locked_carry = _locked_carry(engine)
        if locked_carry and engine.is_known_character(locked_carry):
            std_carry = engine.resolve_role_name(locked_carry) or locked_carry; carry_keys = engine._get_same_character_keys(std_carry)
            owned = bool((std_carry in root_keys) or (carry_keys & root_keys))
            carry_off = [b for b in engine._get_effective_role_bonds(std_carry, raw_input=locked_carry) if b in scores] if (owned or pre_locked) else []
            if carry_off:
                commitment = getattr(engine, "lineup_commitment", None); locked_mb = _commitment_main_bond(engine); best, tied = _max_tied({b: scores.get(b, 0.0) for b in carry_off})
                if best > 0.0:
                    pool = tied; keep_cur = engine.main_bond in carry_off and (best <= 1.0 or engine.main_bond in tied)
                else:
                    pool = carry_off; keep_cur = engine.main_bond in carry_off
                if keep_cur: chosen = engine.main_bond
                elif locked_mb in pool: chosen = locked_mb
                elif len(pool) == 1: chosen = pool[0]
                else: chosen = engine.roll_main_bond(pool)
                engine.main_bond = chosen
                if commitment is not None and getattr(commitment, "state", None) is not None and commitment.state.locked_main_bond not in carry_off: commitment.state.locked_main_bond = chosen
                engine.roll_secondary_bond(field_units, auto_commit=True); return chosen
        active = {b: c for b, c in scores.items() if c > 0.0}
        if active:
            best, tied = _max_tied(active)
            if engine.main_bond and engine.main_bond in cands and (best <= 1.0 or engine.main_bond in tied): chosen = engine.main_bond
            elif len(tied) == 1: chosen = tied[0]
            else: chosen = engine.roll_main_bond(tied)
            engine.main_bond = chosen; engine.roll_secondary_bond(field_units, auto_commit=True); return chosen
        if not engine.main_bond or engine.main_bond not in cands: engine.main_bond = engine.roll_main_bond(cands)
        engine.roll_secondary_bond(field_units, auto_commit=True); return engine.main_bond

    @staticmethod
    def get_active_support_bonds(engine: Any) -> Tuple[str, ...]:
        """当前激活的全部非陷阱交叉【辅助】羁绊（支持不限个数，兼容旧单值 support_bond）。"""
        mb = str(getattr(engine, "main_bond", "") or "").strip(); single = str(getattr(engine, "support_bond", "") or "").strip(); out: List[str] = []
        for b in list(getattr(engine, "support_bonds", None) or ()) + ([single] if single else []):
            bs = str(b or "").strip()
            if bs and bs != mb and bs not in out and not SynergyAndRoleRules.is_trap_bond(engine, bs): out.append(bs)
        return tuple(out)

    @staticmethod
    def derive_support_bonds(engine: Any, field_characters: Sequence[Any] = (), bench_characters: Sequence[Any] = (), shop_characters: Sequence[Any] = (), auto_commit: bool = True) -> List[str]:
        """从全部非陷阱【辅助】羁绊软性加权推演精选辅助羁绊（场上人数 + 主羁绊交叉 + 模型共识 + 首领克制，收敛 Top-3）。"""
        mb = str(getattr(engine, "main_bond", "") or "").strip()
        if not mb: return _commit_support_bonds(engine, [], auto_commit)
        overlapping_set = set(SynergyAndRoleRules.get_overlapping_support_bonds(engine, main_bond=mb))
        all_support = [b for b in SynergyAndRoleRules.get_support_bonds(engine) if b != mb and not SynergyAndRoleRules.is_trap_bond(engine, b)]; eligible = all_support or list(overlapping_set)
        if not eligible: return _commit_support_bonds(engine, [], auto_commit)
        bond_members = getattr(engine, "_bond_members", None) or {}; mb_members = bond_members.get(mb, frozenset()); board_counts: Dict[str, int] = {b: 0 for b in eligible}
        bench_shop_counts: Dict[str, int] = {b: 0 for b in eligible}
        # 场上角色「已通过有效羁绊计入」的羁绊表（含星徽赋予羁绊），供星徽去重判定复用（P0-2）
        board_counted: Dict[str, Set[str]] = {}; seen: Set[str] = set()
        for c in field_characters or ():
            ident = _unit_identity(engine, c)
            if ident is None: continue
            raw_name, canon = ident
            if canon in seen: continue
            seen.add(canon); eff_bonds = engine._get_effective_role_bonds(canon, raw_input=raw_name); register_counted_role_bonds(engine, canon, eff_bonds, board_counted)
            for b in eff_bonds:
                if b in board_counts: board_counts[b] += 1
        seen_extra: Set[str] = set()
        for c in list(bench_characters or ()) + list(shop_characters or ()):
            ident = _unit_identity(engine, c)
            if ident is None: continue
            raw_name, canon = ident
            if canon in seen or canon in seen_extra: continue
            seen_extra.add(canon)
            for b in engine._get_effective_role_bonds(canon, raw_input=raw_name):
                if b in bench_shop_counts: bench_shop_counts[b] += 1
        # 融合星徽 / 通配符实时加成，绝不与角色有效羁绊双重计数
        if getattr(engine, "_active_synergies", None) and field_characters:
            for b_name, syn_state in engine._active_synergies.items():
                if b_name not in board_counts: continue
                extra = count_synergy_extra_members(engine, b_name, syn_state, board_counted)
                if extra > 0: board_counts[b_name] += extra
        model_sup_votes: Dict[str, float] = {}; scorer = getattr(engine, "lineup_model_scorer", None)
        if scorer is not None and hasattr(scorer, "suggest_support_bonds_for_main") and getattr(scorer, "has_guides", False):
            try:
                from core.decision.lineup_model_scorer import collect_live_match_context
                mctx = collect_live_match_context(engine)
                model_sup_votes = scorer.suggest_support_bonds_for_main(
                    mb, owned_roles=list(field_characters or ()) + list(bench_characters or ()),
                    stage_plane=mctx["stage_plane"], environment=mctx["environment"], strategies=mctx["strategies"],
                    items=mctx["items"], eligible_supports=eligible,
                )
            except Exception:
                model_sup_votes = {}
        cur_sup = str(getattr(engine, "support_bond", "") or "").strip(); boss_plan = _safe(_boss_plan, engine)
        def _boss_bonus(b: str) -> float: return boss_plan.get_bond_adjustment(b) * 0.15 if (boss_plan is not None and boss_plan.has_active_bosses) else 0.0
        def _soft_rank_score(b: str) -> float:
            return (float(board_counts.get(b, 0)) * 1.0 + float(bench_shop_counts.get(b, 0)) * 0.45
                    + min(1.5, float(model_sup_votes.get(b, 0.0))) + (0.60 if b in overlapping_set else 0.0) + _boss_bonus(b))
        ranked = sorted(
            eligible,
            key=lambda b: (
                _soft_rank_score(b), float(board_counts.get(b, 0)), 1 if b in overlapping_set else 0,
                float(model_sup_votes.get(b, 0.0)), len(mb_members & bond_members.get(b, frozenset())),
                engine.get_bond_base_weight(b), 1 if b == cur_sup else 0,
            ),
            reverse=True,
        )
        chosen_list = [
            b for b in ranked
            if (board_counts.get(b, 0) >= 1
                or (b in overlapping_set and float(model_sup_votes.get(b, 0.0)) >= 0.50)
                or (boss_plan is not None and boss_plan.get_bond_adjustment(b) >= 6.0))
        ] or [ranked[0]]
        return _commit_support_bonds(engine, chosen_list[:3], auto_commit)

    @staticmethod
    def derive_support_bond(engine: Any, field_characters: Sequence[Any] = (), auto_commit: bool = True) -> str:
        chosen = SynergyAndRoleRules.derive_support_bonds(engine, field_characters=field_characters, auto_commit=auto_commit); return chosen[0] if chosen else ""

    @staticmethod
    def roll_secondary_bond(engine: Any, field_characters: Sequence[Any] = (), auto_commit: bool = True) -> List[str]:
        return SynergyAndRoleRules.derive_support_bonds(engine, field_characters=field_characters, auto_commit=auto_commit)

    @staticmethod
    def get_effective_bond_weight(engine: Any, bond_name: str, settings: Any = None) -> float:
        cfg = settings or GLOBAL_SETTINGS
        if not bond_name: return 1.0
        if bond_name in engine.client_override_bonds: return cfg.bench.client_override_bond_weight
        return round(float(engine._bond_base_weights.get(bond_name, 1.0)), 4)

    @staticmethod
    def get_main_bond_carries(engine: Any, bond_name: Optional[str] = None, settings: Any = None) -> Tuple[str, ...]:
        """指定主羁绊（默认 engine.main_bond）对应的核心主 C 角色列表。"""
        cfg = settings or GLOBAL_SETTINGS; target = str(bond_name if bond_name is not None else getattr(engine, "main_bond", "") or "").strip()
        if not target: return ()
        cfg_map = getattr(cfg.bench, "bond_main_carries", None)
        if isinstance(cfg_map, Mapping) and target in cfg_map:
            cleaned = tuple(dict.fromkeys(str(r).strip() for r in (cfg_map.get(target) or ()) if str(r).strip()))
            if cleaned: return cleaned
        try:
            rules = fetch_data_repository(getattr(engine, "data_path", None)).get_season_rules(); bmc = rules.get("bond_main_carries") if isinstance(rules, dict) else None
            if isinstance(bmc, dict) and target in bmc and isinstance(bmc[target], list):
                cleaned = tuple(dict.fromkeys(str(r).strip() for r in bmc[target] if str(r).strip()))
                if cleaned: return cleaned
        except Exception:
            pass
        # 兜底动态推算：该羁绊下非特殊实体的最高费「输出」标签角色（无输出标签则取最高费成员）
        trait_reg = get_trait_registry(); char_bonds, char_costs, char_tags = (getattr(engine, n, {}) or {} for n in ("_char_bonds", "_char_costs", "_char_tags"))
        everyone: List[Tuple[int, str]] = []; dps: List[Tuple[int, str]] = []
        for cname, blist in char_bonds.items():
            if target not in (blist or ()) or trait_reg.is_protected_from_sell(cname): continue
            cost_val = int(char_costs.get(cname, 0) or 0); everyone.append((cost_val, cname))
            if "输出" in (char_tags.get(cname) or ()): dps.append((cost_val, cname))
        pool = dps or everyone
        if not pool: return ()
        max_cost = max(c for c, _ in pool); return tuple(sorted(name for c, name in pool if c == max_cost))

    @staticmethod
    def is_main_bond_carry(engine: Any, role_name: str, settings: Any = None) -> bool:
        if not getattr(engine, "main_bond", ""): return False
        raw = str(role_name or "").strip()
        if not raw or raw == "empty": return False
        resolved = engine.resolve_role_name(raw) or raw
        if not resolved: return False
        res_norm = normalize_name_key(resolved)
        for c_name in SynergyAndRoleRules.get_main_bond_carries(engine, engine.main_bond, settings=settings):
            c_res = engine.resolve_role_name(c_name) or c_name
            if resolved == c_res or (res_norm and res_norm == normalize_name_key(c_res)): return True
        return False

    @staticmethod
    def calculate_role_score(engine: Any, role_name: str, settings: Any = None) -> float:
        core_score, explicit_bonus = SynergyAndRoleRules._calculate_role_score_parts(engine, role_name, settings=settings)
        if core_score <= 0.0 and explicit_bonus <= 0.0: return 0.0
        return round(max(0.0, core_score + explicit_bonus), 4)

    @staticmethod
    def _calculate_role_score_parts(engine: Any, role_name: str, settings: Any = None) -> Tuple[float, float]:
        cfg = settings or GLOBAL_SETTINGS; raw_input = str(role_name or "").strip(); resolved = engine.resolve_role_name(raw_input)
        if not resolved or resolved == "empty" or engine._is_role_forbidden_override(raw_input, resolved): return (0.0, 0.0)
        base_score = engine._char_base_scores.get(resolved, cfg.bench.default_base_score)
        # 星神★阿哈按普通角色处理；仅当场上触发【欢愉】羁绊（欢愉角色数 >= 2）时把权重分拉到 130
        if resolved == "星神★阿哈":
            elation_cnt = int((getattr(engine, "_live_field_bond_counts", None) or {}).get("欢愉", 0) or 0)
            if elation_cnt < 2 and getattr(engine, "_active_synergies", None):
                syn_el = engine._active_synergies.get("欢愉")
                if syn_el is not None:
                    cnt = int(syn_el.get("count", 0) or 0) if isinstance(syn_el, dict) else int(getattr(syn_el, "count", 0)); elation_cnt = max(elation_cnt, cnt)
            if elation_cnt >= 2: base_score = max(float(base_score), 130.0)
        bonds = engine._get_effective_role_bonds(resolved, raw_input=raw_input); has_main_bond = bool(engine.main_bond and engine.main_bond in bonds)
        has_override = bool(engine.client_override_bonds and any(b in engine.client_override_bonds for b in bonds)); product = 1.0
        for b in bonds:
            w = engine.get_effective_bond_weight(b)
            if w > 0:
                if has_main_bond and b != engine.main_bond and w < 1.0: w = 1.0
                product *= w
        if not has_main_bond and not has_override and engine.main_bond: product = min(product, 1.8)
        final_score = base_score * product
        # 羁绊适度加权（不夸张）：主攻羁绊 +35，任意交叉辅助羁绊 +25（多辅助命中仅记一次）
        if has_main_bond: final_score += float(getattr(cfg.bench, "main_bond_role_bonus", 35.0))
        active_support = SynergyAndRoleRules.get_active_support_bonds(engine)
        if active_support and any(b in active_support for b in bonds): final_score += float(getattr(cfg.bench, "support_bond_role_bonus", 25.0))
        if SynergyAndRoleRules.is_main_bond_carry(engine, resolved, settings=cfg): final_score += float(getattr(cfg.bench, "main_bond_carry_bonus", 65.0))
        explicit_override_bonus = 0.0
        if resolved in engine.client_override_characters or raw_input in engine.client_override_characters: explicit_override_bonus += float(cfg.bench.client_override_char_bonus)
        # 本局位面首领机制克制软调权（仅当已识别到首领时生效）
        try:
            plan = _boss_plan(engine)
            if plan.has_active_bosses:
                final_score += plan.get_role_adjustment(resolved)
                if plan.need_healer and "治疗" in bonds: final_score += 8.0
        except Exception:
            pass
        ov = engine.special_overrides
        if ov is not None:
            m_val = _dual_override_get(getattr(ov, "role_score_multipliers", None) or {}, resolved, raw_input)
            if m_val is not None: final_score *= float(m_val)
            b_val = _dual_override_get(getattr(ov, "role_score_bonuses", None) or {}, resolved, raw_input)
            if b_val is not None: final_score += float(b_val)
            if engine._is_role_preferred_override(raw_input, resolved): explicit_override_bonus += 200.0
        # 统一规则总线的 bond_biases（多羁绊卡取 max 避免无限累加）与 cost_tier_bonuses
        amr = getattr(engine, "active_match_rules", None); combat_ov = (getattr(ov, "combat_bidding_overrides", None) or {}) if ov is not None else {}
        biases = _rule_lookup(amr, "bond_biases", combat_ov, "bond_biases")
        if isinstance(biases, Mapping) and bonds:
            matched = [f for f in (_optional_float(biases[b]) for b in bonds if b in biases) if f is not None]
            if matched: final_score += max(matched)
        cost_bonuses = _rule_lookup(amr, "cost_tier_bonuses", combat_ov, "cost_tier_bonuses")
        if isinstance(cost_bonuses, Mapping):
            unit_cost = int(engine._char_costs.get(resolved, 0) or 0); c_bonus = _optional_float(cost_bonuses.get(unit_cost, cost_bonuses.get(str(unit_cost)))) if unit_cost > 0 else None
            if c_bonus is not None: final_score += c_bonus
        return (max(0.0, float(final_score)), float(explicit_override_bonus))

    @staticmethod
    def is_designated_high_cost_support(engine: Any, role_name: str, settings: Any = None) -> bool:
        cfg = settings or GLOBAL_SETTINGS; raw_input = str(role_name or "").strip()
        if not raw_input or raw_input == "empty": return False
        configured: Set[str] = {str(r).strip() for r in engine.high_cost_support_roles if str(r).strip()}
        configured |= {str(r).strip() for r in (getattr(cfg.bench, "high_cost_support_roles", ()) or ()) if str(r).strip()}
        if not configured: return False
        std_name = engine.resolve_role_name(raw_input) or raw_input
        if raw_input in configured or std_name in configured: return True
        raw_norm, std_norm = normalize_name_key(raw_input), normalize_name_key(std_name)
        for entry in configured:
            entry_std = engine.resolve_role_name(entry) or entry; norms = (normalize_name_key(entry), normalize_name_key(entry_std))
            if entry_std == std_name or (raw_norm and raw_norm in norms) or (std_norm and std_norm in norms): return True
        return False

    @staticmethod
    def evaluate_personalized_role_score(engine: Any, role_name: str, stage: str = "mid", is_transition_carry: bool = False, settings: Any = None, *, for_sell: bool = False) -> float:
        # 实例级注入的评估函数（插件/单测覆写）优先；否则走统一的分数分解入口
        inst_calc = getattr(engine, "calculate_role_score", None)
        if callable(inst_calc) and getattr(inst_calc, "__func__", None) is not getattr(type(engine), "calculate_role_score", None):
            core_score, explicit_override_bonus = float(inst_calc(role_name)), 0.0
        else: core_score, explicit_override_bonus = SynergyAndRoleRules._calculate_role_score_parts(engine, role_name, settings=settings)
        if core_score <= 0.0 and explicit_override_bonus <= 0.0: return 0.0
        raw_input = str(role_name or "").strip(); std_name = engine.resolve_role_name(raw_input); cost = int(engine._char_costs.get(std_name, 1) or 1)
        bonds = engine._get_effective_role_bonds(std_name, raw_input=raw_input); score = float(core_score); rm = engine.runtime_modifiers
        if rm is not None:
            cost_tier_bonus = getattr(rm, "cost_tier_bonus", None)
            if isinstance(cost_tier_bonus, dict): score += float(cost_tier_bonus.get(cost, cost_tier_bonus.get(str(cost), 0.0)) or 0.0)
            bond_bonus = getattr(rm, "bond_bonus", None)
            if isinstance(bond_bonus, dict) and bonds:
                matched = [float(bond_bonus.get(b, 0.0) or 0.0) for b in bonds if b in bond_bonus]
                if matched: score += max(matched)
        stage_norm = str(stage or "mid").strip().lower(); is_designated_support = SynergyAndRoleRules.is_designated_high_cost_support(engine, raw_input, settings=settings)
        if rm is not None and (stage_norm == "late" or bool(getattr(rm, "suppress_reroll_below_target", False))):
            support_bonus = float(getattr(rm, "high_cost_support_bonus", 0.0) or 0.0)
            if support_bonus != 0.0 and is_designated_support: score += support_bonus
        # D6：账号练度乘区只作用于「过渡期买入偏好」，卖出/淘汰评估（for_sell=True）一律跳过
        if engine.account_profile is not None and not for_sell:
            score *= float(engine.account_profile.compute_account_multiplier( std_name, is_transition_carry=is_transition_carry, is_high_cost_support=is_designated_support))
        score += explicit_override_bonus; return round(max(0.0, score), 4)

    @staticmethod
    def get_lineup_commitment_score_delta(engine: Any, role_name: str) -> float:
        """单主 C 强锁定增量：唯一主 C 稳定加权 + 无关外部纯主 C 温和压制（同体系主 C 定位角色绝不被压制）。"""
        raw = str(role_name or "").strip()
        if not raw or raw == "empty" or getattr(engine, "lineup_commitment", None) is None: return 0.0
        getter = getattr(engine, "get_locked_primary_carry", None); primary = str(getter() or "").strip() if callable(getter) else ""
        if not primary: return 0.0
        checker = getattr(engine, "is_locked_primary_carry", None)
        if callable(checker):
            is_primary = bool(_safe(checker, raw, default=False))
        else: is_primary = normalize_name_key(engine.resolve_role_name(raw) or raw) == normalize_name_key(primary)
        if is_primary: return LOCKED_PRIMARY_CARRY_SCORE_BONUS
        role_types = tuple(_safe(engine.get_character_role_types, raw, default=()) or ())
        if "主c" not in role_types: return 0.0
        unrelated = getattr(engine, "is_unrelated_external_carry", None); return -UNRELATED_EXTERNAL_CARRY_SCORE_PENALTY if callable(unrelated) and bool(_safe(unrelated, raw, default=False)) else 0.0

    @staticmethod
    def evaluate_unified_role_score(engine: Any, role_name: str, *, stage: str = "mid", ml_bonus: float = 0.0, ml_weight: float = 1.0, extra_bonus: float = 0.0, settings: Any = None, for_sell: bool = False) -> float:
        """买/卖/替/主角光环统一基础评估入口；for_sell=True 时账号练度乘区一律不参与（D6）。"""
        personalized = (getattr(engine, "runtime_modifiers", None) is not None or getattr(engine, "account_profile", None) is not None or getattr(engine, "tempo_mode", "auto") != "auto")
        if personalized:
            if hasattr(engine, "evaluate_personalized_role_score"):
                base = float(engine.evaluate_personalized_role_score(role_name, stage=stage, for_sell=bool(for_sell)))
            else: base = SynergyAndRoleRules.evaluate_personalized_role_score(engine, role_name, stage=stage, settings=settings, for_sell=bool(for_sell))
        elif hasattr(engine, "calculate_role_score"):
            base = float(engine.calculate_role_score(role_name))
        else: base = SynergyAndRoleRules.calculate_role_score(engine, role_name, settings=settings)
        if base <= 0.0: return 0.0
        total = float(base) + float(extra_bonus) + float(ml_bonus) * float(ml_weight); total += SynergyAndRoleRules.get_lineup_commitment_score_delta(engine, role_name)
        return round(max(0.0, total), 4)

    @staticmethod
    def evaluate_role_sell_score(engine: Any, role_name: str, *, stage: str = "mid", extra_bonus: float = 0.0, settings: Any = None) -> float:
        return SynergyAndRoleRules.evaluate_unified_role_score(engine, role_name, stage=stage, extra_bonus=extra_bonus, settings=settings, for_sell=True)

    @staticmethod
    def evaluate_role_value_policy(engine: Any, role_name: Any, **overrides: Any) -> RoleValueDecision: return evaluate_role_value_policy(engine, role_name, **overrides)

    @staticmethod
    def is_role_worth_keeping(engine: Any, role_name: Any, **overrides: Any) -> bool: return is_role_worth_keeping(engine, role_name, **overrides)

    @staticmethod
    def is_qualified_support(engine: Any, role_name: str, settings: Any = None) -> bool:
        cfg = settings or GLOBAL_SETTINGS
        if not role_name or role_name == "empty" or not engine.is_known_character(role_name): return False
        if engine._is_role_forbidden_override(role_name): return False
        bonds = engine._get_effective_role_bonds(role_name, raw_input=role_name)
        if engine.main_bond and engine.main_bond in bonds: return False
        score = engine._score_role_effective(role_name)
        if engine.secondary_bonds and any(sb in bonds for sb in engine.secondary_bonds) and score > cfg.bench.support_secondary_score_threshold: return True
        return score > cfg.bench.support_score_threshold

    @staticmethod
    def get_protected_support_names(engine: Any, field_units: Sequence[Any], bench_units: Sequence[Any]) -> Set[str]:
        candidates: List[Tuple[float, str, str]] = []
        for u in list(field_units or []) + list(bench_units or []):
            if engine.is_placeholder_unit(u): continue
            raw_name = engine._extract_unit_raw_name(u)
            if raw_name and raw_name != "empty" and engine.is_qualified_support(raw_name):
                candidates.append((engine._score_role_effective(raw_name), raw_name, engine.resolve_role_name(raw_name) or raw_name))
        candidates.sort(key=lambda x: x[0], reverse=True); protected: Set[str] = set(); chosen_std: Set[str] = set()
        for _, raw_name, std_name in candidates:
            if std_name in chosen_std or len(chosen_std) < engine.max_support_units:
                chosen_std.add(std_name); protected.update((raw_name, std_name))
        return protected

    @staticmethod
    def get_role_position_type(engine: Any, role_name: str) -> str:
        resolved = engine.resolve_role_name(role_name)
        if not resolved: return "前后排"
        raw_pos = str(engine._char_positions.get(resolved, "")).strip()
        if raw_pos in ("前后排", "前后", "FLEXIBLE", "DUAL_ROLE") or ("前" in raw_pos and "后" in raw_pos): return "前后排"
        if "前" in raw_pos or raw_pos == "FRONT_ONLY": return "前排"
        if "后" in raw_pos or raw_pos == "BACK_ONLY": return "后排"
        return "前后排"

    @staticmethod
    def get_spend_willingness(engine: Any, gold: int, field_units: Optional[Sequence[Any]] = None, *, extra_weight: float = 0.0,
                              weight_multiplier: float = 1.0, min_gold_override: Optional[int] = None, interest_cap_override: Optional[int] = None, hp: Optional[int] = None,
                              stage: Optional[str] = None, max_pop: Optional[int] = None, intent: str = "roll", stage_schedule: Optional[Dict[str, Any]] = None) -> float:
        return _global_get_spend_willingness(gold, **_willingness_kwargs(
            engine, field_units, extra_weight, weight_multiplier, min_gold_override, interest_cap_override, hp, stage, max_pop, intent, stage_schedule))

    @staticmethod
    def check_gold_intention(engine: Any, gold: int, field_units: Optional[Sequence[Any]] = None, *, extra_weight: float = 0.0,
                              weight_multiplier: float = 1.0, min_gold_override: Optional[int] = None, interest_cap_override: Optional[int] = None, hp: Optional[int] = None,
                              stage: Optional[str] = None, max_pop: Optional[int] = None, intent: str = "roll", stage_schedule: Optional[Dict[str, Any]] = None) -> bool:
        return _global_check_gold_intention(gold, **_willingness_kwargs(
            engine, field_units, extra_weight, weight_multiplier, min_gold_override, interest_cap_override, hp, stage, max_pop, intent, stage_schedule))

__all__ = [
    "RoleValueDecision", "RoleValueFacts", "RoleValuePolicy", "SynergyAndRoleRules", "compute_missing_role_gap_bonus",
    "evaluate_role_value_policy", "get_effective_role_bonds", "is_role_worth_keeping", "is_special_protected_unit",
    "normalize_name_key",
]