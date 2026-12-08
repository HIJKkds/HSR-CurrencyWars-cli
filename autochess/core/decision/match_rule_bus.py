# -*- coding: utf-8 -*-
"""core/decision/match_rule_bus.py - 统一局内规则编译总线 (MatchRuleBus)：脏缓存 + 冲突安全归并 + 6 槽分发 + 光环选人防呆。"""
from __future__ import annotations

import copy
import logging
import threading
from dataclasses import dataclass, field
from types import MappingProxyType
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from core.decision._duck import _get
from core.decision.economy_willingness import classify_hp_tier, parse_stage_progress
from core.decision.investment_special_handler import (InvestmentSpecialHandler, _deep_merge_behavior_flags, get_investment_special_handler, normalize_investment_key)
from core.decision.special_overrides import (ResolvedSpecialOverrides, SpecialOverrideContext, SpecialOverrideRegistry, get_special_override_registry)
from core.season.repository import DataRepository, get_data_repository
from core.state_machine.session_store import (expand_environment_identifiers, expand_strategy_identifiers)

logger = logging.getLogger("MatchRuleBus")
_DEFAULT_HALO_RULES_FILENAME = "protagonist_halo_rules.yaml"
_DEFAULT_PARTNER_RULES_FILENAME = "partner_rules.yaml"
_IMPACT_RANK: Dict[str, int] = {"low": 0, "medium": 1, "high": 2, "critical": 3}
_ACTIVE_RULES_MAPPING_FIELDS: Tuple[str, ...] = ("unit_pop_costs", "bond_biases", "cost_tier_bonuses", "item_weight_bonuses", "behavior_flags")

def _clean_str_tuple(raw: Any) -> Tuple[str, ...]:
    if isinstance(raw, str): return (raw.strip(),) if raw.strip() else ()
    if not isinstance(raw, (list, tuple, set, frozenset)): return ()
    out: List[str] = []
    for item in raw:
        s = str(item or "").strip()
        if s and s not in out: out.append(s)
    return tuple(out)

def _clean_int_tuple(raw: Any) -> Tuple[int, ...]:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool): return (int(raw),)
    if not isinstance(raw, (list, tuple, set, frozenset)): return ()
    out: List[int] = []
    for item in raw:
        try: val = int(item)
        except (TypeError, ValueError): continue
        if val not in out: out.append(val)
    return tuple(out)

def _opt_int(raw: Any) -> Optional[int]:
    try: return None if raw is None or raw == "" else int(raw)
    except (TypeError, ValueError): return None

def _opt_float(raw: Any) -> Optional[float]:
    try: return None if raw is None or raw == "" else float(raw)
    except (TypeError, ValueError): return None

def _num_pairs(raw: Any) -> Tuple[Tuple[str, float], ...]:
    """(name, number) pairs from a mapping (stripped keys, non-numeric dropped) or an already built pair tuple."""
    out: List[Tuple[str, float]] = []
    for k, v in (raw.items() if isinstance(raw, dict) else (raw if isinstance(raw, tuple) else ())):
        ks, fv = str(k or "").strip(), _opt_float(v)
        if ks and fv is not None: out.append((ks, fv))
    return tuple(out)

def _impact_rank_of(rule: Any, default: int = 1) -> int:
    return _IMPACT_RANK.get(str(getattr(rule, "impact_level", "medium") or "medium").strip().lower(), default)

@dataclass(frozen=True)
class HaloTargetEvaluation:
    """主角光环选卡与选目标角色防呆评估结果"""
    allowed: bool = True; score_delta: float = 0.0; avoid_main_carry: bool = False; prefer_main_carry: bool = False
    prefer_low_weight_role: bool = False; matched_rule_id: str = ""; reasons: Tuple[str, ...] = ()

_CONV = {"s": lambda v, d: str(v or d).strip(), "sl": lambda v, d: str(v or d).strip().lower(),
         "b": lambda v, d: bool(v), "i": lambda v, d: _opt_int(v), "f": lambda v, d: _opt_float(v),
         "strs": lambda v, d: _clean_str_tuple(v), "ints": lambda v, d: _clean_int_tuple(v)}

def _spec_values(raw: Mapping[str, Any], spec: Sequence[Tuple[str, str, Optional[str], Any]],
                 sections: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Read (field, converter, section, default) specs out of the raw rule payload."""
    return {name: _CONV[conv]((raw if section is None else sections[section]).get(name), default)
            for name, conv, section, default in spec}

@dataclass(frozen=True)
class ProtagonistHaloRule:
    """单条主角光环声明式原语规则"""
    rule_id: str; halo_id: str; title: str; impact_level: str = "high"; decision_notes: str = ""; plugin: str = ""
    avoid_main_carry: bool = False; prefer_main_carry: bool = False; prefer_low_weight_role: bool = False
    avoid_special_entity: bool = False; min_gold_to_pick: Optional[int] = None; min_hp_to_pick: Optional[int] = None
    max_hp_to_pick: Optional[int] = None; max_cost_tier: Optional[int] = None; require_board_max_cost: bool = False
    require_recommended_role: bool = False; required_roles: Tuple[str, ...] = (); required_cost_tiers: Tuple[int, ...] = ()
    preferred_cost_tiers: Tuple[int, ...] = (); required_bonds: Tuple[str, ...] = (); preferred_bonds: Tuple[str, ...] = ()
    lock_holder_bench_no_sell: bool = False; block_holder_deploy: bool = False; holder_pop_cost: Optional[int] = None
    lock_holder_equipment: bool = False; clear_holder_synergies: bool = False; holder_emblemable_synergy_mult: int = 1
    force_holder_row: str = ""; priority_slot_1_carry: bool = False; interest_cap_override: Optional[int] = None
    gold_floor_override: Optional[int] = None; reroll_cost_override: Optional[int] = None; target_level_override: Optional[int] = None
    buy_exp_weight_mult: Optional[float] = None; roll_weight_mult: Optional[float] = None; undroppable_items: Tuple[str, ...] = ()
    item_weight_bonuses: Tuple[Tuple[str, float], ...] = (); behavior_flags: Dict[str, Any] = field(default_factory=dict)
    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ProtagonistHaloRule":
        tc = raw.get("target_constraints") if isinstance(raw.get("target_constraints"), dict) else {}; rc = raw.get("runtime_effects") if isinstance(raw.get("runtime_effects"), dict) else {}
        vals = _spec_values(raw, _HALO_SPEC, {"tc": tc, "re": rc}); emblem = _opt_int(rc.get("holder_emblemable_synergy_mult")); vals.update(plugin=str(raw.get("plugin") or rc.get("plugin") or "").strip(),
                    holder_emblemable_synergy_mult=max(1, emblem) if emblem is not None else 1,
                    item_weight_bonuses=_num_pairs(rc.get("item_weight_bonuses")),
                    behavior_flags=copy.deepcopy(rc.get("behavior_flags")) if isinstance(rc.get("behavior_flags"), dict) else {})
        return cls(**vals)

@dataclass(frozen=True)
class PartnerRule:
    """单条奇遇伙伴声明式原语规则（支持按位面 active_planes 条件生效）"""
    rule_id: str; variant_id: str; partner_name: str = ""; display_label: str = ""; impact_level: str = "medium"; decision_notes: str = ""; plugin: str = ""
    active_planes: Tuple[int, ...] = (); override_patch: Dict[str, Any] = field(default_factory=dict); roll_weight_mult: Optional[float] = None; undroppable_items: Tuple[str, ...] = ()
    item_weight_bonuses: Tuple[Tuple[str, float], ...] = (); bond_biases: Tuple[Tuple[str, float], ...] = (); behavior_flags: Dict[str, Any] = field(default_factory=dict)
    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "PartnerRule":
        ov, flags = raw.get("override_patch"), raw.get("behavior_flags"); vals = _spec_values(raw, _PARTNER_SPEC, {}); vals.update(override_patch=copy.deepcopy(ov) if isinstance(ov, dict) else {},
                    item_weight_bonuses=_num_pairs(raw.get("item_weight_bonuses")),
                    bond_biases=_num_pairs(raw.get("bond_biases")),
                    behavior_flags=copy.deepcopy(flags) if isinstance(flags, dict) else {})
        return cls(**vals)

_HALO_SPEC: Tuple[Tuple[str, str, Optional[str], Any], ...] = (
    ("rule_id", "s", None, ""), ("halo_id", "s", None, ""), ("title", "s", None, ""),
    ("impact_level", "sl", None, "high"), ("decision_notes", "s", None, ""),
    ("avoid_main_carry", "b", "tc", False), ("prefer_main_carry", "b", "tc", False), ("prefer_low_weight_role", "b", "tc", False),
    ("avoid_special_entity", "b", "tc", False), ("min_gold_to_pick", "i", "tc", None), ("min_hp_to_pick", "i", "tc", None),
    ("max_hp_to_pick", "i", "tc", None), ("max_cost_tier", "i", "tc", None), ("require_board_max_cost", "b", "tc", False),
    ("require_recommended_role", "b", "tc", False), ("required_roles", "strs", "tc", None), ("required_cost_tiers", "ints", "tc", None),
    ("preferred_cost_tiers", "ints", "tc", None), ("required_bonds", "strs", "tc", None), ("preferred_bonds", "strs", "tc", None),
    ("lock_holder_bench_no_sell", "b", "re", False), ("block_holder_deploy", "b", "re", False), ("holder_pop_cost", "i", "re", None),
    ("lock_holder_equipment", "b", "re", False), ("clear_holder_synergies", "b", "re", False), ("force_holder_row", "s", "re", ""),
    ("priority_slot_1_carry", "b", "re", False), ("interest_cap_override", "i", "re", None), ("gold_floor_override", "i", "re", None),
    ("reroll_cost_override", "i", "re", None), ("target_level_override", "i", "re", None), ("buy_exp_weight_mult", "f", "re", None),
    ("roll_weight_mult", "f", "re", None), ("undroppable_items", "strs", "re", None))
_PARTNER_SPEC: Tuple[Tuple[str, str, Optional[str], Any], ...] = (
    ("rule_id", "s", None, ""), ("variant_id", "s", None, ""), ("partner_name", "s", None, ""),
    ("display_label", "s", None, ""), ("impact_level", "sl", None, "medium"), ("decision_notes", "s", None, ""),
    ("plugin", "s", None, ""), ("active_planes", "ints", None, None), ("roll_weight_mult", "f", None, None),
    ("undroppable_items", "strs", None, None))

@dataclass(frozen=True)
class RulePluginContext:
    """传递给命名 Python 插件钩子的只读上下文快照"""
    plugin_id: str; rule_id: str = ""; holder_role: str = ""; stage: str = ""; gold: int = 0; hp: int = 100; level: int = 1; main_bond: str = ""
    environments: Tuple[str, ...] = (); strategies: Tuple[str, ...] = (); board_roles: Tuple[str, ...] = ()
    active_synergies: Tuple[str, ...] = (); role_halos: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()
    partner_name: str = ""; partner_variant_id: str = ""; extra: Dict[str, Any] = field(default_factory=dict)

RulePluginFn = Callable[[RulePluginContext], Optional[Dict[str, Any]]]


class RulePluginRegistry:
    """线程安全的命名规则插件注册中心（仅对极少数复杂机制按需触发）"""
    def __init__(self) -> None:
        self._lock = threading.RLock(); self._plugins: Dict[str, RulePluginFn] = {}; self._version: int = 0
    @property
    def version(self) -> int:
        with self._lock: return self._version
    def register_plugin(self, plugin_id: str, fn: RulePluginFn) -> None:
        pid = str(plugin_id or "").strip()
        if not pid or not callable(fn): raise ValueError("plugin_id 不能为空且 fn 必须可调用")
        with self._lock: self._plugins[pid] = fn; self._version += 1
    def unregister_plugin(self, plugin_id: str) -> bool:
        pid = str(plugin_id or "").strip()
        if not pid: return False
        with self._lock:
            existed = self._plugins.pop(pid, None) is not None
            if existed: self._version += 1
            return existed
    def get_plugin(self, plugin_id: str) -> Optional[RulePluginFn]:
        pid = str(plugin_id or "").strip()
        if not pid: return None
        with self._lock: return self._plugins.get(pid)
    def list_plugins(self) -> Tuple[str, ...]:
        with self._lock: return tuple(sorted(self._plugins.keys()))
    def clear(self) -> None:
        with self._lock:
            if self._plugins: self._plugins.clear(); self._version += 1


@dataclass(frozen=True)
class ActiveMatchRules:
    """编译后的 6 大固定扩展槽只读快照"""
    override_patch: ResolvedSpecialOverrides = field(default_factory=ResolvedSpecialOverrides)
    roll_weight_mult: float = 1.0; unit_pop_costs: Dict[str, int] = field(default_factory=dict); locked_bench_roles: FrozenSet[str] = frozenset(); blocked_deploy_roles: FrozenSet[str] = frozenset()
    max_level_cap: Optional[int] = None; synergy_clear_roles: FrozenSet[str] = frozenset(); synergy_double_emblemable_roles: FrozenSet[str] = frozenset()
    bond_biases: Dict[str, float] = field(default_factory=dict); cost_tier_bonuses: Dict[int, float] = field(default_factory=dict)
    locked_equip_roles: FrozenSet[str] = frozenset(); undroppable_items: FrozenSet[str] = frozenset(); item_weight_bonuses: Dict[str, float] = field(default_factory=dict)
    force_front_roles: FrozenSet[str] = frozenset(); force_back_roles: FrozenSet[str] = frozenset()
    priority_slot_1_carry: bool = False; matched_rule_ids: Tuple[str, ...] = (); behavior_flags: Dict[str, Any] = field(default_factory=dict); advisories: Tuple[str, ...] = ()
    def __post_init__(self) -> None:
        """Freeze every dict slot into a read-only MappingProxyType view (callers never poison the bus cache)."""
        for name in _ACTIVE_RULES_MAPPING_FIELDS: object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name, None) or {})))

    def strip_subjective_overrides(self) -> "ActiveMatchRules":
        """3.0 解绑视图：仅保留客观游戏法则改写，剥离主观打法偏置与权重覆写。"""
        return ActiveMatchRules(
            override_patch=self.override_patch.strip_subjective_overrides(),
            roll_weight_mult=1.0,
            unit_pop_costs=dict(self.unit_pop_costs),
            locked_bench_roles=self.locked_bench_roles,
            blocked_deploy_roles=self.blocked_deploy_roles,
            max_level_cap=self.max_level_cap,
            synergy_clear_roles=self.synergy_clear_roles,
            synergy_double_emblemable_roles=self.synergy_double_emblemable_roles,
            bond_biases={},
            cost_tier_bonuses={},
            locked_equip_roles=self.locked_equip_roles,
            undroppable_items=self.undroppable_items,
            item_weight_bonuses={},
            force_front_roles=self.force_front_roles,
            force_back_roles=self.force_back_roles,
            priority_slot_1_carry=False,
            matched_rule_ids=self.matched_rule_ids,
            behavior_flags={},
            advisories=(),
        )

    def to_objective_feature_vector(self) -> List[float]:
        """导出 16 维归一化客观规则修饰符特征（供 3.0 全局上下文编码器消费）。"""
        ov = self.override_patch.to_objective_feature_dict()
        return [
            ov["has_interest_cap_override"],
            ov["interest_cap_norm"],
            ov["has_reroll_cost_override"],
            ov["reroll_cost_norm"],
            ov["has_gold_floor_override"],
            ov["gold_floor_norm"],
            ov["forbidden_role_count_norm"],
            1.0 if self.max_level_cap is not None else 0.0,
            float(self.max_level_cap or 10) / 10.0,
            min(1.0, len(self.unit_pop_costs) / 5.0),
            min(1.0, len(self.locked_bench_roles) / 5.0),
            min(1.0, len(self.blocked_deploy_roles) / 5.0),
            min(1.0, len(self.locked_equip_roles) / 5.0),
            min(1.0, len(self.undroppable_items) / 5.0),
            min(1.0, (len(self.force_front_roles) + len(self.force_back_roles)) / 5.0),
            min(1.0, len(self.matched_rule_ids) / 10.0),
        ]

class _RuleIndex:
    """不可变规则索引（id / 别名 / 标题 / 归一化标题），按 mtime_ns 原子切换。"""
    def __init__(self, rules: Tuple[Any, ...], mtime_ns: Optional[int]) -> None:
        self.rules, self.mtime_ns = rules, mtime_ns; self.by_id: Dict[str, Any] = {}; self.by_alias: Dict[str, Any] = {}
        self.by_title: Dict[str, Any] = {}; self.by_norm: Dict[str, Any] = {}; self.by_bare: Dict[str, Any] = {}
        for r in rules:
            if r.rule_id: self.by_id[r.rule_id] = r
            alias = getattr(r, "halo_id", "") or getattr(r, "variant_id", "")
            if alias: self.by_alias[alias] = r; self.by_alias[alias.casefold()] = r
            title = getattr(r, "title", "") or getattr(r, "display_label", "")
            if title:
                self.by_title[title] = r; norm = normalize_investment_key(title)
                if norm: self.by_norm[norm] = r
            if not getattr(r, "variant_id", "") and getattr(r, "partner_name", ""): self.by_bare[r.partner_name] = r
    def match(self, token: Any = None, *, variant_id: str = "", partner_name: str = "", display_label: str = "") -> Any:
        if token is not None:
            raw = str(token or "").strip()
            if not raw: return None
            hit = self.by_id.get(raw) or self.by_alias.get(raw) or self.by_alias.get(raw.casefold()) or self.by_title.get(raw)
            if hit is not None: return hit
            norm = normalize_investment_key(raw); return self.by_norm.get(norm) if norm else None
        vid = str(variant_id or "").strip()
        if vid:
            hit = self.by_alias.get(vid) or self.by_alias.get(vid.casefold()) or self.by_id.get(vid)
            if hit is not None: return hit
        lbl = str(display_label or "").strip()
        if lbl:
            hit = self.by_title.get(lbl)
            if hit is not None: return hit
            norm = normalize_investment_key(lbl)
            if norm and self.by_norm.get(norm) is not None: return self.by_norm[norm]
        pname = str(partner_name or "").strip()
        if pname:
            hit = self.by_alias.get(pname) or self.by_title.get(pname) or self.by_bare.get(pname)
            if hit is not None: return hit
        return None

def _extract_role_halos(match_state_or_snapshot: Any) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    """从 GlobalMatchState 或 MatchStateSnapshot 提取稳定的 (role_name, (halo_ids...)) 绑定表"""
    if match_state_or_snapshot is None: return ()
    merged: Dict[str, List[str]] = {}
    def _add(role: Any, halos: Any) -> None:
        rn = str(role or "").strip()
        if not rn or not halos: return
        bucket = merged.setdefault(rn, [])
        for h in halos:
            hs = str(h or "").strip()
            if hs and hs not in bucket: bucket.append(hs)
    role_mem = getattr(match_state_or_snapshot, "_role_halos_memory", None)
    if isinstance(role_mem, Mapping):
        for r, hs in role_mem.items(): _add(str(r), hs)
    fc = getattr(match_state_or_snapshot, "field_characters", None)
    if isinstance(fc, Mapping):
        for r, rec in fc.items(): _add(str(r), _get(rec, "protagonist_halos"))
    for attr in ("field_units", "bench_units"):
        for u in getattr(match_state_or_snapshot, attr, None) or ():
            rn, hs = _get(u, "role_name", ""), _get(u, "protagonist_halos", ())
            if rn and hs: _add(str(rn), hs)
    return tuple((r, tuple(hs)) for r, hs in sorted(merged.items()) if hs)

def _extract_partner_fields(match_state_or_snapshot: Any) -> Tuple[str, str, str]:
    p_obj = getattr(match_state_or_snapshot, "partner", None) if match_state_or_snapshot is not None else None
    if p_obj is None: return ("", "", "")
    return (str(_get(p_obj, "name") or "").strip(), str(_get(p_obj, "variant_id") or "").strip(),
            str(_get(p_obj, "display_label") or "").strip())

class MatchRuleBus:
    """统一局内规则编译总线：脏缓存 + 冲突安全归并 + 6 槽分发 + 光环选人防呆"""
    def __init__(self, *, data_dir: Optional[Union[str, Path]] = None,
                 halo_rules_filename: str = _DEFAULT_HALO_RULES_FILENAME,
                 partner_rules_filename: str = _DEFAULT_PARTNER_RULES_FILENAME,
                 investment_handler: Optional[InvestmentSpecialHandler] = None,
                 override_registry: Optional[SpecialOverrideRegistry] = None,
                 plugin_registry: Optional[RulePluginRegistry] = None) -> None:
        self._repo: DataRepository = get_data_repository(data_dir); self._halo_filename: str = str(halo_rules_filename or _DEFAULT_HALO_RULES_FILENAME).strip()
        self._partner_filename: str = str(partner_rules_filename or _DEFAULT_PARTNER_RULES_FILENAME).strip(); self._investment_handler: InvestmentSpecialHandler = investment_handler or (
            InvestmentSpecialHandler(data_dir=data_dir) if data_dir is not None else get_investment_special_handler())
        self._override_registry: SpecialOverrideRegistry = override_registry or get_special_override_registry()
        self.plugins: RulePluginRegistry = plugin_registry or RulePluginRegistry()
        self._lock = threading.RLock(); self._halo_index: Optional[_RuleIndex] = None; self._halo_rules_version: int = 0; self._partner_index: Optional[_RuleIndex] = None; self._partner_rules_version: int = 0
        self._last_cache_key: Optional[Tuple[Any, ...]] = None; self._last_compiled: Optional[ActiveMatchRules] = None; self._compile_count: int = 0; self._compile_failure_count: int = 0; self.reload()
    def register_plugin(self, plugin_id: str, fn: RulePluginFn) -> None:
        self.plugins.register_plugin(plugin_id, fn); self.invalidate_cache()
    def unregister_plugin(self, plugin_id: str) -> bool:
        removed = self.plugins.unregister_plugin(plugin_id)
        if removed: self.invalidate_cache()
        return removed
    @property
    def compile_count(self) -> int:
        with self._lock: return self._compile_count
    @property
    def compile_failure_count(self) -> int:
        with self._lock: return self._compile_failure_count
    @property
    def rules_version(self) -> Tuple[int, int, int, int, int]:
        self._ensure_fresh("halo"); self._ensure_fresh("partner"); return (int(self._halo_rules_version), int(self._partner_rules_version),
                int(getattr(self._investment_handler, "rules_version", 0) or 0),
                int(getattr(self._override_registry, "rules_version", 0) or 0), int(self.plugins.version))
    def _build_index(self, kind: str) -> _RuleIndex:
        halo = kind == "halo"; filename = self._halo_filename if halo else self._partner_filename
        default_name = _DEFAULT_HALO_RULES_FILENAME if halo else _DEFAULT_PARTNER_RULES_FILENAME
        getter = "get_protagonist_halo_rules" if halo else "get_partner_rules"; cls, label = (ProtagonistHaloRule, "主角光环") if halo else (PartnerRule, "奇遇伙伴"); mtime_ns = self._repo.get_mtime_ns(filename)
        raw = getattr(self._repo, getter)() if (filename == default_name and hasattr(self._repo, getter)) else self._repo.get_yaml(filename, default={}); rules: List[Any] = []
        if isinstance(raw, dict):
            for item in raw.get("rules") or []:
                if not isinstance(item, dict): continue
                rid = str(item.get("rule_id") or "").strip()
                if not rid or rid.startswith("_"): continue
                try: rules.append(cls.from_dict(item))
                except Exception as exc: logger.warning("解析%s规则 %s 失败: %s", label, rid, exc)
        return _RuleIndex(tuple(rules), mtime_ns)
    def _ensure_fresh(self, kind: str) -> _RuleIndex:
        filename = self._halo_filename if kind == "halo" else self._partner_filename; cur_mtime = self._repo.get_mtime_ns(filename); idx = getattr(self, "_%s_index" % kind)
        if idx is not None and idx.mtime_ns == cur_mtime: return idx
        with self._lock:
            idx = getattr(self, "_%s_index" % kind)
            if idx is not None and idx.mtime_ns == cur_mtime: return idx
            idx = self._build_index(kind); setattr(self, "_%s_index" % kind, idx); setattr(self, "_%s_rules_version" % kind, getattr(self, "_%s_rules_version" % kind) + 1); self._last_cache_key = None; return idx
    def _ensure_fresh_halo_index(self) -> _RuleIndex: return self._ensure_fresh("halo")
    def _ensure_fresh_partner_index(self) -> _RuleIndex: return self._ensure_fresh("partner")
    def reload(self) -> None:
        """强制失效缓存并热重载主角光环与奇遇伙伴声明式规则表。"""
        with self._lock:
            self._repo.invalidate(self._halo_filename); self._repo.invalidate(self._partner_filename); self._halo_index = self._build_index("halo"); self._partner_index = self._build_index("partner")
            self._halo_rules_version += 1; self._partner_rules_version += 1; self._last_cache_key = None; self._last_compiled = None
    def invalidate_cache(self) -> None:
        with self._lock: self._last_cache_key = None; self._last_compiled = None
    def match_halo_rule(self, halo_title_or_id: Any) -> Optional[ProtagonistHaloRule]:
        return self._ensure_fresh_halo_index().match(halo_title_or_id)
    def list_halo_rules(self) -> Tuple[ProtagonistHaloRule, ...]: return self._ensure_fresh_halo_index().rules
    def match_partner_rule(self, variant_id: str = "", *, partner_name: str = "",
                           display_label: str = "") -> Optional[PartnerRule]:
        return self._ensure_fresh_partner_index().match(variant_id=variant_id, partner_name=partner_name,
                                                        display_label=display_label)
    def list_partner_rules(self) -> Tuple[PartnerRule, ...]: return self._ensure_fresh_partner_index().rules
    def evaluate_halo_for_role(self, halo_title_or_id: Any, role_name: str = "", *, role_cost: Optional[int] = None,
                               role_bonds: Sequence[str] = (), is_main_carry: bool = False, is_special_entity: bool = False,
                               has_existing_halo: bool = False, gold: Optional[int] = None, hp: Optional[int] = None,
                               board_max_cost: Optional[int] = None, is_recommended_role: Optional[bool] = None) -> HaloTargetEvaluation:
        """评估某主角光环对指定候选角色（及当前局势）的合规性与防呆打分修正。"""
        rule = self.match_halo_rule(halo_title_or_id); clean_role = str(role_name or "").strip()
        if clean_role and has_existing_halo:  # 光环互相覆盖：已持有主角光环的角色不可再选
            return HaloTargetEvaluation(allowed=False, score_delta=-500.0,
                                        avoid_main_carry=bool(rule.avoid_main_carry) if rule is not None else False,
                                        prefer_main_carry=bool(rule.prefer_main_carry) if rule is not None else False,
                                        prefer_low_weight_role=bool(rule.prefer_low_weight_role) if rule is not None else False,
                                        matched_rule_id=rule.rule_id if rule is not None else "",
                                        reasons=("role_already_has_protagonist_halo",))
        if rule is None: return HaloTargetEvaluation(allowed=True, score_delta=0.0, avoid_main_carry=False)
        allowed, score_delta, reasons = True, 0.0, []
        def _hit(ok: bool, ok_delta: float, bad_delta: float, bad_reason: str, ok_reason: str = "") -> None:
            nonlocal allowed, score_delta
            if ok:
                score_delta += ok_delta
                if ok_reason: reasons.append(ok_reason)
            else:
                allowed = False; score_delta += bad_delta; reasons.append(bad_reason)
        if rule.min_gold_to_pick is not None and gold is not None: _hit(int(gold) >= int(rule.min_gold_to_pick), 0.0, -120.0, f"gold({int(gold)})<min_gold({int(rule.min_gold_to_pick)})")
        if rule.min_hp_to_pick is not None and hp is not None: _hit(int(hp) >= int(rule.min_hp_to_pick), 0.0, -120.0, f"hp({int(hp)})<min_hp({int(rule.min_hp_to_pick)})")
        if rule.max_hp_to_pick is not None and hp is not None: _hit(int(hp) <= int(rule.max_hp_to_pick), 0.0, -150.0, f"hp({int(hp)})>max_hp({int(rule.max_hp_to_pick)})")
        if clean_role:
            if rule.avoid_special_entity and is_special_entity: _hit(False, 0.0, -200.0, "avoid_special_entity")
            if rule.avoid_main_carry and is_main_carry: _hit(False, 0.0, -150.0, "avoid_main_carry")
            if rule.prefer_main_carry and is_main_carry: score_delta += 30.0; reasons.append("matched_main_carry")
            if rule.required_roles: _hit(clean_role in rule.required_roles, 35.0, -200.0, "role_not_in_required:" + ",".join(rule.required_roles), "matched_required_role")
            if rule.require_recommended_role and is_recommended_role is not None: _hit(bool(is_recommended_role), 30.0, -180.0, "not_recommended_role", "matched_recommended_role")
            if rule.required_bonds:
                _hit(any(rb in {str(b).strip() for b in (role_bonds or ()) if str(b).strip()} for rb in rule.required_bonds),
                     25.0, -150.0, "missing_required_bonds:" + ",".join(rule.required_bonds), "matched_required_bond")
            if rule.preferred_bonds and any(pb in {str(b).strip() for b in (role_bonds or ()) if str(b).strip()} for pb in rule.preferred_bonds): score_delta += 20.0; reasons.append("matched_preferred_bond")
            if role_cost is not None:
                c_val = int(role_cost)
                if rule.max_cost_tier is not None: _hit(c_val <= int(rule.max_cost_tier), 0.0, -150.0, f"cost({c_val})>max_cost({int(rule.max_cost_tier)})")
                if rule.require_board_max_cost and board_max_cost is not None: _hit(c_val >= int(board_max_cost), 25.0, -150.0, f"cost({c_val})<board_max_cost({int(board_max_cost)})", "matched_board_max_cost")
                if rule.required_cost_tiers: _hit(c_val in rule.required_cost_tiers, 20.0, -150.0, f"cost({c_val})_not_in_{rule.required_cost_tiers}", "matched_required_cost")
                if rule.preferred_cost_tiers and c_val in rule.preferred_cost_tiers: score_delta += 20.0; reasons.append("matched_preferred_cost")
        return HaloTargetEvaluation(allowed=allowed, score_delta=round(score_delta, 4),
                                    avoid_main_carry=bool(rule.avoid_main_carry), prefer_main_carry=bool(rule.prefer_main_carry),
                                    prefer_low_weight_role=bool(rule.prefer_low_weight_role),
                                    matched_rule_id=rule.rule_id, reasons=tuple(reasons))
    def _has_dynamic_override_hooks(self) -> bool:
        reg = self._override_registry; return bool(getattr(reg, "_partner_hooks", None) or getattr(reg, "_environment_hooks", None)
                    or getattr(reg, "_strategy_hooks", None))
    def _override_registry_target_level_rank(self, reg_resolved: Any) -> int:
        """回查特殊覆盖规则的真实 impact_level，避免 getattr 恒缺省为 high 导致静默降级。"""
        explicit = getattr(reg_resolved, "impact_level", None)
        if explicit: return _IMPACT_RANK.get(str(explicit).strip().lower(), 1)
        best_rank = _IMPACT_RANK.get("high", 2); rules_by_id = {getattr(r, "rule_id", ""): r for r in (getattr(self._override_registry, "rules", None) or [])}
        for rid in (getattr(reg_resolved, "matched_rule_ids", None) or []):
            rule = rules_by_id.get(str(rid))
            if rule is None: continue
            ov = getattr(rule, "overrides", None)
            if isinstance(ov, dict) and ov.get("target_level_override") is not None:
                lvl = str(ov.get("impact_level") or "").strip().lower()
                if lvl: best_rank = max(best_rank, _IMPACT_RANK.get(lvl, 1))
        return best_rank
    def compile(self, match_state_or_snapshot: Any = None, *, gold: Optional[int] = None, hp: Optional[int] = None,
                level: Optional[int] = None, stage: Optional[str] = None, board_roles: Sequence[str] = (),
                main_bond: Optional[str] = None, active_synergies: Optional[Sequence[str]] = None,
                extra: Optional[Dict[str, Any]] = None, force_recompile: bool = False) -> ActiveMatchRules:
        """编译当前对局已激活的全部规则为不可变 6 槽快照 ActiveMatchRules（带失败告警与计数）。"""
        try:
            return self._compile_inner(match_state_or_snapshot, gold=gold, hp=hp, level=level, stage=stage,
                                       board_roles=board_roles, main_bond=main_bond,
                                       active_synergies=active_synergies, extra=extra, force_recompile=force_recompile)
        except Exception as exc:
            with self._lock: self._compile_failure_count += 1
            logger.warning("MatchRuleBus 规则编译失败（累计 %d 次）: %s", self._compile_failure_count, exc); raise
    def _compile_inner(self, match_state_or_snapshot: Any = None, *, gold: Optional[int] = None, hp: Optional[int] = None,
                       level: Optional[int] = None, stage: Optional[str] = None, board_roles: Sequence[str] = (),
                       main_bond: Optional[str] = None, active_synergies: Optional[Sequence[str]] = None,
                       extra: Optional[Dict[str, Any]] = None, force_recompile: bool = False) -> ActiveMatchRules:
        """编译当前对局已激活的全部规则为不可变 6 槽快照 ActiveMatchRules（带版本脏缓存）。"""
        ms = match_state_or_snapshot; halo_idx, partner_idx = self._ensure_fresh_halo_index(), self._ensure_fresh_partner_index()
        eff_gold = int(gold) if gold is not None else int(getattr(ms, "gold", 0) or 0); raw_hp = hp if hp is not None else getattr(ms, "hp", None); eff_hp = int(raw_hp) if raw_hp is not None else 100
        eff_level = max(1, int((level if level is not None else getattr(ms, "max_pop", None)) or 1))
        eff_stage = str(stage if stage is not None else getattr(ms, "stage", "")).strip(); eff_main_bond = str(main_bond if main_bond is not None else getattr(ms, "main_bond", "")).strip()
        clean_board_roles = tuple(sorted({str(r).strip() for r in (board_roles or ()) if str(r).strip()})); raw_syns: Any = active_synergies
        if raw_syns is None and ms is not None:
            raw_syns = getattr(ms, "active_synergy_names", None)
            if raw_syns is None: syn_map = getattr(ms, "active_synergies", None); raw_syns = syn_map.keys() if isinstance(syn_map, Mapping) else ()
        clean_synergies = tuple(sorted({str(s).strip() for s in (raw_syns or ()) if str(s).strip()})); role_halos = _extract_role_halos(ms); extra_dict = dict(extra) if isinstance(extra, dict) else {}
        extra_plugins = _clean_str_tuple(extra_dict.get("active_plugins")); cache_key = (str(getattr(ms, "match_id", "") or "") if ms is not None else "",
                     int(getattr(ms, "version", 0) or 0) if ms is not None else 0, self.rules_version,
                     eff_gold, eff_hp, eff_level, eff_stage, eff_main_bond, clean_board_roles, clean_synergies,
                     role_halos, extra_plugins)
        can_use_cache = not force_recompile and not self._has_dynamic_override_hooks() and not extra_plugins
        if can_use_cache:
            with self._lock:
                if self._last_cache_key == cache_key and self._last_compiled is not None: return self._last_compiled
        raw_envs, raw_strats = (), ()
        if ms is not None:
            ms_envs = getattr(ms, "investment_environments", None)
            if ms_envs: raw_envs = tuple(str(e).strip() for e in ms_envs if str(e).strip())
            else:
                single_env = getattr(ms, "investment_environment", None)
                if single_env: raw_envs = (str(single_env).strip(),)
            raw_strats = tuple(str(s).strip() for s in (getattr(ms, "investment_strategies", None) or ()) if str(s).strip())
        envs = expand_environment_identifiers(raw_envs) if raw_envs else (); strats = expand_strategy_identifiers(raw_strats) if raw_strats else (); p_name, p_vid, p_label = _extract_partner_fields(ms)
        inv = self._investment_handler.assess(environments=envs, strategies=strats, stage=eff_stage, gold=eff_gold,
                                              hp=eff_hp, level=eff_level, board_roles=clean_board_roles,
                                              active_synergies=clean_synergies)
        merged_ov = ResolvedSpecialOverrides(); merged_ov.merge_patch(inv.override_patch)
        merged_flags: Dict[str, Any] = copy.deepcopy(inv.behavior_flags); bond_biases: Dict[str, float] = dict(inv.bond_biases)
        cost_tier_bonuses: Dict[int, float] = {int(k): float(v) for k, v in (inv.cost_tier_bonuses or {}).items()}
        advisories: List[str] = list(inv.advisories); matched_rule_ids: List[str] = list(merged_ov.matched_rule_ids)
        caps: List[int] = []; floors: List[int] = []; rerolls: List[int] = []; levels: List[Tuple[int, int]] = []; no_interest_active = bool(merged_flags.get("no_interest") is True)
        def _note(src: Any, rank: Optional[int] = None, clamp: bool = True) -> None:
            """Record explicit override intents from a dict/object into the conflict-merge bags."""
            nonlocal no_interest_active; ic = _get(src, "interest_cap_override")
            if ic is not None:
                ic = max(0, int(ic)) if clamp else int(ic); caps.append(ic)
                if ic == 0: no_interest_active = True
            gf = _get(src, "gold_floor_override")
            if gf is not None: floors.append(max(0, int(gf)) if clamp else int(gf))
            rc = _get(src, "reroll_cost_override")
            if rc is not None: rerolls.append(max(0, int(rc)) if clamp else int(rc))
            tl = _get(src, "target_level_override") if rank is not None else None
            if tl is not None: levels.append((rank, max(1, int(tl))))
        _note(merged_ov, clamp=False); inv_target_added = False
        for rule in inv.matched_rules:
            patch = getattr(rule, "override_patch", None)
            if isinstance(patch, dict) and patch.get("target_level_override") is not None: levels.append((_impact_rank_of(rule, 1), max(1, int(patch["target_level_override"])))); inv_target_added = True
        if merged_ov.target_level_override is not None and not inv_target_added:
            levels.append((max((_impact_rank_of(r, 1) for r in inv.matched_rules), default=_IMPACT_RANK.get("medium", 1)),
                           max(1, int(merged_ov.target_level_override))))
        roll_weight_mult = 1.0; priority_slot_1_carry = False; unit_pop_costs, item_weight_bonuses = {}, {}
        locked_bench_roles, blocked_deploy_roles, synergy_clear_roles = set(), set(), set(); synergy_double_emblemable_roles, locked_equip_roles, undroppable_items = set(), set(), set()
        force_front_roles, force_back_roles = set(), set(); pending_plugins: List[Tuple[str, str, str]] = []
        for rule in inv.matched_rules:
            inv_pid = str(rule.behavior_flags.get("plugin") or "").strip()
            if inv_pid: pending_plugins.append((inv_pid, rule.rule_id, ""))
            raw_bonus = rule.behavior_flags.get("item_weight_bonuses")
            if isinstance(raw_bonus, dict):
                for item_name, bonus in _num_pairs(raw_bonus):
                    if bonus > 0: item_weight_bonuses[item_name] = round(item_weight_bonuses.get(item_name, 1.0) * bonus, 4)
        matched_halo_pairs: List[Tuple[str, ProtagonistHaloRule]] = []
        for holder_role, halo_tokens in role_halos:
            seen_for_role: Set[str] = set()
            for token in halo_tokens:
                h_rule = halo_idx.match(token)
                if h_rule is None or h_rule.rule_id in seen_for_role: continue
                seen_for_role.add(h_rule.rule_id); matched_halo_pairs.append((holder_role, h_rule))
        matched_halo_pairs.sort(key=lambda pair: (_IMPACT_RANK.get(pair[1].impact_level, 1), pair[1].rule_id, pair[0]))
        for holder_role, h_rule in matched_halo_pairs:
            if h_rule.rule_id and h_rule.rule_id not in matched_rule_ids: matched_rule_ids.append(h_rule.rule_id)
            if h_rule.decision_notes: advisories.append(f"[{h_rule.title}@{holder_role}] {h_rule.decision_notes}")
            if h_rule.behavior_flags: _deep_merge_behavior_flags(merged_flags, h_rule.behavior_flags)
            if h_rule.lock_holder_bench_no_sell: locked_bench_roles.add(holder_role)
            if h_rule.block_holder_deploy: blocked_deploy_roles.add(holder_role)
            if h_rule.holder_pop_cost is not None and int(h_rule.holder_pop_cost) > 0: unit_pop_costs[holder_role] = max(unit_pop_costs.get(holder_role, 1), int(h_rule.holder_pop_cost))
            if h_rule.lock_holder_equipment: locked_equip_roles.add(holder_role)
            if h_rule.clear_holder_synergies: synergy_clear_roles.add(holder_role)
            if h_rule.holder_emblemable_synergy_mult >= 2: synergy_double_emblemable_roles.add(holder_role)
            if h_rule.force_holder_row == "前排": force_front_roles.add(holder_role); force_back_roles.discard(holder_role)
            elif h_rule.force_holder_row == "后排": force_back_roles.add(holder_role); force_front_roles.discard(holder_role)
            if h_rule.priority_slot_1_carry: priority_slot_1_carry = True
            _note(h_rule, _IMPACT_RANK.get(getattr(h_rule, "impact_level", "high"), 2))
            if h_rule.buy_exp_weight_mult is not None:
                cur_exp = merged_ov.buy_exp_weight_mult; merged_ov.buy_exp_weight_mult = (float(h_rule.buy_exp_weight_mult) if cur_exp is None
                                                else float(cur_exp) * float(h_rule.buy_exp_weight_mult))
            if h_rule.roll_weight_mult is not None: roll_weight_mult *= float(h_rule.roll_weight_mult)
            undroppable_items.update(h_rule.undroppable_items)
            for item_name, bonus in h_rule.item_weight_bonuses: item_weight_bonuses[item_name] = round(item_weight_bonuses.get(item_name, 1.0) * float(bonus), 4)
            if h_rule.plugin: pending_plugins.append((h_rule.plugin, h_rule.rule_id, holder_role))
        partner_rule = partner_idx.match(variant_id=p_vid, partner_name=p_name, display_label=p_label)
        if partner_rule is not None:
            st_info = parse_stage_progress(eff_stage)
            if not (partner_rule.active_planes and st_info is not None and st_info.plane not in partner_rule.active_planes):
                if partner_rule.rule_id and partner_rule.rule_id not in matched_rule_ids: matched_rule_ids.append(partner_rule.rule_id)
                if partner_rule.decision_notes: tag_lbl = partner_rule.display_label or partner_rule.partner_name or partner_rule.variant_id; advisories.append(f"[{tag_lbl}] {partner_rule.decision_notes}")
                if partner_rule.behavior_flags:
                    _deep_merge_behavior_flags(merged_flags, partner_rule.behavior_flags)
                    if partner_rule.behavior_flags.get("no_interest") is True: no_interest_active = True
                p_ov = partner_rule.override_patch
                if p_ov: _note(p_ov, _IMPACT_RANK.get(getattr(partner_rule, "impact_level", "medium"), 1)); merged_ov.merge_patch(p_ov)
                if partner_rule.roll_weight_mult is not None: roll_weight_mult *= float(partner_rule.roll_weight_mult)
                undroppable_items.update(partner_rule.undroppable_items)
                for item_name, bonus in partner_rule.item_weight_bonuses: item_weight_bonuses[item_name] = round(item_weight_bonuses.get(item_name, 1.0) * float(bonus), 4)
                for bond_name, bond_val in partner_rule.bond_biases: bond_biases[bond_name] = round(bond_biases.get(bond_name, 0.0) + float(bond_val), 4)
                if partner_rule.plugin: pending_plugins.append((partner_rule.plugin, partner_rule.rule_id, ""))
        ov_ctx = SpecialOverrideContext(partner_name=p_name, partner_variant_id=p_vid, partner_display_label=p_label,
                                        environments=envs, strategies=strats, stage=eff_stage, gold=eff_gold, hp=eff_hp,
                                        level=eff_level, board_roles=clean_board_roles, active_synergies=clean_synergies,
                                        main_bond=eff_main_bond, extra=extra_dict)
        reg_resolved = self._override_registry.resolve(ov_ctx)
        reg_rank = self._override_registry_target_level_rank(reg_resolved) if reg_resolved.target_level_override is not None else None; _note(reg_resolved, reg_rank); merged_ov.merge_patch(reg_resolved)
        for rid in reg_resolved.matched_rule_ids:
            if rid not in matched_rule_ids: matched_rule_ids.append(rid)
        for pid in extra_plugins: pending_plugins.append((pid, f"extra:{pid}", ""))
        seen_plugin_invocations: Set[Tuple[str, str]] = set()
        for plugin_id, rule_id, holder_role in pending_plugins:
            inv_key = (plugin_id, holder_role)
            if inv_key in seen_plugin_invocations: continue
            seen_plugin_invocations.add(inv_key)
            fn = self.plugins.get_plugin(plugin_id)
            if fn is None: continue
            p_ctx = RulePluginContext(plugin_id=plugin_id, rule_id=rule_id, holder_role=holder_role, stage=eff_stage,
                                      gold=eff_gold, hp=eff_hp, level=eff_level, main_bond=eff_main_bond,
                                      environments=envs, strategies=strats, board_roles=clean_board_roles,
                                      active_synergies=clean_synergies, role_halos=role_halos, partner_name=p_name,
                                      partner_variant_id=p_vid, extra=extra_dict)
            try: patch = fn(p_ctx)
            except Exception as exc: logger.warning("执行规则插件 [%s] 失败: %s", plugin_id, exc); continue
            if not isinstance(patch, dict): continue
            tag = f"plugin:{plugin_id}"
            if tag not in matched_rule_ids: matched_rule_ids.append(tag)
            ov_sub = patch.get("override_patch") if isinstance(patch.get("override_patch"), dict) else patch
            if isinstance(ov_sub, dict):
                _note(ov_sub, _IMPACT_RANK.get(str(patch.get("impact_level") or ov_sub.get("impact_level") or "medium").strip().lower(), 1))
                merged_ov.merge_patch(ov_sub)
            if patch.get("roll_weight_mult") is not None:
                f_rm = _opt_float(patch.get("roll_weight_mult"))
                if f_rm is not None: roll_weight_mult *= f_rm
            if isinstance(patch.get("unit_pop_costs"), dict):
                for rk, rv in patch["unit_pop_costs"].items():
                    rks, rvi = str(rk or "").strip(), _opt_int(rv)
                    if rks and rvi is not None and rvi > 0: unit_pop_costs[rks] = max(unit_pop_costs.get(rks, 1), rvi)
            locked_bench_roles.update(_clean_str_tuple(patch.get("locked_bench_roles")))
            blocked_deploy_roles.update(_clean_str_tuple(patch.get("blocked_deploy_roles")))
            synergy_clear_roles.update(_clean_str_tuple(patch.get("synergy_clear_roles")))
            synergy_double_emblemable_roles.update(_clean_str_tuple(patch.get("synergy_double_emblemable_roles")))
            locked_equip_roles.update(_clean_str_tuple(patch.get("locked_equip_roles")))
            undroppable_items.update(_clean_str_tuple(patch.get("undroppable_items")))
            if isinstance(patch.get("item_weight_bonuses"), dict):
                for ik, iv in _num_pairs(patch["item_weight_bonuses"]):
                    item_weight_bonuses[ik] = round(item_weight_bonuses.get(ik, 1.0) * iv, 4)
            force_front_roles.update(_clean_str_tuple(patch.get("force_front_roles")))
            force_back_roles.update(_clean_str_tuple(patch.get("force_back_roles")))
            if patch.get("priority_slot_1_carry") is True: priority_slot_1_carry = True
            if isinstance(patch.get("bond_biases"), dict):
                for bk, bv in _num_pairs(patch["bond_biases"]):
                    bond_biases[bk] = round(bond_biases.get(bk, 0.0) + bv, 4)
            if isinstance(patch.get("cost_tier_bonuses"), dict):
                for ck, cv in patch["cost_tier_bonuses"].items():
                    cki, cvf = _opt_int(ck), _opt_float(cv)
                    if cki is not None and cvf is not None: cost_tier_bonuses[cki] = round(cost_tier_bonuses.get(cki, 0.0) + cvf, 4)
            if isinstance(patch.get("behavior_flags"), dict):
                _deep_merge_behavior_flags(merged_flags, patch["behavior_flags"])
                if patch["behavior_flags"].get("no_interest") is True: no_interest_active = True
            advisories.extend(_clean_str_tuple(patch.get("advisories")))
        if no_interest_active: merged_ov.interest_cap_override = 0
        elif caps: merged_ov.interest_cap_override = max(caps)
        non_interest_target = merged_flags.get("non_interest_gold_target")
        if no_interest_active: merged_ov.gold_floor_override = int(non_interest_target) if isinstance(non_interest_target, (int, float)) and non_interest_target > 0 else 0
        elif floors:
            high_hoard = [g for g in floors if g > 50]
            if isinstance(non_interest_target, (int, float)) and non_interest_target > 0: high_hoard.append(int(non_interest_target))
            merged_ov.gold_floor_override = max(high_hoard) if high_hoard else min(floors)
        stage_info = parse_stage_progress(eff_stage); hp_tier = classify_hp_tier(eff_hp)
        if bool(stage_info is not None and stage_info.is_final) or hp_tier == "critical":
            if merged_ov.gold_floor_override is not None and merged_ov.gold_floor_override > 0:
                merged_ov.gold_floor_override = 0; merged_flags["survival_gold_floor_released"] = True; advisories.append(f"[总线生存守卫] stage={eff_stage or '-'}, hp={eff_hp}({hp_tier})，自动解除高额囤金保底以全额保命/终局冲刺")
        elif hp_tier == "danger":
            if merged_ov.gold_floor_override is not None and merged_ov.gold_floor_override > 20: merged_ov.gold_floor_override = 20; merged_flags["survival_gold_floor_capped"] = True
        if rerolls: merged_ov.reroll_cost_override = min(rerolls)
        raw_cap = merged_flags.get("max_level_cap"); hard_level_cap: Optional[int] = int(raw_cap) if isinstance(raw_cap, (int, float)) and raw_cap > 0 else None; merged_flags["max_level_cap"] = hard_level_cap
        if levels:
            merged_ov.target_level_override = max(((rank, idx, val) for idx, (rank, val) in enumerate(levels)),
                                                  key=lambda item: (item[0], item[1]))[2]
        if hard_level_cap is not None:
            merged_ov.combat_bidding_overrides["max_level_cap"] = hard_level_cap; merged_ov.target_level_override = (hard_level_cap if merged_ov.target_level_override is None
                                              else min(merged_ov.target_level_override, hard_level_cap))
            if eff_level >= hard_level_cap: merged_ov.buy_exp_weight_mult = 0.0
        if merged_flags.get("prefer_low_level_slow_roll") is True:
            if not bool(merged_ov.combat_bidding_overrides.get("disable_shop_open", False)): merged_ov.suppress_reroll_below_target = False
            if roll_weight_mult <= 1.0: roll_weight_mult = 1.25
        elif merged_flags.get("prefer_active_reroll") is True and roll_weight_mult == 1.0: roll_weight_mult = 1.25
        if merged_ov.buy_exp_weight_mult is not None: merged_ov.buy_exp_weight_mult = round(max(0.0, min(5.0, float(merged_ov.buy_exp_weight_mult))), 4)
        roll_weight_mult = round(max(0.0, min(5.0, float(roll_weight_mult))), 4)
        for key, roles in (("protected_roles", locked_bench_roles), ("force_front_roles", force_front_roles),
                           ("force_back_roles", force_back_roles)):
            if not roles: continue
            existing = list(merged_ov.combat_bidding_overrides.get(key) or ())
            for r in sorted(roles):
                if r not in existing: existing.append(r)
            merged_ov.combat_bidding_overrides[key] = existing
        if priority_slot_1_carry: merged_flags["priority_slot_1_carry"] = True; merged_ov.combat_bidding_overrides["priority_slot_1_carry"] = True
        merged_ov.matched_rule_ids = list(dict.fromkeys(matched_rule_ids)); compiled = ActiveMatchRules(override_patch=merged_ov, roll_weight_mult=roll_weight_mult,
                                    unit_pop_costs=dict(unit_pop_costs), locked_bench_roles=frozenset(locked_bench_roles),
                                    blocked_deploy_roles=frozenset(blocked_deploy_roles), max_level_cap=hard_level_cap,
                                    synergy_clear_roles=frozenset(synergy_clear_roles),
                                    synergy_double_emblemable_roles=frozenset(synergy_double_emblemable_roles),
                                    bond_biases=dict(bond_biases), cost_tier_bonuses=dict(cost_tier_bonuses),
                                    locked_equip_roles=frozenset(locked_equip_roles),
                                    undroppable_items=frozenset(undroppable_items),
                                    item_weight_bonuses=dict(item_weight_bonuses),
                                    force_front_roles=frozenset(force_front_roles),
                                    force_back_roles=frozenset(force_back_roles),
                                    priority_slot_1_carry=priority_slot_1_carry,
                                    matched_rule_ids=tuple(merged_ov.matched_rule_ids),
                                    behavior_flags=dict(merged_flags), advisories=tuple(advisories))
        with self._lock:
            self._compile_count += 1
            if can_use_cache: self._last_cache_key, self._last_compiled = cache_key, compiled
            else: self._last_cache_key, self._last_compiled = None, None
        return compiled

_BUS_LOCK = threading.RLock(); _DEFAULT_BUS: Optional[MatchRuleBus] = None

def get_match_rule_bus() -> MatchRuleBus:
    """获取线程安全的全局 MatchRuleBus 单例。"""
    global _DEFAULT_BUS
    if _DEFAULT_BUS is not None: return _DEFAULT_BUS
    with _BUS_LOCK:
        if _DEFAULT_BUS is None: _DEFAULT_BUS = MatchRuleBus()
        return _DEFAULT_BUS

def reset_match_rule_bus() -> None:
    """重置全局 MatchRuleBus 单例（用于单测隔离或跨局彻底重建）。"""
    global _DEFAULT_BUS
    with _BUS_LOCK: _DEFAULT_BUS = None

def register_rule_plugin(plugin_id: str, fn: RulePluginFn) -> None:
    """向全局 MatchRuleBus 注册命名规则插件函数。"""
    get_match_rule_bus().register_plugin(plugin_id, fn)


def unregister_rule_plugin(plugin_id: str) -> bool:
    """从全局 MatchRuleBus 注销命名规则插件函数。"""
    return get_match_rule_bus().unregister_plugin(plugin_id)


__all__ = ["HaloTargetEvaluation", "ProtagonistHaloRule", "PartnerRule", "RulePluginContext", "RulePluginFn",
           "ActiveMatchRules", "RulePluginRegistry", "MatchRuleBus", "get_match_rule_bus", "reset_match_rule_bus",
           "register_rule_plugin", "unregister_rule_plugin"]
