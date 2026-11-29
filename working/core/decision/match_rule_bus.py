# -*- coding: utf-8 -*-
"""
core/decision/match_rule_bus.py - 统一局内规则编译总线与可插拔插件注册中心 (MatchRuleBus)

三层解耦架构（Layer ②）：
- 统一汇聚局外声明式规则库：
  1) `data/high_impact_investment_rules.yaml` (via InvestmentSpecialHandler)
  2) `data/protagonist_halo_rules.yaml` (via DataRepository)
  3) `data/special_overrides.yaml` & 运行时钩子 (via SpecialOverrideRegistry)
  4) `RulePluginRegistry` 命名 Python 插件钩子（仅对极少数复杂动态逻辑按需激活）
- 对局内仅编译当前 `GLOBAL_MATCH_STATE` 已激活的 3~8 条规则，按版本与关键局势指纹做脏缓存，
  产出不可变只读 6 槽快照 `ActiveMatchRules`。
- 源码严格零硬编码任何具体中文环境、策略、光环或伙伴名称。
"""
from __future__ import annotations

import copy
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from core.decision.economy_willingness import classify_hp_tier, parse_stage_progress
from core.decision.investment_special_handler import (
    InvestmentSpecialHandler,
    _deep_merge_behavior_flags,
    get_investment_special_handler,
    normalize_investment_key,
)
from core.decision.special_overrides import (
    ResolvedSpecialOverrides,
    SpecialOverrideContext,
    SpecialOverrideRegistry,
    get_special_override_registry,
)
from core.season.repository import DataRepository, get_data_repository
from core.state_machine.session_store import (
    expand_environment_identifiers,
    expand_strategy_identifiers,
)

logger = logging.getLogger("MatchRuleBus")

_DEFAULT_HALO_RULES_FILENAME = "protagonist_halo_rules.yaml"
_DEFAULT_PARTNER_RULES_FILENAME = "partner_rules.yaml"

_IMPACT_RANK: Dict[str, int] = {
    "low": 0,
    "medium": 1,
    "high": 2,
    "critical": 3,
}


def _clean_str_tuple(raw: Any) -> Tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        s = raw.strip()
        return (s,) if s else ()
    if isinstance(raw, (list, tuple, set, frozenset)):
        out: List[str] = []
        for item in raw:
            s = str(item or "").strip()
            if s and s not in out:
                out.append(s)
        return tuple(out)
    return ()


def _clean_int_tuple(raw: Any) -> Tuple[int, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return (int(raw),)
    if isinstance(raw, (list, tuple, set, frozenset)):
        out: List[int] = []
        for item in raw:
            try:
                val = int(item)
            except (TypeError, ValueError):
                continue
            if val not in out:
                out.append(val)
        return tuple(out)
    return ()


def _opt_int(raw: Any) -> Optional[int]:
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _opt_float(raw: Any) -> Optional[float]:
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class HaloTargetEvaluation:
    """主角光环选卡与选目标角色防呆评估结果"""

    allowed: bool = True
    score_delta: float = 0.0
    avoid_main_carry: bool = False
    prefer_main_carry: bool = False
    prefer_low_weight_role: bool = False
    matched_rule_id: str = ""
    reasons: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ProtagonistHaloRule:
    """单条主角光环声明式原语规则"""

    rule_id: str
    halo_id: str
    title: str
    impact_level: str = "high"
    decision_notes: str = ""
    plugin: str = ""
    # 选卡 / 选角约束原语
    avoid_main_carry: bool = False
    prefer_main_carry: bool = False
    prefer_low_weight_role: bool = False
    avoid_special_entity: bool = False
    min_gold_to_pick: Optional[int] = None
    min_hp_to_pick: Optional[int] = None
    max_hp_to_pick: Optional[int] = None
    max_cost_tier: Optional[int] = None
    require_board_max_cost: bool = False
    require_recommended_role: bool = False
    required_roles: Tuple[str, ...] = ()
    required_cost_tiers: Tuple[int, ...] = ()
    preferred_cost_tiers: Tuple[int, ...] = ()
    required_bonds: Tuple[str, ...] = ()
    preferred_bonds: Tuple[str, ...] = ()
    # 运行时局内原语
    lock_holder_bench_no_sell: bool = False
    block_holder_deploy: bool = False
    holder_pop_cost: Optional[int] = None
    lock_holder_equipment: bool = False
    clear_holder_synergies: bool = False
    holder_emblemable_synergy_mult: int = 1
    force_holder_row: str = ""
    priority_slot_1_carry: bool = False
    interest_cap_override: Optional[int] = None
    gold_floor_override: Optional[int] = None
    reroll_cost_override: Optional[int] = None
    target_level_override: Optional[int] = None
    buy_exp_weight_mult: Optional[float] = None
    roll_weight_mult: Optional[float] = None
    undroppable_items: Tuple[str, ...] = ()
    item_weight_bonuses: Tuple[Tuple[str, float], ...] = ()
    behavior_flags: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ProtagonistHaloRule":
        tc = raw.get("target_constraints") if isinstance(raw.get("target_constraints"), dict) else {}
        re_cfg = raw.get("runtime_effects") if isinstance(raw.get("runtime_effects"), dict) else {}

        bonuses: List[Tuple[str, float]] = []
        raw_bonuses = re_cfg.get("item_weight_bonuses")
        if isinstance(raw_bonuses, dict):
            for k, v in raw_bonuses.items():
                ks = str(k or "").strip()
                fv = _opt_float(v)
                if ks and fv is not None:
                    bonuses.append((ks, fv))

        raw_flags = re_cfg.get("behavior_flags")
        flags = copy.deepcopy(raw_flags) if isinstance(raw_flags, dict) else {}

        emblem_mult = _opt_int(re_cfg.get("holder_emblemable_synergy_mult"))
        return cls(
            rule_id=str(raw.get("rule_id") or "").strip(),
            halo_id=str(raw.get("halo_id") or "").strip(),
            title=str(raw.get("title") or "").strip(),
            impact_level=str(raw.get("impact_level") or "high").strip().lower(),
            decision_notes=str(raw.get("decision_notes") or "").strip(),
            plugin=str(raw.get("plugin") or re_cfg.get("plugin") or "").strip(),
            avoid_main_carry=bool(tc.get("avoid_main_carry", False)),
            prefer_main_carry=bool(tc.get("prefer_main_carry", False)),
            prefer_low_weight_role=bool(tc.get("prefer_low_weight_role", False)),
            avoid_special_entity=bool(tc.get("avoid_special_entity", False)),
            min_gold_to_pick=_opt_int(tc.get("min_gold_to_pick")),
            min_hp_to_pick=_opt_int(tc.get("min_hp_to_pick")),
            max_hp_to_pick=_opt_int(tc.get("max_hp_to_pick")),
            max_cost_tier=_opt_int(tc.get("max_cost_tier")),
            require_board_max_cost=bool(tc.get("require_board_max_cost", False)),
            require_recommended_role=bool(tc.get("require_recommended_role", False)),
            required_roles=_clean_str_tuple(tc.get("required_roles")),
            required_cost_tiers=_clean_int_tuple(tc.get("required_cost_tiers")),
            preferred_cost_tiers=_clean_int_tuple(tc.get("preferred_cost_tiers")),
            required_bonds=_clean_str_tuple(tc.get("required_bonds")),
            preferred_bonds=_clean_str_tuple(tc.get("preferred_bonds")),
            lock_holder_bench_no_sell=bool(re_cfg.get("lock_holder_bench_no_sell", False)),
            block_holder_deploy=bool(re_cfg.get("block_holder_deploy", False)),
            holder_pop_cost=_opt_int(re_cfg.get("holder_pop_cost")),
            lock_holder_equipment=bool(re_cfg.get("lock_holder_equipment", False)),
            clear_holder_synergies=bool(re_cfg.get("clear_holder_synergies", False)),
            holder_emblemable_synergy_mult=max(1, emblem_mult) if emblem_mult is not None else 1,
            force_holder_row=str(re_cfg.get("force_holder_row") or "").strip(),
            priority_slot_1_carry=bool(re_cfg.get("priority_slot_1_carry", False)),
            interest_cap_override=_opt_int(re_cfg.get("interest_cap_override")),
            gold_floor_override=_opt_int(re_cfg.get("gold_floor_override")),
            reroll_cost_override=_opt_int(re_cfg.get("reroll_cost_override")),
            target_level_override=_opt_int(re_cfg.get("target_level_override")),
            buy_exp_weight_mult=_opt_float(re_cfg.get("buy_exp_weight_mult")),
            roll_weight_mult=_opt_float(re_cfg.get("roll_weight_mult")),
            undroppable_items=_clean_str_tuple(re_cfg.get("undroppable_items")),
            item_weight_bonuses=tuple(bonuses),
            behavior_flags=flags,
        )


@dataclass(frozen=True)
class PartnerRule:
    """单条奇遇伙伴声明式原语规则（支持按位面 active_planes 条件生效）"""

    rule_id: str
    variant_id: str
    partner_name: str = ""
    display_label: str = ""
    impact_level: str = "medium"
    decision_notes: str = ""
    plugin: str = ""
    active_planes: Tuple[int, ...] = ()
    override_patch: Dict[str, Any] = field(default_factory=dict)
    roll_weight_mult: Optional[float] = None
    undroppable_items: Tuple[str, ...] = ()
    item_weight_bonuses: Tuple[Tuple[str, float], ...] = ()
    bond_biases: Tuple[Tuple[str, float], ...] = ()
    behavior_flags: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "PartnerRule":
        ov = raw.get("override_patch")
        flags = raw.get("behavior_flags")

        bonuses: List[Tuple[str, float]] = []
        raw_bonuses = raw.get("item_weight_bonuses")
        if isinstance(raw_bonuses, dict):
            for k, v in raw_bonuses.items():
                ks = str(k or "").strip()
                fv = _opt_float(v)
                if ks and fv is not None:
                    bonuses.append((ks, fv))

        biases: List[Tuple[str, float]] = []
        raw_biases = raw.get("bond_biases")
        if isinstance(raw_biases, dict):
            for k, v in raw_biases.items():
                ks = str(k or "").strip()
                fv = _opt_float(v)
                if ks and fv is not None:
                    biases.append((ks, fv))

        return cls(
            rule_id=str(raw.get("rule_id") or "").strip(),
            variant_id=str(raw.get("variant_id") or "").strip(),
            partner_name=str(raw.get("partner_name") or "").strip(),
            display_label=str(raw.get("display_label") or "").strip(),
            impact_level=str(raw.get("impact_level") or "medium").strip().lower(),
            decision_notes=str(raw.get("decision_notes") or "").strip(),
            plugin=str(raw.get("plugin") or "").strip(),
            active_planes=_clean_int_tuple(raw.get("active_planes")),
            override_patch=copy.deepcopy(ov) if isinstance(ov, dict) else {},
            roll_weight_mult=_opt_float(raw.get("roll_weight_mult")),
            undroppable_items=_clean_str_tuple(raw.get("undroppable_items")),
            item_weight_bonuses=tuple(bonuses),
            bond_biases=tuple(biases),
            behavior_flags=copy.deepcopy(flags) if isinstance(flags, dict) else {},
        )


@dataclass(frozen=True)
class RulePluginContext:
    """传递给命名 Python 插件钩子的只读上下文快照"""

    plugin_id: str
    rule_id: str = ""
    holder_role: str = ""
    stage: str = ""
    gold: int = 0
    hp: int = 100
    level: int = 1
    main_bond: str = ""
    environments: Tuple[str, ...] = ()
    strategies: Tuple[str, ...] = ()
    board_roles: Tuple[str, ...] = ()
    active_synergies: Tuple[str, ...] = ()
    role_halos: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()
    partner_name: str = ""
    partner_variant_id: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


RulePluginFn = Callable[[RulePluginContext], Optional[Dict[str, Any]]]


@dataclass(frozen=True)
class ActiveMatchRules:
    """编译后的 6 大固定扩展槽只读快照"""

    # 槽 ① 经济与策略覆盖
    override_patch: ResolvedSpecialOverrides = field(default_factory=ResolvedSpecialOverrides)
    roll_weight_mult: float = 1.0

    # 槽 ② 人口与禁卖/禁上
    unit_pop_costs: Dict[str, int] = field(default_factory=dict)
    locked_bench_roles: FrozenSet[str] = frozenset()
    blocked_deploy_roles: FrozenSet[str] = frozenset()
    max_level_cap: Optional[int] = None

    # 槽 ③ 动态羁绊计数
    synergy_clear_roles: FrozenSet[str] = frozenset()
    synergy_double_emblemable_roles: FrozenSet[str] = frozenset()
    bond_biases: Dict[str, float] = field(default_factory=dict)
    cost_tier_bonuses: Dict[int, float] = field(default_factory=dict)

    # 槽 ④ 装备穿戴与拆装锁
    locked_equip_roles: FrozenSet[str] = frozenset()
    undroppable_items: FrozenSet[str] = frozenset()
    item_weight_bonuses: Dict[str, float] = field(default_factory=dict)

    # 槽 ⑤ 站位约束
    force_front_roles: FrozenSet[str] = frozenset()
    force_back_roles: FrozenSet[str] = frozenset()
    priority_slot_1_carry: bool = False

    # 元信息与调试追踪
    matched_rule_ids: Tuple[str, ...] = ()
    behavior_flags: Dict[str, Any] = field(default_factory=dict)
    advisories: Tuple[str, ...] = ()


class RulePluginRegistry:
    """线程安全的命名规则插件注册中心（仅对极少数复杂机制按需触发）"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._plugins: Dict[str, RulePluginFn] = {}
        self._version: int = 0

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def register_plugin(self, plugin_id: str, fn: RulePluginFn) -> None:
        pid = str(plugin_id or "").strip()
        if not pid or not callable(fn):
            raise ValueError("plugin_id 不能为空且 fn 必须可调用")
        with self._lock:
            self._plugins[pid] = fn
            self._version += 1

    def unregister_plugin(self, plugin_id: str) -> bool:
        pid = str(plugin_id or "").strip()
        if not pid:
            return False
        with self._lock:
            existed = self._plugins.pop(pid, None) is not None
            if existed:
                self._version += 1
            return existed

    def get_plugin(self, plugin_id: str) -> Optional[RulePluginFn]:
        pid = str(plugin_id or "").strip()
        if not pid:
            return None
        with self._lock:
            return self._plugins.get(pid)

    def list_plugins(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._plugins.keys()))

    def clear(self) -> None:
        with self._lock:
            if self._plugins:
                self._plugins.clear()
                self._version += 1


class _HaloRuleIndex:
    """不可变主角光环规则索引，按 mtime_ns 原子切换"""

    def __init__(self, rules: Tuple[ProtagonistHaloRule, ...], mtime_ns: Optional[int]) -> None:
        self.rules: Tuple[ProtagonistHaloRule, ...] = rules
        self.mtime_ns: Optional[int] = mtime_ns
        self.by_rule_id: Dict[str, ProtagonistHaloRule] = {}
        self.by_halo_id: Dict[str, ProtagonistHaloRule] = {}
        self.by_title: Dict[str, ProtagonistHaloRule] = {}
        self.by_norm: Dict[str, ProtagonistHaloRule] = {}

        for r in rules:
            if r.rule_id:
                self.by_rule_id[r.rule_id] = r
            if r.halo_id:
                self.by_halo_id[r.halo_id] = r
                self.by_halo_id[r.halo_id.casefold()] = r
            if r.title:
                self.by_title[r.title] = r
                norm = normalize_investment_key(r.title)
                if norm:
                    self.by_norm[norm] = r

    def match(self, token: Any) -> Optional[ProtagonistHaloRule]:
        raw = str(token or "").strip()
        if not raw:
            return None
        hit = (
            self.by_rule_id.get(raw)
            or self.by_halo_id.get(raw)
            or self.by_halo_id.get(raw.casefold())
            or self.by_title.get(raw)
        )
        if hit is not None:
            return hit
        norm = normalize_investment_key(raw)
        return self.by_norm.get(norm) if norm else None


class _PartnerRuleIndex:
    """不可变奇遇伙伴规则索引，按 mtime_ns 原子切换（按 variant_id 精准优先）"""

    def __init__(self, rules: Tuple[PartnerRule, ...], mtime_ns: Optional[int]) -> None:
        self.rules: Tuple[PartnerRule, ...] = rules
        self.mtime_ns: Optional[int] = mtime_ns
        self.by_rule_id: Dict[str, PartnerRule] = {}
        self.by_variant_id: Dict[str, PartnerRule] = {}
        self.by_label: Dict[str, PartnerRule] = {}
        self.by_norm_label: Dict[str, PartnerRule] = {}
        self.by_bare_name: Dict[str, PartnerRule] = {}

        for r in rules:
            if r.rule_id:
                self.by_rule_id[r.rule_id] = r
            if r.variant_id:
                self.by_variant_id[r.variant_id] = r
                self.by_variant_id[r.variant_id.casefold()] = r
            if r.display_label:
                self.by_label[r.display_label] = r
                norm = normalize_investment_key(r.display_label)
                if norm:
                    self.by_norm_label[norm] = r
            if not r.variant_id and r.partner_name:
                self.by_bare_name[r.partner_name] = r

    def match(
        self,
        *,
        variant_id: str = "",
        partner_name: str = "",
        display_label: str = "",
    ) -> Optional[PartnerRule]:
        vid = str(variant_id or "").strip()
        if vid:
            hit = self.by_variant_id.get(vid) or self.by_variant_id.get(vid.casefold()) or self.by_rule_id.get(vid)
            if hit is not None:
                return hit
        lbl = str(display_label or "").strip()
        if lbl:
            hit = self.by_label.get(lbl)
            if hit is not None:
                return hit
            norm = normalize_investment_key(lbl)
            if norm:
                hit = self.by_norm_label.get(norm)
                if hit is not None:
                    return hit
        pname = str(partner_name or "").strip()
        if pname:
            hit = self.by_variant_id.get(pname) or self.by_label.get(pname) or self.by_bare_name.get(pname)
            if hit is not None:
                return hit
        return None


def _extract_role_halos(match_state_or_snapshot: Any) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    """从 GlobalMatchState 或 MatchStateSnapshot 提取稳定的 (role_name, (halo_ids...)) 绑定表"""
    if match_state_or_snapshot is None:
        return ()

    merged: Dict[str, List[str]] = {}

    def _add(role: str, halos: Iterable[Any]) -> None:
        rn = str(role or "").strip()
        if not rn or not halos:
            return
        bucket = merged.setdefault(rn, [])
        for h in halos:
            hs = str(h or "").strip()
            if hs and hs not in bucket:
                bucket.append(hs)

    # 1) GlobalMatchState._role_halos_memory / field_characters（含尚未同步到 field_units 的刚选光环）
    role_mem = getattr(match_state_or_snapshot, "_role_halos_memory", None)
    if isinstance(role_mem, Mapping):
        for r, hs in role_mem.items():
            _add(str(r), hs)

    fc = getattr(match_state_or_snapshot, "field_characters", None)
    if isinstance(fc, Mapping):
        for r, rec in fc.items():
            hs = getattr(rec, "protagonist_halos", None) if not isinstance(rec, Mapping) else rec.get("protagonist_halos")
            if hs:
                _add(str(r), hs)

    # 2) MatchStateSnapshot / GlobalMatchState 的 field_units 与 bench_units
    for attr in ("field_units", "bench_units"):
        units = getattr(match_state_or_snapshot, attr, None) or ()
        for u in units:
            rn = u.get("role_name", "") if isinstance(u, Mapping) else getattr(u, "role_name", "")
            hs = u.get("protagonist_halos", ()) if isinstance(u, Mapping) else getattr(u, "protagonist_halos", ())
            if rn and hs:
                _add(str(rn), hs)

    return tuple((r, tuple(hs)) for r, hs in sorted(merged.items()) if hs)


def _extract_partner_fields(match_state_or_snapshot: Any) -> Tuple[str, str, str]:
    p_obj = getattr(match_state_or_snapshot, "partner", None) if match_state_or_snapshot is not None else None
    if isinstance(p_obj, Mapping):
        return (
            str(p_obj.get("name") or "").strip(),
            str(p_obj.get("variant_id") or "").strip(),
            str(p_obj.get("display_label") or "").strip(),
        )
    if p_obj is not None:
        return (
            str(getattr(p_obj, "name", "") or "").strip(),
            str(getattr(p_obj, "variant_id", "") or "").strip(),
            str(getattr(p_obj, "display_label", "") or "").strip(),
        )
    return ("", "", "")


class MatchRuleBus:
    """统一局内规则编译总线：脏缓存 + 冲突安全归并 + 6 槽分发 + 光环选人防呆"""

    def __init__(
        self,
        *,
        data_dir: Optional[Union[str, Path]] = None,
        halo_rules_filename: str = _DEFAULT_HALO_RULES_FILENAME,
        partner_rules_filename: str = _DEFAULT_PARTNER_RULES_FILENAME,
        investment_handler: Optional[InvestmentSpecialHandler] = None,
        override_registry: Optional[SpecialOverrideRegistry] = None,
        plugin_registry: Optional[RulePluginRegistry] = None,
    ) -> None:
        self._repo: DataRepository = get_data_repository(data_dir)
        self._halo_filename: str = str(halo_rules_filename or _DEFAULT_HALO_RULES_FILENAME).strip()
        self._partner_filename: str = str(partner_rules_filename or _DEFAULT_PARTNER_RULES_FILENAME).strip()
        self._investment_handler: InvestmentSpecialHandler = investment_handler or (
            InvestmentSpecialHandler(data_dir=data_dir) if data_dir is not None else get_investment_special_handler()
        )
        self._override_registry: SpecialOverrideRegistry = override_registry or get_special_override_registry()
        self.plugins: RulePluginRegistry = plugin_registry or RulePluginRegistry()

        self._lock = threading.RLock()
        self._halo_index: Optional[_HaloRuleIndex] = None
        self._halo_rules_version: int = 0
        self._partner_index: Optional[_PartnerRuleIndex] = None
        self._partner_rules_version: int = 0
        self._last_cache_key: Optional[Tuple[Any, ...]] = None
        self._last_compiled: Optional[ActiveMatchRules] = None
        self._compile_count: int = 0
        self._compile_failure_count: int = 0
        self.reload()

    @property
    def compile_count(self) -> int:
        with self._lock:
            return self._compile_count

    @property
    def compile_failure_count(self) -> int:
        with self._lock:
            return self._compile_failure_count

    @property
    def rules_version(self) -> Tuple[int, int, int, int, int]:
        self._ensure_fresh_halo_index()
        self._ensure_fresh_partner_index()
        return (
            int(self._halo_rules_version),
            int(self._partner_rules_version),
            int(getattr(self._investment_handler, "rules_version", 0) or 0),
            int(getattr(self._override_registry, "rules_version", 0) or 0),
            int(self.plugins.version),
        )

    def _build_halo_index_from_repo(self) -> _HaloRuleIndex:
        mtime_ns = self._repo.get_mtime_ns(self._halo_filename)
        if self._halo_filename == _DEFAULT_HALO_RULES_FILENAME and hasattr(self._repo, "get_protagonist_halo_rules"):
            raw = self._repo.get_protagonist_halo_rules()
        else:
            raw = self._repo.get_yaml(self._halo_filename, default={})
        rules: List[ProtagonistHaloRule] = []
        if isinstance(raw, dict):
            raw_rules = raw.get("rules") or []
            if isinstance(raw_rules, list):
                for item in raw_rules:
                    if not isinstance(item, dict):
                        continue
                    rid = str(item.get("rule_id") or "").strip()
                    if not rid or rid.startswith("_"):
                        continue
                    try:
                        rules.append(ProtagonistHaloRule.from_dict(item))
                    except Exception as exc:
                        logger.warning("解析主角光环规则 %s 失败: %s", rid, exc)
        return _HaloRuleIndex(tuple(rules), mtime_ns)

    def _ensure_fresh_halo_index(self) -> _HaloRuleIndex:
        cur_mtime = self._repo.get_mtime_ns(self._halo_filename)
        idx = self._halo_index
        if idx is not None and idx.mtime_ns == cur_mtime:
            return idx
        with self._lock:
            idx = self._halo_index
            if idx is not None and idx.mtime_ns == cur_mtime:
                return idx
            self._halo_index = self._build_halo_index_from_repo()
            self._halo_rules_version += 1
            self._last_cache_key = None
            return self._halo_index

    def _build_partner_index_from_repo(self) -> _PartnerRuleIndex:
        mtime_ns = self._repo.get_mtime_ns(self._partner_filename)
        if self._partner_filename == _DEFAULT_PARTNER_RULES_FILENAME and hasattr(self._repo, "get_partner_rules"):
            raw = self._repo.get_partner_rules()
        else:
            raw = self._repo.get_yaml(self._partner_filename, default={})
        rules: List[PartnerRule] = []
        if isinstance(raw, dict):
            raw_rules = raw.get("rules") or []
            if isinstance(raw_rules, list):
                for item in raw_rules:
                    if not isinstance(item, dict):
                        continue
                    rid = str(item.get("rule_id") or "").strip()
                    if not rid or rid.startswith("_"):
                        continue
                    try:
                        rules.append(PartnerRule.from_dict(item))
                    except Exception as exc:
                        logger.warning("解析奇遇伙伴规则 %s 失败: %s", rid, exc)
        return _PartnerRuleIndex(tuple(rules), mtime_ns)

    def _ensure_fresh_partner_index(self) -> _PartnerRuleIndex:
        cur_mtime = self._repo.get_mtime_ns(self._partner_filename)
        idx = self._partner_index
        if idx is not None and idx.mtime_ns == cur_mtime:
            return idx
        with self._lock:
            idx = self._partner_index
            if idx is not None and idx.mtime_ns == cur_mtime:
                return idx
            self._partner_index = self._build_partner_index_from_repo()
            self._partner_rules_version += 1
            self._last_cache_key = None
            return self._partner_index

    def reload(self) -> None:
        """强制失效缓存并热重载主角光环与奇遇伙伴声明式规则表。"""
        with self._lock:
            self._repo.invalidate(self._halo_filename)
            self._repo.invalidate(self._partner_filename)
            self._halo_index = self._build_halo_index_from_repo()
            self._partner_index = self._build_partner_index_from_repo()
            self._halo_rules_version += 1
            self._partner_rules_version += 1
            self._last_cache_key = None
            self._last_compiled = None

    def invalidate_cache(self) -> None:
        with self._lock:
            self._last_cache_key = None
            self._last_compiled = None

    def register_plugin(self, plugin_id: str, fn: RulePluginFn) -> None:
        self.plugins.register_plugin(plugin_id, fn)
        self.invalidate_cache()

    def unregister_plugin(self, plugin_id: str) -> bool:
        removed = self.plugins.unregister_plugin(plugin_id)
        if removed:
            self.invalidate_cache()
        return removed

    def match_halo_rule(self, halo_title_or_id: Any) -> Optional[ProtagonistHaloRule]:
        idx = self._ensure_fresh_halo_index()
        return idx.match(halo_title_or_id)

    def list_halo_rules(self) -> Tuple[ProtagonistHaloRule, ...]:
        return self._ensure_fresh_halo_index().rules

    def match_partner_rule(
        self,
        variant_id: str = "",
        *,
        partner_name: str = "",
        display_label: str = "",
    ) -> Optional[PartnerRule]:
        idx = self._ensure_fresh_partner_index()
        return idx.match(
            variant_id=variant_id,
            partner_name=partner_name,
            display_label=display_label,
        )

    def list_partner_rules(self) -> Tuple[PartnerRule, ...]:
        return self._ensure_fresh_partner_index().rules

    def evaluate_halo_for_role(
        self,
        halo_title_or_id: Any,
        role_name: str = "",
        *,
        role_cost: Optional[int] = None,
        role_bonds: Sequence[str] = (),
        is_main_carry: bool = False,
        is_special_entity: bool = False,
        has_existing_halo: bool = False,
        gold: Optional[int] = None,
        hp: Optional[int] = None,
        board_max_cost: Optional[int] = None,
        is_recommended_role: Optional[bool] = None,
    ) -> HaloTargetEvaluation:
        """评估某主角光环对指定候选角色（及当前局势）的合规性与防呆打分修正。"""
        rule = self.match_halo_rule(halo_title_or_id)
        clean_role = str(role_name or "").strip()
        # 0) 全局硬规则：主角光环会互相覆盖，已持有主角光环的角色不能再作为可选对象
        if clean_role and has_existing_halo:
            return HaloTargetEvaluation(
                allowed=False,
                score_delta=-500.0,
                avoid_main_carry=bool(rule.avoid_main_carry) if rule is not None else False,
                prefer_main_carry=bool(rule.prefer_main_carry) if rule is not None else False,
                prefer_low_weight_role=bool(rule.prefer_low_weight_role) if rule is not None else False,
                matched_rule_id=rule.rule_id if rule is not None else "",
                reasons=("role_already_has_protagonist_halo",),
            )
        if rule is None:
            return HaloTargetEvaluation(allowed=True, score_delta=0.0, avoid_main_carry=False)

        allowed = True
        score_delta = 0.0
        reasons: List[str] = []

        # 1) 局势门槛检查（如立即扣金/掉血类或仅低血才拿类光环）
        if rule.min_gold_to_pick is not None and gold is not None and int(gold) < int(rule.min_gold_to_pick):
            allowed = False
            score_delta -= 120.0
            reasons.append(f"gold({int(gold)})<min_gold({int(rule.min_gold_to_pick)})")

        if rule.min_hp_to_pick is not None and hp is not None and int(hp) < int(rule.min_hp_to_pick):
            allowed = False
            score_delta -= 120.0
            reasons.append(f"hp({int(hp)})<min_hp({int(rule.min_hp_to_pick)})")

        if rule.max_hp_to_pick is not None and hp is not None and int(hp) > int(rule.max_hp_to_pick):
            allowed = False
            score_delta -= 150.0
            reasons.append(f"hp({int(hp)})>max_hp({int(rule.max_hp_to_pick)})")

        # 2) 角色约束检查（当传入具体 role_name 时执行）
        if clean_role:
            if rule.avoid_special_entity and is_special_entity:
                allowed = False
                score_delta -= 200.0
                reasons.append("avoid_special_entity")

            if rule.avoid_main_carry and is_main_carry:
                allowed = False
                score_delta -= 150.0
                reasons.append("avoid_main_carry")

            if rule.prefer_main_carry and is_main_carry:
                score_delta += 30.0
                reasons.append("matched_main_carry")

            if rule.required_roles:
                if clean_role not in rule.required_roles:
                    allowed = False
                    score_delta -= 200.0
                    reasons.append(f"role_not_in_required:{','.join(rule.required_roles)}")
                else:
                    score_delta += 35.0
                    reasons.append("matched_required_role")

            if rule.require_recommended_role and is_recommended_role is not None:
                if not is_recommended_role:
                    allowed = False
                    score_delta -= 180.0
                    reasons.append("not_recommended_role")
                else:
                    score_delta += 30.0
                    reasons.append("matched_recommended_role")

            if rule.required_bonds:
                clean_bonds = {str(b).strip() for b in (role_bonds or ()) if str(b).strip()}
                if not any(rb in clean_bonds for rb in rule.required_bonds):
                    allowed = False
                    score_delta -= 150.0
                    reasons.append(f"missing_required_bonds:{','.join(rule.required_bonds)}")
                else:
                    score_delta += 25.0
                    reasons.append("matched_required_bond")
            if rule.preferred_bonds:
                clean_bonds = {str(b).strip() for b in (role_bonds or ()) if str(b).strip()}
                if any(pb in clean_bonds for pb in rule.preferred_bonds):
                    score_delta += 20.0
                    reasons.append("matched_preferred_bond")

            if role_cost is not None:
                c_val = int(role_cost)
                if rule.max_cost_tier is not None and c_val > int(rule.max_cost_tier):
                    allowed = False
                    score_delta -= 150.0
                    reasons.append(f"cost({c_val})>max_cost({int(rule.max_cost_tier)})")
                if rule.require_board_max_cost and board_max_cost is not None:
                    if c_val < int(board_max_cost):
                        allowed = False
                        score_delta -= 150.0
                        reasons.append(f"cost({c_val})<board_max_cost({int(board_max_cost)})")
                    else:
                        score_delta += 25.0
                        reasons.append("matched_board_max_cost")
                if rule.required_cost_tiers:
                    if c_val not in rule.required_cost_tiers:
                        allowed = False
                        score_delta -= 150.0
                        reasons.append(f"cost({c_val})_not_in_{rule.required_cost_tiers}")
                    else:
                        score_delta += 20.0
                        reasons.append("matched_required_cost")
                if rule.preferred_cost_tiers:
                    if c_val in rule.preferred_cost_tiers:
                        score_delta += 20.0
                        reasons.append("matched_preferred_cost")

        return HaloTargetEvaluation(
            allowed=allowed,
            score_delta=round(score_delta, 4),
            avoid_main_carry=bool(rule.avoid_main_carry),
            prefer_main_carry=bool(rule.prefer_main_carry),
            prefer_low_weight_role=bool(rule.prefer_low_weight_role),
            matched_rule_id=rule.rule_id,
            reasons=tuple(reasons),
        )

    def _has_dynamic_override_hooks(self) -> bool:
        reg = self._override_registry
        return bool(
            getattr(reg, "_partner_hooks", None)
            or getattr(reg, "_environment_hooks", None)
            or getattr(reg, "_strategy_hooks", None)
        )

    def _override_registry_target_level_rank(self, reg_resolved: Any) -> int:
        """回查特殊覆盖规则的真实 impact_level，避免 getattr 恒缺省为 high 导致静默降级。

        未来版本 ResolvedSpecialOverrides 若携带 impact_level 则直接采用；
        否则按 matched_rule_ids 回查 YAML 规则 overrides 中声明的 impact_level。
        """
        explicit = getattr(reg_resolved, "impact_level", None)
        if explicit:
            return _IMPACT_RANK.get(str(explicit).strip().lower(), 1)
        best_rank = _IMPACT_RANK.get("high", 2)
        rules_by_id = {
            getattr(r, "rule_id", ""): r
            for r in (getattr(self._override_registry, "rules", None) or [])
        }
        for rid in (getattr(reg_resolved, "matched_rule_ids", None) or []):
            rule = rules_by_id.get(str(rid))
            if rule is None:
                continue
            ov = getattr(rule, "overrides", None)
            if isinstance(ov, dict) and ov.get("target_level_override") is not None:
                lvl = str(ov.get("impact_level") or "").strip().lower()
                if lvl:
                    best_rank = max(best_rank, _IMPACT_RANK.get(lvl, 1))
        return best_rank

    def compile(
        self,
        match_state_or_snapshot: Any = None,
        *,
        gold: Optional[int] = None,
        hp: Optional[int] = None,
        level: Optional[int] = None,
        stage: Optional[str] = None,
        board_roles: Sequence[str] = (),
        main_bond: Optional[str] = None,
        active_synergies: Optional[Sequence[str]] = None,
        extra: Optional[Dict[str, Any]] = None,
        force_recompile: bool = False,
    ) -> ActiveMatchRules:
        """编译当前对局已激活的全部规则为不可变 6 槽快照 ActiveMatchRules（带失败告警与计数）。"""
        try:
            return self._compile_inner(
                match_state_or_snapshot,
                gold=gold,
                hp=hp,
                level=level,
                stage=stage,
                board_roles=board_roles,
                main_bond=main_bond,
                active_synergies=active_synergies,
                extra=extra,
                force_recompile=force_recompile,
            )
        except Exception as exc:
            with self._lock:
                self._compile_failure_count += 1
            logger.warning(
                "MatchRuleBus 规则编译失败（累计 %d 次）: %s", self._compile_failure_count, exc
            )
            raise

    def _compile_inner(
        self,
        match_state_or_snapshot: Any = None,
        *,
        gold: Optional[int] = None,
        hp: Optional[int] = None,
        level: Optional[int] = None,
        stage: Optional[str] = None,
        board_roles: Sequence[str] = (),
        main_bond: Optional[str] = None,
        active_synergies: Optional[Sequence[str]] = None,
        extra: Optional[Dict[str, Any]] = None,
        force_recompile: bool = False,
    ) -> ActiveMatchRules:
        """编译当前对局已激活的全部规则为不可变 6 槽快照 ActiveMatchRules（带版本脏缓存）。"""
        halo_idx = self._ensure_fresh_halo_index()
        partner_idx = self._ensure_fresh_partner_index()
        ms = match_state_or_snapshot

        ms_match_id = str(getattr(ms, "match_id", "") or "") if ms is not None else ""
        ms_version = int(getattr(ms, "version", 0) or 0) if ms is not None else 0

        eff_gold = int(gold) if gold is not None else int(getattr(ms, "gold", 0) or 0)
        raw_hp = hp if hp is not None else (getattr(ms, "hp", None) if ms is not None else None)
        eff_hp = int(raw_hp) if raw_hp is not None else 100
        raw_level = level if level is not None else (getattr(ms, "max_pop", None) if ms is not None else None)
        eff_level = max(1, int(raw_level or 1))
        eff_stage = str(
            stage if stage is not None else (getattr(ms, "stage", "") if ms is not None else "")
        ).strip()
        eff_main_bond = str(
            main_bond if main_bond is not None else (getattr(ms, "main_bond", "") if ms is not None else "")
        ).strip()

        clean_board_roles = tuple(sorted({str(r).strip() for r in (board_roles or ()) if str(r).strip()}))
        if active_synergies is not None:
            clean_synergies = tuple(sorted({str(s).strip() for s in active_synergies if str(s).strip()}))
        elif ms is not None:
            raw_syns = getattr(ms, "active_synergy_names", None)
            if raw_syns is None:
                syn_map = getattr(ms, "active_synergies", None)
                raw_syns = syn_map.keys() if isinstance(syn_map, Mapping) else ()
            clean_synergies = tuple(sorted({str(s).strip() for s in raw_syns if str(s).strip()}))
        else:
            clean_synergies = ()

        role_halos = _extract_role_halos(ms)
        extra_dict = dict(extra) if isinstance(extra, dict) else {}
        extra_plugins = _clean_str_tuple(extra_dict.get("active_plugins"))

        cache_key = (
            ms_match_id,
            ms_version,
            self.rules_version,
            eff_gold,
            eff_hp,
            eff_level,
            eff_stage,
            eff_main_bond,
            clean_board_roles,
            clean_synergies,
            role_halos,
            extra_plugins,
        )

        can_use_cache = (
            not force_recompile
            and not self._has_dynamic_override_hooks()
            and not extra_plugins
        )
        if can_use_cache:
            with self._lock:
                if self._last_cache_key == cache_key and self._last_compiled is not None:
                    return self._last_compiled

        # ------------------------------------------------------------------
        # Stage 1: 提取本局激活的投资环境 / 投资策略 / 奇遇伙伴
        # ------------------------------------------------------------------
        raw_envs: Tuple[str, ...] = ()
        raw_strats: Tuple[str, ...] = ()
        if ms is not None:
            ms_envs = getattr(ms, "investment_environments", None)
            if ms_envs:
                raw_envs = tuple(str(e).strip() for e in ms_envs if str(e).strip())
            else:
                single_env = getattr(ms, "investment_environment", None)
                if single_env:
                    raw_envs = (str(single_env).strip(),)
            ms_strats = getattr(ms, "investment_strategies", None) or ()
            raw_strats = tuple(str(s).strip() for s in ms_strats if str(s).strip())

        envs = expand_environment_identifiers(raw_envs) if raw_envs else ()
        strats = expand_strategy_identifiers(raw_strats) if raw_strats else ()
        p_name, p_vid, p_label = _extract_partner_fields(ms)

        # ------------------------------------------------------------------
        # Stage 2: 归并投资环境/策略（251 条 Layer ① 规则）
        # ------------------------------------------------------------------
        inv_assessment = self._investment_handler.assess(
            environments=envs,
            strategies=strats,
            stage=eff_stage,
            gold=eff_gold,
            hp=eff_hp,
            level=eff_level,
            board_roles=clean_board_roles,
            active_synergies=clean_synergies,
        )

        merged_ov = ResolvedSpecialOverrides()
        merged_ov.merge_patch(inv_assessment.override_patch)
        merged_flags: Dict[str, Any] = copy.deepcopy(inv_assessment.behavior_flags)
        bond_biases: Dict[str, float] = dict(inv_assessment.bond_biases)
        cost_tier_bonuses: Dict[int, float] = {
            int(k): float(v) for k, v in (inv_assessment.cost_tier_bonuses or {}).items()
        }
        advisories: List[str] = list(inv_assessment.advisories)
        matched_rule_ids: List[str] = list(merged_ov.matched_rule_ids)

        # 冲突归并收集器
        explicit_interest_caps: List[int] = []
        explicit_gold_floors: List[int] = []
        explicit_reroll_costs: List[int] = []
        explicit_target_levels: List[Tuple[int, int]] = []
        no_interest_active = bool(merged_flags.get("no_interest") is True)
        if merged_ov.interest_cap_override is not None:
            explicit_interest_caps.append(int(merged_ov.interest_cap_override))
            if int(merged_ov.interest_cap_override) == 0:
                no_interest_active = True
        if merged_ov.gold_floor_override is not None:
            explicit_gold_floors.append(int(merged_ov.gold_floor_override))
        if merged_ov.reroll_cost_override is not None:
            explicit_reroll_costs.append(int(merged_ov.reroll_cost_override))
        inv_target_level_added = False
        for inv_rule in inv_assessment.matched_rules:
            inv_patch = getattr(inv_rule, "override_patch", None)
            if isinstance(inv_patch, dict) and inv_patch.get("target_level_override") is not None:
                inv_rank = _IMPACT_RANK.get(
                    str(getattr(inv_rule, "impact_level", "medium") or "medium").strip().lower(),
                    1,
                )
                explicit_target_levels.append((inv_rank, max(1, int(inv_patch["target_level_override"]))))
                inv_target_level_added = True
        if merged_ov.target_level_override is not None and not inv_target_level_added:
            fallback_rank = max(
                (
                    _IMPACT_RANK.get(
                        str(getattr(r, "impact_level", "medium") or "medium").strip().lower(),
                        1,
                    )
                    for r in inv_assessment.matched_rules
                ),
                default=_IMPACT_RANK.get("medium", 1),
            )
            explicit_target_levels.append((fallback_rank, max(1, int(merged_ov.target_level_override))))

        roll_weight_mult = 1.0
        unit_pop_costs: Dict[str, int] = {}
        locked_bench_roles: Set[str] = set()
        blocked_deploy_roles: Set[str] = set()
        synergy_clear_roles: Set[str] = set()
        synergy_double_emblemable_roles: Set[str] = set()
        locked_equip_roles: Set[str] = set()
        undroppable_items: Set[str] = set()
        item_weight_bonuses: Dict[str, float] = {}
        force_front_roles: Set[str] = set()
        force_back_roles: Set[str] = set()
        priority_slot_1_carry = False
        pending_plugins: List[Tuple[str, str, str]] = []  # (plugin_id, rule_id, holder_role)

        # 同步投资规则中可能声明的插件 ID 与装备权重乘子（纯数据驱动，零硬编码名称）
        for inv_rule in inv_assessment.matched_rules:
            inv_pid = str(inv_rule.behavior_flags.get("plugin") or "").strip()
            if inv_pid:
                pending_plugins.append((inv_pid, inv_rule.rule_id, ""))
            raw_inv_item_bonuses = inv_rule.behavior_flags.get("item_weight_bonuses")
            if isinstance(raw_inv_item_bonuses, dict):
                for item_name, bonus_mult in raw_inv_item_bonuses.items():
                    iname = str(item_name or "").strip()
                    bval = _opt_float(bonus_mult)
                    if iname and bval is not None and bval > 0:
                        item_weight_bonuses[iname] = round(
                            item_weight_bonuses.get(iname, 1.0) * float(bval),
                            4,
                        )

        # ------------------------------------------------------------------
        # Stage 3: 逐角色绑定已选主角光环原语
        # ------------------------------------------------------------------
        matched_halo_pairs: List[Tuple[str, ProtagonistHaloRule]] = []
        for holder_role, halo_tokens in role_halos:
            seen_for_role: Set[str] = set()
            for token in halo_tokens:
                h_rule = halo_idx.match(token)
                if h_rule is None or h_rule.rule_id in seen_for_role:
                    continue
                seen_for_role.add(h_rule.rule_id)
                matched_halo_pairs.append((holder_role, h_rule))

        matched_halo_pairs.sort(
            key=lambda pair: (_IMPACT_RANK.get(pair[1].impact_level, 1), pair[1].rule_id, pair[0])
        )

        for holder_role, h_rule in matched_halo_pairs:
            if h_rule.rule_id and h_rule.rule_id not in matched_rule_ids:
                matched_rule_ids.append(h_rule.rule_id)
            if h_rule.decision_notes:
                advisories.append(f"[{h_rule.title}@{holder_role}] {h_rule.decision_notes}")
            if h_rule.behavior_flags:
                _deep_merge_behavior_flags(merged_flags, h_rule.behavior_flags)
            if h_rule.lock_holder_bench_no_sell:
                locked_bench_roles.add(holder_role)
            if h_rule.block_holder_deploy:
                blocked_deploy_roles.add(holder_role)
            if h_rule.holder_pop_cost is not None and int(h_rule.holder_pop_cost) > 0:
                prev_cost = unit_pop_costs.get(holder_role, 1)
                unit_pop_costs[holder_role] = max(prev_cost, int(h_rule.holder_pop_cost))
            if h_rule.lock_holder_equipment:
                locked_equip_roles.add(holder_role)
            if h_rule.clear_holder_synergies:
                synergy_clear_roles.add(holder_role)
            if h_rule.holder_emblemable_synergy_mult >= 2:
                synergy_double_emblemable_roles.add(holder_role)
            if h_rule.force_holder_row == "前排":
                force_front_roles.add(holder_role)
                force_back_roles.discard(holder_role)
            elif h_rule.force_holder_row == "后排":
                force_back_roles.add(holder_role)
                force_front_roles.discard(holder_role)
            if h_rule.priority_slot_1_carry:
                priority_slot_1_carry = True
            if h_rule.interest_cap_override is not None:
                ic = max(0, int(h_rule.interest_cap_override))
                explicit_interest_caps.append(ic)
                if ic == 0:
                    no_interest_active = True
            if h_rule.gold_floor_override is not None:
                explicit_gold_floors.append(max(0, int(h_rule.gold_floor_override)))
            if h_rule.reroll_cost_override is not None:
                explicit_reroll_costs.append(max(0, int(h_rule.reroll_cost_override)))
            if h_rule.target_level_override is not None:
                explicit_target_levels.append((_IMPACT_RANK.get(getattr(h_rule, "impact_level", "high"), 2), max(1, int(h_rule.target_level_override))))
            if h_rule.buy_exp_weight_mult is not None:
                cur_exp = merged_ov.buy_exp_weight_mult
                merged_ov.buy_exp_weight_mult = (
                    float(h_rule.buy_exp_weight_mult)
                    if cur_exp is None
                    else float(cur_exp) * float(h_rule.buy_exp_weight_mult)
                )
            if h_rule.roll_weight_mult is not None:
                roll_weight_mult *= float(h_rule.roll_weight_mult)
            for item_name in h_rule.undroppable_items:
                undroppable_items.add(item_name)
            for item_name, bonus_mult in h_rule.item_weight_bonuses:
                item_weight_bonuses[item_name] = round(
                    item_weight_bonuses.get(item_name, 1.0) * float(bonus_mult),
                    4,
                )
            if h_rule.plugin:
                pending_plugins.append((h_rule.plugin, h_rule.rule_id, holder_role))

        # ------------------------------------------------------------------
        # Stage 3.5: 归并当前局内奇遇伙伴声明式规则（支持 active_planes 位面门控）
        # ------------------------------------------------------------------
        partner_rule = partner_idx.match(
            variant_id=p_vid,
            partner_name=p_name,
            display_label=p_label,
        )
        if partner_rule is not None:
            st_info_partner = parse_stage_progress(eff_stage)
            plane_allowed = (
                not partner_rule.active_planes
                or st_info_partner is None
                or st_info_partner.plane in partner_rule.active_planes
            )
            if plane_allowed:
                if partner_rule.rule_id and partner_rule.rule_id not in matched_rule_ids:
                    matched_rule_ids.append(partner_rule.rule_id)
                if partner_rule.decision_notes:
                    tag_lbl = partner_rule.display_label or partner_rule.partner_name or partner_rule.variant_id
                    advisories.append(f"[{tag_lbl}] {partner_rule.decision_notes}")
                if partner_rule.behavior_flags:
                    _deep_merge_behavior_flags(merged_flags, partner_rule.behavior_flags)
                    if partner_rule.behavior_flags.get("no_interest") is True:
                        no_interest_active = True
                if partner_rule.override_patch:
                    p_ov = partner_rule.override_patch
                    if p_ov.get("interest_cap_override") is not None:
                        ic = max(0, int(p_ov["interest_cap_override"]))
                        explicit_interest_caps.append(ic)
                        if ic == 0:
                            no_interest_active = True
                    if p_ov.get("gold_floor_override") is not None:
                        explicit_gold_floors.append(max(0, int(p_ov["gold_floor_override"])))
                    if p_ov.get("reroll_cost_override") is not None:
                        explicit_reroll_costs.append(max(0, int(p_ov["reroll_cost_override"])))
                    if p_ov.get("target_level_override") is not None:
                        explicit_target_levels.append((_IMPACT_RANK.get(getattr(partner_rule, "impact_level", "medium"), 1), max(1, int(p_ov["target_level_override"]))))
                    merged_ov.merge_patch(p_ov)
                if partner_rule.roll_weight_mult is not None:
                    roll_weight_mult *= float(partner_rule.roll_weight_mult)
                for item_name in partner_rule.undroppable_items:
                    undroppable_items.add(item_name)
                for item_name, bonus_mult in partner_rule.item_weight_bonuses:
                    item_weight_bonuses[item_name] = round(
                        item_weight_bonuses.get(item_name, 1.0) * float(bonus_mult),
                        4,
                    )
                for b_name, b_val in partner_rule.bond_biases:
                    bond_biases[b_name] = round(bond_biases.get(b_name, 0.0) + float(b_val), 4)
                if partner_rule.plugin:
                    pending_plugins.append((partner_rule.plugin, partner_rule.rule_id, ""))

        # ------------------------------------------------------------------
        # Stage 4: 归并 SpecialOverrideRegistry（用户 YAML / 奇遇伙伴钩子）
        # ------------------------------------------------------------------
        ov_ctx = SpecialOverrideContext(
            partner_name=p_name,
            partner_variant_id=p_vid,
            partner_display_label=p_label,
            environments=envs,
            strategies=strats,
            stage=eff_stage,
            gold=eff_gold,
            hp=eff_hp,
            level=eff_level,
            board_roles=clean_board_roles,
            active_synergies=clean_synergies,
            main_bond=eff_main_bond,
            extra=extra_dict,
        )
        reg_resolved = self._override_registry.resolve(ov_ctx)
        if reg_resolved.interest_cap_override is not None:
            ic = max(0, int(reg_resolved.interest_cap_override))
            explicit_interest_caps.append(ic)
            if ic == 0:
                no_interest_active = True
        if reg_resolved.gold_floor_override is not None:
            explicit_gold_floors.append(max(0, int(reg_resolved.gold_floor_override)))
        if reg_resolved.reroll_cost_override is not None:
            explicit_reroll_costs.append(max(0, int(reg_resolved.reroll_cost_override)))
        if reg_resolved.target_level_override is not None:
            explicit_target_levels.append((self._override_registry_target_level_rank(reg_resolved), max(1, int(reg_resolved.target_level_override))))
        merged_ov.merge_patch(reg_resolved)
        for rid in reg_resolved.matched_rule_ids:
            if rid not in matched_rule_ids:
                matched_rule_ids.append(rid)

        # ------------------------------------------------------------------
        # Stage 5: 执行当前已激活规则引用的命名 Python 插件钩子
        # ------------------------------------------------------------------
        for pid in extra_plugins:
            pending_plugins.append((pid, f"extra:{pid}", ""))

        seen_plugin_invocations: Set[Tuple[str, str]] = set()
        for plugin_id, rule_id, holder_role in pending_plugins:
            inv_key = (plugin_id, holder_role)
            if inv_key in seen_plugin_invocations:
                continue
            seen_plugin_invocations.add(inv_key)
            fn = self.plugins.get_plugin(plugin_id)
            if fn is None:
                continue
            p_ctx = RulePluginContext(
                plugin_id=plugin_id,
                rule_id=rule_id,
                holder_role=holder_role,
                stage=eff_stage,
                gold=eff_gold,
                hp=eff_hp,
                level=eff_level,
                main_bond=eff_main_bond,
                environments=envs,
                strategies=strats,
                board_roles=clean_board_roles,
                active_synergies=clean_synergies,
                role_halos=role_halos,
                partner_name=p_name,
                partner_variant_id=p_vid,
                extra=extra_dict,
            )
            try:
                patch = fn(p_ctx)
            except Exception as exc:
                logger.warning("执行规则插件 [%s] 失败: %s", plugin_id, exc)
                continue
            if not isinstance(patch, dict):
                continue

            tag = f"plugin:{plugin_id}"
            if tag not in matched_rule_ids:
                matched_rule_ids.append(tag)

            # 合并标准 ResolvedSpecialOverrides 字段
            ov_sub = patch.get("override_patch") if isinstance(patch.get("override_patch"), dict) else patch
            if isinstance(ov_sub, dict):
                if ov_sub.get("interest_cap_override") is not None:
                    ic = max(0, int(ov_sub["interest_cap_override"]))
                    explicit_interest_caps.append(ic)
                    if ic == 0:
                        no_interest_active = True
                if ov_sub.get("gold_floor_override") is not None:
                    explicit_gold_floors.append(max(0, int(ov_sub["gold_floor_override"])))
                if ov_sub.get("reroll_cost_override") is not None:
                    explicit_reroll_costs.append(max(0, int(ov_sub["reroll_cost_override"])))
                if ov_sub.get("target_level_override") is not None:
                    explicit_target_levels.append((_IMPACT_RANK.get(str(patch.get("impact_level") or ov_sub.get("impact_level") or "medium").strip().lower(), 1), max(1, int(ov_sub["target_level_override"]))))
                merged_ov.merge_patch(ov_sub)

            if patch.get("roll_weight_mult") is not None:
                f_rm = _opt_float(patch.get("roll_weight_mult"))
                if f_rm is not None:
                    roll_weight_mult *= f_rm
            if isinstance(patch.get("unit_pop_costs"), dict):
                for rk, rv in patch["unit_pop_costs"].items():
                    rks = str(rk or "").strip()
                    rvi = _opt_int(rv)
                    if rks and rvi is not None and rvi > 0:
                        unit_pop_costs[rks] = max(unit_pop_costs.get(rks, 1), rvi)
            locked_bench_roles.update(_clean_str_tuple(patch.get("locked_bench_roles")))
            blocked_deploy_roles.update(_clean_str_tuple(patch.get("blocked_deploy_roles")))
            synergy_clear_roles.update(_clean_str_tuple(patch.get("synergy_clear_roles")))
            synergy_double_emblemable_roles.update(_clean_str_tuple(patch.get("synergy_double_emblemable_roles")))
            locked_equip_roles.update(_clean_str_tuple(patch.get("locked_equip_roles")))
            undroppable_items.update(_clean_str_tuple(patch.get("undroppable_items")))
            if isinstance(patch.get("item_weight_bonuses"), dict):
                for ik, iv in patch["item_weight_bonuses"].items():
                    iks = str(ik or "").strip()
                    ivf = _opt_float(iv)
                    if iks and ivf is not None:
                        item_weight_bonuses[iks] = round(item_weight_bonuses.get(iks, 1.0) * ivf, 4)
            force_front_roles.update(_clean_str_tuple(patch.get("force_front_roles")))
            force_back_roles.update(_clean_str_tuple(patch.get("force_back_roles")))
            if patch.get("priority_slot_1_carry") is True:
                priority_slot_1_carry = True
            if isinstance(patch.get("bond_biases"), dict):
                for bk, bv in patch["bond_biases"].items():
                    bks = str(bk or "").strip()
                    bvf = _opt_float(bv)
                    if bks and bvf is not None:
                        bond_biases[bks] = round(bond_biases.get(bks, 0.0) + bvf, 4)
            if isinstance(patch.get("cost_tier_bonuses"), dict):
                for ck, cv in patch["cost_tier_bonuses"].items():
                    cki = _opt_int(ck)
                    cvf = _opt_float(cv)
                    if cki is not None and cvf is not None:
                        cost_tier_bonuses[cki] = round(cost_tier_bonuses.get(cki, 0.0) + cvf, 4)
            if isinstance(patch.get("behavior_flags"), dict):
                _deep_merge_behavior_flags(merged_flags, patch["behavior_flags"])
                if patch["behavior_flags"].get("no_interest") is True:
                    no_interest_active = True
            for adv in _clean_str_tuple(patch.get("advisories")):
                advisories.append(adv)

        # ------------------------------------------------------------------
        # Stage 6: 统一冲突安全归并 & 全局生存/终局守卫
        # ------------------------------------------------------------------
        # 6.1 利息上限：硬零息 (0) 永远压过一切上调，否则取最大明确上限
        if no_interest_active:
            merged_ov.interest_cap_override = 0
        elif explicit_interest_caps:
            merged_ov.interest_cap_override = max(explicit_interest_caps)

        # 6.2 金币保底线：零息归零（除非存在非利息囤钱目标），否则高囤金优先，危血/终局强制退让
        non_interest_target = merged_flags.get("non_interest_gold_target")
        if no_interest_active:
            if isinstance(non_interest_target, (int, float)) and non_interest_target > 0:
                merged_ov.gold_floor_override = int(non_interest_target)
            else:
                merged_ov.gold_floor_override = 0
        elif explicit_gold_floors:
            high_hoard = [g for g in explicit_gold_floors if g > 50]
            if isinstance(non_interest_target, (int, float)) and non_interest_target > 0:
                high_hoard.append(int(non_interest_target))
            if high_hoard:
                merged_ov.gold_floor_override = max(high_hoard)
            else:
                merged_ov.gold_floor_override = min(explicit_gold_floors)

        stage_info = parse_stage_progress(eff_stage)
        is_final_stage = bool(stage_info is not None and stage_info.is_final)
        hp_tier = classify_hp_tier(eff_hp)
        if is_final_stage or hp_tier == "critical":
            if merged_ov.gold_floor_override is not None and merged_ov.gold_floor_override > 0:
                merged_ov.gold_floor_override = 0
                merged_flags["survival_gold_floor_released"] = True
                advisories.append(
                    f"[总线生存守卫] stage={eff_stage or '-'}, hp={eff_hp}({hp_tier})，自动解除高额囤金保底以全额保命/终局冲刺"
                )
        elif hp_tier == "danger":
            if merged_ov.gold_floor_override is not None and merged_ov.gold_floor_override > 20:
                merged_ov.gold_floor_override = 20
                merged_flags["survival_gold_floor_capped"] = True

        # 6.3 刷店费取最低有效费用
        if explicit_reroll_costs:
            merged_ov.reroll_cost_override = min(explicit_reroll_costs)

        # 6.4 硬等级上限钳制
        raw_cap = merged_flags.get("max_level_cap")
        hard_level_cap: Optional[int] = int(raw_cap) if isinstance(raw_cap, (int, float)) and raw_cap > 0 else None
        # 双处写入保持一致：behavior_flags 与 combat_bidding_overrides 同步同一硬上限
        merged_flags["max_level_cap"] = hard_level_cap
        if explicit_target_levels:
            _, _, best_target_level = max(
                ((rank, idx, val) for idx, (rank, val) in enumerate(explicit_target_levels)),
                key=lambda item: (item[0], item[1]),
            )
            merged_ov.target_level_override = best_target_level
        if hard_level_cap is not None:
            merged_ov.combat_bidding_overrides["max_level_cap"] = hard_level_cap
            if merged_ov.target_level_override is None:
                merged_ov.target_level_override = hard_level_cap
            else:
                merged_ov.target_level_override = min(merged_ov.target_level_override, hard_level_cap)
            if eff_level >= hard_level_cap:
                merged_ov.buy_exp_weight_mult = 0.0

        # 6.5 倍率范围钳制 & 通用主动刷店/低级慢 D 行为标志自动映射
        if merged_flags.get("prefer_low_level_slow_roll") is True:
            if not bool(merged_ov.combat_bidding_overrides.get("disable_shop_open", False)):
                merged_ov.suppress_reroll_below_target = False
            if roll_weight_mult <= 1.0:
                roll_weight_mult = 1.25
        elif merged_flags.get("prefer_active_reroll") is True and roll_weight_mult == 1.0:
            roll_weight_mult = 1.25

        if merged_ov.buy_exp_weight_mult is not None:
            merged_ov.buy_exp_weight_mult = round(max(0.0, min(5.0, float(merged_ov.buy_exp_weight_mult))), 4)
        roll_weight_mult = round(max(0.0, min(5.0, float(roll_weight_mult))), 4)

        # 6.6 将保护角色、站位约束同步透传至 combat_bidding_overrides，确保既有消费端零遗漏
        if locked_bench_roles:
            existing_prot = list(merged_ov.combat_bidding_overrides.get("protected_roles") or ())
            for r in sorted(locked_bench_roles):
                if r not in existing_prot:
                    existing_prot.append(r)
            merged_ov.combat_bidding_overrides["protected_roles"] = existing_prot
        if force_front_roles:
            existing_ff = list(merged_ov.combat_bidding_overrides.get("force_front_roles") or ())
            for r in sorted(force_front_roles):
                if r not in existing_ff:
                    existing_ff.append(r)
            merged_ov.combat_bidding_overrides["force_front_roles"] = existing_ff
        if force_back_roles:
            existing_fb = list(merged_ov.combat_bidding_overrides.get("force_back_roles") or ())
            for r in sorted(force_back_roles):
                if r not in existing_fb:
                    existing_fb.append(r)
            merged_ov.combat_bidding_overrides["force_back_roles"] = existing_fb
        if priority_slot_1_carry:
            merged_flags["priority_slot_1_carry"] = True
            merged_ov.combat_bidding_overrides["priority_slot_1_carry"] = True

        merged_ov.matched_rule_ids = list(dict.fromkeys(matched_rule_ids))

        compiled = ActiveMatchRules(
            override_patch=merged_ov,
            roll_weight_mult=roll_weight_mult,
            unit_pop_costs=dict(unit_pop_costs),
            locked_bench_roles=frozenset(locked_bench_roles),
            blocked_deploy_roles=frozenset(blocked_deploy_roles),
            max_level_cap=hard_level_cap,
            synergy_clear_roles=frozenset(synergy_clear_roles),
            synergy_double_emblemable_roles=frozenset(synergy_double_emblemable_roles),
            bond_biases=dict(bond_biases),
            cost_tier_bonuses=dict(cost_tier_bonuses),
            locked_equip_roles=frozenset(locked_equip_roles),
            undroppable_items=frozenset(undroppable_items),
            item_weight_bonuses=dict(item_weight_bonuses),
            force_front_roles=frozenset(force_front_roles),
            force_back_roles=frozenset(force_back_roles),
            priority_slot_1_carry=priority_slot_1_carry,
            matched_rule_ids=tuple(merged_ov.matched_rule_ids),
            behavior_flags=dict(merged_flags),
            advisories=tuple(advisories),
        )

        with self._lock:
            self._compile_count += 1
            if can_use_cache:
                self._last_cache_key = cache_key
                self._last_compiled = compiled
            else:
                self._last_cache_key = None
                self._last_compiled = None
        return compiled


_BUS_LOCK = threading.RLock()
_DEFAULT_BUS: Optional[MatchRuleBus] = None


def get_match_rule_bus() -> MatchRuleBus:
    """获取线程安全的全局 MatchRuleBus 单例。"""
    global _DEFAULT_BUS
    bus = _DEFAULT_BUS
    if bus is not None:
        return bus
    with _BUS_LOCK:
        if _DEFAULT_BUS is None:
            _DEFAULT_BUS = MatchRuleBus()
        return _DEFAULT_BUS


def reset_match_rule_bus() -> None:
    """重置全局 MatchRuleBus 单例（用于单测隔离或跨局彻底重建）。"""
    global _DEFAULT_BUS
    with _BUS_LOCK:
        _DEFAULT_BUS = None


def register_rule_plugin(plugin_id: str, fn: RulePluginFn) -> None:
    """向全局 MatchRuleBus 注册命名规则插件函数。"""
    get_match_rule_bus().register_plugin(plugin_id, fn)


def unregister_rule_plugin(plugin_id: str) -> bool:
    """从全局 MatchRuleBus 注销命名规则插件函数。"""
    return get_match_rule_bus().unregister_plugin(plugin_id)


__all__ = [
    "HaloTargetEvaluation",
    "ProtagonistHaloRule",
    "PartnerRule",
    "RulePluginContext",
    "ActiveMatchRules",
    "RulePluginRegistry",
    "MatchRuleBus",
    "get_match_rule_bus",
    "reset_match_rule_bus",
    "register_rule_plugin",
    "unregister_rule_plugin",
]
