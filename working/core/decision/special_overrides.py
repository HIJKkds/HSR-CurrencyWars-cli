# -*- coding: utf-8 -*-
"""
core/decision/special_overrides.py - 特殊奇遇伙伴 / 特殊环境 / 投资策略 统一扩展覆盖注册中心

配置读取全面接入 `DataRepository` (`get_data_repository()`), 消除每帧裸文件读取与硬编码路径，
并维护单调递增的 `rules_version` 供状态机缓存失效校验。
"""
from __future__ import annotations

import copy
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple, Union

from core.decision.mechanics._repo import fetch_data_repository
from core.infra.config import get_data_dir

logger = logging.getLogger("SpecialOverrides")

HookFn = Callable[["SpecialOverrideContext"], Any]

_SCALAR_OVERRIDE_FIELDS = (
    "gold_floor_override",
    "interest_cap_override",
    "reroll_cost_override",
    "target_level_override",
    "suppress_reroll_below_target",
)


def _merge_nested_dict(target: Dict[str, Any], incoming: Dict[str, Any]) -> None:
    for k, v in incoming.items():
        key = str(k).strip()
        if not key:
            continue
        cur = target.get(key)
        if isinstance(cur, dict) and isinstance(v, dict):
            _merge_nested_dict(cur, v)
        elif isinstance(cur, list) and isinstance(v, (list, tuple, set)):
            merged = list(cur)
            for item in v:
                if item not in merged:
                    merged.append(item)
            target[key] = merged
        elif isinstance(v, dict):
            target[key] = copy.deepcopy(v)
        elif isinstance(v, (list, tuple, set)):
            target[key] = list(dict.fromkeys(v))
        else:
            target[key] = copy.deepcopy(v)


@dataclass(frozen=True)
class SpecialOverrideContext:
    """特殊覆盖解析上下文（只读快照，供规则匹配与 Python 钩子使用）"""

    partner_name: str = ""
    partner_variant_id: str = ""
    partner_display_label: str = ""
    environments: Tuple[str, ...] = ()
    strategies: Tuple[str, ...] = ()
    stage: str = ""
    gold: int = 0
    hp: int = 100
    level: int = 1
    board_roles: Tuple[str, ...] = ()
    active_synergies: Tuple[str, ...] = ()
    main_bond: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResolvedSpecialOverrides:
    """归并后的特殊伙伴/环境/策略 14 维运行时决策覆盖结果"""

    role_score_multipliers: Dict[str, float] = field(default_factory=dict)
    role_score_bonuses: Dict[str, float] = field(default_factory=dict)
    preferred_roles: Set[str] = field(default_factory=set)
    forbidden_roles: Set[str] = field(default_factory=set)
    gold_floor_override: Optional[int] = None
    interest_cap_override: Optional[int] = None
    reroll_cost_override: Optional[int] = None
    target_level_override: Optional[int] = None
    suppress_reroll_below_target: Optional[bool] = None
    buy_exp_weight_mult: Optional[float] = None
    combat_bidding_overrides: Dict[str, Any] = field(default_factory=dict)
    supply_priority_keywords: Dict[str, float] = field(default_factory=dict)
    special_multi_select_preferences: Dict[str, Any] = field(default_factory=dict)
    matched_rule_ids: List[str] = field(default_factory=list)

    def merge_patch(self, patch: Union["ResolvedSpecialOverrides", Dict[str, Any], None]) -> None:
        """按安全语义叠加单个规则或钩子返回的覆盖补丁"""
        if patch is None:
            return
        if isinstance(patch, ResolvedSpecialOverrides):
            data: Dict[str, Any] = {
                "role_score_multipliers": patch.role_score_multipliers,
                "role_score_bonuses": patch.role_score_bonuses,
                "preferred_roles": patch.preferred_roles,
                "forbidden_roles": patch.forbidden_roles,
                "gold_floor_override": patch.gold_floor_override,
                "interest_cap_override": patch.interest_cap_override,
                "reroll_cost_override": patch.reroll_cost_override,
                "target_level_override": patch.target_level_override,
                "suppress_reroll_below_target": patch.suppress_reroll_below_target,
                "buy_exp_weight_mult": patch.buy_exp_weight_mult,
                "combat_bidding_overrides": patch.combat_bidding_overrides,
                "supply_priority_keywords": patch.supply_priority_keywords,
                "special_multi_select_preferences": patch.special_multi_select_preferences,
                "matched_rule_ids": patch.matched_rule_ids,
            }
        elif isinstance(patch, dict):
            data = patch
        else:
            return

        raw_mults = data.get("role_score_multipliers")
        if isinstance(raw_mults, dict):
            for role, val in raw_mults.items():
                r = str(role).strip()
                if not r:
                    continue
                try:
                    self.role_score_multipliers[r] = self.role_score_multipliers.get(r, 1.0) * float(val)
                except (TypeError, ValueError):
                    continue

        raw_bonuses = data.get("role_score_bonuses")
        if isinstance(raw_bonuses, dict):
            for role, val in raw_bonuses.items():
                r = str(role).strip()
                if not r:
                    continue
                try:
                    self.role_score_bonuses[r] = self.role_score_bonuses.get(r, 0.0) + float(val)
                except (TypeError, ValueError):
                    continue

        raw_pref = data.get("preferred_roles")
        if isinstance(raw_pref, (list, tuple, set)):
            for role in raw_pref:
                r = str(role).strip()
                if r:
                    self.preferred_roles.add(r)
                    self.forbidden_roles.discard(r)

        raw_forb = data.get("forbidden_roles")
        if isinstance(raw_forb, (list, tuple, set)):
            for role in raw_forb:
                r = str(role).strip()
                if r:
                    self.forbidden_roles.add(r)
                    self.preferred_roles.discard(r)

        for scalar_key in _SCALAR_OVERRIDE_FIELDS:
            val = data.get(scalar_key)
            if val is not None:
                if scalar_key == "suppress_reroll_below_target":
                    setattr(self, scalar_key, bool(val))
                else:
                    try:
                        setattr(self, scalar_key, int(val))
                    except (TypeError, ValueError):
                        pass

        raw_exp_mult = data.get("buy_exp_weight_mult")
        if raw_exp_mult is not None:
            try:
                f_val = float(raw_exp_mult)
                self.buy_exp_weight_mult = (
                    f_val
                    if self.buy_exp_weight_mult is None
                    else (self.buy_exp_weight_mult * f_val)
                )
            except (TypeError, ValueError):
                pass

        raw_combat = data.get("combat_bidding_overrides")
        if isinstance(raw_combat, dict):
            _merge_nested_dict(self.combat_bidding_overrides, raw_combat)

        raw_supply = data.get("supply_priority_keywords")
        if isinstance(raw_supply, dict):
            for kw, val in raw_supply.items():
                k = str(kw).strip()
                if k:
                    try:
                        self.supply_priority_keywords[k] = float(val)
                    except (TypeError, ValueError):
                        continue
        elif isinstance(raw_supply, (list, tuple, set)):
            for kw in raw_supply:
                k = str(kw).strip()
                if k:
                    self.supply_priority_keywords.setdefault(k, 50.0)

        raw_sms = data.get("special_multi_select_preferences")
        if isinstance(raw_sms, dict):
            _merge_nested_dict(self.special_multi_select_preferences, raw_sms)

        for rid in data.get("matched_rule_ids") or ():
            s = str(rid).strip()
            if s and s not in self.matched_rule_ids:
                self.matched_rule_ids.append(s)


def _clean_str_tuple(raw: Any) -> Tuple[str, ...]:
    if isinstance(raw, str):
        s = raw.strip()
        return (s,) if s else ()
    if isinstance(raw, (list, tuple, set)):
        return tuple(str(x).strip() for x in raw if str(x).strip())
    return ()


def _opt_int(raw: Any) -> Optional[int]:
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


@dataclass
class SpecialOverrideRule:
    """声明式特殊伙伴/环境覆盖规则"""

    rule_id: str
    enabled: bool = True
    priority: int = 0
    order: int = 0
    partner_names: Tuple[str, ...] = ()
    partner_variants: Tuple[str, ...] = ()
    environments: Tuple[str, ...] = ()
    strategies: Tuple[str, ...] = ()
    stages: Tuple[str, ...] = ()
    min_hp: Optional[int] = None
    max_hp: Optional[int] = None
    min_gold: Optional[int] = None
    max_gold: Optional[int] = None
    min_level: Optional[int] = None
    max_level: Optional[int] = None
    required_roles_on_board: Tuple[str, ...] = ()
    required_synergies: Tuple[str, ...] = ()
    overrides: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], order: int = 0) -> "SpecialOverrideRule":
        when = raw.get("when") if isinstance(raw.get("when"), dict) else raw
        if isinstance(raw.get("overrides"), dict):
            ov = copy.deepcopy(raw["overrides"])
        else:
            ov_keys = {
                "role_score_multipliers",
                "role_score_bonuses",
                "preferred_roles",
                "forbidden_roles",
                "gold_floor_override",
                "interest_cap_override",
                "reroll_cost_override",
                "target_level_override",
                "suppress_reroll_below_target",
                "buy_exp_weight_mult",
                "combat_bidding_overrides",
                "supply_priority_keywords",
                "special_multi_select_preferences",
            }
            ov = {k: copy.deepcopy(v) for k, v in raw.items() if k in ov_keys}

        return cls(
            rule_id=str(raw.get("rule_id") or f"rule_{order}").strip(),
            enabled=bool(raw.get("enabled", True)),
            priority=int(raw.get("priority", 0) or 0),
            order=order,
            partner_names=_clean_str_tuple(when.get("partner_names")),
            partner_variants=_clean_str_tuple(when.get("partner_variants")),
            environments=_clean_str_tuple(when.get("environments")),
            strategies=_clean_str_tuple(when.get("strategies")),
            stages=_clean_str_tuple(when.get("stages")),
            min_hp=_opt_int(when.get("min_hp")),
            max_hp=_opt_int(when.get("max_hp")),
            min_gold=_opt_int(when.get("min_gold")),
            max_gold=_opt_int(when.get("max_gold")),
            min_level=_opt_int(when.get("min_level")),
            max_level=_opt_int(when.get("max_level")),
            required_roles_on_board=_clean_str_tuple(when.get("required_roles_on_board")),
            required_synergies=_clean_str_tuple(when.get("required_synergies")),
            overrides=ov,
        )

    def matches(self, ctx: SpecialOverrideContext) -> bool:
        if not self.enabled:
            return False

        if self.partner_names:
            cands = {
                x for x in (ctx.partner_name, ctx.partner_display_label, ctx.partner_variant_id) if x
            }
            if not any(pn in cands or any(pn in c for c in cands) for pn in self.partner_names):
                return False

        if self.partner_variants:
            cands = {x for x in (ctx.partner_variant_id, ctx.partner_display_label) if x}
            if not (set(self.partner_variants) & cands):
                return False

        if self.environments:
            env_set = set(ctx.environments)
            if not any(e in env_set or any(e in ce for ce in env_set) for e in self.environments):
                return False

        if self.strategies:
            strat_set = set(ctx.strategies)
            if not any(s in strat_set or any(s in cs for cs in strat_set) for s in self.strategies):
                return False

        if self.stages:
            cur_stage = str(ctx.stage or "").strip()
            if not cur_stage:
                return False
            if not any(cur_stage == st or cur_stage.startswith(st) for st in self.stages):
                return False

        if self.min_hp is not None and int(ctx.hp) < self.min_hp:
            return False
        if self.max_hp is not None and int(ctx.hp) > self.max_hp:
            return False
        if self.min_gold is not None and int(ctx.gold) < self.min_gold:
            return False
        if self.max_gold is not None and int(ctx.gold) > self.max_gold:
            return False
        if self.min_level is not None and int(ctx.level) < self.min_level:
            return False
        if self.max_level is not None and int(ctx.level) > self.max_level:
            return False

        if self.required_roles_on_board:
            board_set = set(ctx.board_roles)
            if not all(r in board_set for r in self.required_roles_on_board):
                return False

        if self.required_synergies:
            syn_set = set(ctx.active_synergies)
            if not all(s in syn_set for s in self.required_synergies):
                return False

        return True


def _resolve_default_overrides_paths() -> List[Path]:
    data_dir = get_data_dir()
    root_dir = data_dir.parent
    candidates = [data_dir / "special_overrides.yaml"]
    active_repo = fetch_data_repository(root_dir / "assets" / "seasons")
    cfg = active_repo.get_yaml("active_season.yaml", default=None)
    if isinstance(cfg, dict) and cfg.get("active_season"):
        sname = str(cfg["active_season"]).strip()
        if sname:
            candidates.append(root_dir / "assets" / "seasons" / sname / "data" / "special_overrides.yaml")
    return candidates


class SpecialOverrideRegistry:
    """线程安全的声明式规则 + Python 钩子联合注册表"""

    def __init__(self, config_path: Optional[Union[str, Path]] = None) -> None:
        self._lock = threading.RLock()
        self._explicit_config_path: Optional[Path] = Path(config_path) if config_path is not None else None
        self.rules: List[SpecialOverrideRule] = []
        self.rules_version: int = 0
        self._partner_hooks: Dict[str, List[HookFn]] = {}
        self._environment_hooks: Dict[str, List[HookFn]] = {}
        self._strategy_hooks: Dict[str, List[HookFn]] = {}
        self.reload()

    def reload(self, config_path: Optional[Union[str, Path]] = None) -> None:
        """重新加载 YAML 声明式规则（保留已注册的 Python 钩子），并递增 rules_version"""
        with self._lock:
            if config_path is not None:
                self._explicit_config_path = Path(config_path)

            if self._explicit_config_path is not None:
                candidates = [self._explicit_config_path]
            else:
                candidates = _resolve_default_overrides_paths()

            loaded_rules: List[SpecialOverrideRule] = []
            for p in candidates:
                if not p.exists():
                    continue
                try:
                    repo = fetch_data_repository(p.parent)
                    raw = repo.get_yaml(p.name, default=None)
                    if isinstance(raw, dict):
                        raw_rules = raw.get("rules") or []
                        if isinstance(raw_rules, list):
                            for idx, item in enumerate(raw_rules):
                                if isinstance(item, dict) and not str(item.get("rule_id", "")).startswith("_"):
                                    loaded_rules.append(SpecialOverrideRule.from_dict(item, order=idx))
                    break
                except Exception as exc:
                    logger.warning("读取 special_overrides.yaml 失败 (%s): %s", p, exc)

            self.rules = loaded_rules
            self.rules_version += 1

    def reload_rules(self, config_path: Optional[Union[str, Path]] = None) -> None:
        """reload 的语义别名"""
        self.reload(config_path=config_path)

    @staticmethod
    def _register_hook(bucket: Dict[str, List[HookFn]], key: str, fn: HookFn) -> bool:
        clean_key = str(key or "").strip()
        if not clean_key or not callable(fn):
            return False
        fns = bucket.setdefault(clean_key, [])
        if fn not in fns:
            fns.append(fn)
            return True
        return False

    @staticmethod
    def _unregister_hook(bucket: Dict[str, List[HookFn]], key: str, fn: Optional[HookFn] = None) -> bool:
        clean_key = str(key or "").strip()
        if not clean_key or clean_key not in bucket:
            return False
        if fn is None:
            bucket.pop(clean_key, None)
            return True
        prev_len = len(bucket[clean_key])
        bucket[clean_key] = [f for f in bucket[clean_key] if f is not fn]
        if not bucket[clean_key]:
            bucket.pop(clean_key, None)
        return len(bucket.get(clean_key, [])) != prev_len

    def register_partner_hook(self, key: str, fn: HookFn) -> None:
        with self._lock:
            if self._register_hook(self._partner_hooks, key, fn):
                self.rules_version += 1

    def register_environment_hook(self, key: str, fn: HookFn) -> None:
        with self._lock:
            if self._register_hook(self._environment_hooks, key, fn):
                self.rules_version += 1

    def register_strategy_hook(self, key: str, fn: HookFn) -> None:
        with self._lock:
            if self._register_hook(self._strategy_hooks, key, fn):
                self.rules_version += 1

    def unregister_partner_hook(self, key: str, fn: Optional[HookFn] = None) -> None:
        with self._lock:
            if self._unregister_hook(self._partner_hooks, key, fn):
                self.rules_version += 1

    def unregister_environment_hook(self, key: str, fn: Optional[HookFn] = None) -> None:
        with self._lock:
            if self._unregister_hook(self._environment_hooks, key, fn):
                self.rules_version += 1

    def unregister_strategy_hook(self, key: str, fn: Optional[HookFn] = None) -> None:
        with self._lock:
            if self._unregister_hook(self._strategy_hooks, key, fn):
                self.rules_version += 1

    def clear_hooks(self) -> None:
        with self._lock:
            self._partner_hooks.clear()
            self._environment_hooks.clear()
            self._strategy_hooks.clear()
            self.rules_version += 1

    def _collect_hooks_locked(
        self,
        bucket: Dict[str, List[HookFn]],
        keys: Iterable[str],
    ) -> List[Tuple[str, HookFn]]:
        out: List[Tuple[str, HookFn]] = []
        seen: Set[int] = set()
        search_keys: List[str] = ["*"]
        for k in keys:
            sk = str(k or "").strip()
            if sk and sk not in search_keys:
                search_keys.append(sk)
        for sk in search_keys:
            for fn in bucket.get(sk, ()):
                fid = id(fn)
                if fid not in seen:
                    seen.add(fid)
                    out.append((sk, fn))
        return out

    def resolve(self, ctx: SpecialOverrideContext) -> ResolvedSpecialOverrides:
        """按 声明式 YAML 规则 -> 环境钩子 -> 策略钩子 -> 伙伴钩子 顺序归并生效覆盖"""
        with self._lock:
            rules_snap = [r for r in self.rules if r.matches(ctx)]
            rules_snap.sort(key=lambda r: (r.priority, r.order))

            env_hooks = self._collect_hooks_locked(self._environment_hooks, ctx.environments)
            strat_hooks = self._collect_hooks_locked(self._strategy_hooks, ctx.strategies)
            partner_hooks = self._collect_hooks_locked(
                self._partner_hooks,
                (ctx.partner_variant_id, ctx.partner_name, ctx.partner_display_label),
            )

        resolved = ResolvedSpecialOverrides()
        for rule in rules_snap:
            resolved.merge_patch(rule.overrides)
            if rule.rule_id and rule.rule_id not in resolved.matched_rule_ids:
                resolved.matched_rule_ids.append(rule.rule_id)

        for kind, hooks in (
            ("env", env_hooks),
            ("strategy", strat_hooks),
            ("partner", partner_hooks),
        ):
            for key, fn in hooks:
                try:
                    patch = fn(ctx)
                except Exception as exc:
                    logger.warning("执行特殊覆盖钩子失败 [%s:%s]: %s", kind, key, exc)
                    continue
                if patch is not None:
                    resolved.merge_patch(patch)
                    tag = f"hook:{kind}:{key}"
                    if tag not in resolved.matched_rule_ids:
                        resolved.matched_rule_ids.append(tag)

        return resolved


_REGISTRY_LOCK = threading.Lock()
_DEFAULT_REGISTRY: Optional[SpecialOverrideRegistry] = None


def get_special_override_registry() -> SpecialOverrideRegistry:
    global _DEFAULT_REGISTRY
    reg = _DEFAULT_REGISTRY
    if reg is not None:
        return reg
    with _REGISTRY_LOCK:
        if _DEFAULT_REGISTRY is None:
            _DEFAULT_REGISTRY = SpecialOverrideRegistry()
        return _DEFAULT_REGISTRY


def register_partner_hook(key: str, fn: HookFn) -> None:
    get_special_override_registry().register_partner_hook(key, fn)


def register_environment_hook(key: str, fn: HookFn) -> None:
    get_special_override_registry().register_environment_hook(key, fn)


def register_strategy_hook(key: str, fn: HookFn) -> None:
    get_special_override_registry().register_strategy_hook(key, fn)


__all__ = [
    "SpecialOverrideContext",
    "ResolvedSpecialOverrides",
    "SpecialOverrideRule",
    "SpecialOverrideRegistry",
    "get_special_override_registry",
    "register_partner_hook",
    "register_environment_hook",
    "register_strategy_hook",
]
