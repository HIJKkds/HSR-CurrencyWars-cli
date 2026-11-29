# -*- coding: utf-8 -*-
"""
core/decision/investment_special_handler.py - 高影响投资环境与投资策略专项处理引擎

架构边界（严格遵守三层解耦）：
- Layer ①（纯数据配置表）：`data/high_impact_investment_rules.yaml`
  承载全部官方高影响投资环境/策略条目及其结构化决策覆写、羁绊/费用偏置与行为标志位；
- Layer ②（本模块）：纯通用规则加载、标识归一化匹配、多规则冲突安全合并与运行时上下文守卫；
  源码零硬编码任何具体中文环境或策略名称，全部通过 `get_data_repository()`（`RLock` + `mtime_ns` 缓存）热加载；
- Layer ③（上层仲裁/决策接入）：可通过 `build_override_hook()` 注册进 `SpecialOverrideRegistry`，
  或在 `arbiter.py` / `CurrencyWarPolicyEngine` 中直接调用 `assess()` / `to_special_overrides()`。
"""
from __future__ import annotations

import copy
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from core.decision.special_overrides import (
    ResolvedSpecialOverrides,
    SpecialOverrideContext,
)
from core.season.repository import DataRepository, get_data_repository

logger = logging.getLogger("InvestmentSpecialHandler")

_DEFAULT_RULES_FILENAME = "high_impact_investment_rules.yaml"

_IMPACT_RANK: Dict[str, int] = {
    "medium": 1,
    "high": 2,
    "critical": 3,
}

_SOURCE_RANK: Dict[str, int] = {
    "environment": 0,
    "strategy": 1,
}

# 行为标志位中的“严格上限取 min”与“严格下限取 max”键集合（纯抽象机制键，无具体条目名）
_MIN_MERGE_INT_FLAGS: frozenset[str] = frozenset(
    {
        "max_level_cap",
        "max_bench_count_target",
        "bond_cap_units",
        "leftmost_bench_trigger_refreshes",
        "halo_refresh_cost",
    }
)

_MAX_MERGE_INT_FLAGS: frozenset[str] = frozenset(
    {
        "min_backline_units",
        "min_bench_count_target",
        "safe_hp_floor_min",
        "gold_milestone_target",
        "non_interest_gold_target",
        "min_total_entities_on_board",
        "keep_bench_slots_before_supply",
        "keep_bench_slots_for_roster_drop",
        "keep_bench_slot_before_levelup",
        "min_gold_to_avoid_withdrawal",
        "reserve_gold_before_plane_start",
        "synergy_quest_target_count",
        "buy_exp_hp_min_safe",
        "hp_survival_priority_threshold",
        "winstreak_gold_mult",
        "encounter_reward_mult",
    }
)

_ADDITIVE_INT_FLAGS: frozenset[str] = frozenset(
    {
        "free_refreshes_granted",
        "free_halo_refreshes",
        "free_refresh_every_node",
        "passive_exp_per_node",
        "passive_gold_per_node",
        "team_size_bonus",
        "delayed_gold_windfall",
        "instant_exp_granted",
        "post_combat_hp_heal",
        "safe_hp_floor_delta",
        "random_emblems_granted",
        "multi_emblem_anchor_count",
    }
)

_NORM_STRIP_RE = re.compile(r"[\s\u3000·・•\.\-_:：,，!！\?？\[\]【】()（）]+")


def normalize_investment_key(raw: Any) -> str:
    """将投资环境/策略标识规范化为去空白与常见标点的紧凑键（兼容 OCR 轻度差异）。"""
    if raw is None:
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    return _NORM_STRIP_RE.sub("", text).casefold()


def _coerce_identifier_sequence(items: Any) -> List[str]:
    if items is None:
        return []
    if isinstance(items, (str, int)):
        s = str(items).strip()
        return [s] if s else []
    out: List[str] = []
    for item in items:
        s = str(item or "").strip()
        if s:
            out.append(s)
    return out


def _deep_merge_behavior_flags(target: Dict[str, Any], incoming: Dict[str, Any]) -> None:
    """冲突安全地合并多条高影响规则的 behavior_flags。"""
    for raw_k, val in incoming.items():
        key = str(raw_k).strip()
        if not key:
            continue
        if key not in target:
            target[key] = copy.deepcopy(val)
            continue

        cur = target[key]
        if key in _MIN_MERGE_INT_FLAGS and isinstance(cur, (int, float)) and isinstance(val, (int, float)):
            target[key] = int(min(cur, val))
        elif key in _MAX_MERGE_INT_FLAGS and isinstance(cur, (int, float)) and isinstance(val, (int, float)):
            target[key] = int(max(cur, val))
        elif key in _ADDITIVE_INT_FLAGS and isinstance(cur, (int, float)) and isinstance(val, (int, float)):
            target[key] = int(cur) + int(val)
        elif isinstance(cur, bool) and isinstance(val, bool):
            target[key] = cur or val
        elif isinstance(cur, list) and isinstance(val, (list, tuple, set)):
            merged = list(cur)
            for elem in val:
                if elem not in merged:
                    merged.append(copy.deepcopy(elem))
            target[key] = merged
        elif isinstance(cur, dict) and isinstance(val, dict):
            _deep_merge_behavior_flags(cur, val)
        else:
            target[key] = copy.deepcopy(val)


@dataclass(frozen=True)
class InvestmentImpactRule:
    """单条高影响投资环境/投资策略的声明式结构化规则（严格溯源至官方 JSON）"""

    rule_id: str
    content_id: int
    title: str
    source_type: str
    category: str
    impact_level: str
    official_description: str
    override_patch: Dict[str, Any] = field(default_factory=dict)
    behavior_flags: Dict[str, Any] = field(default_factory=dict)
    decision_notes: str = ""
    bond_biases: Dict[str, float] = field(default_factory=dict)
    cost_tier_bonuses: Dict[int, float] = field(default_factory=dict)
    rarity: str = ""
    source_planes: str = ""

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "InvestmentImpactRule":
        raw_bonds = raw.get("bond_biases")
        bond_biases: Dict[str, float] = {}
        if isinstance(raw_bonds, dict):
            for bk, bv in raw_bonds.items():
                k = str(bk or "").strip()
                if not k:
                    continue
                try:
                    bond_biases[k] = float(bv)
                except (TypeError, ValueError):
                    continue

        raw_costs = raw.get("cost_tier_bonuses")
        cost_tier_bonuses: Dict[int, float] = {}
        if isinstance(raw_costs, dict):
            for ck, cv in raw_costs.items():
                try:
                    cost_tier_bonuses[int(ck)] = float(cv)
                except (TypeError, ValueError):
                    continue

        ov = raw.get("override_patch")
        flags = raw.get("behavior_flags")
        return cls(
            rule_id=str(raw.get("rule_id") or "").strip(),
            content_id=int(raw.get("content_id") or 0),
            title=str(raw.get("title") or "").strip(),
            source_type=str(raw.get("source_type") or "").strip().lower(),
            category=str(raw.get("category") or "").strip(),
            impact_level=str(raw.get("impact_level") or "medium").strip().lower(),
            official_description=str(raw.get("official_description") or ""),
            override_patch=copy.deepcopy(ov) if isinstance(ov, dict) else {},
            behavior_flags=copy.deepcopy(flags) if isinstance(flags, dict) else {},
            decision_notes=str(raw.get("decision_notes") or "").strip(),
            bond_biases=bond_biases,
            cost_tier_bonuses=cost_tier_bonuses,
            rarity=str(raw.get("rarity") or "").strip(),
            source_planes=str(raw.get("source_planes") or "").strip(),
        )


@dataclass
class InvestmentImpactAssessment:
    """归并多个已激活投资环境与投资策略后的运行时评估快照"""

    matched_rules: List[InvestmentImpactRule] = field(default_factory=list)
    override_patch: ResolvedSpecialOverrides = field(default_factory=ResolvedSpecialOverrides)
    behavior_flags: Dict[str, Any] = field(default_factory=dict)
    active_categories: Tuple[str, ...] = ()
    bond_biases: Dict[str, float] = field(default_factory=dict)
    cost_tier_bonuses: Dict[int, float] = field(default_factory=dict)
    advisories: List[str] = field(default_factory=list)


class _RuleIndex:
    """不可变规则索引快照，按 mtime_ns 原子切换以支持无锁读路径"""

    def __init__(
        self,
        rules: Tuple[InvestmentImpactRule, ...],
        categories_meta: Dict[str, Dict[str, str]],
        mtime_ns: Optional[int],
    ) -> None:
        self.rules: Tuple[InvestmentImpactRule, ...] = rules
        self.categories_meta: Dict[str, Dict[str, str]] = categories_meta
        self.mtime_ns: Optional[int] = mtime_ns

        self.by_rule_id: Dict[str, InvestmentImpactRule] = {}
        self.by_source_and_cid: Dict[Tuple[str, int], InvestmentImpactRule] = {}
        self.by_cid: Dict[int, InvestmentImpactRule] = {}
        self.by_source_and_title: Dict[Tuple[str, str], InvestmentImpactRule] = {}
        self.by_title: Dict[str, InvestmentImpactRule] = {}
        self.by_source_and_norm: Dict[Tuple[str, str], InvestmentImpactRule] = {}
        self.by_norm: Dict[str, InvestmentImpactRule] = {}

        for rule in rules:
            if rule.rule_id:
                self.by_rule_id[rule.rule_id] = rule
            if rule.content_id > 0:
                self.by_source_and_cid[(rule.source_type, rule.content_id)] = rule
                self.by_cid.setdefault(rule.content_id, rule)
            if rule.title:
                self.by_source_and_title.setdefault((rule.source_type, rule.title), rule)
                self.by_title.setdefault(rule.title, rule)
                norm = normalize_investment_key(rule.title)
                if norm:
                    self.by_source_and_norm.setdefault((rule.source_type, norm), rule)
                    self.by_norm.setdefault(norm, rule)


class InvestmentSpecialHandler:
    """高影响投资环境与投资策略专项处理引擎（线程安全 + DataRepository 热加载）"""

    def __init__(
        self,
        data_dir: Optional[Union[str, Path]] = None,
        rules_filename: str = _DEFAULT_RULES_FILENAME,
    ) -> None:
        self._repo: DataRepository = get_data_repository(data_dir)
        self._rules_filename: str = str(rules_filename or _DEFAULT_RULES_FILENAME).strip()
        self._lock = threading.RLock()
        self._index: Optional[_RuleIndex] = None
        self._rules_version: int = 0
        self.reload()

    @property
    def rules_version(self) -> int:
        with self._lock:
            return self._rules_version

    def _build_index_from_repo(self) -> _RuleIndex:
        mtime_ns = self._repo.get_mtime_ns(self._rules_filename)
        raw = self._repo.get_yaml(self._rules_filename, default={})
        rules: List[InvestmentImpactRule] = []
        categories_meta: Dict[str, Dict[str, str]] = {}
        if isinstance(raw, dict):
            raw_cats = raw.get("categories")
            if isinstance(raw_cats, dict):
                for ck, cv in raw_cats.items():
                    if isinstance(cv, dict):
                        categories_meta[str(ck)] = {
                            "label": str(cv.get("label") or ck),
                            "description": str(cv.get("description") or ""),
                        }
            raw_rules = raw.get("rules") or []
            if isinstance(raw_rules, list):
                for item in raw_rules:
                    if not isinstance(item, dict):
                        continue
                    rid = str(item.get("rule_id") or "").strip()
                    if not rid or rid.startswith("_"):
                        continue
                    try:
                        rules.append(InvestmentImpactRule.from_dict(item))
                    except Exception as exc:
                        logger.warning("解析高影响规则 %s 失败: %s", rid, exc)
        return _RuleIndex(tuple(rules), categories_meta, mtime_ns)

    def _ensure_fresh_index(self) -> _RuleIndex:
        current_mtime = self._repo.get_mtime_ns(self._rules_filename)
        idx = self._index
        if idx is not None and idx.mtime_ns == current_mtime:
            return idx
        with self._lock:
            idx = self._index
            if idx is not None and idx.mtime_ns == current_mtime:
                return idx
            self._index = self._build_index_from_repo()
            self._rules_version += 1
            return self._index

    def reload(self) -> None:
        """显式失效缓存并重新加载 Layer ① 规则表。"""
        with self._lock:
            self._repo.invalidate(self._rules_filename)
            self._index = self._build_index_from_repo()
            self._rules_version += 1

    def get_categories_meta(self) -> Dict[str, Dict[str, str]]:
        idx = self._ensure_fresh_index()
        return copy.deepcopy(idx.categories_meta)

    def list_rules(
        self,
        source_type: Optional[str] = None,
        category: Optional[str] = None,
    ) -> List[InvestmentImpactRule]:
        """按可选 source_type / category 过滤列出全部已加载的高影响规则。"""
        idx = self._ensure_fresh_index()
        st_filter = str(source_type).strip().lower() if source_type else None
        cat_filter = str(category).strip() if category else None
        out: List[InvestmentImpactRule] = []
        for rule in idx.rules:
            if st_filter and rule.source_type != st_filter:
                continue
            if cat_filter and rule.category != cat_filter:
                continue
            out.append(rule)
        return out

    @staticmethod
    def _match_single_in_index(
        idx: _RuleIndex,
        identifier: Union[str, int],
        *,
        source_type: Optional[str] = None,
        exact_id_only: bool = False,
    ) -> Optional[InvestmentImpactRule]:
        raw = str(identifier or "").strip()
        if not raw:
            return None
        st = str(source_type).strip().lower() if source_type else None

        # 1) 精确 rule_id 匹配
        by_rid = idx.by_rule_id.get(raw)
        if by_rid is not None and (st is None or by_rid.source_type == st):
            return by_rid

        # 2) 精确数字 content_id 匹配
        if raw.isdigit():
            cid = int(raw)
            if st is not None:
                hit = idx.by_source_and_cid.get((st, cid))
                if hit is not None:
                    return hit
            else:
                hit = idx.by_cid.get(cid)
                if hit is not None:
                    return hit

        if exact_id_only:
            return None

        # 3) 官方原题精确匹配
        if st is not None:
            hit = idx.by_source_and_title.get((st, raw))
            if hit is not None:
                return hit
        else:
            hit = idx.by_title.get(raw)
            if hit is not None:
                return hit

        # 4) 规范化去空白与标点标题匹配
        norm = normalize_investment_key(raw)
        if norm:
            if st is not None:
                return idx.by_source_and_norm.get((st, norm))
            return idx.by_norm.get(norm)
        return None

    def match_rule(
        self,
        identifier: Union[str, int],
        *,
        source_type: Optional[str] = None,
    ) -> Optional[InvestmentImpactRule]:
        """按 content_id、rule_id、官方 title 或规范化去空白标题匹配单条规则。"""
        idx = self._ensure_fresh_index()
        return self._match_single_in_index(idx, identifier, source_type=source_type)

    def _collect_matched_rules(
        self,
        idx: _RuleIndex,
        identifiers: Sequence[str],
        source_type: str,
    ) -> List[InvestmentImpactRule]:
        matched: List[InvestmentImpactRule] = []
        seen_rule_ids: Set[str] = set()
        seen_norm_titles: Set[str] = set()

        # Pass 1: 优先匹配精确 content_id / rule_id，确保同名不同 ID 的条目可精准命中
        for token in identifiers:
            rule = self._match_single_in_index(
                idx,
                token,
                source_type=source_type,
                exact_id_only=True,
            )
            if rule is None or rule.rule_id in seen_rule_ids:
                continue
            seen_rule_ids.add(rule.rule_id)
            norm = normalize_investment_key(rule.title)
            if norm:
                seen_norm_titles.add(norm)
            matched.append(rule)

        # Pass 2: 匹配标题/规范化标题，自动去重已由 Pass 1 命中的同标题别名对
        for token in identifiers:
            rule = self._match_single_in_index(
                idx,
                token,
                source_type=source_type,
                exact_id_only=False,
            )
            if rule is None or rule.rule_id in seen_rule_ids:
                continue
            norm = normalize_investment_key(rule.title)
            if norm and norm in seen_norm_titles:
                continue
            seen_rule_ids.add(rule.rule_id)
            if norm:
                seen_norm_titles.add(norm)
            matched.append(rule)

        return matched

    @staticmethod
    def _merge_rules_conflict_safe(
        matched_rules: List[InvestmentImpactRule],
        *,
        stage: str,
        gold: int,
        hp: int,
        level: int,
        board_roles: Tuple[str, ...],
        active_synergies: Tuple[str, ...],
    ) -> InvestmentImpactAssessment:
        if not matched_rules:
            return InvestmentImpactAssessment()

        # 按影响等级升序（medium -> high -> critical）合并，高影响规则在标量冲突中自然拥有更高优先级
        ordered = sorted(
            matched_rules,
            key=lambda r: (
                _IMPACT_RANK.get(r.impact_level, 1),
                _SOURCE_RANK.get(r.source_type, 1),
                r.content_id,
            ),
        )

        merged_ov = ResolvedSpecialOverrides()
        merged_flags: Dict[str, Any] = {}
        bond_biases: Dict[str, float] = {}
        cost_tier_bonuses: Dict[int, float] = {}
        advisories: List[str] = []
        categories_ordered: List[str] = []

        explicit_interest_caps: List[int] = []
        explicit_gold_floors: List[int] = []
        explicit_reroll_costs: List[int] = []
        explicit_target_levels: List[int] = []
        explicit_suppress_flags: List[bool] = []
        no_interest_active = False

        for rule in ordered:
            if rule.category and rule.category not in categories_ordered:
                categories_ordered.append(rule.category)

            _deep_merge_behavior_flags(merged_flags, rule.behavior_flags)

            for bond_name, bias_val in rule.bond_biases.items():
                bond_biases[bond_name] = round(bond_biases.get(bond_name, 0.0) + float(bias_val), 4)

            for cost_tier, bonus_val in rule.cost_tier_bonuses.items():
                cost_tier_bonuses[cost_tier] = round(
                    cost_tier_bonuses.get(cost_tier, 0.0) + float(bonus_val),
                    4,
                )

            patch = rule.override_patch or {}
            # 先将标量冲突敏感字段提取出来做冲突安全归并，其余集合/字典/倍率字段交给 merge_patch
            safe_patch = {
                k: v
                for k, v in patch.items()
                if k
                not in (
                    "interest_cap_override",
                    "gold_floor_override",
                    "reroll_cost_override",
                    "target_level_override",
                    "suppress_reroll_below_target",
                )
            }
            merged_ov.merge_patch(safe_patch)

            if rule.rule_id and rule.rule_id not in merged_ov.matched_rule_ids:
                merged_ov.matched_rule_ids.append(rule.rule_id)

            if rule.behavior_flags.get("no_interest") is True:
                no_interest_active = True

            if patch.get("interest_cap_override") is not None:
                icap = max(0, int(patch["interest_cap_override"]))
                explicit_interest_caps.append(icap)
                if icap == 0:
                    no_interest_active = True

            if patch.get("gold_floor_override") is not None:
                explicit_gold_floors.append(max(0, int(patch["gold_floor_override"])))

            if patch.get("reroll_cost_override") is not None:
                explicit_reroll_costs.append(max(0, int(patch["reroll_cost_override"])))

            if patch.get("target_level_override") is not None:
                explicit_target_levels.append(max(1, int(patch["target_level_override"])))

            if patch.get("suppress_reroll_below_target") is not None:
                explicit_suppress_flags.append(bool(patch["suppress_reroll_below_target"]))

            if rule.decision_notes:
                advisories.append(f"[{rule.title}] {rule.decision_notes}")

        # 1) 冲突安全归并：利息上限（硬禁息 0 优先于一切上调，否则取最大明确上限）
        if no_interest_active:
            merged_ov.interest_cap_override = 0
        elif explicit_interest_caps:
            merged_ov.interest_cap_override = max(explicit_interest_caps)

        # 2) 冲突安全归并：金币保底线
        non_interest_target = merged_flags.get("non_interest_gold_target")
        if no_interest_active:
            if isinstance(non_interest_target, (int, float)) and non_interest_target > 0:
                merged_ov.gold_floor_override = int(non_interest_target)
            else:
                merged_ov.gold_floor_override = 0
        elif explicit_gold_floors:
            high_hoard_floors = [g for g in explicit_gold_floors if g > 50]
            if isinstance(non_interest_target, (int, float)) and non_interest_target > 0:
                high_hoard_floors.append(int(non_interest_target))
            if high_hoard_floors:
                merged_ov.gold_floor_override = max(high_hoard_floors)
            else:
                # 均属于压低保底线（如连胜/积极刷店 20~30 金），取更激进的低保底值
                merged_ov.gold_floor_override = min(explicit_gold_floors)

        # 3) 冲突安全归并：刷店单次费用（取最低有效费用，如 0 金免刷优于 1 金折扣）
        if explicit_reroll_costs:
            merged_ov.reroll_cost_override = min(explicit_reroll_costs)

        # 4) 冲突安全归并：目标人口上限（硬等级上限 max_level_cap 强制钳制）
        hard_level_cap = merged_flags.get("max_level_cap")
        if explicit_target_levels:
            merged_ov.target_level_override = explicit_target_levels[-1]
        if isinstance(hard_level_cap, (int, float)) and hard_level_cap > 0:
            cap_i = int(hard_level_cap)
            if merged_ov.target_level_override is None:
                merged_ov.target_level_override = cap_i
            else:
                merged_ov.target_level_override = min(merged_ov.target_level_override, cap_i)

        # 5) 冲突安全归并：低于目标等级是否抑制刷新
        shop_disabled = bool(merged_ov.combat_bidding_overrides.get("disable_shop_open", False))
        if shop_disabled:
            merged_ov.suppress_reroll_below_target = True
        elif merged_ov.reroll_cost_override == 0 or merged_flags.get("prefer_active_reroll") is True:
            merged_ov.suppress_reroll_below_target = False
        elif explicit_suppress_flags:
            merged_ov.suppress_reroll_below_target = explicit_suppress_flags[-1]

        # 6) 冲突安全归并：买经验倍率范围保护
        if merged_ov.buy_exp_weight_mult is not None:
            merged_ov.buy_exp_weight_mult = round(
                max(0.0, min(5.0, float(merged_ov.buy_exp_weight_mult))),
                4,
            )

        # 7) 通用冲突检测与运行时上下文守卫（零硬编码名称，纯由抽象行为标志驱动）
        min_bench = merged_flags.get("min_bench_count_target")
        max_bench = merged_flags.get("max_bench_count_target")
        if (
            isinstance(min_bench, (int, float))
            and isinstance(max_bench, (int, float))
            and int(min_bench) > int(max_bench)
        ):
            merged_flags["bench_constraint_conflict"] = True
            advisories.append(
                f"[冲突提示] 同时存在备战席满席目标(>={int(min_bench)})与留空/上限目标(<={int(max_bench)})，请按当前阶段优先级择一执行。"
            )

        if (
            merged_flags.get("leftmost_bench_role_driver")
            and merged_flags.get("leftmost_bench_mutate_slots")
        ):
            merged_flags["leftmost_bench_conflict"] = True
            advisories.append(
                "[冲突提示] 备战席最左格同时受费用锚定与回合突变规则影响，最左格变卡后需立刻确认费用是否仍符合目标。"
            )

        if (
            merged_flags.get("prefer_duplicate_advanced_items")
            and merged_flags.get("avoid_duplicate_items")
        ):
            merged_flags["equipment_uniqueness_conflict"] = True
            advisories.append(
                "[冲突提示] 存在相同进阶装融合与不重复装备增益并存，优先合成为特权装即可兼顾不重复计数。"
            )

        # 上下文守卫 A：硬等级上限达成后强制禁止继续买经验
        if isinstance(hard_level_cap, (int, float)) and int(level) >= int(hard_level_cap):
            merged_ov.buy_exp_weight_mult = 0.0
            merged_ov.suppress_reroll_below_target = False
            merged_flags["level_cap_reached"] = True
            advisories.append(
                f"[运行时守卫] 当前等级({int(level)})已达硬上限({int(hard_level_cap)})，停止买经验并全力转化经济为质量。"
            )

        # 上下文守卫 B：阶段性升级里程碑达成后解除刷新抑制
        lvl_milestone = merged_flags.get("level_milestone_target")
        if isinstance(lvl_milestone, (int, float)) and int(level) >= int(lvl_milestone):
            merged_ov.suppress_reroll_below_target = False
            merged_flags["level_milestone_reached"] = True

        # 上下文守卫 C：卖血买经验时触发低血量停手保护
        if merged_flags.get("buy_exp_costs_hp"):
            safe_hp = int(merged_flags.get("buy_exp_hp_min_safe") or 24)
            if int(hp) <= safe_hp:
                merged_ov.buy_exp_weight_mult = 0.0
                merged_flags["buy_exp_hp_guard_triggered"] = True
                advisories.append(
                    f"[运行时守卫] 当前生命值({int(hp)})低于卖血买经验安全线({safe_hp})，暂停消耗生命升级。"
                )

        # 上下文守卫 D：金币里程碑达成提示
        gold_milestone = merged_flags.get("gold_milestone_target")
        if isinstance(gold_milestone, (int, float)) and int(gold) >= int(gold_milestone):
            merged_flags["gold_milestone_reached"] = True
            advisories.append(
                f"[运行时守卫] 当前金币({int(gold)})已达目标里程碑({int(gold_milestone)})，可锁定节点收益并释放多余经济。"
            )

        # 上下文守卫 E：低血量保命覆盖高额囤钱线
        survival_th = merged_flags.get("hp_survival_priority_threshold")
        if survival_th is None and merged_flags.get("double_damage_taken"):
            survival_th = merged_flags.get("safe_hp_floor_min", 45)
        if isinstance(survival_th, (int, float)) and int(hp) <= int(survival_th):
            merged_flags["survival_override_active"] = True
            if merged_ov.gold_floor_override is not None and merged_ov.gold_floor_override > 20:
                merged_ov.gold_floor_override = 0 if int(hp) <= 25 else 20
            if not shop_disabled:
                merged_ov.suppress_reroll_below_target = False
            advisories.append(
                f"[运行时守卫] 生命值({int(hp)})触发保命阈值({int(survival_th)})，自动下调囤金底线并放开刷店提战力。"
            )

        # 上下文守卫 F：多羁绊任务达成状态标记
        syn_target = merged_flags.get("synergy_quest_target_count")
        if isinstance(syn_target, (int, float)) and len(active_synergies) >= int(syn_target):
            merged_flags["synergy_quest_ready"] = True

        # 供下游通过 ResolvedSpecialOverrides 透传读取的结构化元数据（不影响既有键语义）
        if merged_flags:
            merged_ov.combat_bidding_overrides["investment_behavior_flags"] = copy.deepcopy(merged_flags)
        if bond_biases:
            merged_ov.combat_bidding_overrides["bond_biases"] = dict(bond_biases)
        if cost_tier_bonuses:
            merged_ov.combat_bidding_overrides["cost_tier_bonuses"] = dict(cost_tier_bonuses)

        # 保留原始入参上下文元信息便于调试追踪（无副作用）
        _ = (stage, board_roles)

        return InvestmentImpactAssessment(
            matched_rules=ordered,
            override_patch=merged_ov,
            behavior_flags=merged_flags,
            active_categories=tuple(categories_ordered),
            bond_biases=bond_biases,
            cost_tier_bonuses=cost_tier_bonuses,
            advisories=advisories,
        )

    def assess(
        self,
        environments: Iterable[Union[str, int]] = (),
        strategies: Iterable[Union[str, int]] = (),
        *,
        stage: str = "",
        gold: int = 0,
        hp: int = 100,
        level: int = 1,
        board_roles: Iterable[str] = (),
        active_synergies: Iterable[str] = (),
    ) -> InvestmentImpactAssessment:
        """评估当前激活的投资环境与投资策略组合，返回冲突安全合并后的综合决策评估结果。"""
        idx = self._ensure_fresh_index()
        env_tokens = _coerce_identifier_sequence(environments)
        strat_tokens = _coerce_identifier_sequence(strategies)

        matched: List[InvestmentImpactRule] = []
        if env_tokens:
            matched.extend(self._collect_matched_rules(idx, env_tokens, "environment"))
        if strat_tokens:
            matched.extend(self._collect_matched_rules(idx, strat_tokens, "strategy"))

        roles_tuple = tuple(_coerce_identifier_sequence(board_roles))
        syns_tuple = tuple(_coerce_identifier_sequence(active_synergies))

        return self._merge_rules_conflict_safe(
            matched,
            stage=str(stage or "").strip(),
            gold=int(gold),
            hp=int(hp),
            level=max(1, int(level)),
            board_roles=roles_tuple,
            active_synergies=syns_tuple,
        )

    def to_special_overrides(
        self,
        environments: Iterable[Union[str, int]] = (),
        strategies: Iterable[Union[str, int]] = (),
        **ctx_kwargs: Any,
    ) -> ResolvedSpecialOverrides:
        """直接将当前激活的投资环境与投资策略归约为 ResolvedSpecialOverrides。"""
        assessment = self.assess(
            environments=environments,
            strategies=strategies,
            stage=str(ctx_kwargs.get("stage", "") or ""),
            gold=int(ctx_kwargs.get("gold", 0) or 0),
            hp=int(ctx_kwargs.get("hp", 100) if ctx_kwargs.get("hp") is not None else 100),
            level=int(ctx_kwargs.get("level", 1) or 1),
            board_roles=ctx_kwargs.get("board_roles", ()) or (),
            active_synergies=ctx_kwargs.get("active_synergies", ()) or (),
        )
        return assessment.override_patch

    def build_override_hook(self) -> Callable[[SpecialOverrideContext], ResolvedSpecialOverrides]:
        """构建可直接注册到 SpecialOverrideRegistry 的运行时决策覆盖钩子。"""

        def _hook(ctx: SpecialOverrideContext) -> ResolvedSpecialOverrides:
            return self.to_special_overrides(
                environments=ctx.environments,
                strategies=ctx.strategies,
                stage=ctx.stage,
                gold=ctx.gold,
                hp=ctx.hp,
                level=ctx.level,
                board_roles=ctx.board_roles,
                active_synergies=ctx.active_synergies,
            )

        return _hook


_HANDLER_LOCK = threading.RLock()
_DEFAULT_HANDLER: Optional[InvestmentSpecialHandler] = None


def get_investment_special_handler() -> InvestmentSpecialHandler:
    """获取线程安全的 InvestmentSpecialHandler 全局单例。"""
    global _DEFAULT_HANDLER
    inst = _DEFAULT_HANDLER
    if inst is not None:
        return inst
    with _HANDLER_LOCK:
        if _DEFAULT_HANDLER is None:
            _DEFAULT_HANDLER = InvestmentSpecialHandler()
        return _DEFAULT_HANDLER


def reset_investment_special_handler() -> None:
    """重置全局单例（仅供单测隔离使用）。"""
    global _DEFAULT_HANDLER
    with _HANDLER_LOCK:
        _DEFAULT_HANDLER = None


__all__ = [
    "InvestmentImpactRule",
    "InvestmentImpactAssessment",
    "InvestmentSpecialHandler",
    "get_investment_special_handler",
    "reset_investment_special_handler",
    "normalize_investment_key",
]
