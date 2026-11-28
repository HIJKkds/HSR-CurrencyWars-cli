# -*- coding: utf-8 -*-
"""
core/ml/schema.py - 货币战争官方阵容攻略（前期/中期/最终三阶段 + 投资策略/环境 + 主角光环 + 量化开局条件）
与轻量阵容推理训练样本强类型数据契约及 JSONL 序列化工具。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Union


def _coerce_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value).strip()


def _coerce_int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, str):
        s = value.strip().replace(",", "")
        if s.endswith("万"):
            try:
                return int(round(float(s[:-1]) * 10000))
            except ValueError:
                return default
        value = s
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _coerce_opt_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y")
    return bool(value)


def _coerce_str_list(value: Any) -> List[str]:
    if not value:
        return []
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",") if part.strip()]
        return list(dict.fromkeys(items))
    if isinstance(value, (list, tuple, set)):
        out: List[str] = []
        seen: Set[str] = set()
        for item in value:
            s = str(item or "").strip()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
        return out
    return []


def _coerce_str_int_dict(value: Any) -> Dict[str, int]:
    if not isinstance(value, Mapping):
        return {}
    out: Dict[str, int] = {}
    for k, v in value.items():
        ks = str(k or "").strip()
        if ks:
            out[ks] = max(0, _coerce_int(v, 0))
    return out


def _coerce_pref_sec_map(value: Any) -> Dict[str, Dict[str, List[str]]]:
    if not isinstance(value, Mapping):
        return {}
    out: Dict[str, Dict[str, List[str]]] = {}
    for role, cfg in value.items():
        rn = str(role or "").strip()
        if not rn or not isinstance(cfg, Mapping):
            continue
        out[rn] = {
            "preferred": _coerce_str_list(cfg.get("preferred")),
            "secondary": _coerce_str_list(cfg.get("secondary")),
        }
    return out


@dataclass
class StageRoleUnit:
    """单阶段（前期/中期/最终）棋盘上的单个角色节点。"""

    name: str
    cost: int = 1
    star: int = 1
    is_carry: bool = False
    row: str = "front"  # "front" | "back"
    preferred_equipments: List[str] = field(default_factory=list)
    secondary_equipments: List[str] = field(default_factory=list)
    preferred_halos: List[str] = field(default_factory=list)
    secondary_halos: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any, default_row: str = "front") -> "StageRoleUnit":
        if isinstance(data, str):
            return cls(name=data.strip(), row=default_row)
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected str or Mapping for StageRoleUnit, got {type(data).__name__}")
        return cls(
            name=_coerce_str(data.get("name")),
            cost=max(1, _coerce_int(data.get("cost", data.get("rarity")), 1)),
            star=max(1, _coerce_int(data.get("star"), 1)),
            is_carry=_coerce_bool(data.get("is_carry"), False),
            row=_coerce_str(data.get("row"), default_row) or default_row,
            preferred_equipments=_coerce_str_list(data.get("preferred_equipments")),
            secondary_equipments=_coerce_str_list(data.get("secondary_equipments")),
            preferred_halos=_coerce_str_list(data.get("preferred_halos")),
            secondary_halos=_coerce_str_list(data.get("secondary_halos")),
        )


@dataclass
class StageLineupSnapshot:
    """攻略单一阶段（前期 Early / 中期 Mid / 最终 Final）的完整前后排棋盘与羁绊。"""

    stage: str = "Final"  # "Early" | "Mid" | "Final"
    front_roles: List[StageRoleUnit] = field(default_factory=list)
    back_roles: List[StageRoleUnit] = field(default_factory=list)
    active_bonds: Dict[str, int] = field(default_factory=dict)

    def all_role_names(self) -> List[str]:
        out: List[str] = []
        seen: Set[str] = set()
        for unit in list(self.front_roles) + list(self.back_roles):
            n = str(unit.name or "").strip()
            if n and n not in seen:
                seen.add(n)
                out.append(n)
        return out

    def carry_names(self) -> List[str]:
        out: List[str] = []
        seen: Set[str] = set()
        for unit in list(self.front_roles) + list(self.back_roles):
            if unit.is_carry and unit.name and unit.name not in seen:
                seen.add(unit.name)
                out.append(unit.name)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], default_stage: str = "Final") -> "StageLineupSnapshot":
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for StageLineupSnapshot, got {type(data).__name__}")
        raw_front = data.get("front_roles") if "front_roles" in data else data.get("front")
        raw_back = data.get("back_roles") if "back_roles" in data else data.get("back")
        raw_bonds = data.get("active_bonds") if "active_bonds" in data else data.get("bonds")
        front = [StageRoleUnit.from_dict(x, default_row="front") for x in (raw_front or ()) if x]
        back = [StageRoleUnit.from_dict(x, default_row="back") for x in (raw_back or ()) if x]
        front = [u for u in front if u.name]
        back = [u for u in back if u.name]
        return cls(
            stage=_coerce_str(data.get("stage"), default_stage) or default_stage,
            front_roles=front,
            back_roles=back,
            active_bonds=_coerce_str_int_dict(raw_bonds),
        )


@dataclass
class OpeningConditionSpec:
    """从攻略『运营思路』与环境/策略中量化整理出的可计算开局条件契约。"""

    required_opening_roles: List[str] = field(default_factory=list)
    recommended_opening_roles: List[str] = field(default_factory=list)
    opening_transition_bonds: Dict[str, int] = field(default_factory=dict)
    favorable_environments: List[str] = field(default_factory=list)
    favorable_strategies: List[str] = field(default_factory=list)
    key_starting_items: List[str] = field(default_factory=list)
    roll_level: Optional[int] = None
    roll_stage: str = ""
    target_level: Optional[int] = None
    tempo_mode: str = "balanced"  # fast_8 | fast_9 | slow_roll_5 | slow_roll_6 | slow_roll_7 | balanced
    allow_lose_streak: bool = False
    trial_friendly: bool = True
    requires_emblem: bool = False
    summary_condition: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> "OpeningConditionSpec":
        if not isinstance(data, Mapping):
            return cls()
        return cls(
            required_opening_roles=_coerce_str_list(data.get("required_opening_roles")),
            recommended_opening_roles=_coerce_str_list(data.get("recommended_opening_roles")),
            opening_transition_bonds=_coerce_str_int_dict(data.get("opening_transition_bonds")),
            favorable_environments=_coerce_str_list(data.get("favorable_environments")),
            favorable_strategies=_coerce_str_list(data.get("favorable_strategies")),
            key_starting_items=_coerce_str_list(data.get("key_starting_items")),
            roll_level=_coerce_opt_int(data.get("roll_level")),
            roll_stage=_coerce_str(data.get("roll_stage")),
            target_level=_coerce_opt_int(data.get("target_level")),
            tempo_mode=_coerce_str(data.get("tempo_mode"), "balanced") or "balanced",
            allow_lose_streak=_coerce_bool(data.get("allow_lose_streak"), False),
            trial_friendly=_coerce_bool(data.get("trial_friendly"), True),
            requires_emblem=_coerce_bool(data.get("requires_emblem"), False),
            summary_condition=_coerce_str(data.get("summary_condition")),
        )


@dataclass
class GuideLineupRecord:
    """结构化货币战争阵容攻略记录（对齐官方专题页前/中/后期阵容、策略、环境、光环与量化开局条件）。"""

    post_id: str
    title: str = ""
    source: str = "currency_wars_showcase"
    season: str = "S2"
    version: str = "4.7"
    author: str = ""
    tempo_tag: str = ""
    overclock_applicable: bool = False
    roles: List[str] = field(default_factory=list)
    main_bond: str = ""
    support_bond: str = ""
    main_carries: List[str] = field(default_factory=list)
    core_equipments: List[str] = field(default_factory=list)
    tier_hint: str = ""
    likes: int = 0
    bookmarks: int = 0
    views: int = 0
    use_count: int = 0
    quality_weight: float = 1.0
    created_at: str = ""
    raw_url: str = ""
    description: str = ""
    early_stage: Optional[StageLineupSnapshot] = None
    mid_stage: Optional[StageLineupSnapshot] = None
    final_stage: Optional[StageLineupSnapshot] = None
    protagonist_halos: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)
    role_equipments: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)
    basic_equip_priority: List[str] = field(default_factory=list)
    advanced_equip_priority: List[str] = field(default_factory=list)
    preferred_strategies: List[str] = field(default_factory=list)
    secondary_strategies: List[str] = field(default_factory=list)
    recommended_environments: List[str] = field(default_factory=list)
    opening_conditions: OpeningConditionSpec = field(default_factory=OpeningConditionSpec)

    def get_stage_roles(self, stage_plane: int = 3) -> List[str]:
        """按位面阶段返回对应参考阵容角色（1=前期, 2=中期, 3=最终；缺失时自动向后/向前兜底）。"""
        plane = max(1, min(3, int(stage_plane or 3)))
        if plane == 1:
            order = (self.early_stage, self.mid_stage, self.final_stage)
        elif plane == 2:
            order = (self.mid_stage, self.final_stage, self.early_stage)
        else:
            order = (self.final_stage, self.mid_stage, self.early_stage)
        for snap in order:
            if snap is not None:
                names = snap.all_role_names()
                if names:
                    return names
        return list(self.roles)

    def compute_opening_compatibility(
        self,
        owned_roles: Sequence[str] = (),
        *,
        environment: str = "",
        strategies: Sequence[str] = (),
        items: Sequence[str] = (),
    ) -> float:
        """基于量化开局条件计算当前开局与本套攻略的契合度 [0.0, 1.0]。"""
        oc = self.opening_conditions
        owned_set = {str(r).strip() for r in (owned_roles or ()) if str(r).strip()}
        strat_set = {str(s).strip() for s in (strategies or ()) if str(s).strip()}
        item_set = {str(it).strip() for it in (items or ()) if str(it).strip()}
        env_clean = str(environment or "").strip()

        score = 0.50  # 中性基准：未触发硬门槛也不额外加分
        # 1. 开局必备角色（硬需求：命中大幅加分，全缺失小幅减分）
        if oc.required_opening_roles:
            hit_req = sum(1 for r in oc.required_opening_roles if r in owned_set)
            ratio = hit_req / float(len(oc.required_opening_roles))
            score += 0.25 * ratio - 0.18 * (1.0 - ratio)

        # 2. 推荐前期过渡角色 / 前期阵容重合度
        early_pool = list(oc.recommended_opening_roles)
        if not early_pool and self.early_stage is not None:
            early_pool = self.early_stage.all_role_names()
        if early_pool and owned_set:
            hit_early = sum(1 for r in early_pool if r in owned_set)
            score += 0.18 * min(1.0, hit_early / max(1.0, min(3.0, float(len(early_pool)))))

        # 3. 推荐/利好投资环境命中
        fav_envs = set(oc.favorable_environments) | set(self.recommended_environments)
        if env_clean and fav_envs:
            if any(env_clean in fe or fe in env_clean for fe in fav_envs if fe):
                score += 0.22

        # 4. 推荐/利好投资策略命中
        fav_strats = set(oc.favorable_strategies) | set(self.preferred_strategies) | set(self.secondary_strategies)
        if strat_set and fav_strats:
            hit_s = sum(1 for s in strat_set if any(s in fs or fs in s for fs in fav_strats if fs))
            if hit_s > 0:
                score += min(0.18, 0.10 * hit_s)

        # 5. 关键开局散件命中
        key_items = set(oc.key_starting_items) | set(self.basic_equip_priority[:2])
        if item_set and key_items:
            if any(it in key_items for it in item_set):
                score += 0.08

        return round(max(0.0, min(1.0, score)), 4)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GuideLineupRecord":
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for GuideLineupRecord.from_dict, got {type(data).__name__}")
        early = StageLineupSnapshot.from_dict(data["early_stage"], "Early") if isinstance(data.get("early_stage"), Mapping) else None
        mid = StageLineupSnapshot.from_dict(data["mid_stage"], "Mid") if isinstance(data.get("mid_stage"), Mapping) else None
        final = StageLineupSnapshot.from_dict(data["final_stage"], "Final") if isinstance(data.get("final_stage"), Mapping) else None

        roles = _coerce_str_list(data.get("roles"))
        if not roles and final is not None:
            roles = final.all_role_names()
        main_carries = _coerce_str_list(data.get("main_carries"))
        if not main_carries and final is not None:
            main_carries = final.carry_names()

        return cls(
            post_id=_coerce_str(data.get("post_id") or data.get("id")),
            title=_coerce_str(data.get("title")),
            source=_coerce_str(data.get("source"), "currency_wars_showcase"),
            season=_coerce_str(data.get("season"), "S2"),
            version=_coerce_str(data.get("version"), "4.7"),
            author=_coerce_str(data.get("author")),
            tempo_tag=_coerce_str(data.get("tempo_tag")),
            overclock_applicable=_coerce_bool(data.get("overclock_applicable"), False),
            roles=roles,
            main_bond=_coerce_str(data.get("main_bond")),
            support_bond=_coerce_str(data.get("support_bond")),
            main_carries=main_carries,
            core_equipments=_coerce_str_list(data.get("core_equipments")),
            tier_hint=_coerce_str(data.get("tier_hint")),
            likes=max(0, _coerce_int(data.get("likes"), 0)),
            bookmarks=max(0, _coerce_int(data.get("bookmarks"), 0)),
            views=max(0, _coerce_int(data.get("views"), 0)),
            use_count=max(0, _coerce_int(data.get("use_count"), 0)),
            quality_weight=_coerce_float(data.get("quality_weight"), 1.0),
            created_at=_coerce_str(data.get("created_at")),
            raw_url=_coerce_str(data.get("raw_url")),
            description=_coerce_str(data.get("description")),
            early_stage=early,
            mid_stage=mid,
            final_stage=final,
            protagonist_halos=_coerce_pref_sec_map(data.get("protagonist_halos")),
            role_equipments=_coerce_pref_sec_map(data.get("role_equipments")),
            basic_equip_priority=_coerce_str_list(data.get("basic_equip_priority")),
            advanced_equip_priority=_coerce_str_list(data.get("advanced_equip_priority")),
            preferred_strategies=_coerce_str_list(data.get("preferred_strategies")),
            secondary_strategies=_coerce_str_list(data.get("secondary_strategies")),
            recommended_environments=_coerce_str_list(data.get("recommended_environments")),
            opening_conditions=OpeningConditionSpec.from_dict(data.get("opening_conditions")),
        )


@dataclass
class LineupTrainingSample:
    """轻量级候选角色评估训练样本（Phase 2/3 监督与排序训练样本契约）。"""

    sample_id: str = ""
    board_roles: List[str] = field(default_factory=list)
    bench_roles: List[str] = field(default_factory=list)
    candidate_role: str = ""
    label: float = 0.0
    weight: float = 1.0
    main_bond: str = ""
    support_bond: str = ""
    stage_plane: int = 1
    gold: int = 20
    current_pop: int = 4
    max_pop: int = 6
    environment: str = ""
    strategies: List[str] = field(default_factory=list)
    source_post_id: str = ""
    features: List[float] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LineupTrainingSample":
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for LineupTrainingSample.from_dict, got {type(data).__name__}")
        raw_feats = data.get("features") or []
        features: List[float] = []
        if isinstance(raw_feats, (list, tuple)):
            for val in raw_feats:
                features.append(_coerce_float(val, 0.0))
        raw_meta = data.get("meta")
        meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        return cls(
            sample_id=_coerce_str(data.get("sample_id")),
            board_roles=_coerce_str_list(data.get("board_roles")),
            bench_roles=_coerce_str_list(data.get("bench_roles")),
            candidate_role=_coerce_str(data.get("candidate_role")),
            label=_coerce_float(data.get("label"), 0.0),
            weight=_coerce_float(data.get("weight"), 1.0),
            main_bond=_coerce_str(data.get("main_bond")),
            support_bond=_coerce_str(data.get("support_bond")),
            stage_plane=max(1, _coerce_int(data.get("stage_plane"), 1)),
            gold=max(0, _coerce_int(data.get("gold"), 20)),
            current_pop=max(0, _coerce_int(data.get("current_pop"), 4)),
            max_pop=max(1, _coerce_int(data.get("max_pop"), 6)),
            environment=_coerce_str(data.get("environment")),
            strategies=_coerce_str_list(data.get("strategies")),
            source_post_id=_coerce_str(data.get("source_post_id")),
            features=features,
            meta=meta,
        )


def save_lineup_records_jsonl(
    records: Sequence[GuideLineupRecord],
    path: Union[str, Path],
) -> Path:
    """将 GuideLineupRecord 序列保存为 UTF-8 JSONL 文件（自动创建父目录）。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            line = json.dumps(rec.to_dict(), ensure_ascii=False)
            f.write(line + "\n")
    return out_path


def load_lineup_records_jsonl(path: Union[str, Path]) -> List[GuideLineupRecord]:
    """从 UTF-8 JSONL 文件加载 GuideLineupRecord 列表；文件不存在时返回空列表。"""
    in_path = Path(path)
    if not in_path.is_file():
        return []
    records: List[GuideLineupRecord] = []
    with open(in_path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            clean = raw_line.strip()
            if not clean:
                continue
            payload = json.loads(clean)
            if not isinstance(payload, dict):
                raise ValueError(f"{in_path}:{line_no} JSONL 行必须为 JSON 对象")
            records.append(GuideLineupRecord.from_dict(payload))
    return records


def save_training_samples_jsonl(
    samples: Sequence[LineupTrainingSample],
    path: Union[str, Path],
) -> Path:
    """将 LineupTrainingSample 序列保存为 UTF-8 JSONL 文件。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
    return out_path


def load_training_samples_jsonl(path: Union[str, Path]) -> List[LineupTrainingSample]:
    """从 UTF-8 JSONL 文件加载 LineupTrainingSample 列表。"""
    in_path = Path(path)
    if not in_path.is_file():
        return []
    samples: List[LineupTrainingSample] = []
    with open(in_path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            clean = raw_line.strip()
            if not clean:
                continue
            payload = json.loads(clean)
            if not isinstance(payload, dict):
                raise ValueError(f"{in_path}:{line_no} JSONL 行必须为 JSON 对象")
            samples.append(LineupTrainingSample.from_dict(payload))
    return samples


__all__ = [
    "StageRoleUnit",
    "StageLineupSnapshot",
    "OpeningConditionSpec",
    "GuideLineupRecord",
    "LineupTrainingSample",
    "save_lineup_records_jsonl",
    "load_lineup_records_jsonl",
    "save_training_samples_jsonl",
    "load_training_samples_jsonl",
]
