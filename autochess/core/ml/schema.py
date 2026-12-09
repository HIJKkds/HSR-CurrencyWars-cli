# -*- coding: utf-8 -*-
"""core/ml/schema.py - 攻略三阶段阵容/开局条件/训练样本强类型数据契约与 JSONL 序列化工具。"""
from __future__ import annotations
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Union

def _coerce_str(value: Any, default: str = "") -> str:
    return default if value is None else str(value).strip()

def _coerce_int(value: Any, default: int = 0) -> int:
    if value is None or value == "": return default
    if isinstance(value, str):
        s = value.strip().replace(",", "")
        if s.endswith("万"):
            try: return int(round(float(s[:-1]) * 10000))
            except ValueError: return default
        value = s
    try: return int(float(value))
    except (TypeError, ValueError): return default

def _coerce_opt_int(value: Any) -> Optional[int]:
    if value is None or value == "": return None
    try: return int(value)
    except (TypeError, ValueError): return None

def _coerce_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "": return default
    try: return float(value)
    except (TypeError, ValueError): return default

def _coerce_bool(value: Any, default: bool = False) -> bool:
    if value is None: return default
    if isinstance(value, bool): return value
    if isinstance(value, str): return value.strip().lower() in ("1", "true", "yes", "y")
    return bool(value)

def _coerce_str_list(value: Any) -> List[str]:
    if not value: return []
    if isinstance(value, str): return list(dict.fromkeys(p.strip() for p in value.split(",") if p.strip()))
    if isinstance(value, (list, tuple, set)): return list(dict.fromkeys(str(i or "").strip() for i in value if str(i or "").strip()))
    return []

def _coerce_str_int_dict(value: Any) -> Dict[str, int]:
    if not isinstance(value, Mapping): return {}
    return {str(k or "").strip(): max(0, _coerce_int(v, 0)) for k, v in value.items() if str(k or "").strip()}

def _coerce_pref_sec_map(value: Any) -> Dict[str, Dict[str, List[str]]]:
    if not isinstance(value, Mapping): return {}
    return {str(r or "").strip(): {"preferred": _coerce_str_list(c.get("preferred")),
                                   "secondary": _coerce_str_list(c.get("secondary"))}
            for r, c in value.items() if str(r or "").strip() and isinstance(c, Mapping)}

@dataclass
class StageRoleUnit:
    name: str
    cost: int = 1; star: int = 1; is_carry: bool = False; row: str = "front"
    preferred_equipments: List[str] = field(default_factory=list); secondary_equipments: List[str] = field(default_factory=list)
    preferred_halos: List[str] = field(default_factory=list); secondary_halos: List[str] = field(default_factory=list)
    def to_dict(self) -> Dict[str, Any]: return asdict(self)
    @classmethod
    def from_dict(cls, data: Any, default_row: str = "front") -> "StageRoleUnit":
        if isinstance(data, str): return cls(name=data.strip(), row=default_row)
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected str or Mapping for StageRoleUnit, got {type(data).__name__}")
        return cls(name=_coerce_str(data.get("name")), cost=max(1, _coerce_int(data.get("cost", data.get("rarity")), 1)),
                   star=max(1, _coerce_int(data.get("star"), 1)), is_carry=_coerce_bool(data.get("is_carry"), False),
                   row=_coerce_str(data.get("row"), default_row) or default_row, preferred_equipments=_coerce_str_list(data.get("preferred_equipments")),
                   secondary_equipments=_coerce_str_list(data.get("secondary_equipments")), preferred_halos=_coerce_str_list(data.get("preferred_halos")),
                   secondary_halos=_coerce_str_list(data.get("secondary_halos")))

@dataclass
class StageLineupSnapshot:
    stage: str = "Final"  # "Early" | "Mid" | "Final"
    front_roles: List[StageRoleUnit] = field(default_factory=list); back_roles: List[StageRoleUnit] = field(default_factory=list)
    active_bonds: Dict[str, int] = field(default_factory=dict)
    def all_role_names(self) -> List[str]:
        return list(dict.fromkeys(str(u.name or "").strip() for u in list(self.front_roles) + list(self.back_roles) if str(u.name or "").strip()))
    def carry_names(self) -> List[str]:
        return list(dict.fromkeys(u.name for u in list(self.front_roles) + list(self.back_roles) if u.is_carry and u.name))
    def to_dict(self) -> Dict[str, Any]: return asdict(self)
    @classmethod
    def from_dict(cls, data: Mapping[str, Any], default_stage: str = "Final") -> "StageLineupSnapshot":
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for StageLineupSnapshot, got {type(data).__name__}")
        g = data.get
        raw_front = g("front_roles") if "front_roles" in data else g("front")
        raw_back = g("back_roles") if "back_roles" in data else g("back")
        raw_bonds = g("active_bonds") if "active_bonds" in data else g("bonds")
        front = [u for u in (StageRoleUnit.from_dict(x, "front") for x in (raw_front or ()) if x) if u.name]
        back = [u for u in (StageRoleUnit.from_dict(x, "back") for x in (raw_back or ()) if x) if u.name]
        return cls(stage=_coerce_str(g("stage"), default_stage) or default_stage, front_roles=front,
                   back_roles=back, active_bonds=_coerce_str_int_dict(raw_bonds))

@dataclass
class OpeningConditionSpec:
    required_opening_roles: List[str] = field(default_factory=list); recommended_opening_roles: List[str] = field(default_factory=list)
    opening_transition_bonds: Dict[str, int] = field(default_factory=dict)
    favorable_environments: List[str] = field(default_factory=list); favorable_strategies: List[str] = field(default_factory=list)
    key_starting_items: List[str] = field(default_factory=list)
    roll_level: Optional[int] = None; roll_stage: str = ""; target_level: Optional[int] = None
    tempo_mode: str = "balanced"  # fast_8 | fast_9 | slow_roll_5 | slow_roll_6 | slow_roll_7 | balanced
    allow_lose_streak: bool = False; trial_friendly: bool = True; requires_emblem: bool = False; summary_condition: str = ""
    def to_dict(self) -> Dict[str, Any]: return asdict(self)
    @classmethod
    def from_dict(cls, data: Any) -> "OpeningConditionSpec":
        if not isinstance(data, Mapping): return cls()
        g = data.get
        return cls(required_opening_roles=_coerce_str_list(g("required_opening_roles")), recommended_opening_roles=_coerce_str_list(g("recommended_opening_roles")),
                   opening_transition_bonds=_coerce_str_int_dict(g("opening_transition_bonds")), favorable_environments=_coerce_str_list(g("favorable_environments")),
                   favorable_strategies=_coerce_str_list(g("favorable_strategies")), key_starting_items=_coerce_str_list(g("key_starting_items")),
                   roll_level=_coerce_opt_int(g("roll_level")), roll_stage=_coerce_str(g("roll_stage")), target_level=_coerce_opt_int(g("target_level")),
                   tempo_mode=_coerce_str(g("tempo_mode"), "balanced") or "balanced", allow_lose_streak=_coerce_bool(g("allow_lose_streak"), False),
                   trial_friendly=_coerce_bool(g("trial_friendly"), True), requires_emblem=_coerce_bool(g("requires_emblem"), False),
                   summary_condition=_coerce_str(g("summary_condition")))

@dataclass
class GuideLineupRecord:
    post_id: str
    title: str = ""; source: str = "currency_wars_showcase"; season: str = "S2"; version: str = "4.7"; author: str = ""
    tempo_tag: str = ""; overclock_applicable: bool = False; roles: List[str] = field(default_factory=list)
    main_bond: str = ""; support_bond: str = ""; main_carries: List[str] = field(default_factory=list)
    core_equipments: List[str] = field(default_factory=list); tier_hint: str = ""
    likes: int = 0; bookmarks: int = 0; views: int = 0; use_count: int = 0; quality_weight: float = 1.0
    created_at: str = ""; raw_url: str = ""; description: str = ""
    early_stage: Optional[StageLineupSnapshot] = None; mid_stage: Optional[StageLineupSnapshot] = None; final_stage: Optional[StageLineupSnapshot] = None
    protagonist_halos: Dict[str, Dict[str, List[str]]] = field(default_factory=dict); role_equipments: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)
    basic_equip_priority: List[str] = field(default_factory=list); advanced_equip_priority: List[str] = field(default_factory=list)
    preferred_strategies: List[str] = field(default_factory=list); secondary_strategies: List[str] = field(default_factory=list)
    recommended_environments: List[str] = field(default_factory=list)
    opening_conditions: OpeningConditionSpec = field(default_factory=OpeningConditionSpec)

    def get_stage_roles(self, stage_plane: int = 3) -> List[str]:
        plane = max(1, min(3, int(stage_plane or 3)))
        snaps = (self.early_stage, self.mid_stage, self.final_stage)
        order = (1, 2, 3) if plane == 1 else ((2, 3, 1) if plane == 2 else (3, 2, 1))
        for p in order:
            names = snaps[p - 1].all_role_names() if snaps[p - 1] is not None else []
            if names: return names
        return list(self.roles)

    def compute_opening_compatibility(self, owned_roles: Sequence[str] = (), *, environment: str = "",
                                      strategies: Sequence[str] = (), items: Sequence[str] = ()) -> float:
        oc = self.opening_conditions
        owned = {str(r).strip() for r in (owned_roles or ()) if str(r).strip()}
        strats = {str(s).strip() for s in (strategies or ()) if str(s).strip()}
        item_set = {str(it).strip() for it in (items or ()) if str(it).strip()}
        env = str(environment or "").strip()
        score = 0.50  # 中性基准：未触发硬门槛也不额外加分
        if oc.required_opening_roles:  # 硬需求：命中大幅加分，全缺失小幅减分
            ratio = sum(1 for r in oc.required_opening_roles if r in owned) / float(len(oc.required_opening_roles))
            score += 0.25 * ratio - 0.18 * (1.0 - ratio)
        early = list(oc.recommended_opening_roles) or (self.early_stage.all_role_names() if self.early_stage is not None else [])
        if early and owned: score += 0.18 * min(1.0, sum(1 for r in early if r in owned) / max(1.0, min(3.0, float(len(early)))))
        fav_envs = set(oc.favorable_environments) | set(self.recommended_environments)
        if env and fav_envs and any(env in fe or fe in env for fe in fav_envs if fe): score += 0.22
        fav_strats = set(oc.favorable_strategies) | set(self.preferred_strategies) | set(self.secondary_strategies)
        if strats and fav_strats and (hit_s := sum(1 for s in strats if any(s in fs or fs in s for fs in fav_strats if fs))):
            score += min(0.18, 0.10 * hit_s)
        key_items = set(oc.key_starting_items) | set(self.basic_equip_priority[:2])
        if item_set and key_items and any(it in key_items for it in item_set): score += 0.08
        return round(max(0.0, min(1.0, score)), 4)

    def to_dict(self) -> Dict[str, Any]: return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GuideLineupRecord":
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for GuideLineupRecord.from_dict, got {type(data).__name__}")
        g = data.get
        early = StageLineupSnapshot.from_dict(g("early_stage"), "Early") if isinstance(g("early_stage"), Mapping) else None
        mid = StageLineupSnapshot.from_dict(g("mid_stage"), "Mid") if isinstance(g("mid_stage"), Mapping) else None
        final = StageLineupSnapshot.from_dict(g("final_stage"), "Final") if isinstance(g("final_stage"), Mapping) else None
        roles = _coerce_str_list(g("roles")) or (final.all_role_names() if final is not None else [])
        carries = _coerce_str_list(g("main_carries")) or (final.carry_names() if final is not None else [])
        return cls(post_id=_coerce_str(g("post_id") or g("id")), title=_coerce_str(g("title")), source=_coerce_str(g("source"), "currency_wars_showcase"),
                   season=_coerce_str(g("season"), "S2"), version=_coerce_str(g("version"), "4.7"), author=_coerce_str(g("author")), tempo_tag=_coerce_str(g("tempo_tag")),
                   overclock_applicable=_coerce_bool(g("overclock_applicable"), False), roles=roles, main_bond=_coerce_str(g("main_bond")), support_bond=_coerce_str(g("support_bond")),
                   main_carries=carries, core_equipments=_coerce_str_list(g("core_equipments")), tier_hint=_coerce_str(g("tier_hint")), likes=max(0, _coerce_int(g("likes"), 0)),
                   bookmarks=max(0, _coerce_int(g("bookmarks"), 0)), views=max(0, _coerce_int(g("views"), 0)), use_count=max(0, _coerce_int(g("use_count"), 0)),
                   quality_weight=_coerce_float(g("quality_weight"), 1.0), created_at=_coerce_str(g("created_at")), raw_url=_coerce_str(g("raw_url")), description=_coerce_str(g("description")),
                   early_stage=early, mid_stage=mid, final_stage=final, protagonist_halos=_coerce_pref_sec_map(g("protagonist_halos")), role_equipments=_coerce_pref_sec_map(g("role_equipments")),
                   basic_equip_priority=_coerce_str_list(g("basic_equip_priority")), advanced_equip_priority=_coerce_str_list(g("advanced_equip_priority")),
                   preferred_strategies=_coerce_str_list(g("preferred_strategies")), secondary_strategies=_coerce_str_list(g("secondary_strategies")),
                   recommended_environments=_coerce_str_list(g("recommended_environments")), opening_conditions=OpeningConditionSpec.from_dict(g("opening_conditions")))

@dataclass
class LineupTrainingSample:
    sample_id: str = ""; board_roles: List[str] = field(default_factory=list); bench_roles: List[str] = field(default_factory=list)
    candidate_role: str = ""; label: float = 0.0; weight: float = 1.0
    main_bond: str = ""; support_bond: str = ""; stage_plane: int = 1; gold: int = 20; current_pop: int = 4; max_pop: int = 6
    environment: str = ""; strategies: List[str] = field(default_factory=list); source_post_id: str = ""
    features: List[float] = field(default_factory=list); meta: Dict[str, Any] = field(default_factory=dict)
    def to_dict(self) -> Dict[str, Any]: return asdict(self)
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LineupTrainingSample":
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for LineupTrainingSample.from_dict, got {type(data).__name__}")
        g = data.get
        raw_feats = g("features") or []
        features = [_coerce_float(v, 0.0) for v in raw_feats] if isinstance(raw_feats, (list, tuple)) else []
        raw_meta = g("meta")
        return cls(sample_id=_coerce_str(g("sample_id")), board_roles=_coerce_str_list(g("board_roles")), bench_roles=_coerce_str_list(g("bench_roles")),
                   candidate_role=_coerce_str(g("candidate_role")), label=_coerce_float(g("label"), 0.0), weight=_coerce_float(g("weight"), 1.0),
                   main_bond=_coerce_str(g("main_bond")), support_bond=_coerce_str(g("support_bond")), stage_plane=max(1, _coerce_int(g("stage_plane"), 1)),
                   gold=max(0, _coerce_int(g("gold"), 20)), current_pop=max(0, _coerce_int(g("current_pop"), 4)), max_pop=max(1, _coerce_int(g("max_pop"), 6)),
                   environment=_coerce_str(g("environment")), strategies=_coerce_str_list(g("strategies")),
                   source_post_id=_coerce_str(g("source_post_id")), features=features,
                   meta=dict(raw_meta) if isinstance(raw_meta, Mapping) else {})

def _save_jsonl(items: Sequence[Any], path: Union[str, Path]) -> Path:
    out_path = Path(path); out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for item in items: f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
    return out_path

def _load_jsonl(path: Union[str, Path], cls: Any) -> List[Any]:
    in_path = Path(path)
    if not in_path.is_file(): return []
    out: List[Any] = []
    with open(in_path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            clean = raw_line.strip()
            if not clean: continue
            payload = json.loads(clean)
            if not isinstance(payload, dict): raise ValueError(f"{in_path}:{line_no} JSONL 行必须为 JSON 对象")
            out.append(cls.from_dict(payload))
    return out

def save_lineup_records_jsonl(records: Sequence[GuideLineupRecord], path: Union[str, Path]) -> Path:
    return _save_jsonl(records, path)

def load_lineup_records_jsonl(path: Union[str, Path]) -> List[GuideLineupRecord]:
    return _load_jsonl(path, GuideLineupRecord)

def save_training_samples_jsonl(samples: Sequence[LineupTrainingSample], path: Union[str, Path]) -> Path:
    return _save_jsonl(samples, path)

def load_training_samples_jsonl(path: Union[str, Path]) -> List[LineupTrainingSample]:
    return _load_jsonl(path, LineupTrainingSample)

__all__ = ["StageRoleUnit", "StageLineupSnapshot", "OpeningConditionSpec", "GuideLineupRecord",
           "LineupTrainingSample", "save_lineup_records_jsonl", "load_lineup_records_jsonl",
           "save_training_samples_jsonl", "load_training_samples_jsonl"]


ACHIEVEMENT_FARM_KEYWORDS = ("\u6210\u5c31", "\u5237\u6210\u5c31", "\u6446\u70c2", "\u901f\u5237\u5956\u52b1")

def is_achievement_farm_guide(rec) -> bool:
    blob = f"{getattr(rec, 'title', '') or ''} {getattr(rec, 'description', '') or ''}"
    return any(k in blob for k in ACHIEVEMENT_FARM_KEYWORDS)
