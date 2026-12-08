# -*- coding: utf-8 -*-
"""core/decision/boss_counter.py - 位面首领机制克制查询与软加权评估器 (Layer III)。"""
from __future__ import annotations

import re; from dataclasses import dataclass, field; from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from core.season.repository import get_data_repository

_NORM_RE = re.compile(r"[\s·•・\.\-_:：,，!！\?？\[\]【】()（）「」『』]+"); _SEVERITY_RANK = {"critical": 3, "high": 2, "normal": 1}; _SEV_MULT = {"critical": 1.0, "high": 0.72, "normal": 0.42}
_BOSS_COUNTER_DERIVED_KEY = "boss_counter_table"

def _norm_key(text: str) -> str:
    return _NORM_RE.sub("", str(text or "")).strip().lower()

def _norm_dot(text: str) -> str:
    return str(text or "").strip().replace("•", "·").replace("・", "·")

def _str_tuple(raw: Any, dot: bool = False) -> Tuple[str, ...]:
    return tuple((_norm_dot(x) if dot else str(x).strip()) for x in (raw or ()) if str(x).strip())

def _bump(target: Dict[str, float], names: Sequence[str], delta: float, cap: float, up: bool) -> None:
    for n in names: prev = target.get(n, 0.0); target[n] = min(cap, prev + delta) if up else max(cap, prev - delta)

@dataclass(frozen=True)
class BossCounterProfile:
    boss_name: str; group_name: str = ""; active: bool = False; severity: str = "ignore"; weight: float = 0.0; mechanic_tags: Tuple[str, ...] = (); summary: str = ""
    counter_bonds: Tuple[str, ...] = (); counter_roles: Tuple[str, ...] = (); avoid_bonds: Tuple[str, ...] = (); avoid_roles: Tuple[str, ...] = (); need_healer: bool = False
    need_cleanse: bool = False

@dataclass
class MatchBossCounterPlan:
    bosses: Tuple[Optional[str], Optional[str], Optional[str]] = (None, None, None); profiles: Tuple[Tuple[int, BossCounterProfile], ...] = ()
    bond_bonus: Dict[str, float] = field(default_factory=dict); role_bonus: Dict[str, float] = field(default_factory=dict); counter_bonds: Tuple[str, ...] = (); avoid_bonds: Tuple[str, ...] = ()
    need_healer: bool = False; need_cleanse: bool = False; alerts: Tuple[str, ...] = ()

    @property
    def has_active_bosses(self) -> bool:
        return bool(self.profiles)

    def get_bond_adjustment(self, bond_name: str) -> float:
        return float(self.bond_bonus.get(str(bond_name or "").strip(), 0.0))

    def get_role_adjustment(self, role_name: str) -> float:
        return float(self.role_bonus.get(_norm_dot(role_name), 0.0))

    def score_guide_delta(self, guide: Any) -> float:
        if not self.profiles or guide is None: return 0.0
        g_bonds: set[str] = set(); mb = str(getattr(guide, "main_bond", "") or "").strip(); sb = str(getattr(guide, "support_bond", "") or "").strip()
        for b in (mb, sb):
            if b: g_bonds.add(b)
        final_st = getattr(guide, "final_stage", None)
        if final_st is not None and getattr(final_st, "active_bonds", None): g_bonds.update(str(k).strip() for k in final_st.active_bonds.keys() if str(k).strip())
        g_roles = {_norm_dot(r) for r in (getattr(guide, "roles", ()) or ()) if r}
        if final_st is not None: g_roles.update(_norm_dot(r) for r in final_st.all_role_names() if r)
        delta = 0.0
        for b in g_bonds:
            adj = self.bond_bonus.get(b, 0.0)
            if adj > 0: delta += min(0.08, adj * 0.008)
            elif adj < 0: delta += max(-0.08, adj * 0.008)
        role_hits = sum(1 for r in g_roles if self.role_bonus.get(r, 0.0) > 0.0)
        if role_hits > 0: delta += min(0.06, role_hits * 0.015)
        return max(-0.10, min(0.14, round(delta, 4)))

    def to_feature_vector(self) -> List[float]:
        """导出 8 维归一化 Boss 机制威胁特征（供 3.0 模型替代静态 ±16 偏置）。"""
        max_sev = max((_SEVERITY_RANK.get(p.severity, 0) for _, p in self.profiles), default=0)
        max_w = max((float(p.weight) for _, p in self.profiles), default=0.0)
        return [
            1.0 if self.profiles else 0.0,
            min(1.0, len(self.profiles) / 3.0),
            1.0 if self.need_healer else 0.0,
            1.0 if self.need_cleanse else 0.0,
            min(1.0, max_sev / 3.0),
            min(1.0, max(0.0, max_w)),
            min(1.0, len(self.counter_bonds) / 5.0),
            min(1.0, len(self.avoid_bonds) / 5.0),
        ]

    def to_summary_dict(self) -> Dict[str, Any]:
        return {"match_bosses": list(self.bosses), "active_count": len(self.profiles),
                "need_healer": self.need_healer, "need_cleanse": self.need_cleanse,
                "counter_bonds": list(self.counter_bonds), "avoid_bonds": list(self.avoid_bonds),
                "alerts": list(self.alerts)}

def _build_boss_counter_table(repo: Any) -> Dict[str, BossCounterProfile]:
    raw = repo.get_json("boss_counters.json", default={}, borrow=True); bosses_map = raw.get("bosses", {}) if isinstance(raw, Mapping) else {}; out: Dict[str, BossCounterProfile] = {}
    if not isinstance(bosses_map, Mapping): return out
    for bname, cfg in bosses_map.items():
        bn = str(bname or "").strip()
        if not isinstance(cfg, Mapping) or not bn: continue
        out[bn] = BossCounterProfile(
            boss_name=bn, group_name=str(cfg.get("group_name") or "").strip(),
            active=bool(cfg.get("active", False)),
            severity=str(cfg.get("severity") or "ignore").strip().lower(),
            weight=float(cfg.get("weight", 0.0) or 0.0),
            mechanic_tags=_str_tuple(cfg.get("mechanic_tags")),
            summary=str(cfg.get("summary") or "").strip(),
            counter_bonds=_str_tuple(cfg.get("counter_bonds")),
            counter_roles=_str_tuple(cfg.get("counter_roles"), True),
            avoid_bonds=_str_tuple(cfg.get("avoid_bonds")),
            avoid_roles=_str_tuple(cfg.get("avoid_roles"), True),
            need_healer=bool(cfg.get("need_healer", False)),
            need_cleanse=bool(cfg.get("need_cleanse", False)))
    return out

def load_boss_counter_table(data_path: Optional[str] = None) -> Mapping[str, BossCounterProfile]:
    table = get_data_repository(data_path).get_derived( _BOSS_COUNTER_DERIVED_KEY, ("boss_counters.json",), _build_boss_counter_table); return table if isinstance(table, Mapping) else {}

def resolve_boss_counter_profile(boss_name: Optional[str], table: Optional[Mapping[str, BossCounterProfile]] = None, *, data_path: Optional[str] = None) -> Optional[BossCounterProfile]:
    raw = str(boss_name or "").strip()
    if not raw: return None
    tbl = table if table is not None else load_boss_counter_table(data_path=data_path)
    if not tbl: return None
    if raw in tbl: return tbl[raw]
    nk = _norm_key(raw)
    if not nk: return None
    for prof in tbl.values():
        if _norm_key(prof.boss_name) == nk or (prof.group_name and _norm_key(prof.group_name) == nk): return prof
    for prof in tbl.values():
        pnorm = _norm_key(prof.boss_name)
        if len(nk) >= 3 and (nk in pnorm or pnorm in nk): return prof
    return None

def evaluate_match_boss_plan(match_bosses: Optional[Sequence[Optional[str]]] = None, *, current_plane: int = 1, data_path: Optional[str] = None) -> MatchBossCounterPlan:
    if match_bosses is None:
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            match_bosses = getattr(GLOBAL_MATCH_STATE, "match_bosses", (None, None, None))
            if current_plane <= 0: m = re.search(r"([1-3])\s*[-－—]\s*\d+", str(getattr(GLOBAL_MATCH_STATE, "stage", "") or "")); current_plane = int(m.group(1)) if m else 1
        except Exception: match_bosses = (None, None, None)

    padded_list = (list(match_bosses or ()) + [None, None, None])[:3]; padded: Tuple[Optional[str], Optional[str], Optional[str]] = tuple( str(v).strip() if v else None for v in padded_list)
    if not any(padded): return MatchBossCounterPlan(bosses=padded)

    tbl = load_boss_counter_table(data_path=data_path); cur_p = max(1, min(3, int(current_plane or 1))); matched_profiles: List[Tuple[int, BossCounterProfile]] = []; bond_bonus: Dict[str, float] = {}
    role_bonus: Dict[str, float] = {}; need_healer = need_cleanse = False; alerts: List[str] = []
    for idx, bname in enumerate(padded):
        plane = idx + 1
        if not bname or plane < cur_p: continue
        prof = resolve_boss_counter_profile(bname, table=tbl)
        if prof is None or not prof.active or prof.weight <= 0.0: continue
        matched_profiles.append((plane, prof)); horizon_mult = 1.0 if plane == cur_p else (0.90 if plane == 3 else 0.75); eff = prof.weight * horizon_mult * _SEV_MULT.get(prof.severity, 0.45)
        _bump(bond_bonus, prof.counter_bonds, 12.0 * eff, 14.0, True); _bump(bond_bonus, prof.avoid_bonds, 9.0 * eff, -10.0, False); _bump(role_bonus, prof.counter_roles, 14.0 * eff, 16.0, True)
        _bump(role_bonus, prof.avoid_roles, 10.0 * eff, -12.0, False); severity_rank = _SEVERITY_RANK.get(prof.severity, 1); need_healer = need_healer or (prof.need_healer and severity_rank >= 2)
        need_cleanse = need_cleanse or (prof.need_cleanse and severity_rank >= 2)
        if prof.severity in ("critical", "high"):
            tag_label = "强机制专怪" if prof.severity == "critical" else "高危首领"; rec_str = "/".join(prof.counter_bonds[:3]) or "对应机制"
            alerts.append(f"位面{plane} {tag_label}【{prof.boss_name}】→ 推荐 {rec_str}")

    counter_bonds = tuple(k for k, v in sorted(bond_bonus.items(), key=lambda kv: -kv[1]) if v > 0.0); avoid_bonds = tuple(k for k, v in sorted(bond_bonus.items(), key=lambda kv: kv[1]) if v < 0.0)
    return MatchBossCounterPlan(
        bosses=padded, profiles=tuple(matched_profiles),
        bond_bonus={k: round(v, 2) for k, v in bond_bonus.items()},
        role_bonus={k: round(v, 2) for k, v in role_bonus.items()},
        counter_bonds=counter_bonds, avoid_bonds=avoid_bonds,
        need_healer=need_healer, need_cleanse=need_cleanse, alerts=tuple(alerts))

__all__ = ["BossCounterProfile", "MatchBossCounterPlan", "load_boss_counter_table", "resolve_boss_counter_profile", "evaluate_match_boss_plan"]
