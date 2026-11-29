# -*- coding: utf-8 -*-
"""
core/decision/boss_counter.py - 位面首领机制克制查询与软加权评估器 (Layer III)

职责：
1. 通过 DataRepository SSOT 读取 `data/boss_counters.json`（覆盖全部 22 位 S2 首领，mtime 自动热重载）。
2. 根据 `GLOBAL_MATCH_STATE.match_bosses`（位面 1/2/3 首领）与当前阶段位面，计算克制羁绊、克制角色、
   被反制羁绊/角色的克制调权，以及面向三阶段攻略推荐的软契合度修正。
3. 当 `match_bosses` 未识别（全为 None/空）时严格返回零增量，确保 100% 向后兼容。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.season.repository import get_data_repository

_NORM_RE = re.compile(r"[\s·•・\.\-_:：,，!！\?？\[\]【】()（）「」『』]+")

_SEVERITY_RANK = {"critical": 3, "high": 2, "normal": 1}


def _norm_key(text: str) -> str:
    return _NORM_RE.sub("", str(text or "")).strip().lower()


def _norm_dot(text: str) -> str:
    return str(text or "").strip().replace("•", "·").replace("・", "·")


@dataclass(frozen=True)
class BossCounterProfile:
    boss_name: str
    group_name: str = ""
    active: bool = False
    severity: str = "ignore"  # "critical" | "high" | "normal" | "ignore"
    weight: float = 0.0
    mechanic_tags: Tuple[str, ...] = ()
    summary: str = ""
    counter_bonds: Tuple[str, ...] = ()
    counter_roles: Tuple[str, ...] = ()
    avoid_bonds: Tuple[str, ...] = ()
    avoid_roles: Tuple[str, ...] = ()
    need_healer: bool = False
    need_cleanse: bool = False


@dataclass
class MatchBossCounterPlan:
    """本局（1~3 位面）首领机制克制聚合方案。"""

    bosses: Tuple[Optional[str], Optional[str], Optional[str]] = (None, None, None)
    profiles: Tuple[Tuple[int, BossCounterProfile], ...] = ()
    bond_bonus: Dict[str, float] = field(default_factory=dict)
    role_bonus: Dict[str, float] = field(default_factory=dict)
    counter_bonds: Tuple[str, ...] = ()
    avoid_bonds: Tuple[str, ...] = ()
    need_healer: bool = False
    need_cleanse: bool = False
    alerts: Tuple[str, ...] = ()

    @property
    def has_active_bosses(self) -> bool:
        return bool(self.profiles)

    def get_bond_adjustment(self, bond_name: str) -> float:
        return float(self.bond_bonus.get(str(bond_name or "").strip(), 0.0))

    def get_role_adjustment(self, role_name: str) -> float:
        rn = _norm_dot(role_name)
        return float(self.role_bonus.get(rn, 0.0))

    def score_guide_delta(self, guide: Any) -> float:
        """为三阶段攻略推荐计算克制软偏移量 [-0.10, +0.14]，引导对局自然靠向克制体系。"""
        if not self.profiles or guide is None:
            return 0.0
        g_bonds: set[str] = set()
        mb = str(getattr(guide, "main_bond", "") or "").strip()
        sb = str(getattr(guide, "support_bond", "") or "").strip()
        if mb:
            g_bonds.add(mb)
        if sb:
            g_bonds.add(sb)
        final_st = getattr(guide, "final_stage", None)
        if final_st is not None and getattr(final_st, "active_bonds", None):
            g_bonds.update(str(k).strip() for k in final_st.active_bonds.keys() if str(k).strip())

        g_roles = {_norm_dot(r) for r in (getattr(guide, "roles", ()) or ()) if r}
        if final_st is not None:
            g_roles.update(_norm_dot(r) for r in final_st.all_role_names() if r)

        delta = 0.0
        for b in g_bonds:
            adj = self.bond_bonus.get(b, 0.0)
            if adj > 0:
                delta += min(0.08, adj * 0.008)
            elif adj < 0:
                delta += max(-0.08, adj * 0.008)

        role_hits = sum(1 for r in g_roles if self.role_bonus.get(r, 0.0) > 0.0)
        if role_hits > 0:
            delta += min(0.06, role_hits * 0.015)

        return max(-0.10, min(0.14, round(delta, 4)))

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "match_bosses": list(self.bosses),
            "active_count": len(self.profiles),
            "need_healer": self.need_healer,
            "need_cleanse": self.need_cleanse,
            "counter_bonds": list(self.counter_bonds),
            "avoid_bonds": list(self.avoid_bonds),
            "alerts": list(self.alerts),
        }


def load_boss_counter_table(data_path: Optional[str] = None) -> Dict[str, BossCounterProfile]:
    """从 DataRepository 读取 boss_counters.json，返回规范首领名 -> BossCounterProfile 映射。"""
    repo = get_data_repository(data_path)
    raw = repo.get_json("boss_counters.json", default={})
    bosses_map = raw.get("bosses", {}) if isinstance(raw, dict) else {}
    out: Dict[str, BossCounterProfile] = {}
    if not isinstance(bosses_map, dict):
        return out
    for bname, cfg in bosses_map.items():
        if not isinstance(cfg, dict):
            continue
        bn = str(bname or "").strip()
        if not bn:
            continue
        out[bn] = BossCounterProfile(
            boss_name=bn,
            group_name=str(cfg.get("group_name") or "").strip(),
            active=bool(cfg.get("active", False)),
            severity=str(cfg.get("severity") or "ignore").strip().lower(),
            weight=float(cfg.get("weight", 0.0) or 0.0),
            mechanic_tags=tuple(str(x).strip() for x in (cfg.get("mechanic_tags") or ()) if str(x).strip()),
            summary=str(cfg.get("summary") or "").strip(),
            counter_bonds=tuple(str(x).strip() for x in (cfg.get("counter_bonds") or ()) if str(x).strip()),
            counter_roles=tuple(_norm_dot(x) for x in (cfg.get("counter_roles") or ()) if str(x).strip()),
            avoid_bonds=tuple(str(x).strip() for x in (cfg.get("avoid_bonds") or ()) if str(x).strip()),
            avoid_roles=tuple(_norm_dot(x) for x in (cfg.get("avoid_roles") or ()) if str(x).strip()),
            need_healer=bool(cfg.get("need_healer", False)),
            need_cleanse=bool(cfg.get("need_cleanse", False)),
        )
    return out


def resolve_boss_counter_profile(
    boss_name: Optional[str],
    table: Optional[Dict[str, BossCounterProfile]] = None,
    *,
    data_path: Optional[str] = None,
) -> Optional[BossCounterProfile]:
    """按全名、归一化名、集团名或短后缀匹配首领机制克制档案。"""
    raw = str(boss_name or "").strip()
    if not raw:
        return None
    tbl = table if table is not None else load_boss_counter_table(data_path=data_path)
    if not tbl:
        return None
    if raw in tbl:
        return tbl[raw]
    nk = _norm_key(raw)
    if not nk:
        return None
    for prof in tbl.values():
        if _norm_key(prof.boss_name) == nk or (prof.group_name and _norm_key(prof.group_name) == nk):
            return prof
    for prof in tbl.values():
        pnorm = _norm_key(prof.boss_name)
        if len(nk) >= 3 and (nk in pnorm or pnorm in nk):
            return prof
    return None


def evaluate_match_boss_plan(
    match_bosses: Optional[Sequence[Optional[str]]] = None,
    *,
    current_plane: int = 1,
    data_path: Optional[str] = None,
) -> MatchBossCounterPlan:
    """
    聚合本局位面 1/2/3 首领的克制信号：
    - 尚未打过的当前位面首领权重 1.0，未来位面（尤其是位面 3 终极守关首领）权重 0.90，已过位面权重 0.0。
    - 角色分调整克制封顶在 [-12.0, +16.0]，羁绊分调整封顶在 [-10.0, +14.0]，避免压垮基础构筑。
    """
    if match_bosses is None:
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            match_bosses = getattr(GLOBAL_MATCH_STATE, "match_bosses", (None, None, None))
            if current_plane <= 0:
                stage = str(getattr(GLOBAL_MATCH_STATE, "stage", "") or "")
                m = re.search(r"([1-3])\s*[-－—]\s*\d+", stage)
                current_plane = int(m.group(1)) if m else 1
        except Exception:
            match_bosses = (None, None, None)

    padded_list = (list(match_bosses or ()) + [None, None, None])[:3]
    padded: Tuple[Optional[str], Optional[str], Optional[str]] = (
        str(padded_list[0]).strip() if padded_list[0] else None,
        str(padded_list[1]).strip() if padded_list[1] else None,
        str(padded_list[2]).strip() if padded_list[2] else None,
    )
    if not any(padded):
        return MatchBossCounterPlan(bosses=padded)

    tbl = load_boss_counter_table(data_path=data_path)
    cur_p = max(1, min(3, int(current_plane or 1)))
    matched_profiles: List[Tuple[int, BossCounterProfile]] = []
    bond_bonus: Dict[str, float] = {}
    role_bonus: Dict[str, float] = {}
    need_healer = False
    need_cleanse = False
    alerts: List[str] = []

    for idx, bname in enumerate(padded):
        plane = idx + 1
        if not bname or plane < cur_p:
            continue
        prof = resolve_boss_counter_profile(bname, table=tbl)
        if prof is None or not prof.active or prof.weight <= 0.0:
            continue
        matched_profiles.append((plane, prof))

        # 当前位面=1.0；位面3最终Boss即便在位面1也需提前防备(0.90)；位面2=0.75
        if plane == cur_p:
            horizon_mult = 1.0
        elif plane == 3:
            horizon_mult = 0.90
        else:
            horizon_mult = 0.75

        sev_mult = {"critical": 1.0, "high": 0.72, "normal": 0.42}.get(prof.severity, 0.45)
        eff = prof.weight * horizon_mult * sev_mult

        for b in prof.counter_bonds:
            bond_bonus[b] = min(14.0, bond_bonus.get(b, 0.0) + 12.0 * eff)
        for b in prof.avoid_bonds:
            bond_bonus[b] = max(-10.0, bond_bonus.get(b, 0.0) - 9.0 * eff)

        for r in prof.counter_roles:
            role_bonus[r] = min(16.0, role_bonus.get(r, 0.0) + 14.0 * eff)
        for r in prof.avoid_roles:
            role_bonus[r] = max(-12.0, role_bonus.get(r, 0.0) - 10.0 * eff)

        if prof.need_healer and _SEVERITY_RANK.get(prof.severity, 1) >= 2:
            need_healer = True
        if prof.need_cleanse and _SEVERITY_RANK.get(prof.severity, 1) >= 2:
            need_cleanse = True
        if prof.severity in ("critical", "high"):
            tag_label = "强机制专怪" if prof.severity == "critical" else "高危首领"
            rec_str = "/".join(prof.counter_bonds[:3]) or "对应机制"
            alerts.append(f"位面{plane} {tag_label}【{prof.boss_name}】→ 推荐 {rec_str}")

    counter_bonds = tuple(
        k for k, v in sorted(bond_bonus.items(), key=lambda kv: -kv[1]) if v > 0.0
    )
    avoid_bonds = tuple(
        k for k, v in sorted(bond_bonus.items(), key=lambda kv: kv[1]) if v < 0.0
    )
    return MatchBossCounterPlan(
        bosses=padded,
        profiles=tuple(matched_profiles),
        bond_bonus={k: round(v, 2) for k, v in bond_bonus.items()},
        role_bonus={k: round(v, 2) for k, v in role_bonus.items()},
        counter_bonds=counter_bonds,
        avoid_bonds=avoid_bonds,
        need_healer=need_healer,
        need_cleanse=need_cleanse,
        alerts=tuple(alerts),
    )


__all__ = [
    "BossCounterProfile",
    "MatchBossCounterPlan",
    "load_boss_counter_table",
    "resolve_boss_counter_profile",
    "evaluate_match_boss_plan",
]
