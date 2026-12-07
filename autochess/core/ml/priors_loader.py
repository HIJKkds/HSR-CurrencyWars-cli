# -*- coding: utf-8 -*-
"""core/ml/priors_loader.py - v2.0 蒸馏先验三表 (SSOT) 统一加载与 O(1) 查询器。"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

_AFFIX_PREFIXES: Tuple[str, ...] = ("侵蚀·", "侵蚀•", "狂化·", "狂化•")
_EMBLEM_SUFFIX_RE = re.compile(r"(?:星徽|徽章|转职)$")

_AFFIX_TO_ROLE_TAG_BRIDGE: Dict[str, FrozenSet[str]] = {
    "early_tempo": frozenset({"early_tempo_carry", "early_bond_enabler", "insta_kill_mob"}),
    "late_scaling": frozenset({"perma_scaling", "burst_scaling", "scaling_cost", "speed_scaling", "dmg_amp_stack"}),
    "healer": frozenset({"heal", "emergency_heal", "minor_heal", "self_heal", "revive", "global_passive_revive"}),
    "shield": frozenset({"shield", "dmg_reduction", "def_buff", "fatal_prevent", "immortal", "max_hp_buff"}),
    "cleanse_cc_immune": frozenset({"cleanse", "anti_cc"}),
    "hp_drain_self_damage": frozenset({"hp_drain", "hp_drain_synergy", "unit_sacrifice"}),
    "counter_hit_taken": frozenset({"counter", "taunt", "dmg_reduction"}),
    "dot": frozenset({"dot", "detonate"}),
    "fua_high_freq": frozenset({"followup", "high_freq", "additional_dmg"}),
    "combo_action_advance": frozenset({"action_advance", "combo_extra_turn", "summon_aa", "speed_buff", "speed_amp", "infinite_loop"}),
    "summon_memosprite": frozenset({"summon", "summon_aa", "twin_unit"}),
    "elation_punchline": frozenset({"elation_aha", "punchline_gen", "lucky_strike", "lucky_strike_dmg"}),
    "energy_ult_loop": frozenset({"energy_bar", "energy_battery", "ult_loop", "sp_gen"}),
    "break": frozenset({"break", "break_effect_team", "multi_toughness_enabler", "toughness_ignore"}),
    "aoe_multi_target": frozenset({"aoe"}),
    "single_nuke": frozenset({"single_target", "max_hp_pct_nuke", "true_dmg"}),
    "multi_dps": frozenset({"additional_dmg", "bond_flex", "onfield_strength_double", "onfield_strength_transfer", "skill_copy"}),
    "high_star_reroll": frozenset({"early_tempo_carry", "perma_scaling", "onfield_strength_double"}),
    "fast_level_econ": frozenset({"econ_gen", "econ_pivot", "econ_xp_hp", "infinite_econ", "shop_mod", "progress_steal"}),
    "equipment_spread": frozenset({"equip_copy", "equip_scaling_buff", "two_equip_slots"}),
    "av_extend_control": frozenset({"av_freeze", "slow_delay"}),
    "bond_damage": frozenset({"dot", "elation_aha", "summon", "chrysos_buff"}),
}


def _expand_role_to_affix_tags(role_tags: Set[str]) -> Set[str]:
    expanded = set(role_tags)
    for af_tag, fine_tags in _AFFIX_TO_ROLE_TAG_BRIDGE.items():
        if role_tags & fine_tags:
            expanded.add(af_tag)
    return expanded


def norm_dot(text: Any) -> str:
    return str(text or "").strip().replace("•", "·").replace("・", "·")


def canonical_affix_key(raw: Any) -> str:
    s = norm_dot(raw)
    if not s:
        return ""
    for pref in _AFFIX_PREFIXES:
        npref = norm_dot(pref)
        if s.startswith(npref):
            return s[len(npref):].strip()
    return s


class DistilledPriorsStore:
    """加载 `autochess/data/ml/priors/` 下三张 SSOT 先验表并提供 O(1) 特征信号查询。"""

    def __init__(self, priors_dir: Path) -> None:
        self.priors_dir = Path(priors_dir)
        self.affixes: Dict[str, Dict[str, Any]] = {}
        self.bosses: Dict[str, Dict[str, Any]] = {}
        self.items: Dict[str, Dict[str, Any]] = {}
        self.roles: Dict[str, Dict[str, Any]] = {}
        self.special_bond_params: Dict[str, Any] = {}
        self.trap_roles: Set[str] = set()
        self.s_tier_roles: Set[str] = set()
        self.bonds_viability: Dict[str, Dict[str, Any]] = {}
        self.role_equip_priority: Dict[str, Dict[str, Any]] = {}
        self.banned_auto_roles: Set[str] = set()
        self._load_all()

    def _read_json(self, filename: str) -> Dict[str, Any]:
        p = self.priors_dir / filename
        if not p.is_file():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _load_all(self) -> None:
        aff_doc = self._read_json("affix_priors.json")
        for k, v in (aff_doc.get("affixes") or {}).items():
            if not isinstance(v, Mapping):
                continue
            entry = dict(v)
            nk = norm_dot(entry.get("affix_name") or k)
            ck = canonical_affix_key(nk)
            if nk:
                self.affixes[nk] = entry
            if ck and ck not in self.affixes:
                self.affixes[ck] = entry
        for k, v in (aff_doc.get("bosses") or {}).items():
            if not isinstance(v, Mapping):
                continue
            entry = dict(v)
            nk = norm_dot(entry.get("boss_name") or k)
            if nk:
                self.bosses[nk] = entry

        eq_doc = self._read_json("equipment_tier_priors.json")
        for rk, rv in (eq_doc.get("role_equipment_priority") or {}).items():
            rnk = norm_dot(rk)
            if rnk and isinstance(rv, Mapping):
                self.role_equip_priority[rnk] = dict(rv)
        raw_items = eq_doc.get("items") or []
        if isinstance(raw_items, list):
            for it in raw_items:
                if not isinstance(it, Mapping):
                    continue
                nk = norm_dot(it.get("item_name"))
                if nk:
                    self.items[nk] = dict(it)

        role_doc = self._read_json("role_mechanic_tags.json")
        if isinstance(role_doc.get("special_bond_params"), Mapping):
            self.special_bond_params = dict(role_doc["special_bond_params"])
        for r in (role_doc.get("roles") or []):
            if not isinstance(r, Mapping):
                continue
            nk = norm_dot(r.get("role_name"))
            if not nk:
                continue
            entry = dict(r)
            self.roles[nk] = entry
            tier = str(entry.get("community_tier") or "").strip().upper()
            if tier == "TRAP":
                self.trap_roles.add(nk)
            elif tier == "S":
                self.s_tier_roles.add(nk)
            if entry.get("banned_auto_play"):
                self.banned_auto_roles.add(nk)
        bv_doc = self._read_json("bond_viability_priors.json")
        for bk, bv in (bv_doc.get("bonds") or {}).items():
            if isinstance(bv, Mapping):
                self.bonds_viability[str(bk).strip()] = dict(bv)

    def get_role(self, role_name: Any) -> Dict[str, Any]:
        return self.roles.get(norm_dot(role_name)) or {}

    def get_item(self, item_name: Any) -> Dict[str, Any]:
        return self.items.get(norm_dot(item_name)) or {}

    def get_affix(self, affix_name: Any) -> Dict[str, Any]:
        nk = norm_dot(affix_name)
        return self.affixes.get(nk) or self.affixes.get(canonical_affix_key(nk)) or {}

    def get_boss(self, boss_name: Any) -> Dict[str, Any]:
        nk = norm_dot(boss_name)
        if nk in self.bosses:
            return self.bosses[nk]
        for bk, bv in self.bosses.items():
            if nk and (nk in bk or bk in nk):
                return bv
        return {}

    def extract_emblem_bonds(self, items: Sequence[Any], known_bonds: Optional[Set[str]] = None) -> Set[str]:
        """从持有的装备/道具名中识别转职星徽对应的羁绊名。"""
        out: Set[str] = set()
        for raw in items or ():
            nk = norm_dot(raw)
            if not nk:
                continue
            info = self.items.get(nk)
            is_emblem = (info is not None and str(info.get("category") or "") == "emblem") or bool(
                _EMBLEM_SUFFIX_RE.search(nk)
            )
            if not is_emblem:
                continue
            base = _EMBLEM_SUFFIX_RE.sub("", nk).strip("·•・ ")
            if not base:
                continue
            if known_bonds:
                if base in known_bonds:
                    out.add(base)
                else:
                    for kb in known_bonds:
                        if base in kb or kb in base:
                            out.add(kb)
                            break
            else:
                out.add(base)
        return out

    def compute_equip_signals(
        self,
        role_name: str,
        bag_items: Sequence[Any],
        board_items: Sequence[Any],
        stage_plane: int,
    ) -> Tuple[float, float, float, float, float]:
        """返回 (scaling_equip_fit, rare_mult_equip_fit, normal_equip_fit, has_wrench, has_reforge)。"""
        rinfo = self.get_role(role_name)
        scale_aff = float(rinfo.get("scaling_equip_affinity", 0.45) or 0.45)
        rare_aff = float(rinfo.get("rare_mult_affinity", 0.50) or 0.50)
        early_p = float(rinfo.get("early_tempo_power", 0.50) or 0.50)
        late_p = float(rinfo.get("late_ceiling_power", 0.50) or 0.50)
        plane_idx = max(0, min(2, int(stage_plane or 1) - 1))

        scale_acc = rare_acc = norm_acc = 0.0
        has_wrench = has_reforge = 0.0

        def _acc(raw_list: Sequence[Any], source_w: float) -> None:
            nonlocal scale_acc, rare_acc, norm_acc, has_wrench, has_reforge
            for raw in raw_list or ():
                info = self.get_item(raw)
                if not info:
                    continue
                cat = str(info.get("category") or "")
                crole = str(info.get("consumable_role") or "")
                if crole == "wrench":
                    has_wrench = 1.0
                elif crole == "reforge":
                    has_reforge = 1.0
                if cat != "normal":
                    continue
                ntier = str(info.get("normal_tier") or "")
                pwr = float(info.get("power_score", 0.5) or 0.5)
                if ntier == "scaling_growth":
                    decay = info.get("plane_decay")
                    p_mult = float(decay[plane_idx]) if isinstance(decay, list) and len(decay) == 3 else (1.0, 0.78, 0.42)[plane_idx]
                    early_b = float(info.get("early_scaling_bonus", 0.15) or 0.15) if plane_idx <= 1 else 0.0
                    scale_acc += source_w * (pwr + early_b) * p_mult * scale_aff
                elif ntier == "rare_multiplier":
                    rare_acc += source_w * pwr * rare_aff
                elif ntier in ("flat_stat", "utility"):
                    role_pwr = early_p if plane_idx == 0 else late_p
                    norm_acc += source_w * pwr * (0.45 + 0.55 * role_pwr)

        _acc(bag_items, 1.0)
        _acc(board_items, 0.45)
        return (
            float(np.clip(scale_acc / 1.8, 0.0, 1.0)),
            float(np.clip(rare_acc / 1.6, 0.0, 1.0)),
            float(np.clip(norm_acc / 2.2, 0.0, 1.0)),
            has_wrench,
            has_reforge,
        )

    def compute_affix_signals(
        self,
        role_name: str,
        role_bonds: Sequence[str],
        role_pos: str,
        affixes: Sequence[Any],
        stage_plane: int,
    ) -> Tuple[float, float]:
        """返回 (affix_mechanic_synergy [-1, 1], affix_plane_pressure [0, 1])。"""
        if not affixes:
            return 0.0, 0.0
        rinfo = self.get_role(role_name)
        r_tags = _expand_role_to_affix_tags(set(str(t).strip() for t in (rinfo.get("mechanic_tags") or ()) if str(t).strip()))
        r_std = norm_dot(role_name)
        bond_set = set(str(b).strip() for b in (role_bonds or ()) if str(b).strip())
        plane_idx = max(0, min(2, int(stage_plane or 1) - 1))

        syn_sum = 0.0
        max_press = 0.0
        for raw_af in affixes:
            af = self.get_affix(raw_af)
            if not af:
                continue
            conf = float(af.get("confidence", 0.7) or 0.7)
            pp = af.get("plane_pressure")
            if isinstance(pp, list) and len(pp) == 3:
                max_press = max(max_press, float(pp[plane_idx]) * (0.5 + 0.5 * conf))
            af_syn = 0.0
            md = af.get("mechanic_deltas") or {}
            if isinstance(md, Mapping) and r_tags:
                matched = [float(md[t]) for t in r_tags if t in md]
                if matched:
                    af_syn += float(np.clip(sum(matched) / max(1.0, len(matched) ** 0.5), -1.0, 1.0)) * 0.65
            ro = af.get("role_overrides") or {}
            if isinstance(ro, Mapping) and r_std in ro:
                af_syn += float(ro[r_std]) * 0.70
            avoid_b = set(str(b).strip() for b in (af.get("avoid_bonds") or ()))
            favor_b = set(str(b).strip() for b in (af.get("favored_bonds") or ()))
            if bond_set & avoid_b:
                af_syn -= 0.55
            if bond_set & favor_b:
                af_syn += 0.35
            avoid_row = str(af.get("avoid_row") or "").strip()
            if avoid_row and role_pos and role_pos == avoid_row:
                af_syn -= 0.40
            syn_sum += af_syn * (0.4 + 0.6 * conf)
        return float(np.clip(syn_sum / max(1.0, len(affixes) ** 0.5), -1.0, 1.0)), float(np.clip(max_press, 0.0, 1.0))

    def compute_boss_counter_fit(
        self,
        role_name: str,
        role_bonds: Sequence[str],
        role_types: Set[str],
        bosses: Sequence[Any],
    ) -> float:
        """返回候选角色对本局 Boss 列表的克制匹配度 [-1, 1]。"""
        if not bosses:
            return 0.0
        rinfo = self.get_role(role_name)
        r_tags = _expand_role_to_affix_tags(set(str(t).strip() for t in (rinfo.get("mechanic_tags") or ()) if str(t).strip()))
        r_std = norm_dot(role_name)
        bond_set = set(str(b).strip() for b in (role_bonds or ()) if str(b).strip())
        is_sustain = ("生存" in role_types) or bool(bond_set & {"治疗", "守护"})
        acc = 0.0
        for raw_b in bosses:
            b = self.get_boss(raw_b)
            if not b:
                continue
            conf = float(b.get("confidence", 0.7) or 0.7)
            delta = 0.0
            if r_std in {norm_dot(x) for x in (b.get("counter_roles") or ())}:
                delta += 0.65
            fav_m = set(str(x).strip() for x in (b.get("favored_mechanics") or ()))
            if r_tags & fav_m:
                delta += 0.35
            if bool(b.get("need_healer")) and ("healer" in r_tags or "治疗" in bond_set or is_sustain):
                delta += 0.35
            if bool(b.get("need_cleanse")) and ("cleanse_cc_immune" in r_tags or "cleanse" in r_tags or "治疗" in bond_set):
                delta += 0.30
            if bond_set & set(str(x).strip() for x in (b.get("avoid_bonds") or ())):
                delta -= 0.55
            acc += delta * (0.4 + 0.6 * conf)
        return float(np.clip(acc / max(1.0, len(bosses) ** 0.5), -1.0, 1.0))



    def is_banned_auto_role(self, role_name: Any) -> bool:
        nk = norm_dot(role_name)
        return nk in self.banned_auto_roles or nk == "白厄"

    def get_role_equip_priority(self, role_name: Any) -> Dict[str, Any]:
        return self.role_equip_priority.get(norm_dot(role_name)) or {}

    def compute_bond_viability_score(
        self, bonds: Sequence[str], *, role_name: Any = None, account_profile: Any = None
    ) -> float:
        """计算候选角色所处羁绊的可行性分 [-1.0, 1.0]，严格区分羁绊陷阱与羁绊内强单卡。"""
        if not bonds:
            return 0.0
        rk = norm_dot(role_name) if role_name else ""
        scores: List[float] = []
        for b in bonds:
            bs = str(b or "").strip()
            ent = self.bonds_viability.get(bs)
            if not ent:
                scores.append(0.5)
                continue
            unlock_role = str(ent.get("unlock_by_account_role") or "").strip()
            if unlock_role and account_profile is not None and hasattr(account_profile, "is_bond_unlocked_by_account"):
                if account_profile.is_bond_unlocked_by_account(bs):
                    scores.append(0.85)
                    continue
            exempt = {norm_dot(x) for x in (ent.get("exempt_strong_units") or ())}
            base_v = float(ent.get("viability_score", 0.5) or 0.5)
            if rk and rk in exempt:
                # 强力单卡不连坐：给中性偏正分，避免因羁绊低分错杀强单卡
                scores.append(max(0.65, base_v))
            else:
                scores.append(base_v)
        # 取最佳羁绊与平均值的加权，映射至 [-1, 1]
        val = 0.65 * max(scores) + 0.35 * (sum(scores) / len(scores))
        return float(max(-1.0, min(1.0, (val - 0.55) * 2.0)))

    def compute_v22_role_features(
        self,
        role_name: Any,
        cand_bonds: Sequence[str],
        *,
        board_roles: Sequence[str],
        bag_items: Sequence[str],
        board_items: Sequence[str],
        stage_plane: int,
        hp: int,
        primary_carry: str = "",
        account_profile: Any = None,
    ) -> Tuple[float, float, float, float, float, float, float]:
        """返回 7 维 v2.2 语义特征：(account_power_signal, bond_viability_score, is_banned_auto_role,
        sustain_need_match, aa_synergy_match, equip_priority_match, plane2_hp_pivot_urgency)。"""
        rk = norm_dot(role_name)
        rinfo = self.get_role(rk)
        # 1. account_power_signal
        acct_sig = 0.0
        if account_profile is not None and hasattr(account_profile, "compute_model_account_signal"):
            is_prim = bool(primary_carry and norm_dot(primary_carry) == rk)
            acct_sig = float(account_profile.compute_model_account_signal(rk, is_primary_carry=is_prim))
        # 2. bond_viability_score
        bv_score = self.compute_bond_viability_score(cand_bonds, role_name=rk, account_profile=account_profile)
        # 3. is_banned_auto_role
        banned_flag = 1.0 if self.is_banned_auto_role(rk) else 0.0
        # 4. sustain_need_match
        board_norms = [norm_dot(x) for x in (board_roles or ()) if x]
        has_t0_sustain = any(self.get_role(x).get("solo_sustain_grade") == "S_solo" for x in board_norms)
        has_fragile_carry = any(self.get_role(x).get("sustain_dependency") in ("T0_critical", "T1_bound_hyacine") for x in board_norms)
        cand_sus_grade = str(rinfo.get("solo_sustain_grade") or "none")
        cand_sus_dep = str(rinfo.get("sustain_dependency") or "none")
        if cand_sus_grade == "S_solo":
            sustain_match = 1.0 if (has_fragile_carry and not has_t0_sustain) else (0.65 if not has_t0_sustain else 0.15)
        elif cand_sus_dep in ("T0_critical", "T1_bound_hyacine"):
            sustain_match = 0.35 if has_t0_sustain else (-0.35 if stage_plane >= 2 else 0.0)
        elif cand_sus_grade == "C_weak" and has_fragile_carry and not has_t0_sustain:
            sustain_match = -0.30
        else:
            sustain_match = 0.0
        # 5. aa_synergy_match
        sub_tpl = str(rinfo.get("support_sub_template") or "")
        prim_k = norm_dot(primary_carry) if primary_carry else ""
        if not prim_k:
            for br in board_norms:
                if self.get_role(br).get("aa_compatibility") in ("high", "medium", "low"):
                    prim_k = br
                    break
        prim_aa = str(self.get_role(prim_k).get("aa_compatibility") or "none") if prim_k else "none"
        cand_aa = str(rinfo.get("aa_compatibility") or "none")
        if sub_tpl == "action_advance":
            aa_match = 0.90 if prim_aa == "high" else (0.20 if prim_aa == "medium" else (-0.35 if prim_aa == "low" else 0.15))
        elif cand_aa in ("high", "low"):
            has_aa_sup = any(self.get_role(x).get("support_sub_template") == "action_advance" for x in board_norms)
            if cand_aa == "high":
                aa_match = 0.75 if has_aa_sup else 0.10
            else:
                aa_match = -0.15 if has_aa_sup else 0.25
        else:
            aa_match = 0.0
        # 6. equip_priority_match
        eq_prio = self.get_role_equip_priority(rk)
        prio_list = [norm_dot(x) for x in (eq_prio.get("priority") or ())]
        avoid_set = {norm_dot(x) for x in (eq_prio.get("avoid") or ())}
        all_items = [norm_dot(x).replace("·特权", "") for x in list(bag_items or ()) + list(board_items or ()) if x]
        eq_match = 0.0
        if prio_list and all_items:
            best = 0.0
            for it in all_items:
                if it in prio_list:
                    idx = prio_list.index(it)
                    score = 1.0 if idx == 0 else (0.70 if idx == 1 else 0.45)
                    if score > best:
                        best = score
                elif it in avoid_set and best == 0.0:
                    best = -0.25
            eq_match = best
        # 7. plane2_hp_pivot_urgency
        lifecycle = str(rinfo.get("carry_lifecycle") or "standard")
        pivot_urg = 0.0
        if stage_plane == 2 and hp < 60:
            pressure = min(1.0, (60 - hp) / 35.0)
            if lifecycle in ("early_pivot", "early_pivot_unless_high_eidolon"):
                is_unlocked_fn = getattr(account_profile, "is_bond_unlocked_by_account", None) if account_profile is not None else None
                if not (rk == "流萤" and callable(is_unlocked_fn) and is_unlocked_fn("击破")):
                    pivot_urg = -0.85 * pressure
            elif rk in ("风堇", "昔涟", "千冶·刃", "刃", "雪衣", "丹恒·腾荒"):
                pivot_urg = 0.85 * pressure
            elif lifecycle == "lock_to_end":
                pivot_urg = 0.30 * pressure
        return (acct_sig, bv_score, banned_flag, sustain_match, aa_match, eq_match, pivot_urg)

@lru_cache(maxsize=4)
def get_priors_store(priors_dir: Optional[str] = None) -> DistilledPriorsStore:
    if priors_dir:
        return DistilledPriorsStore(Path(priors_dir))
    default_dir = Path(__file__).resolve().parents[2] / "data" / "ml" / "priors"
    return DistilledPriorsStore(default_dir)


__all__ = ["DistilledPriorsStore", "get_priors_store", "norm_dot", "canonical_affix_key"]
