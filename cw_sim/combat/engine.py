# -*- coding: utf-8 -*-
"""cw_sim/combat/engine.py - Data-driven AV timeline combat engine for Currency Wars S2.

100% grounded in real HSR skill numbers (Nanoka) + real Currency Wars S2 skill/star overrides (BWIKI)
+ real 29-bond mechanics + real items/emblems/codex hooks + faction-bound enemy waves
+ 6-archetype Boss state machines + active A8-20 affix combat hooks + real S2 AV & RES rules.
ZERO subjective tier/trap/guide scoring rules.
"""
from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .bond_registry import build_bond_combat_effects
from .equip_registry import aggregate_unit_equips
from .schemas import (
    BondCombatEffects,
    CharacterKit,
    CombatEnemy,
    CombatUnit,
    EquipModifiers,
    FieldActor,
    ParsedSkill,
    RowKitOverride,
)
from .skill_parser import load_all_character_kits

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SSOT_DIR = _REPO_ROOT / "autochess" / "data" / "ssot"
_CW_DATA_DIR = _REPO_ROOT / "cw_sim" / "data"

_TRIAL_ATK_MULT = 2.35
_TRIAL_HP_MULT = 3.10
_TRIAL_DEF_MULT = 1.85
_TRIAL_SPD_OFFSET_STD = 33.0
_TRIAL_SPD_OFFSET_SLOW = 6.0

_MONSTER_POOL_CACHE: Optional[Dict[str, Any]] = None

# 6-archetype Boss state machine mapping for all 22 Currency Wars S2 bosses
_BOSS_ARCHETYPE_KEYWORDS: List[Tuple[str, Tuple[str, ...]]] = [
    ("亚婆离", ("damage_reduction_layers:elation", "minion_link_dr")),
    ("帕姆王", ("damage_reduction_layers:elation",)),
    ("无量塔绘世", ("minion_link_dr", "ignore_shield_and_burn")),
    ("裁定忘却之形", ("minion_link_dr", "control_and_sp_drain")),
    ("火花大会", ("minion_link_dr", "damage_reduction_layers:elation")),
    ("邪愿莲华主", ("control_and_sp_drain", "minion_link_dr")),
    ("玻吕刻斯", ("ignore_shield_and_burn", "damage_reduction_layers:ally_hp_loss")),
    ("死龙", ("ignore_shield_and_burn", "damage_reduction_layers:ally_hp_loss")),
    ("赞达尔", ("minion_link_dr", "control_and_sp_drain")),
    ("诡弈砂金", ("control_and_sp_drain",)),
    ("萨姆", ("ignore_shield_and_burn", "weakness_lock_phase")),
    ("盗火行者", ("minion_link_dr",)),
    ("纷争的化身", ("damage_reduction_layers:hits",)),
    ("蛮神", ("damage_reduction_layers:hits",)),
    ("深魇蝗灾", ("minion_link_dr", "ignore_shield_and_burn")),
    ("永在的剧目", ("shared_hp_pool", "control_and_sp_drain")),
    ("蕉研组", ("shared_hp_pool",)),
    ("卡芙卡", ("control_and_sp_drain",)),
    ("可可利亚", ("minion_link_dr", "control_and_sp_drain")),
    ("史瓦罗", ("control_and_sp_drain", "minion_link_dr")),
    ("彦卿", ("weakness_lock_phase", "minion_link_dr")),
    ("丰饶玄鹿", ("minion_link_dr",)),
    ("银枝", ("minion_link_dr",)),
    ("杰帕德", ("minion_link_dr",)),
]


def _boss_archetypes_for(name: str) -> Tuple[str, ...]:
    s = str(name or "")
    for kw, archs in _BOSS_ARCHETYPE_KEYWORDS:
        if kw in s:
            return archs
    return ()


def initial_enemy_difficulty_for_rank(rank: Any) -> int:
    s = str(rank or "A8_20").strip().upper()
    if s.isdigit():
        return max(1, int(s))
    if s.startswith("A8_") and s[3:].isdigit():
        wc = max(1, min(50, int(s[3:])))
        # Anchor A8_20=89; scale smoothly across WC 1..50
        return max(60, int(round(89 + (wc - 20) * (1.15 if wc > 20 else 0.9))))
    mapping = {
        "STANDARD": 25, "A1": 10, "A2": 20, "A3": 30, "A4": 42, "A5": 54, "A6": 66, "A7": 78,
        "A8": 89,
    }
    return mapping.get(s, 89)


def get_enemy_difficulty_scale(enemy_difficulty: int, plane: int) -> Tuple[float, float, float]:
    """Return (hp_mult, atk_mult, spd_mult) anchored to in-game D=89 screenshot."""
    d = max(1.0, float(enemy_difficulty))
    pl = max(1, min(3, int(plane)))
    atk_pct = (d + 9.0 * (pl - 1)) / 100.0
    spd_pct = (0.80 * d + 17.8 * (pl - 1)) / 100.0
    plane_ratio = (1.0, 3.80, 8.80)[pl - 1]
    hp_mult = (1.0 + 31.81 * ((d / 89.0) ** 2.35)) * plane_ratio
    return (hp_mult, 1.0 + atk_pct, 1.0 + spd_pct)


def _load_monster_pools() -> Dict[str, Any]:
    global _MONSTER_POOL_CACHE
    if _MONSTER_POOL_CACHE is not None:
        return _MONSTER_POOL_CACHE
    path = _SSOT_DIR / "nanoka_hsr_base_stats.json"
    monsters = json.loads(path.read_text(encoding="utf-8")).get("monsters", {}) if path.exists() else {}
    by_name: Dict[str, Dict[str, Any]] = {}
    minions: List[Dict[str, Any]] = []
    elites: List[Dict[str, Any]] = []
    bosses: List[Dict[str, Any]] = []
    for name, m in monsters.items():
        rank = str(m.get("rank") or "")
        weaknesses = tuple(str(w) for w in (m.get("weaknesses") or ()) if w)
        entry = {
            "name": name,
            "hp_ratio": (
                max(46.0, min(68.0, float(m.get("hp_base") or 2400.0) / 50.0)) if rank in ("BigBoss", "LittleBoss")
                else (max(8.0, min(15.0, float(m.get("hp_base") or 1000.0) / 95.0)) if rank == "Elite"
                else max(0.80, min(1.4, float(m.get("hp_base") or 240.0) / 240.0)))
            ),
            "atk_ratio": float(m.get("atk_ratio") or 1.0),
            "def_ratio": float(m.get("def_ratio") or 1.0),
            "spd": float(m.get("spd_base") or 100.0),
            "toughness": float(m.get("toughness") or 60.0),
            "weaknesses": weaknesses or ("Physical", "Fire", "Ice"),
        }
        by_name[name] = entry
        if rank in ("BigBoss", "LittleBoss"):
            bosses.append(entry)
        elif rank == "Elite":
            elites.append(entry)
        else:
            minions.append(entry)
    if not minions:
        minions = [{"name": "自动机兵", "hp_ratio": 1.0, "atk_ratio": 1.0, "def_ratio": 1.0, "spd": 100.0, "toughness": 60.0, "weaknesses": ("Physical", "Thunder")}]
    if not elites:
        elites = [{"name": "精英敌人", "hp_ratio": 2.4, "atk_ratio": 1.25, "def_ratio": 1.0, "spd": 112.0, "toughness": 300.0, "weaknesses": ("Fire", "Ice", "Quantum")}]
    if not bosses:
        bosses = [{"name": "位面首领", "hp_ratio": 6.5, "atk_ratio": 1.50, "def_ratio": 1.1, "spd": 120.0, "toughness": 480.0, "weaknesses": ("Fire", "Thunder", "Imaginary")}]

    # Load faction-bound enemy pools from combat_benchmark.json
    cb_path = _CW_DATA_DIR / "combat_benchmark.json"
    raw_factions = json.loads(cb_path.read_text(encoding="utf-8")).get("rival_factions", []) if cb_path.exists() else []
    factions: List[Dict[str, Any]] = []
    for fac in raw_factions:
        if not isinstance(fac, dict):
            continue
        b_name = str(fac.get("boss") or "")
        b_tpl = by_name.get(b_name)
        if b_tpl is None:
            for k, v in by_name.items():
                if b_name and (b_name in k or k in b_name):
                    b_tpl = v
                    break
        if b_tpl is None:
            b_tpl = {"name": b_name or "位面首领", "hp_ratio": 5.5, "atk_ratio": 1.45, "def_ratio": 1.1, "spd": 120.0, "toughness": 600.0, "weaknesses": ("Fire", "Thunder", "Imaginary")}
        e_tpls = [by_name[n] for n in (fac.get("elite") or ()) if n in by_name] or elites
        n_tpls = [by_name[n] for n in (fac.get("normal") or ()) if n in by_name] or minions
        factions.append({
            "corp": str(fac.get("corp") or ""),
            "boss": b_tpl,
            "elites": e_tpls,
            "minions": n_tpls,
        })

    # Load stage -> boss names from bosses.json
    bosses_path = _CW_DATA_DIR / "bosses.json"
    stage_boss_names: Dict[int, List[str]] = {1: [], 2: [], 3: []}
    if bosses_path.exists():
        bdoc = json.loads(bosses_path.read_text(encoding="utf-8"))
        by_stage = bdoc.get("by_stage") or {}
        for st_key, pl in (("1-9", 1), ("2-7", 2), ("3-7", 3)):
            items = by_stage.get(st_key)
            if isinstance(items, list):
                stage_boss_names[pl] = [str(x.get("boss_name") or x.get("name") or x) if isinstance(x, dict) else str(x) for x in items]
            elif isinstance(items, dict):
                stage_boss_names[pl] = [str(k) for k in items.keys()]

    _MONSTER_POOL_CACHE = {
        "by_name": by_name,
        "minions": minions,
        "elites": elites,
        "bosses": bosses,
        "factions": factions,
        "stage_boss_names": stage_boss_names,
    }
    return _MONSTER_POOL_CACHE


def _resolve_row_skills(kit: CharacterKit, row: str, s_idx: int) -> Tuple[ParsedSkill, ParsedSkill, float, float, float, int, float, bool]:
    """Apply BWIKI Currency Wars S2 row+star overrides onto Nanoka base skills."""
    ov: RowKitOverride = kit.back_override if row == "back" else kit.front_override
    sk = copy.copy(kit.skill)
    ul = copy.copy(kit.ult)

    if ov.skill_tag_override:
        sk.tag = ov.skill_tag_override
    if ov.skill_main_by_star is not None:
        sk.main_mult = ov.skill_main_by_star[s_idx]
    if ov.skill_adj_by_star is not None:
        sk.adj_mult = ov.skill_adj_by_star[s_idx]
    if ov.skill_dmg_boost_by_star is not None:
        sk.dmg_boost = ov.skill_dmg_boost_by_star[s_idx]
    if ov.init_debuff_stacks > 0 and ov.debuff_stack_mult_by_star is not None:
        sk.main_mult += ov.init_debuff_stacks * ov.debuff_stack_mult_by_star[s_idx] * 0.45

    if ov.ult_tag_override:
        ul.tag = ov.ult_tag_override
    if ov.ult_main_by_star is not None:
        ul.main_mult = ov.ult_main_by_star[s_idx]
    if ov.ult_super_break_by_star is not None:
        ul.super_break_mult = ov.ult_super_break_by_star[s_idx]
    if ov.ult_spd_boost_by_star is not None:
        ul.spd_boost_pct = ov.ult_spd_boost_by_star[s_idx]
    if ov.ult_cd_boost_by_star is not None:
        ul.crit_dmg_boost = ov.ult_cd_boost_by_star[s_idx]

    sum_spd = ov.summon_spd_by_star[s_idx] if ov.summon_spd_by_star is not None else (kit.talent.summon_spd or 0.0)
    sum_mult = (
        ov.summon_mult_by_star[s_idx]
        if ov.summon_mult_by_star is not None
        else (kit.summon_skill.main_mult if kit.summon_skill else 0.75)
    )
    sum_adj = ov.summon_adj_ratio if ov.summon_adj_ratio > 0 else 0.25

    return (
        sk,
        ul,
        sum_spd,
        sum_mult,
        sum_adj,
        ov.skill_extra_bounce_hits,
        ov.base_combo_rate,
        ov.always_enhanced,
    )


def build_combat_unit(
    uid: int,
    name: str,
    star: int,
    row: str,
    equipped_items: Sequence[str],
    emblem_bonds: Sequence[str],
    bond_eff: BondCombatEffects,
    kits: Dict[str, CharacterKit],
    item_stacks: int = 0,
    team_aura_dmg: float = 0.0,
    team_aura_spd: float = 0.0,
    team_aura_fstr: float = 0.0,
    global_dps_mult: float = 1.0,
    global_ehp_mult: float = 1.0,
    ranger_team_bonus: float = 0.0,
    merchant_member_bonus: float = 0.0,
    ally_count: int = 4,
) -> CombatUnit:
    kit = kits.get(name)
    if kit is None:
        kit = kits.get("三月七") or next((k for k in kits.values() if k.cost == 1), next(iter(kits.values())))

    # Support 4-star scaling seamlessly on top of 3-star BWIKI curve
    s_idx = max(0, min(2, int(star) - 1))
    four_star_mult = 1.55 if int(star) >= 4 else 1.0
    all_bonds = tuple(dict.fromkeys(list(kit.bonds) + [str(b) for b in (emblem_bonds or ()) if b]))
    eq = aggregate_unit_equips(equipped_items)

    res_sk, res_ul, sum_spd, sum_mult, sum_adj, extra_bounce, base_combo, always_enh = _resolve_row_skills(kit, row, s_idx)

    hp_amp = kit.hp_amp_by_star[s_idx] * four_star_mult + eq.hp_pct + bond_eff.team_hp_pct
    cost_scale_mult = 1.0 + 0.16 * max(0, kit.cost - 1)
    star_scale_mult = (1.00, 1.35, 1.85, 2.55)[max(0, min(3, int(star) - 1))]
    max_hp = kit.base_hp * _TRIAL_HP_MULT * cost_scale_mult * star_scale_mult * (1.0 + hp_amp) * max(0.35, global_ehp_mult)
    cost_atk_mult = 1.0 + 0.16 * max(0, kit.cost - 1)
    star_atk_mult = (1.00, 1.35, 1.85, 2.55)[max(0, min(3, int(star) - 1))]
    atk = kit.base_atk * _TRIAL_ATK_MULT * cost_atk_mult * star_atk_mult * (1.0 + 0.015 * min(40, item_stacks))
    defense = kit.base_def * _TRIAL_DEF_MULT * (1.0 + eq.def_pct + bond_eff.team_def_pct)

    if row == "back" and kit.back_fixed_spd > 0:
        base_spd = kit.back_fixed_spd * kit.back_spd_mult_by_star[s_idx] * (1.20 if int(star) >= 4 else 1.0)
    else:
        spd_offset = _TRIAL_SPD_OFFSET_SLOW if (kit.has_counter or kit.base_spd <= 95.0) else _TRIAL_SPD_OFFSET_STD
        base_spd = (kit.base_spd + spd_offset) * (1.0 + kit.spd_amp_by_star[s_idx])

    bond_spd = bond_eff.team_spd_pct + team_aura_spd + ranger_team_bonus
    for b in all_bonds:
        bond_spd += bond_eff.bond_member_spd_pct.get(b, 0.0)
    if "梦境交织" in all_bonds and bond_eff.dream_dance_share_spd > 0:
        bond_spd += bond_eff.dream_dance_share_spd * 0.5
    base_spd *= (1.0 + bond_spd)

    traveler_str = bond_eff.traveler_member_str if "星间旅人" in all_bonds else bond_eff.traveler_team_str
    front_str = (kit.front_str_by_star[s_idx] / 100.0) * four_star_mult + eq.front_str_pct + team_aura_fstr + bond_eff.team_front_str + traveler_str
    back_str = (kit.back_str_by_star[s_idx] / 100.0) * four_star_mult + eq.back_str_pct + bond_eff.team_back_str + traveler_str
    for b in all_bonds:
        front_str += bond_eff.bond_member_front_str.get(b, 0.0)
        back_str += bond_eff.bond_member_back_str.get(b, 0.0)
    if "梦境交织" in all_bonds and bond_eff.dream_dance_share_str > 0:
        front_str += bond_eff.dream_dance_share_str * 0.5
        back_str += bond_eff.dream_dance_share_str * 0.5
    if "机心巧匠" in all_bonds and bond_eff.craftsman_bonus > 0:
        front_str += bond_eff.craftsman_bonus
    front_str *= max(0.30, global_dps_mult)
    back_str *= max(0.30, global_dps_mult)

    dmg_boost = eq.dmg_boost + bond_eff.team_dmg_boost + team_aura_dmg + ranger_team_bonus
    if eq.emblem_per_ally_dmg > 0:
        dmg_boost += eq.emblem_per_ally_dmg * max(1, ally_count)
    break_dmg = 0.60 + eq.break_dmg
    dot_dmg = 0.0
    for b in all_bonds:
        dmg_boost += bond_eff.bond_member_dmg_boost.get(b, 0.0)
        break_dmg += bond_eff.bond_member_break_dmg.get(b, 0.0)
        dot_dmg += bond_eff.bond_member_dot_dmg.get(b, 0.0)

    merch_b = merchant_member_bonus if "千星商会" in all_bonds else 0.0
    lucky_rate = min(1.0, 0.10 + eq.lucky_rate + bond_eff.team_lucky_rate + merch_b)
    lucky_dmg = 0.50 + eq.lucky_dmg + bond_eff.team_lucky_dmg + merch_b
    dmg_red = min(0.65, eq.dmg_reduction + bond_eff.team_dmg_reduction)

    heal_str_mult = 1.0 + (kit.heal_str_by_star[s_idx] / 100.0) + eq.heal_boost
    shield_str_mult = 1.0 + (kit.shield_str_by_star[s_idx] / 100.0) + eq.shield_boost
    if eq.emblem_shield_to_dmg > 0:
        dmg_boost += (kit.shield_str_by_star[s_idx] + eq.shield_boost * 100.0) * eq.emblem_shield_to_dmg

    init_en = min(kit.max_energy, (0.5 * kit.max_energy if not kit.is_special_energy else 0.35 * kit.max_energy) + eq.init_energy)

    return CombatUnit(
        uid=uid,
        name=name,
        cost=kit.cost,
        star=star,
        row=row,
        bonds=all_bonds,
        kit=kit,
        equip=eq,
        resolved_skill=res_sk,
        resolved_ult=res_ul,
        resolved_summon_spd=sum_spd,
        resolved_summon_mult=sum_mult,
        resolved_summon_adj_ratio=sum_adj,
        resolved_extra_bounce_hits=extra_bounce,
        base_combo_rate=base_combo + eq.emblem_combo_rate + (0.25 if name == '阿格莱雅' else 0.0),
        max_hp=max_hp,
        hp=max_hp,
        atk=atk,
        defense=defense,
        base_spd=base_spd,
        front_strength=max(0.4, front_str),
        back_strength=max(0.4, back_str),
        dmg_boost=dmg_boost,
        lucky_rate=lucky_rate,
        lucky_dmg=lucky_dmg,
        break_eff=1.0 + eq.break_eff,
        break_dmg=break_dmg,
        dot_dmg=dot_dmg,
        dmg_reduction=dmg_red,
        heal_power=heal_str_mult,
        shield_power=shield_str_mult,
        energy=init_en,
        max_energy=kit.max_energy,
        av=10000.0 / max(30.0, base_spd),
        always_enhanced=always_enh,
        item_stacks=item_stacks,
    )


def _pick_faction(pools: Dict[str, Any], plane: int, rng: random.Random, forced_boss_name: str = "") -> Dict[str, Any]:
    factions: List[Dict[str, Any]] = pools.get("factions") or []
    if not factions:
        return {"corp": "默认集团", "boss": rng.choice(pools["bosses"]), "elites": pools["elites"], "minions": pools["minions"]}
    if forced_boss_name:
        for f in factions:
            bname = str(f["boss"].get("name") or "")
            if forced_boss_name in bname or bname in forced_boss_name:
                return f
    stage_names = pools.get("stage_boss_names", {}).get(max(1, min(3, plane)), [])
    if stage_names:
        matched = [f for f in factions if any((sn in f["boss"]["name"] or f["boss"]["name"] in sn) for sn in stage_names)]
        if matched:
            return rng.choice(matched)
    return rng.choice(factions)


def _spawn_enemies(
    plane: int,
    node_in_plane: int,
    node_type: str,
    enemy_difficulty: int,
    bond_eff: BondCombatEffects,
    rng: random.Random,
    enemy_hp_mult: float = 1.0,
    enemy_atk_mult: float = 1.0,
    enemy_spd_pct: float = 0.0,
    active_affixes: Set[str] = frozenset(),
    forced_boss_name: str = "",
) -> Tuple[List[CombatEnemy], List[CombatEnemy]]:
    pools = _load_monster_pools()
    faction = _pick_faction(pools, plane, rng, forced_boss_name=forced_boss_name)
    hp_scale, atk_scale, spd_scale = get_enemy_difficulty_scale(enemy_difficulty, plane)

    # Calibrated for real S2 AV budget (150/125/100 normal, 180/150/150 boss) + 20% non-weakness RES + boss/affix mechanics
    nip_mult = 1.0 + 0.05 * max(0, node_in_plane - 1)
    base_hp = 9.5 * nip_mult * hp_scale * max(0.25, enemy_hp_mult)
    plane_atk_step = 1.0 + 0.90 * (plane - 1)
    base_atk = 1080.0 * nip_mult * plane_atk_step * atk_scale * max(0.25, enemy_atk_mult) * (1.0 - min(0.40, bond_eff.enemy_atk_reduction))
    base_def = 720.0 + 140.0 * (plane - 1)

    is_reward = (node_type == "reward")
    active: List[CombatEnemy] = []
    reserve: List[CombatEnemy] = []
    uid_seq = 100

    # Fix P0-4: effect_parser stores enemy_speed_pct in percentage points (e.g. 8.0 = +8%)
    spd_pct_frac = enemy_spd_pct / 100.0 if abs(enemy_spd_pct) > 1.5 else enemy_spd_pct

    def _make(tpl: Dict[str, Any], is_boss: bool, is_elite: bool, hp_factor: float = 1.0, shared_group: int = -1) -> CombatEnemy:
        nonlocal uid_seq
        uid_seq += 1
        hr = max(0.65, min(72.0 if is_boss else (16.0 if is_elite else 1.6), tpl["hp_ratio"]))
        ar = max(0.75, min(1.55, tpl["atk_ratio"]))
        mhp = base_hp * hr * hp_factor
        atk = base_atk * ar * (1.35 if is_boss else (1.15 if is_elite else 1.0))
        spd = max(70.0, tpl["spd"]) * spd_scale * max(0.4, 1.0 + spd_pct_frac)
        # Real Nanoka toughness without artificial 240 cap
        tough = max(60.0, float(tpl.get("toughness") or (480.0 if is_boss else (240.0 if is_elite else 60.0))))
        cur_hp = max(1.0, mhp * 0.01) if is_reward else mhp
        if (not is_reward) and ("紧急止血" in active_affixes):
            cur_hp = mhp * 0.80

        archs = _boss_archetypes_for(tpl["name"]) if is_boss else ()
        dr_layers = 0
        dr_per_layer = 0.0
        dr_mode = ""
        for a in archs:
            if a.startswith("damage_reduction_layers:"):
                dr_mode = a.split(":", 1)[1]
                if dr_mode == "hits":
                    dr_layers, dr_per_layer = 6, 0.07
                elif dr_mode == "elation":
                    dr_layers, dr_per_layer = 4, 0.10
                elif dr_mode == "ally_hp_loss":
                    dr_layers, dr_per_layer = 4, 0.09

        init_av = 0.0 if ("一鼓作气" in active_affixes and (is_boss or is_elite)) else (10000.0 / max(40.0, spd))
        return CombatEnemy(
            uid=uid_seq,
            name=tpl["name"],
            is_boss=is_boss,
            is_elite=is_elite,
            max_hp=mhp,
            hp=cur_hp,
            atk=atk,
            defense=base_def * tpl["def_ratio"],
            base_spd=spd,
            max_toughness=tough,
            toughness=tough,
            weaknesses=tuple(tpl.get("weaknesses") or ("Physical", "Fire", "Ice")),
            weakness_locked=("weakness_lock_phase" in archs),
            boss_archetypes=archs,
            dr_layers=dr_layers,
            dr_per_layer=dr_per_layer,
            dr_break_mode=dr_mode,
            shared_hp_group=shared_group,
            shield=(mhp * 0.08 if is_boss and "杰帕德" in tpl["name"] else 0.0),
            extra_toughness_bars=(2 if bond_eff.break_multi_toughness_ratio > 0 else 0),
            extra_toughness_ratio=bond_eff.break_multi_toughness_ratio,
            av=init_av,
            vuln=bond_eff.enemy_vuln + bond_eff.counter_vuln,
            emergency_heal_left=(3 if "紧急止血" in active_affixes else 0),
        )

    if node_type == "boss":
        boss_tpl = faction["boss"]
        archs = _boss_archetypes_for(boss_tpl["name"])
        if "shared_hp_pool" in archs:
            # Shared HP pool multi-body boss (e.g. 永在的剧目 / 蕉研组)
            for _ in range(3):
                active.append(_make(boss_tpl, is_boss=True, is_elite=False, hp_factor=1.75, shared_group=1))
        else:
            active.append(_make(boss_tpl, is_boss=True, is_elite=False, hp_factor=1.45))
            for _ in range(2):
                m = _make(rng.choice(faction["minions"]), is_boss=False, is_elite=False, hp_factor=0.85)
                m.is_summoned_minion = ("minion_link_dr" in archs)
                active.append(m)
            for _ in range(2):
                m = _make(rng.choice(faction["minions"]), is_boss=False, is_elite=False, hp_factor=0.85)
                m.is_summoned_minion = ("minion_link_dr" in archs)
                reserve.append(m)
    elif node_type == "encounter":
        for _ in range(2):
            active.append(_make(rng.choice(faction["elites"]), is_boss=False, is_elite=True, hp_factor=1.25))
        for _ in range(2):
            active.append(_make(rng.choice(faction["minions"]), is_boss=False, is_elite=False, hp_factor=0.90))
        for _ in range(3):
            reserve.append(_make(rng.choice(faction["minions"]), is_boss=False, is_elite=False, hp_factor=0.90))
    else:
        enhanced_factor = rng.uniform(1.10, 1.25) if (not is_reward and rng.random() < 0.40) else 1.0
        for _ in range(4):
            active.append(_make(rng.choice(faction["minions"]), is_boss=False, is_elite=False, hp_factor=enhanced_factor * 1.40))
        for _ in range(9):
            reserve.append(_make(rng.choice(faction["minions"]), is_boss=False, is_elite=False, hp_factor=enhanced_factor * 1.40))

    # Tag special assassin affixes on a live enemy
    if active and not is_reward:
        if "时间刺客" in active_affixes:
            active[-1].is_time_assassin = True
        if "小队生命刺客" in active_affixes:
            active[0].is_hp_assassin = True

    return active, reserve


def _calc_damage(
    attacker: CombatUnit,
    target: CombatEnemy,
    mult: float,
    scale_stat: str = "atk",
    extra_dmg_boost: float = 0.0,
    extra_res_pen: float = 0.0,
    is_break: bool = False,
    is_dot: bool = False,
    is_true: bool = False,
    is_elation: bool = False,
    live_enemies: int = 1,
    active_affixes: Set[str] = frozenset(),
    top_dmg_uid: int = -1,
    all_enemies: Optional[Sequence[CombatEnemy]] = None,
) -> float:
    if mult <= 0.0:
        return 0.0
    # Misfire affixes (前台熄火 / 后台熄火 / 重复熄火): next attack deals 1 damage
    if attacker.misfire_charges > 0 and not is_dot:
        attacker.misfire_charges -= 1
        return 1.0

    if scale_stat == "hp":
        base = attacker.max_hp
    elif scale_stat == "def":
        base = attacker.defense
    else:
        base = attacker.atk

    strength = attacker.effective_strength(live_enemies=live_enemies)

    # Conditional affix multipliers
    affix_mult = 1.0
    if "区别对待" in active_affixes:
        affix_mult *= (0.80 if attacker.star == 1 else (0.90 if attacker.star == 2 else 1.05))
    if "软弱无力" in active_affixes and len(attacker.equip.raw_names) < 3:
        affix_mult *= 0.80
    if "榜样激励" in active_affixes and top_dmg_uid > 0:
        affix_mult *= (0.75 if attacker.uid == top_dmg_uid else 1.10)

    if is_true:
        return base * mult * strength * affix_mult

    # Boss damage reduction state machines
    boss_dr_mult = 1.0
    if target.dr_layers > 0:
        if target.dr_break_mode == "elation" and (is_elation or attacker.kit.is_elation):
            boss_dr_mult = 1.0
        else:
            boss_dr_mult *= max(0.35, 1.0 - target.dr_layers * target.dr_per_layer)
    if target.is_boss and "minion_link_dr" in target.boss_archetypes and all_enemies:
        if any(e.alive and e.is_summoned_minion for e in all_enemies):
            boss_dr_mult *= 0.65

    # Elemental weakness / 20% non-weakness RES
    has_weakness = (not target.weakness_locked) and (
        attacker.kit.damage_type in target.weaknesses or attacker.kit.ignore_weakness_break
    )
    base_res = 0.0 if has_weakness else 0.20
    res_mult = max(0.20, 1.0 - base_res + extra_res_pen + target.res_shred)

    if is_break:
        def_mult = 1000.0 / (1000.0 + target.defense * max(0.0, 1.0 - target.def_shred))
        return base * mult * strength * (1.0 + attacker.break_dmg) * def_mult * (1.0 + target.vuln) * res_mult * boss_dr_mult * affix_mult

    if is_dot:
        def_mult = 1000.0 / (1000.0 + target.defense * max(0.0, 1.0 - target.def_shred))
        return base * mult * strength * (1.0 + attacker.dmg_boost + attacker.dot_dmg) * def_mult * (1.0 + target.vuln) * res_mult * boss_dr_mult * affix_mult

    counter_emblem_dmg = min(10, attacker.counter_stacks) * attacker.equip.emblem_counter_dmg
    dmg_boost = 1.0 + attacker.dmg_boost + attacker.buff_dmg_boost + extra_dmg_boost + counter_emblem_dmg
    cr = min(1.0, attacker.crit_rate + attacker.buff_crit_rate)
    cd = attacker.crit_dmg + attacker.buff_crit_dmg
    crit_exp = 1.0 + cr * cd

    extra_lr = min(5, attacker.ult_stacks) * attacker.equip.ult_lucky_rate_stack
    extra_ld = max(0, attacker.ult_stacks - 5) * 0.08 if attacker.equip.ult_lucky_rate_stack > 0 else 0.0
    lr = min(1.0, attacker.lucky_rate + extra_lr)
    ld = attacker.lucky_dmg + extra_ld
    lucky_exp = 1.0 + lr * ld

    def_mult = 1000.0 / (1000.0 + target.defense * max(0.0, 1.0 - target.def_shred))
    vuln_mult = 1.0 + target.vuln
    broken_mult = 1.0 if target.broken_turns > 0 else 0.90

    return base * mult * strength * dmg_boost * crit_exp * lucky_exp * def_mult * vuln_mult * res_mult * broken_mult * boss_dr_mult * affix_mult


def _apply_damage_to_enemy(
    attacker: CombatUnit,
    target: CombatEnemy,
    dmg: float,
    stance: float,
    bond_eff: BondCombatEffects,
    all_enemies: List[CombatEnemy],
    is_fua: bool = False,
    is_elation: bool = False,
    active_affixes: Set[str] = frozenset(),
    battle_ctx: Optional[Dict[str, Any]] = None,
) -> float:
    if not target.alive or dmg <= 0:
        return 0.0

    # Dynamic gear: 分子溶剂 (3% max-HP shred on hit, capped vs Boss)
    if any("分子溶剂" in str(n) for n in attacker.equip.raw_names):
        shred_ratio = 0.008 if target.is_boss else 0.03
        dmg += target.max_hp * shred_ratio
    # Dynamic gear: 反重力皮靴 (stacking +12% SPD per attack up to +60%)
    if any("反重力皮靴" in str(n) for n in attacker.equip.raw_names):
        attacker.buff_spd_pct = min(0.60, attacker.buff_spd_pct + 0.12)
    # Enemy shield absorbs damage first (e.g. Gepard)
    if target.shield > 0:
        absorbed = min(target.shield, dmg)
        target.shield -= absorbed
        dmg -= absorbed
        if dmg <= 0:
            return 0.0

    if attacker.equip.execute_hp_pct > 0 and (target.hp / max(1.0, target.max_hp)) <= attacker.equip.execute_hp_pct:
        dmg = max(dmg, target.hp + 1.0)

    # Affix: 免死金牌 (cheat death at 1% -> clamp to 10% and swallow overflow damage once)
    if ("免死金牌" in active_affixes) and (not target.cheat_death_used) and (target.hp - dmg < target.max_hp * 0.01):
        target.cheat_death_used = True
        dealt = max(0.0, target.hp - target.max_hp * 0.10)
        target.hp = target.max_hp * 0.10
        if "冷冻冬眠" in active_affixes:
            attacker.frozen_turns = max(attacker.frozen_turns, 1)
    else:
        dealt = min(target.hp, dmg)
        target.hp -= dealt

    attacker.total_damage_dealt += dealt
    if battle_ctx is not None and "仙舟舰队" in attacker.bonds and not battle_ctx.get("_in_skiff", False):
        battle_ctx["xianzhou_cum_dmg"] = float(battle_ctx.get("xianzhou_cum_dmg", 0.0)) + dealt
    target.hit_count += 1

    # Shared HP pool synchronization (e.g. 永在的剧目 / 蕉研组)
    if target.shared_hp_group >= 0 and dealt > 0:
        for peer in all_enemies:
            if peer.uid != target.uid and peer.alive and peer.shared_hp_group == target.shared_hp_group:
                peer.hp = max(0.0, peer.hp - dealt)
                if peer.hp <= 0:
                    peer.alive = False

    # Boss DR layer peeling (hits / elation)
    if target.dr_layers > 0:
        if target.dr_break_mode == "hits":
            target.dr_layers = max(0, target.dr_layers - 1)
        elif target.dr_break_mode == "elation" and (is_elation or attacker.kit.is_elation):
            target.dr_layers = max(0, target.dr_layers - 1)

    # Affix: 净化身心 (first time < 50% HP: cleanse debuffs & heal 10% + 2% per debuff)
    if ("净化身心" in active_affixes) and (not target.purified_used) and target.hp > 0 and target.hp < target.max_hp * 0.50:
        target.purified_used = True
        debuff_cnt = int(target.vuln_turns > 0) + int(target.def_shred_turns > 0) + int(target.slow_turns > 0) + int(target.dot_turns > 0)
        target.vuln = bond_eff.enemy_vuln + bond_eff.counter_vuln
        target.vuln_turns = 0
        target.def_shred = 0.0
        target.def_shred_turns = 0
        target.slow_pct = 0.0
        target.slow_turns = 0
        target.dot_dmg_pool = 0.0
        target.dot_turns = 0
        target.hp = min(target.max_hp, target.hp + target.max_hp * (0.10 + 0.02 * debuff_cnt))

    # Affix: 应激反应 (first time < 50% HP -> 100% advance) & 忍无可忍 (every 7 hits -> 100% advance)
    if target.hp > 0:
        if ("应激反应" in active_affixes) and (not target.half_hp_triggered) and target.hp < target.max_hp * 0.50:
            target.half_hp_triggered = True
            target.av = 0.0
        if ("忍无可忍" in active_affixes) and (target.hit_count % 7 == 0):
            target.av = 0.0

    # Affix: 能量逃逸 (-4 energy on attack) & 正当防卫 (frontline attacker takes counter hit)
    if ("能量逃逸" in active_affixes) and (not attacker.kit.is_special_energy) and attacker.energy < attacker.max_energy:
        attacker.energy = max(0.0, attacker.energy - 4.0)
    if ("正当防卫" in active_affixes) and attacker.row == "front" and target.hp > 0 and attacker.alive:
        cdmg = target.atk * 0.35 * (1.0 - min(0.75, attacker.dmg_reduction + attacker.buff_dmg_red))
        if attacker.shield > 0:
            ab = min(attacker.shield, cdmg)
            attacker.shield -= ab
            cdmg -= ab
        attacker.hp = max(1.0, attacker.hp - cdmg)

    if attacker.equip.on_hit_vuln > 0:
        target.vuln = max(target.vuln, bond_eff.enemy_vuln + bond_eff.counter_vuln + attacker.equip.on_hit_vuln)
        target.vuln_turns = max(target.vuln_turns, 2)
    if attacker.equip.on_hit_def_shred > 0:
        target.def_shred = min(0.80, max(target.def_shred, attacker.equip.on_hit_def_shred))
        target.def_shred_turns = max(target.def_shred_turns, 2)
    if attacker.equip.emblem_dot_mult > 0 and target.hp > 0:
        target.dot_dmg_pool = max(target.dot_dmg_pool, _calc_damage(attacker, target, attacker.equip.emblem_dot_mult, is_dot=True))
        target.dot_turns = max(target.dot_turns, 2)

    # Weakness-gated toughness break & Super-Break
    can_break = (not target.weakness_locked) and (
        attacker.kit.damage_type in target.weaknesses or attacker.kit.ignore_weakness_break
    )
    if stance > 0 and target.alive and can_break:
        eff_stance = stance * attacker.break_eff
        if target.toughness > 0:
            target.toughness -= eff_stance
            if target.toughness <= 0:
                if battle_ctx is not None:
                    battle_ctx["breaks"] = int(battle_ctx.get("breaks", 0)) + 1
                brk_dmg = _calc_damage(attacker, target, 1.80, is_break=True, active_affixes=active_affixes)
                brk_dealt = min(target.hp, brk_dmg)
                target.hp -= brk_dealt
                attacker.total_damage_dealt += brk_dealt
                dealt += brk_dealt
                target.broken_turns = 1
                if "破而后立" in active_affixes:
                    target.av = max(0.0, target.av - (10000.0 / target.effective_spd()) * 0.20)
                else:
                    target.av += (10000.0 / target.effective_spd()) * 0.25
                if target.extra_toughness_bars > 0 and target.hp > 0:
                    target.extra_toughness_bars -= 1
                    target.toughness = target.max_toughness * target.extra_toughness_ratio
                    target.broken_turns = 0
        else:
            sb_mult = attacker.resolved_ult.super_break_mult or attacker.kit.talent.super_break_mult
            if attacker.kit.has_break or "击破" in attacker.bonds:
                sb_mult = max(sb_mult, 0.75)
            if sb_mult > 0:
                sb_dmg = _calc_damage(attacker, target, sb_mult * (eff_stance / 30.0), is_break=True, active_affixes=active_affixes)
                sb_dealt = min(target.hp, sb_dmg)
                target.hp -= sb_dealt
                attacker.total_damage_dealt += sb_dealt
                dealt += sb_dealt

    if bond_eff.fua_ko_accum_pct > 0 and (is_fua or "追击" in attacker.bonds) and target.hp > 0:
        target.ko_accum += dealt * bond_eff.fua_ko_accum_pct
        if target.ko_accum >= target.max_hp * 0.35:
            ko_dmg = min(target.hp, target.ko_accum * 0.85)
            target.hp -= ko_dmg
            attacker.total_damage_dealt += ko_dmg
            dealt += ko_dmg
            target.ko_accum = 0.0

    if target.hp <= 0.0:
        target.hp = 0.0
        target.alive = False
        if not attacker.kit.is_special_energy:
            attacker.energy = min(attacker.max_energy, attacker.energy + 10.0)
        # Boss minion death feedback (e.g. 裁定忘却之形: killing summon damages boss toughness; 彦卿: unlocks weakness)
        if target.is_summoned_minion:
            for b in all_enemies:
                if b.alive and b.is_boss:
                    b.toughness = max(0.0, b.toughness - 60.0)
                    if not any(e.alive and e.is_summoned_minion for e in all_enemies):
                        b.weakness_locked = False

    return dealt


def _pick_primary_carry(allies: List[CombatUnit]) -> Optional[CombatUnit]:
    alive = [a for a in allies if a.alive]
    if not alive:
        return None
    carries = [a for a in alive if a.kit.is_carry]
    pool = carries if carries else alive
    return max(pool, key=lambda u: u.atk * u.effective_strength() * (1.0 + 0.25 * len(u.equip.raw_names)))


def _cast_skill(
    caster: CombatUnit,
    sk: ParsedSkill,
    allies: List[CombatUnit],
    enemies: List[CombatEnemy],
    actors: List[FieldActor],
    bond_eff: BondCombatEffects,
    rng: random.Random,
    is_ult: bool = False,
    active_affixes: Set[str] = frozenset(),
    battle_ctx: Optional[Dict[str, Any]] = None,
) -> None:
    alive_enemies = [e for e in enemies if e.alive]
    alive_allies = [a for a in allies if a.alive]
    if not alive_enemies or not alive_allies:
        return

    if sk.self_hp_consume_pct > 0:
        caster.hp = max(1.0, caster.hp - caster.max_hp * sk.self_hp_consume_pct)
        for a in alive_allies:
            if a.kit.name == "遐蝶":
                a.buff_dmg_boost = min(2.40, a.buff_dmg_boost + 0.30)
                a.buff_dmg_turns = max(a.buff_dmg_turns, 3)
                a.enhanced_turns = max(a.enhanced_turns, 2)
                a.energy = min(a.max_energy, a.energy + 22.0)
            if a.kit.name == "刃":
                a.blind_bet_stacks += 1
                if a.blind_bet_stacks >= 4:
                    a.blind_bet_stacks = 0
                    for ce in list(alive_enemies):
                        bd = _calc_damage(a, ce, 1.30, scale_stat="hp", live_enemies=len(alive_enemies), active_affixes=active_affixes, all_enemies=enemies)
                        _apply_damage_to_enemy(a, ce, bd, 15.0, bond_eff, enemies, is_fua=True, active_affixes=active_affixes, battle_ctx=battle_ctx)
        # Boss: 死龙 DR peeled by ally HP loss
        for e in alive_enemies:
            if e.dr_layers > 0 and e.dr_break_mode == "ally_hp_loss":
                e.dr_layers = max(0, e.dr_layers - 1)

    # Boss: 萨姆燃烧领域 (burning SP deals self HP burn + 50% heal reduction)
    sam_active = any(e.is_boss and "萨姆" in e.name for e in alive_enemies)
    if sam_active and sk.bp_cost > 0:
        caster.hp = max(1.0, caster.hp - caster.max_hp * 0.06)

    # 1. Healing
    if sk.heal_mult > 0 or sk.heal_flat > 0:
        base_stat = caster.max_hp if sk.scale_stat == "hp" else caster.atk
        heal_amt = (base_stat * sk.heal_mult + sk.heal_flat) * caster.heal_power * 0.95
        if sam_active:
            heal_amt *= 0.50
        targets = alive_allies if sk.heal_aoe else [min(alive_allies, key=lambda a: a.hp / max(1.0, a.max_hp))]
        for t in targets:
            h_eff = heal_amt * (0.50 if t.heal_shield_debuff_turns > 0 else 1.0)
            eff_cap = t.max_hp * (1.0 - min(0.60, t.max_hp_loss_pct))
            t.hp = min(eff_cap, t.hp + h_eff)
            if caster.equip.on_skill_ally_front_str > 0:
                t.buff_front_str = max(t.buff_front_str, caster.equip.on_skill_ally_front_str)
                t.buff_front_turns = max(t.buff_front_turns, 2)
                t.buff_dmg_red = max(t.buff_dmg_red, caster.equip.on_skill_ally_dmg_red)
                t.buff_dmg_red_turns = max(t.buff_dmg_red_turns, 2)

    # 2. Shielding
    if sk.shield_mult > 0 or sk.shield_flat > 0:
        base_stat = caster.defense if sk.scale_stat == "def" else (caster.max_hp if sk.scale_stat == "hp" else caster.atk)
        sh_amt = (base_stat * sk.shield_mult + sk.shield_flat) * caster.shield_power * 0.85
        targets = alive_allies if sk.shield_aoe else [min(alive_allies, key=lambda a: (a.hp + a.shield) / max(1.0, a.max_hp))]
        for t in targets:
            s_eff = sh_amt * (0.50 if t.heal_shield_debuff_turns > 0 else 1.0)
            t.shield = min(t.max_hp * 0.90, t.shield + s_eff)

    # 3. Ally Support Buffs & Action Advance
    if sk.tag in ("Support", "Enhance", "Summon") or sk.dmg_boost > 0 or sk.action_advance > 0 or sk.crit_dmg_boost > 0 or sk.energy_restore_pct > 0:
        primary = _pick_primary_carry(alive_allies)
        targets = alive_allies if (sk.action_advance_aoe or caster.kit.name == "昔涟") else ([primary] if primary else [])
        if sk.tag == "Enhance" and caster.kit.is_carry:
            targets = [caster]
            caster.enhanced_turns = max(caster.enhanced_turns, 3)

        for t in targets:
            if sk.dmg_boost > 0:
                t.buff_dmg_boost = min(2.40, t.buff_dmg_boost + sk.dmg_boost * 0.70)
                t.buff_dmg_turns = max(t.buff_dmg_turns, 2)
            if sk.crit_rate_boost > 0:
                t.buff_crit_rate = min(0.80, t.buff_crit_rate + sk.crit_rate_boost * 0.70)
                t.buff_crit_turns = max(t.buff_crit_turns, 2)
            if sk.crit_dmg_boost > 0:
                t.buff_crit_dmg = min(2.00, t.buff_crit_dmg + sk.crit_dmg_boost * 0.70)
                t.buff_crit_turns = max(t.buff_crit_turns, 2)
            if caster.uid != t.uid and t.kit.is_special_energy:
                t.energy = min(t.max_energy, t.energy + 2.5)
            if caster.kit.name == "刻律德菈" and t.kit.name in ("那刻夏", "瓦尔特", "姬子·启行", "白厄", "大黑塔", "镜流"):
                t.skill_copy_ready = True
            if sk.spd_boost_pct > 0:
                t.buff_spd_pct = max(t.buff_spd_pct, sk.spd_boost_pct)
                t.buff_spd_turns = max(t.buff_spd_turns, 2)
            if sk.spd_boost_flat > 0:
                t.buff_spd_flat = max(t.buff_spd_flat, sk.spd_boost_flat)
                t.buff_spd_turns = max(t.buff_spd_turns, 2)
            if sk.dmg_reduction > 0:
                t.buff_dmg_red = max(t.buff_dmg_red, sk.dmg_reduction)
                t.buff_dmg_red_turns = max(t.buff_dmg_red_turns, 2)
            if sk.energy_restore_pct > 0 and not t.kit.is_special_energy:
                t.energy = min(t.max_energy, t.energy + t.max_energy * sk.energy_restore_pct)
            if sk.energy_restore_flat > 0 and not t.kit.is_special_energy:
                t.energy = min(t.max_energy, t.energy + sk.energy_restore_flat)
            if sk.tag == "Enhance" and caster.kit.has_summon:
                for act in actors:
                    if act.kind == "summon" and act.owner_uid == caster.uid:
                        act.av = 0.0
                        act.spd *= 1.18
            if sk.action_advance > 0 and (t.uid != caster.uid or sk.tag == "Enhance"):
                t.av = max(0.0, t.av * (1.0 - sk.action_advance))
                for act in actors:
                    if act.kind == "summon" and act.owner_uid == t.uid:
                        act.av = max(0.0, act.av * (1.0 - sk.action_advance))
            if caster.equip.on_skill_ally_front_str > 0 and t.uid != caster.uid:
                t.buff_front_str = max(t.buff_front_str, caster.equip.on_skill_ally_front_str)
                t.buff_front_turns = max(t.buff_front_turns, 2)
                t.buff_dmg_red = max(t.buff_dmg_red, caster.equip.on_skill_ally_dmg_red)
                t.buff_dmg_red_turns = max(t.buff_dmg_red_turns, 2)

    # 4. Attack Damage
    if sk.main_mult > 0 or sk.elation_mult > 0:
        alive_enemies = [e for e in enemies if e.alive]
        if not alive_enemies:
            return
        live_cnt = len(alive_enemies)
        top_uid = max(alive_allies, key=lambda a: a.total_damage_dealt).uid if alive_allies else -1
        main_idx = max(range(live_cnt), key=lambda i: (alive_enemies[i].is_boss, alive_enemies[i].is_elite, alive_enemies[i].hp))
        main_target = alive_enemies[main_idx]
        mult = max(sk.main_mult, sk.elation_mult)
        is_ela_atk = (sk.elation_mult > 0) or (sk.skill_type == "ElationDamage")
        total_aoe_splash = 0.0

        def _hit_one(e: CombatEnemy, m: float, st: float) -> float:
            d = _calc_damage(
                caster, e, m, scale_stat=sk.scale_stat, extra_res_pen=sk.res_pen,
                is_elation=is_ela_atk, live_enemies=live_cnt, active_affixes=active_affixes,
                top_dmg_uid=top_uid, all_enemies=enemies,
            )
            if caster.kit.talent.extra_dmg_mult > 0 and (e.slow_turns > 0 or e.vuln_turns > 0):
                d += _calc_damage(
                    caster, e, caster.kit.talent.extra_dmg_mult, scale_stat=sk.scale_stat,
                    live_enemies=live_cnt, active_affixes=active_affixes, top_dmg_uid=top_uid, all_enemies=enemies,
                )
            dealt = _apply_damage_to_enemy(
                caster, e, d, st, bond_eff, enemies, is_elation=is_ela_atk,
                active_affixes=active_affixes, battle_ctx=battle_ctx,
            )
            if is_ult and sk.super_break_mult > 0 and e.alive and st > 0:
                sb_d = _calc_damage(
                    caster, e, sk.super_break_mult * (st * caster.break_eff / 30.0),
                    is_break=True, live_enemies=live_cnt, active_affixes=active_affixes, all_enemies=enemies,
                )
                dealt += _apply_damage_to_enemy(caster, e, sb_d, 0.0, bond_eff, enemies, active_affixes=active_affixes, battle_ctx=battle_ctx)
            if sk.vuln_debuff > 0:
                e.vuln = max(e.vuln, bond_eff.enemy_vuln + bond_eff.counter_vuln + sk.vuln_debuff)
                e.vuln_turns = max(e.vuln_turns, 2)
            if sk.def_shred > 0:
                e.def_shred = min(0.85, max(e.def_shred, sk.def_shred))
                e.def_shred_turns = max(e.def_shred_turns, 2)
            if sk.action_delay > 0 and e.alive:
                e.av += (10000.0 / e.effective_spd()) * sk.action_delay
                e.slow_pct = max(e.slow_pct, 0.10)
                e.slow_turns = max(e.slow_turns, 2)
            if sk.dot_mult > 0 and e.alive:
                e.dot_dmg_pool = max(e.dot_dmg_pool, _calc_damage(caster, e, sk.dot_mult, is_dot=True, active_affixes=active_affixes))
                e.dot_turns = max(e.dot_turns, 2)
            return dealt

        if sk.tag == "AoEAttack":
            for e in list(alive_enemies):
                dealt = _hit_one(e, mult, max(sk.stance_aoe, sk.stance_main, 20.0))
                if e.uid != main_target.uid:
                    total_aoe_splash += dealt
            if (not is_ult) and caster.resolved_extra_bounce_hits > 0:
                for _ in range(caster.resolved_extra_bounce_hits):
                    cur_alive = [e for e in enemies if e.alive]
                    if not cur_alive:
                        break
                    _hit_one(rng.choice(cur_alive), mult, 10.0)
        elif sk.tag == "Blast":
            _hit_one(main_target, mult, max(sk.stance_main, 30.0))
            adj_m = sk.adj_mult if sk.adj_mult > 0 else mult * 0.50
            adj_st = max(sk.stance_adj, 15.0)
            for off in (-1, 1):
                ai = main_idx + off
                if 0 <= ai < len(alive_enemies):
                    total_aoe_splash += _hit_one(alive_enemies[ai], adj_m, adj_st)
        elif sk.tag == "Bounce":
            hits = max(2, sk.hits)
            st_per = max(10.0, sk.stance_main / max(1, hits) if sk.stance_main > 0 else 15.0)
            _hit_one(main_target, mult, st_per)
            for _ in range(hits - 1):
                cur_alive = [e for e in enemies if e.alive]
                if not cur_alive:
                    break
                _hit_one(rng.choice(cur_alive), mult, st_per)
        else:
            _hit_one(main_target, mult, max(sk.stance_main, 30.0))

        # 帕姆王 Currency Wars S2 Ult: extra true damage based on team cumulative damage dealt
        if is_ult and caster.kit.name == "帕姆王":
            team_cum = sum(a.total_damage_dealt for a in allies)
            cur_alive = [e for e in enemies if e.alive]
            if cur_alive and team_cum > 0:
                per_enemy_true = (team_cum * 0.14) / len(cur_alive)
                for e in cur_alive:
                    _apply_damage_to_enemy(caster, e, per_enemy_true, 0.0, bond_eff, enemies, active_affixes=active_affixes, battle_ctx=battle_ctx)

        # 群攻 bond 【灵魂】 transfer
        if bond_eff.aoe_soul_transfer_pct > 0 and total_aoe_splash > 0 and main_target.alive and "群攻" in caster.bonds:
            xfer = min(main_target.hp, total_aoe_splash * bond_eff.aoe_soul_transfer_pct)
            main_target.hp -= xfer
            caster.total_damage_dealt += xfer
            if main_target.hp <= 0:
                main_target.hp = 0.0
                main_target.alive = False

        if sk.applies_debuff:
            for a in alive_allies:
                if a.kit.is_special_energy and a.max_energy <= 15.0 and a.uid != caster.uid:
                    a.energy = min(a.max_energy, a.energy + 1.0)

        if caster.kit.has_summon:
            delta_st = (5 if (is_ult and caster.kit.name == '遐蝶') else (3 if is_ult else (2 if sk.skill_type == 'BPSkill' else 1)))
            caster.summon_stacks = min(10, caster.summon_stacks + delta_st)

        # 阿格莱雅 剑锋 true damage proc
        if caster.kit.name == "阿格莱雅" and main_target.alive and caster.atk_stacks > 0:
            jf_mult = min(1.50, 0.08 * caster.atk_stacks)
            jf_dmg = _calc_damage(caster, main_target, jf_mult, is_true=True, live_enemies=live_cnt, active_affixes=active_affixes, top_dmg_uid=top_uid, all_enemies=enemies)
            _apply_damage_to_enemy(caster, main_target, jf_dmg, 0.0, bond_eff, enemies, active_affixes=active_affixes, battle_ctx=battle_ctx)
        for a in alive_allies:
            if a.kit.name == "阿格莱雅":
                a.atk_stacks = min(20, a.atk_stacks + 1)

        if caster.kit.has_followup and not is_ult and caster.kit.talent.followup_mult > 0:
            cur_alive = [e for e in enemies if e.alive]
            if cur_alive and rng.random() < 0.45:
                tgt = cur_alive[0]
                fd = _calc_damage(caster, tgt, caster.kit.talent.followup_mult * 0.65, live_enemies=len(cur_alive), active_affixes=active_affixes, all_enemies=enemies)
                _apply_damage_to_enemy(caster, tgt, fd, 15.0, bond_eff, enemies, is_fua=True, active_affixes=active_affixes, battle_ctx=battle_ctx)


@dataclass
class CombatBattleResult:
    won: bool
    av_used: float
    av_budget: float
    progress: float
    total_damage: float
    ally_deaths: int
    wiped: bool
    enemies_killed: int
    enemies_total: int
    enemy_turns: int = 0
    ults_cast: int = 0
    breaks_triggered: int = 0
    extra_team_hp_loss: int = 0


def run_combat_battle(
    allies: List[CombatUnit],
    active_enemies: List[CombatEnemy],
    reserve_enemies: List[CombatEnemy],
    bond_eff: BondCombatEffects,
    av_budget: float,
    rng: random.Random,
    active_affixes: Set[str] = frozenset(),
) -> CombatBattleResult:
    if not allies:
        return CombatBattleResult(False, av_budget, av_budget, 0.0, 0.0, 0, True, 0, len(active_enemies) + len(reserve_enemies))

    enemies: List[CombatEnemy] = list(active_enemies)
    reserve: List[CombatEnemy] = list(reserve_enemies)
    def _unique_hp(elist: Sequence[CombatEnemy], attr: str) -> float:
        seen_groups: Set[int] = set()
        tot = 0.0
        for e in elist:
            if e.shared_hp_group >= 0:
                if e.shared_hp_group in seen_groups:
                    continue
                seen_groups.add(e.shared_hp_group)
            tot += float(getattr(e, attr))
        return tot
    total_enemy_hp = _unique_hp(enemies + reserve, "max_hp")
    total_enemies_count = len(enemies) + len(reserve)
    max_sp = 7 if any(a.kit.name == '花火' for a in allies) else 5
    sp = 4 if max_sp == 7 else 3
    battle_ctx: Dict[str, Any] = {"breaks": 0, "extra_team_hp_loss": 0, "dual_dragon_charge": 8 if bond_eff.dual_dragon_active else 0, "xianzhou_cum_dmg": 0.0}

    # Opening shields from 守护星徽
    for a in allies:
        if a.equip.emblem_init_shield_def > 0:
            sh = a.defense * a.equip.emblem_init_shield_def * a.shield_power
            for t in allies:
                if t.row == "front":
                    t.shield = min(t.max_hp * 0.90, t.shield + sh)

    # Opening affixes: 前台熄火 / 后台熄火 / 坠入陷阱
    if "前台熄火" in active_affixes:
        for a in allies:
            if a.row == "front":
                a.misfire_charges += 1
    if "后台熄火" in active_affixes:
        for a in allies:
            if a.row == "back":
                a.misfire_charges += 1
    if "坠入陷阱" in active_affixes:
        for a in allies:
            if rng.random() < 0.40:
                a.av += (10000.0 / a.effective_spd()) * 0.25

    if bond_eff.energy_ult_activate_count > 0:
        activated = 0
        for a in allies:
            if bond_eff.energy_ult_activate_count >= 99 or "能量" in a.bonds:
                a.energy = a.max_energy
                activated += 1
                if activated >= bond_eff.energy_ult_activate_count:
                    break

    actors: List[FieldActor] = []
    for a in allies:
        if a.kit.has_summon:
            sum_spd = a.resolved_summon_spd or (165.0 if a.kit.name == "遐蝶" else a.effective_spd() * 0.70)
            actors.append(FieldActor(
                actor_id=f"sum_{a.uid}",
                kind="summon",
                owner_uid=a.uid,
                spd=max(50.0, sum_spd),
                av=10000.0 / max(50.0, sum_spd),
                mult=max(0.66, a.resolved_summon_mult),
                adj_ratio=a.resolved_summon_adj_ratio,
            ))
    if bond_eff.elation_aha_tier > 0:
        aha_spd = 80.0 + 15.0 * bond_eff.elation_aha_tier
        actors.append(FieldActor("bond_aha", "aha", -1, aha_spd, 10000.0 / aha_spd, mult=1.2 * bond_eff.elation_aha_tier))
    if bond_eff.dot_thorn_spd > 0:
        actors.append(FieldActor("bond_dot_thorn", "dot_thorn", -1, bond_eff.dot_thorn_spd, 10000.0 / bond_eff.dot_thorn_spd))
    if bond_eff.quintet_spd > 0:
        actors.append(FieldActor("bond_quintet", "quintet", -1, bond_eff.quintet_spd, 10000.0 / bond_eff.quintet_spd, mult=bond_eff.quintet_mult))
    if bond_eff.xianzhou_skiff_active:
        total_eq_pts = sum(len(a.equip.raw_names) for a in allies)
        skiff_spd = min(240.0, 60.0 + 15.0 * total_eq_pts)
        actors.append(FieldActor("bond_skiff", "xianzhou_skiff", -1, skiff_spd, 10000.0 / skiff_spd, mult=0.22))
    if bond_eff.flame_reaver_active:
        actors.append(FieldActor("bond_flame_reaver", "flame_reaver", -1, 200.0, 10000.0 / 200.0, mult=10.0))

    av_used = 0.0
    enemy_turns = 0
    ults_cast = 0
    max_events = 360

    def _refill_wave() -> None:
        live = sum(1 for e in enemies if e.alive)
        while live < 4 and reserve:
            nxt = reserve.pop(0)
            nxt.av = 10000.0 / nxt.effective_spd()
            enemies.append(nxt)
            live += 1

    def _trigger_dual_dragon() -> None:
        if not bond_eff.dual_dragon_active or battle_ctx["dual_dragon_charge"] < 12:
            return
        battle_ctx["dual_dragon_charge"] -= 12
        anchor = next((a for a in allies if a.alive and "双龙吟" in a.bonds), None) or next((a for a in allies if a.alive), None)
        if anchor is None:
            return
        for e in [x for x in enemies if x.alive]:
            dd = _calc_damage(anchor, e, 2.2, active_affixes=active_affixes, all_enemies=enemies)
            _apply_damage_to_enemy(anchor, e, dd, 30.0, bond_eff, enemies, active_affixes=active_affixes, battle_ctx=battle_ctx)
        for a in allies:
            if a.alive and a.row == "front":
                a.shield = min(a.max_hp * 0.90, a.shield + a.max_hp * 0.30)

    def _trigger_ready_ults() -> None:
        nonlocal ults_cast, sp
        for a in allies:
            if not a.alive or a.energy < a.max_energy or a.frozen_turns > 0 or a.restrain_owner_uid >= 0:
                continue
            if not any(e.alive for e in enemies):
                break
            a.energy = 0.0
            a.ult_stacks += 1
            ults_cast += 1
            _cast_skill(a, a.resolved_ult, allies, enemies, actors, bond_eff, rng, is_ult=True, active_affixes=active_affixes, battle_ctx=battle_ctx)
            if a.kit.name == "花火":
                sp = min(max_sp, sp + 4)
            if a.kit.name == "丹恒·饮月":
                a.enhanced_turns = max(a.enhanced_turns, 1)
            if a.equip.emblem_ult_energy_refund > 0 and not a.kit.is_special_energy:
                a.energy = min(a.max_energy, a.energy + a.equip.emblem_ult_energy_refund)
            if a.kit.enhanced_skill is not None:
                a.enhanced_turns = max(a.enhanced_turns, 2)
            if a.kit.name == "遐蝶":
                for act in actors:
                    if act.kind == "summon" and act.owner_uid == a.uid:
                        act.av = 0.0
            _refill_wave()

    _trigger_ready_ults()

    for _ in range(max_events):
        _refill_wave()
        alive_allies = [a for a in allies if a.alive]
        alive_enemies = [e for e in enemies if e.alive]
        if not alive_allies or not alive_enemies:
            break

        best_av = 1e9
        best_kind = ""
        best_obj: Any = None

        for a in alive_allies:
            if a.av < best_av:
                best_av, best_kind, best_obj = a.av, "ally", a
        for e in alive_enemies:
            if e.av < best_av:
                best_av, best_kind, best_obj = e.av, "enemy", e
        for act in actors:
            if act.kind == "summon":
                owner = next((u for u in alive_allies if u.uid == act.owner_uid), None)
                if owner is None:
                    continue
            if act.av < best_av:
                best_av, best_kind, best_obj = act.av, "actor", act

        if best_obj is None:
            break
        dt = max(0.0, best_av)
        if av_used + dt > av_budget:
            av_used = av_budget
            break
        av_used += dt

        for a in alive_allies:
            a.av = max(0.0, a.av - dt)
        for e in alive_enemies:
            e.av = max(0.0, e.av - dt)
        for act in actors:
            act.av = max(0.0, act.av - dt)

        if best_kind == "ally":
            u: CombatUnit = best_obj
            # Check restraint (Svarog mechanical arm) & freeze
            if u.restrain_owner_uid >= 0:
                holder = next((e for e in enemies if e.uid == u.restrain_owner_uid and e.alive), None)
                if holder is None:
                    u.restrain_owner_uid = -1
                else:
                    u.av = 10000.0 / u.effective_spd()
                    continue
            if u.frozen_turns > 0:
                u.frozen_turns -= 1
                u.av = 10000.0 / u.effective_spd()
                continue

            # Affix: 灼热轰炸 DoT tick on ally turn
            if u.burn_dot_stacks > 0:
                bd = u.max_hp * 0.08 * min(3, u.burn_dot_stacks)
                u.hp = max(1.0, u.hp - bd)
                u.burn_dot_stacks = max(0, u.burn_dot_stacks - 1)

            u.actions_taken += 1
            u.atk_stacks += 1

            # 治疗星徽: heal front team 10% MaxHP on action
            if u.equip.emblem_action_heal_hp > 0:
                ha = u.max_hp * u.equip.emblem_action_heal_hp * u.heal_power
                for a in alive_allies:
                    if a.row == "front":
                        a.hp = min(a.max_hp, a.hp + ha)

            if u.buff_dmg_turns > 0:
                u.buff_dmg_turns -= 1
                if u.buff_dmg_turns == 0:
                    u.buff_dmg_boost = 0.0
            if u.buff_front_turns > 0:
                u.buff_front_turns -= 1
                if u.buff_front_turns == 0:
                    u.buff_front_str = 0.0
            if u.buff_crit_turns > 0:
                u.buff_crit_turns -= 1
                if u.buff_crit_turns == 0:
                    u.buff_crit_rate = 0.0
                    u.buff_crit_dmg = 0.0
            if u.buff_spd_turns > 0:
                u.buff_spd_turns -= 1
                if u.buff_spd_turns == 0:
                    u.buff_spd_pct = 0.0
                    u.buff_spd_flat = 0.0
            if u.buff_dmg_red_turns > 0:
                u.buff_dmg_red_turns -= 1
                if u.buff_dmg_red_turns == 0:
                    u.buff_dmg_red = 0.0
            if u.heal_shield_debuff_turns > 0:
                u.heal_shield_debuff_turns -= 1

            if u.row == "back":
                sk = u.kit.enhanced_skill if (u.enhanced_turns > 0 and u.kit.enhanced_skill is not None) else (u.resolved_skill if (u.resolved_skill.main_mult > 0 or u.resolved_skill.heal_mult > 0 or u.resolved_skill.shield_mult > 0 or u.resolved_skill.dmg_boost > 0) else u.kit.basic)
                _cast_skill(u, sk, allies, enemies, actors, bond_eff, rng, is_ult=False, active_affixes=active_affixes, battle_ctx=battle_ctx)
                if u.kit.name == "星期日" and sk is u.resolved_skill:
                    sp = min(max_sp, sp + 1)
                if u.skill_copy_ready and sk.main_mult > 0:
                    u.skill_copy_ready = False
                    _cast_skill(u, sk, allies, enemies, actors, bond_eff, rng, is_ult=False, active_affixes=active_affixes, battle_ctx=battle_ctx)
                if not u.kit.is_special_energy:
                    u.energy = min(u.max_energy, u.energy + max(20.0, sk.energy_gain) * (1.0 + u.equip.energy_regen_pct))
                else:
                    u.energy = min(u.max_energy, u.energy + 1.0)
            else:
                use_enh = u.always_enhanced or (u.enhanced_turns > 0) or (u.kit.name == "丹恒·饮月" and sp >= 2)
                has_real_enh_sk = (
                    u.kit.enhanced_skill is not None
                    and (u.kit.enhanced_skill.main_mult > 0 or u.kit.enhanced_skill.heal_mult > 0 or u.kit.enhanced_skill.shield_mult > 0 or u.kit.enhanced_skill.dmg_boost > 0)
                )
                if use_enh and has_real_enh_sk and sp >= 1:
                    sk = u.kit.enhanced_skill
                    sp -= 1
                elif use_enh and u.kit.enhanced_basic is not None and u.kit.enhanced_basic.main_mult > 0:
                    sk = u.kit.enhanced_basic
                    if u.kit.name == "丹恒·饮月":
                        if u.enhanced_turns <= 0:
                            sp = max(0, sp - 2)
                    else:
                        sp = min(max_sp, sp + 1)
                elif u.kit.name == "丹恒·饮月" and sp >= 1 and u.kit.enhanced_basic is not None:
                    sk = copy.copy(u.kit.enhanced_basic)
                    sk.main_mult *= 0.72
                    sk.adj_mult *= 0.72
                    sp = max(0, sp - 1)
                elif sp >= 1 and (u.resolved_skill.main_mult > 0 or u.resolved_skill.heal_mult > 0 or u.resolved_skill.shield_mult > 0 or u.resolved_skill.dmg_boost > 0) and (u.kit.is_carry or (u.kit.is_support and (sp >= 2 or u.kit.name in ("星期日", "花火") or not any(a.kit.name == "丹恒·饮月" and a.alive for a in alive_allies))) or (u.kit.is_sustain and min(a.hp / max(1.0, a.max_hp) for a in alive_allies) < 0.78)):
                    sk = u.resolved_skill
                    sp = max(0, sp - max(1, sk.bp_cost))
                else:
                    sk = u.kit.basic
                    sp = min(max_sp, sp + max(1, sk.bp_gain))

                if u.enhanced_turns > 0:
                    u.enhanced_turns -= 1

                _cast_skill(u, sk, allies, enemies, actors, bond_eff, rng, is_ult=False, active_affixes=active_affixes, battle_ctx=battle_ctx)
                if u.skill_copy_ready and sk.main_mult > 0:
                    u.skill_copy_ready = False
                    _cast_skill(u, sk, allies, enemies, actors, bond_eff, rng, is_ult=False, active_affixes=active_affixes, battle_ctx=battle_ctx)
                if not u.kit.is_special_energy:
                    u.energy = min(u.max_energy, u.energy + max(20.0, sk.energy_gain) * (1.0 + u.equip.energy_regen_pct))
                else:
                    u.energy = min(u.max_energy, u.energy + 2.0)

            # 双龙吟 charge
            if bond_eff.dual_dragon_active and ("双龙吟" in u.bonds):
                battle_ctx["dual_dragon_charge"] += 2
                _trigger_dual_dragon()

            # 连击 extra turn
            combo_p = u.base_combo_rate + (bond_eff.combo_extra_turn_chance if "连击" in u.bonds else 0.0)
            if combo_p > 0 and rng.random() < min(0.75, combo_p):
                cur_alive = [e for e in enemies if e.alive]
                if cur_alive:
                    tgt = cur_alive[0]
                    cm = max(1.0, u.resolved_skill.main_mult) * (1.0 + u.equip.emblem_combo_dmg)
                    cd = _calc_damage(u, tgt, cm, live_enemies=len(cur_alive), active_affixes=active_affixes, all_enemies=enemies)
                    dealt = _apply_damage_to_enemy(u, tgt, cd, 15.0, bond_eff, enemies, active_affixes=active_affixes, battle_ctx=battle_ctx)
                    if bond_eff.combo_true_dmg_pct > 0 and tgt.alive:
                        _apply_damage_to_enemy(u, tgt, dealt * bond_eff.combo_true_dmg_pct, 0.0, bond_eff, enemies, active_affixes=active_affixes, battle_ctx=battle_ctx)

            if "云上五骁" in u.bonds:
                for act in actors:
                    if act.kind == "quintet":
                        act.av = max(0.0, act.av * 0.95)

            base_next_av = 10000.0 / u.effective_spd()
            if u.equip.emblem_action_advance > 0:
                base_next_av *= (1.0 - min(0.5, u.equip.emblem_action_advance))
            u.av = base_next_av
            _refill_wave()
            _trigger_ready_ults()

        elif best_kind == "actor":
            act: FieldActor = best_obj
            cur_alive = [e for e in enemies if e.alive]
            if not cur_alive:
                break
            if act.kind == "summon":
                owner = next((u for u in alive_allies if u.uid == act.owner_uid), None)
                if owner is not None:
                    if owner.kit.name == '阿格莱雅':
                        act.spd = max(act.spd, owner.effective_spd() * 1.40)
                    if owner.kit.name == '风堇':
                        for ce in list(cur_alive):
                            fd = _calc_damage(owner, ce, 0.45, scale_stat="hp", live_enemies=len(cur_alive), active_affixes=active_affixes, all_enemies=enemies)
                            _apply_damage_to_enemy(owner, ce, fd, 10.0, bond_eff, enemies, is_fua=True, active_affixes=active_affixes, battle_ctx=battle_ctx)
                        for aa in alive_allies:
                            aa.hp = min(aa.max_hp, aa.hp + owner.max_hp * 0.12 * owner.heal_power)
                    hits = max(1, owner.summon_stacks)
                    sum_scale = 1.0 + 0.18 * bond_eff.summon_power_level
                    for _ in range(min(10, hits)):
                        ce = [e for e in enemies if e.alive]
                        if not ce:
                            break
                        tgt = ce[0]
                        sum_stat = "hp" if (owner.resolved_skill.scale_stat == "hp" or owner.kit.name == "遐蝶") else "atk"
                        if owner.kit.name == "遐蝶":
                            for e_aoe in list(ce):
                                sd = _calc_damage(owner, e_aoe, act.mult * sum_scale, scale_stat="hp", live_enemies=len(ce), active_affixes=active_affixes, all_enemies=enemies)
                                _apply_damage_to_enemy(owner, e_aoe, sd, 10.0, bond_eff, enemies, is_fua=True, active_affixes=active_affixes, battle_ctx=battle_ctx)
                        else:
                            sd = _calc_damage(owner, tgt, act.mult * sum_scale, scale_stat=sum_stat, live_enemies=len(ce), active_affixes=active_affixes, all_enemies=enemies)
                            _apply_damage_to_enemy(owner, tgt, sd, 10.0, bond_eff, enemies, is_fua=True, active_affixes=active_affixes, battle_ctx=battle_ctx)
                            if act.adj_ratio > 0 and len(ce) > 1:
                                _apply_damage_to_enemy(owner, ce[1], sd * act.adj_ratio, 5.0, bond_eff, enemies, is_fua=True, active_affixes=active_affixes, battle_ctx=battle_ctx)
                    owner.summon_stacks = 3
                    if "追忆时耗" in active_affixes:
                        av_used += 5.0
            elif act.kind == "aha":
                ela_allies = [a for a in alive_allies if a.kit.is_elation] or alive_allies[:1]
                for a in ela_allies:
                    m = (a.kit.elation_skill.main_mult if a.kit.elation_skill else 1.6) + a.equip.extra_elation_mult
                    for e in list(cur_alive):
                        ed = _calc_damage(a, e, m * (0.28 + 0.12 * bond_eff.elation_aha_tier), is_elation=True, live_enemies=len(cur_alive), active_affixes=active_affixes, all_enemies=enemies)
                        _apply_damage_to_enemy(a, e, ed, 15.0, bond_eff, enemies, is_elation=True, active_affixes=active_affixes, battle_ctx=battle_ctx)
            elif act.kind == "dot_thorn":
                dot_owner = next((a for a in alive_allies if a.kit.has_dot), alive_allies[0])
                procs = 2 if bond_eff.dot_thorn_extra_proc else 1
                for _ in range(procs):
                    for e in [x for x in enemies if x.alive]:
                        if e.dot_dmg_pool > 0:
                            _apply_damage_to_enemy(dot_owner, e, e.dot_dmg_pool * 0.75, 0.0, bond_eff, enemies, active_affixes=active_affixes, battle_ctx=battle_ctx)
            elif act.kind == "quintet":
                anchor = next((a for a in alive_allies if "云上五骁" in a.bonds), alive_allies[0])
                for e in list(cur_alive):
                    qd = _calc_damage(anchor, e, act.mult * 0.14, live_enemies=len(cur_alive), active_affixes=active_affixes, all_enemies=enemies)
                    _apply_damage_to_enemy(anchor, e, qd, 20.0, bond_eff, enemies, active_affixes=active_affixes, battle_ctx=battle_ctx)
            elif act.kind == "xianzhou_skiff":
                anchor = next((a for a in alive_allies if "仙舟舰队" in a.bonds), alive_allies[0])
                cum = float(battle_ctx.get("xianzhou_cum_dmg", 0.0))
                battle_ctx["xianzhou_cum_dmg"] = 0.0
                if cum > 0.0 and cur_alive:
                    battle_ctx["_in_skiff"] = True
                    per_e = (cum * act.mult) / max(1, len(cur_alive))
                    for e in list(cur_alive):
                        _apply_damage_to_enemy(anchor, e, per_e, 10.0, bond_eff, enemies, active_affixes=active_affixes, battle_ctx=battle_ctx)
                    battle_ctx["_in_skiff"] = False
            elif act.kind == "flame_reaver":
                anchor = next((a for a in alive_allies if "盗火行者" in a.bonds), alive_allies[0])
                for e in list(cur_alive):
                    fd = _calc_damage(anchor, e, act.mult * 0.18, live_enemies=len(cur_alive), active_affixes=active_affixes, all_enemies=enemies)
                    _apply_damage_to_enemy(anchor, e, fd, 25.0, bond_eff, enemies, active_affixes=active_affixes, battle_ctx=battle_ctx)

            act.av = 10000.0 / max(40.0, act.spd)
            _refill_wave()
            _trigger_ready_ults()

        elif best_kind == "enemy":
            e: CombatEnemy = best_obj
            enemy_turns += 1
            e.action_count += 1

            # Affix: 重复熄火 (every 7 enemy turns, allies next attack deals 1 dmg)
            if ("重复熄火" in active_affixes) and (enemy_turns % 7 == 0):
                for a in alive_allies:
                    a.misfire_charges += 1

            # Boss minion_link_dr heal_minions (亚婆离 / 丰饶玄鹿): summoned minions heal boss 4%
            if e.is_summoned_minion and e.alive:
                for b in enemies:
                    if b.alive and b.is_boss and ("亚婆离" in b.name or "丰饶玄鹿" in b.name):
                        b.hp = min(b.max_hp, b.hp + b.max_hp * 0.04)
            if e.is_boss and "杰帕德" in e.name and e.action_count == 2:
                e.shield = max(e.shield, e.max_hp * 0.06)
            if e.is_boss and ("深魇蝗灾" in e.name or "盗火行者" in e.name) and e.action_count % 2 == 1:
                live_cnt_e = sum(1 for x in enemies if x.alive)
                if live_cnt_e < 4:
                    clone = CombatEnemy(
                        uid=900 + enemy_turns,
                        name=("真蛰虫" if "深魇蝗灾" in e.name else "灾厄暗影"),
                        is_boss=False,
                        is_elite=False,
                        max_hp=e.max_hp * 0.008,
                        hp=e.max_hp * 0.008,
                        atk=e.atk * 0.55,
                        defense=e.defense * 0.85,
                        base_spd=e.base_spd * 0.90,
                        max_toughness=60.0,
                        toughness=60.0,
                        weaknesses=e.weaknesses,
                        is_summoned_minion=True,
                        av=10000.0 / max(50.0, e.base_spd * 0.90),
                    )
                    enemies.append(clone)

            # Affix: 紧急止血 (heal 15% on action up to 3 times)
            if e.emergency_heal_left > 0 and e.alive:
                e.emergency_heal_left -= 1
                e.hp = min(e.max_hp, e.hp + e.max_hp * 0.15)

            if e.dot_turns > 0 and e.dot_dmg_pool > 0:
                dot_owner = next((a for a in alive_allies if a.kit.has_dot), alive_allies[0])
                _apply_damage_to_enemy(dot_owner, e, e.dot_dmg_pool, 0.0, bond_eff, enemies, active_affixes=active_affixes, battle_ctx=battle_ctx)
                e.dot_turns -= 1
                if not e.alive:
                    _refill_wave()
                    continue

            if e.vuln_turns > 0:
                e.vuln_turns -= 1
                if e.vuln_turns == 0:
                    e.vuln = bond_eff.enemy_vuln + bond_eff.counter_vuln
            if e.def_shred_turns > 0:
                e.def_shred_turns -= 1
                if e.def_shred_turns == 0:
                    e.def_shred = 0.0
            if e.slow_turns > 0:
                e.slow_turns -= 1
                if e.slow_turns == 0:
                    e.slow_pct = 0.0

            if e.broken_turns > 0:
                e.broken_turns -= 1
                if e.broken_turns == 0:
                    e.toughness = e.max_toughness
                e.av = 10000.0 / e.effective_spd()
                continue

            # Assassin affix penalties on enemy action
            if e.is_time_assassin:
                av_used += 7.0
            if e.is_hp_assassin:
                battle_ctx["extra_team_hp_loss"] = int(battle_ctx.get("extra_team_hp_loss", 0)) + 2

            # Enemy attacks frontline allies
            front_alive = [a for a in alive_allies if a.row == "front"] or alive_allies
            if e.is_boss:
                targets = front_alive
                atk_mult = 1.55 if ("赞达尔" in e.name and e.action_count % 2 == 0) else 1.38
            elif e.is_elite and len(front_alive) >= 2:
                targets = front_alive[:2]
                atk_mult = 0.85
            else:
                weights = [max(10.0, a.kit.taunt) for a in front_alive]
                targets = [rng.choices(front_alive, weights=weights, k=1)[0]]
                atk_mult = 1.00

            ignore_shield = ("ignore_shield_and_burn" in e.boss_archetypes and "死龙" in e.name or "玻吕刻斯" in e.name)

            # Boss control / SP drain mechanics
            if e.is_boss and "control_and_sp_drain" in e.boss_archetypes and e.action_count % 2 == 0:
                if "邪愿莲华主" in e.name:
                    sp = max(0, sp - 1)
                    for a in front_alive:
                        a.av += (10000.0 / a.effective_spd()) * 0.15
                elif "史瓦罗" in e.name:
                    pc = _pick_primary_carry(front_alive)
                    if pc is not None and any(m.alive and m.is_summoned_minion for m in enemies):
                        holder = next(m for m in enemies if m.alive and m.is_summoned_minion)
                        pc.restrain_owner_uid = holder.uid
                elif "诡弈砂金" in e.name:
                    for a in front_alive:
                        if a.resolved_skill.tag != "AoEAttack":
                            a.energy = max(0.0, a.energy - 15.0)
                            if rng.random() < 0.35:
                                a.frozen_turns = max(a.frozen_turns, 1)
                elif "卡芙卡" in e.name or "可可利亚" in e.name or "永在的剧目" in e.name:
                    tgt_c = rng.choice(front_alive)
                    if rng.random() < 0.40:
                        tgt_c.frozen_turns = max(tgt_c.frozen_turns, 1)

            for t in targets:
                if not t.alive:
                    continue
                def_red = 1000.0 / (1000.0 + t.defense)
                dr = min(0.75, t.dmg_reduction + t.buff_dmg_red)
                raw_dmg = e.atk * atk_mult * def_red * (1.0 - dr)

                # Affix: 额外打击 (+8% true dmg per empty equip slot)
                if "额外打击" in active_affixes:
                    empty_slots = max(0, 3 - len(t.equip.raw_names))
                    raw_dmg *= (1.0 + 0.08 * empty_slots)

                if (not ignore_shield) and t.shield > 0:
                    absorbed = min(t.shield, raw_dmg)
                    t.shield -= absorbed
                    raw_dmg -= absorbed
                if raw_dmg > 0:
                    t.hp -= raw_dmg
                    if "永久创伤" in active_affixes:
                        t.max_hp_loss_pct = min(0.60, t.max_hp_loss_pct + 0.08)
                    # Boss: 死龙 DR peeled by ally HP loss
                    if e.dr_layers > 0 and e.dr_break_mode == "ally_hp_loss":
                        e.dr_layers = max(0, e.dr_layers - 1)

                # Affix: 沉重脚步 (delay 8%), 重症难题 (heal/shield -50%), 灼热轰炸 (burn DoT)
                if "沉重脚步" in active_affixes:
                    t.av += (10000.0 / t.effective_spd()) * 0.08
                if "重症难题" in active_affixes:
                    t.heal_shield_debuff_turns = max(t.heal_shield_debuff_turns, 2)
                if "灼热轰炸" in active_affixes:
                    t.burn_dot_stacks = min(3, t.burn_dot_stacks + 1)

                # 反击星徽: advance + dmg stack on hit
                if t.equip.emblem_counter_adv > 0:
                    t.av = max(0.0, t.av * (1.0 - t.equip.emblem_counter_adv))
                    t.counter_stacks = min(10, t.counter_stacks + 1)

                if not t.kit.is_special_energy:
                    t.energy = min(t.max_energy, t.energy + 10.0 * (1.0 + t.equip.energy_regen_pct))

                if t.hp > 0 and t.hp <= t.max_hp * 0.50:
                    for supporter in alive_allies:
                        if supporter.equip.on_low_hp_shield_def > 0 and supporter.low_hp_shield_procs < 3:
                            supporter.low_hp_shield_procs += 1
                            t.shield += supporter.defense * supporter.equip.on_low_hp_shield_def * 0.50

                if (t.kit.has_counter or bond_eff.counter_reflect_mult > 0) and e.alive:
                    cm = max(1.2, bond_eff.counter_reflect_mult * 0.25)
                    cdmg = _calc_damage(t, e, cm, live_enemies=len(alive_enemies), active_affixes=active_affixes, all_enemies=enemies)
                    _apply_damage_to_enemy(t, e, cdmg, 15.0, bond_eff, enemies, is_fua=True, active_affixes=active_affixes, battle_ctx=battle_ctx)
                if t.kit.name == "刃" and t.alive:
                    t.blind_bet_stacks += 1
                    if t.blind_bet_stacks >= 4 and e.alive:
                        t.blind_bet_stacks = 0
                        for ce in [x for x in enemies if x.alive]:
                            bd = _calc_damage(t, ce, 1.30, scale_stat="hp", live_enemies=len(alive_enemies), active_affixes=active_affixes, all_enemies=enemies)
                            _apply_damage_to_enemy(t, ce, bd, 15.0, bond_eff, enemies, is_fua=True, active_affixes=active_affixes, battle_ctx=battle_ctx)
                if t.kit.is_shielder and t.kit.has_followup:
                    t.blind_bet_stacks += 1
                    if t.blind_bet_stacks >= 7:
                        t.blind_bet_stacks = 0
                        for a in alive_allies:
                            a.shield = min(a.max_hp * 0.9, a.shield + t.defense * 0.12 * t.shield_power)
                        if e.alive:
                            _apply_damage_to_enemy(
                                t, e, _calc_damage(t, e, 1.4, scale_stat="def", live_enemies=len(alive_enemies), active_affixes=active_affixes, all_enemies=enemies),
                                20.0, bond_eff, enemies, is_fua=True, active_affixes=active_affixes, battle_ctx=battle_ctx,
                            )

                if t.shield > 0 and e.alive and any("尖刺护盾" in str(n) for n in t.equip.raw_names):
                    ref_dmg = max(1.0, t.defense * 0.65)
                    _apply_damage_to_enemy(t, e, ref_dmg, 0.0, bond_eff, enemies, is_fua=True, active_affixes=active_affixes, battle_ctx=battle_ctx)
                if t.hp <= 0:
                    if t.equip.revive_once and not t.revived:
                        t.revived = True
                        t.hp = t.max_hp * 0.50
                    else:
                        # Real Currency Wars rule: on-field unit heals back and deducts ~25 AV instead of permanent death
                        battle_ctx["revive_downs"] = int(battle_ctx.get("revive_downs", 0)) + 1
                        av_used += 25.0
                        if int(battle_ctx["revive_downs"]) >= 8:
                            t.hp = 0.0
                            t.alive = False
                        else:
                            t.hp = t.max_hp * 0.65

            e.av = 10000.0 / e.effective_spd()
            _trigger_ready_ults()

    remaining_hp = _unique_hp([e for e in enemies if e.alive] + reserve, "hp")
    progress = max(0.0, min(1.0, 1.0 - (remaining_hp / max(1.0, total_enemy_hp))))
    killed = sum(1 for e in enemies if not e.alive)
    ally_deaths = sum(1 for a in allies if not a.alive) + int(battle_ctx.get("revive_downs", 0))
    wiped = (sum(1 for a in allies if not a.alive) == len(allies)) or (int(battle_ctx.get("revive_downs", 0)) >= 8)
    won = (not wiped) and (killed == total_enemies_count)
    total_dmg = sum(a.total_damage_dealt for a in allies)
    return CombatBattleResult(
        won=won,
        av_used=av_used,
        av_budget=av_budget,
        progress=1.0 if won else progress,
        total_damage=total_dmg,
        ally_deaths=ally_deaths,
        wiped=wiped,
        enemies_killed=killed,
        enemies_total=total_enemies_count,
        enemy_turns=enemy_turns,
        ults_cast=ults_cast,
        breaks_triggered=int(battle_ctx.get("breaks", 0)),
        extra_team_hp_loss=int(battle_ctx.get("extra_team_hp_loss", 0)),
    )


def resolve_combat_battle(
    field_units: Sequence[Any],
    active_bonds: Mapping[str, int],
    node_type: str,
    plane: int,
    node_in_plane: int,
    difficulty: Any = "A8_20",
    modifiers: Any = None,
    seed: int = 0,
    extra_enemy_mult: float = 1.0,
    forced_boss_name: str = "",
    account_profile: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    kits = load_all_character_kits()
    rng = random.Random(int(seed) ^ (plane * 7919 + node_in_plane * 104729))

    enemy_diff = initial_enemy_difficulty_for_rank(difficulty)
    team_dps_mult = 1.0
    team_ehp_mult = 1.0
    enemy_hp_mult = float(extra_enemy_mult)
    enemy_atk_mult = 1.0
    enemy_spd_pct = 0.0
    countdown_delta_pct = 0.0
    bond_power_mults: Dict[str, float] = {}
    hp_loss_mult = 1.0
    active_affixes: Set[str] = set()

    diff_str = str(difficulty or "").strip().upper()
    if diff_str.startswith("A8_") and diff_str[3:].isdigit():
        wc_lv = max(1, min(50, int(diff_str[3:])))
        if wc_lv != 20:
            # Anchor A8_20 baseline; match real WC1 (+2103%) -> WC20 (+6119%) -> WC50 (+35705%)
            enemy_hp_mult *= (1.058 ** (wc_lv - 20))
    if modifiers is not None:
        d_val = getattr(modifiers, "enemy_difficulty", None)
        if d_val is not None and int(d_val) > 0:
            enemy_diff = int(d_val)
        if node_type in ("encounter", "boss"):
            enemy_diff = max(1, enemy_diff + int(getattr(modifiers, "encounter_boss_diff_delta", 0) or 0))
        team_dps_mult *= float(getattr(modifiers, "team_dps_mult", 1.0) or 1.0)
        team_dps_mult *= float(getattr(modifiers, "team_power_mult", 1.0) or 1.0)
        team_ehp_mult *= float(getattr(modifiers, "team_ehp_mult", 1.0) or 1.0)
        enemy_hp_mult *= float(getattr(modifiers, "enemy_hp_mult", 1.0) or 1.0)
        enemy_atk_mult *= float(getattr(modifiers, "enemy_atk_mult", 1.0) or 1.0)
        enemy_spd_pct += float(getattr(modifiers, "enemy_speed_pct", 0.0) or 0.0)
        soft = float(getattr(modifiers, "enemy_ehp_soft_mult", 1.0) or 1.0)
        if soft > 1.0:
            enemy_hp_mult *= (1.0 + (soft - 1.0) * 0.35)
        plane_mults = getattr(modifiers, "plane_enemy_mults", None) or {}
        if plane in plane_mults:
            enemy_hp_mult *= float(plane_mults[plane])
        if node_type == "boss":
            enemy_hp_mult *= float(getattr(modifiers, "boss_enemy_mult", 1.0) or 1.0)
            countdown_delta_pct += float(getattr(modifiers, "boss_countdown_delta_pct", 0.0) or 0.0)
        else:
            enemy_hp_mult *= float(getattr(modifiers, "non_boss_enemy_mult", 1.0) or 1.0)
            countdown_delta_pct += float(getattr(modifiers, "combat_countdown_delta_pct", 0.0) or 0.0)
        countdown_delta_pct += float(getattr(modifiers, "countdown_delta_pct", 0.0) or 0.0)
        bond_power_mults = dict(getattr(modifiers, "bond_power_mults", None) or {})
        hp_loss_mult = float(getattr(modifiers, "hp_loss_mult", 1.0) or 1.0)
        active_affixes = {str(x) for x in (getattr(modifiers, "active_affixes", None) or ()) if x}
        halos = getattr(modifiers, "selected_halos", None) or ()
        if any("遇强则强" in str(h) for h in halos):
            bonus = 0.05 * float(enemy_diff // 10)
            for ms in (60, 120, 160):
                if enemy_diff >= ms:
                    bonus *= 2.0
            team_dps_mult *= (1.0 + min(4.0, bonus))

    bond_eff = build_bond_combat_effects(active_bonds, bond_power_mults)

    # Star-scaled bond totals (巡海游侠 / 千星商会: 1/2/3/4★ -> 1x/2x/4x/8x)
    star_mult_map = {1: 1.0, 2: 2.0, 3: 4.0, 4: 8.0}
    ranger_team_bonus = 0.0
    merchant_member_bonus = 0.0
    team_aura_dmg = 0.0
    team_aura_spd = 0.0
    team_aura_fstr = 0.0
    for u in field_units:
        eq = aggregate_unit_equips(getattr(u, "equipped_items", ()) or ())
        team_aura_dmg += eq.team_dmg_boost
        team_aura_spd += eq.team_spd_pct
        team_aura_fstr += eq.team_front_str
        uname = str(getattr(u, "role_name", getattr(u, "name", "")))
        ustar = max(1, min(4, int(getattr(u, "star", 1) or 1)))
        ukit = kits.get(uname)
        ubonds = set(ukit.bonds if ukit else ()) | set(getattr(u, "emblem_bonds", ()) or ())
        if bond_eff.ranger_bonus_per_unit > 0 and "巡海游侠" in ubonds:
            ranger_team_bonus += bond_eff.ranger_bonus_per_unit * star_mult_map[ustar]
        if bond_eff.merchant_lucky_per_unit > 0 and "千星商会" in ubonds:
            merchant_member_bonus += bond_eff.merchant_lucky_per_unit * star_mult_map[ustar]

    total_team_stars = sum(max(1, min(4, int(getattr(u, "star", 1) or 1))) for u in field_units)
    gold_hotel_stars = sum(
        max(1, min(4, int(getattr(u, "star", 1) or 1))) for u in field_units
        if str(getattr(u, "role_name", getattr(u, "name", ""))) in ("白厄", "昔涟", "遐蝶", "万敌")
    )
    if bond_eff.gold_hotel_tier > 0 and gold_hotel_stars > 0:
        dish_bonus = 0.05 * gold_hotel_stars * bond_eff.gold_hotel_tier
        bond_eff.bond_member_front_str["黄金大饭店"] = bond_eff.bond_member_front_str.get("黄金大饭店", 0.0) + dish_bonus
        bond_eff.bond_member_back_str["黄金大饭店"] = bond_eff.bond_member_back_str.get("黄金大饭店", 0.0) + dish_bonus
    if bond_eff.aha_lord_active:
        asc_str = 0.65 if total_team_stars >= 18 else (0.28 if total_team_stars >= 12 else 0.0)
        if asc_str > 0:
            bond_eff.bond_member_front_str["幻乐之主"] = bond_eff.bond_member_front_str.get("幻乐之主", 0.0) + asc_str
            bond_eff.bond_member_back_str["幻乐之主"] = bond_eff.bond_member_back_str.get("幻乐之主", 0.0) + asc_str
    if bond_eff.black_market_active:
        jade_star = max((int(getattr(u, "star", 1) or 1) for u in field_units if str(getattr(u, "role_name", getattr(u, "name", ""))) == "翡翠"), default=1)
        bond_eff.team_dmg_boost += 0.06 * jade_star

    halo_flags = getattr(modifiers, "halo_runtime_flags", {}) or {} if modifiers is not None else {}
    ct_flags = getattr(modifiers, "combat_temp_flags", {}) or {} if modifiers is not None else {}
    front_eidolon_bonus = int(getattr(modifiers, "front_eidolon_bonus", 0) or 0) if modifiers is not None else 0
    gold_held = int(getattr(modifiers, "gold_held_for_combat", 0) or 0) if modifiers is not None else 0
    if ct_flags.get("gold_hoarder") and gold_held > 0:
        team_dps_mult *= (1.0 + min(0.30, gold_held * 0.005))
    star_shift_idx = -1
    if ct_flags.get("temp_1cost_3star"):
        one_costs = [i for i, u in enumerate(field_units) if int(getattr(u, "cost", 1) or 1) == 1]
        if one_costs:
            star_shift_idx = rng.choice(one_costs)
    acct_chars = (account_profile.get("characters") or {}) if isinstance(account_profile, Mapping) else {}

    allies: List[CombatUnit] = []
    ally_cnt = len(field_units)
    for idx, u in enumerate(field_units):
        name = str(getattr(u, "role_name", getattr(u, "name", "")))
        star = 3 if idx == star_shift_idx else int(getattr(u, "star", 1) or 1)
        row = str(getattr(u, "row", "front") or "front")
        equips = tuple(getattr(u, "equipped_items", ()) or ())
        emblems = tuple(getattr(u, "emblem_bonds", ()) or ())
        raw_st = getattr(u, "item_stacks", 0)
        istacks = int(sum(v for v in raw_st.values() if isinstance(v, (int, float)))) if isinstance(raw_st, dict) else int(raw_st or 0)
        unit_dps_mult = team_dps_mult
        # Protagonist Halo unit-specific hooks
        if halo_flags.get("high_pride_giant_role") == name:
            unit_dps_mult *= 2.0
        if halo_flags.get("savior_role") == name:
            unit_dps_mult *= 1.35
        if halo_flags.get("torch_pass_role") == name:
            unit_dps_mult *= 0.01
        elif halo_flags.get("torch_pass_role") and idx == 0:
            unit_dps_mult *= 1.45
        # 7-cost Aeon ☆ Aha ascension
        if bool(getattr(u, "is_aeon_aha", False)):
            unit_dps_mult *= 2.60
        # 脱颖而出: 3-item unit temporarily upgrades 1 item to Privileged
        if ct_flags.get("temp_privilege_3item") and len(equips) >= 3:
            unit_dps_mult *= 1.18
        # Mode-exclusive Eidolon DMG Amp (front_eidolon_bonus + account_profile eidolon)
        u_acct = acct_chars.get(name) if isinstance(acct_chars, Mapping) else None
        eidolon = int(u_acct.get("eidolon", 0) or 0) if isinstance(u_acct, Mapping) else 0
        if row == "front":
            eidolon += front_eidolon_bonus
        if eidolon > 0:
            unit_dps_mult *= (1.0 + 0.08 * min(6, eidolon))
        cu = build_combat_unit(
            uid=idx + 1,
            name=name,
            star=star,
            row=row,
            equipped_items=equips,
            emblem_bonds=emblems,
            bond_eff=bond_eff,
            kits=kits,
            item_stacks=istacks,
            team_aura_dmg=team_aura_dmg,
            team_aura_spd=team_aura_spd,
            team_aura_fstr=team_aura_fstr,
            global_dps_mult=unit_dps_mult,
            global_ehp_mult=team_ehp_mult,
            ranger_team_bonus=min(1.20, ranger_team_bonus),
            merchant_member_bonus=min(0.80, merchant_member_bonus),
            ally_count=ally_cnt,
        )
        allies.append(cu)
    # 杨叔·贝洛伯格机器人: primary carry gets +15% effective speed / action advance
    if ct_flags.get("hypercarry_advance") and allies:
        primary = max(allies, key=lambda a: (a.atk * a.effective_strength(), a.star))
        primary.buff_spd_pct += 0.15

    active_enemies, reserve_enemies = _spawn_enemies(
        plane=plane,
        node_in_plane=node_in_plane,
        node_type=node_type,
        enemy_difficulty=enemy_diff,
        bond_eff=bond_eff,
        rng=rng,
        enemy_hp_mult=enemy_hp_mult,
        enemy_atk_mult=enemy_atk_mult,
        enemy_spd_pct=enemy_spd_pct,
        active_affixes=active_affixes,
        forced_boss_name=forced_boss_name,
    )

    # Real S2 AV countdown budgets: Plane 1 150/180, Plane 2 125/150, Plane 3 100/150 (Reward = no timer)
    pl = max(1, min(3, int(plane)))
    if node_type == "reward":
        base_av = 300.0
    elif node_type == "boss":
        base_av = {1: 180.0, 2: 150.0, 3: 150.0}[pl]
    else:
        base_av = {1: 150.0, 2: 125.0, 3: 100.0}[pl]
    av_budget = max(70.0, base_av * (1.0 + countdown_delta_pct))
    res = run_combat_battle(allies, active_enemies, reserve_enemies, bond_eff, av_budget, rng, active_affixes=active_affixes)

    if res.won:
        hp_loss = res.extra_team_hp_loss
    else:
        # Real S2 defeat base HP loss: P1 5/10, P2 10/15, P3 15/20 + un-cleared % + low-progress penalty
        base_loss = (5 * pl + 5) if node_type == "boss" else (5 * pl)
        unclear_mult = 1.0 + (1.0 - res.progress) * 0.85
        thresh_mult = 1.0
        if (node_type == "boss" and res.progress < 0.33) or (node_type == "encounter" and res.progress < 0.25):
            thresh_mult = 1.65
        hp_loss = max(3, int(round(base_loss * unclear_mult * thresh_mult * hp_loss_mult)))
        if res.wiped:
            hp_loss = int(round(hp_loss * 1.25))
        hp_loss += res.extra_team_hp_loss

    return {
        "won": res.won,
        "hp_loss": hp_loss,
        "progress": res.progress,
        "av_used": res.av_used,
        "av_budget": res.av_budget,
        "team_dps": res.total_damage / max(1.0, res.av_used / 100.0),
        "team_ehp": sum(a.max_hp for a in allies),
        "ally_deaths": res.ally_deaths,
        "wiped": res.wiped,
        "enemy_turns": res.enemy_turns,
        "ults_cast": res.ults_cast,
        "breaks_triggered": res.breaks_triggered,
        "active_bonds": dict(active_bonds),
    }
