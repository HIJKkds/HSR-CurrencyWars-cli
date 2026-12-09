# -*- coding: utf-8 -*-
"""cw_sim/combat/equip_registry.py - Data-driven parser for all Currency Wars S2 items, emblems & codex."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from .schemas import EquipModifiers

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EQUIP_PATH = _REPO_ROOT / "cw_sim" / "data" / "equipment.json"

_ITEM_CACHE: Optional[Dict[str, EquipModifiers]] = None


def _parse_item_desc(name: str, desc: str) -> EquipModifiers:
    """Parse real numeric stats & combat hooks directly from equipment.json description."""
    m = EquipModifiers(raw_names=(name,))
    d = str(desc or "")
    if not d:
        return m

    # Basic & direct stat modifiers
    for pat, attr in [
        (r"(?:前/后台强度|前后台强度)(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "both_str"),
        (r"前台强度(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "front_str_pct"),
        (r"后台强度(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "back_str_pct"),
        (r"伤害增幅(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "dmg_boost"),
        (r"造成的伤害提高\s*([0-9]+(?:\.[0-9]+)?)%", "dmg_boost"),
        (r"生命上限(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "hp_pct"),
        (r"生命增幅(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "hp_pct"),
        (r"防御力(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "def_pct"),
        (r"速度增幅(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "spd_pct"),
        (r"速度(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "spd_pct"),
        (r"速度(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)\s*点", "spd_flat"),
        (r"幸运一击率(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "lucky_rate"),
        (r"幸运一击伤害(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "lucky_dmg"),
        (r"击破效率(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "break_eff"),
        (r"击破(?:特攻|伤害)(?:增幅)?(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "break_dmg"),
        (r"初始能量\s*([0-9]+(?:\.[0-9]+)?)", "init_energy"),
        (r"能量恢复效率(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "energy_regen_pct"),
        (r"伤害减免(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "dmg_reduction"),
        (r"受到的伤害降低\s*([0-9]+(?:\.[0-9]+)?)%", "dmg_reduction"),
        (r"治疗量(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "heal_boost"),
        (r"护盾量(?:提高)?\s*([0-9]+(?:\.[0-9]+)?)%", "shield_boost"),
    ]:
        hit = re.search(pat, d)
        if not hit:
            continue
        val = float(hit.group(1))
        if attr in ("spd_flat", "init_energy"):
            setattr(m, attr, getattr(m, attr) + val)
        elif attr == "both_str":
            if "每存在1名敌人" in d or "每点【身高】" in d:
                continue
            m.front_str_pct += val / 100.0
            m.back_str_pct += val / 100.0
        else:
            # Avoid double-counting conditional ally/per-unit buffs into self static stats
            if "使其前台强度提高" in d and attr == "front_str_pct":
                continue
            if "使装备者的幸运一击率提高" in d and "每次施放终结技" in d and attr == "lucky_rate":
                continue
            if "每有10点速度" in d and attr in ("front_str_pct", "back_str_pct"):
                continue
            if "每有1个友方目标" in d and attr == "dmg_boost":
                continue
            if "连击的额外回合中" in d and attr == "dmg_boost":
                continue
            if "受到敌方目标攻击后" in d and attr == "dmg_boost":
                continue
            setattr(m, attr, getattr(m, attr) + val / 100.0)

    # Dynamic hooks parsed directly from real item text
    ms = re.search(r"每有\s*10\s*点速度[^。]*?([0-9.]+)%\s*前台强度[^。]*?([0-9.]+)%\s*后台强度", d)
    if ms:
        m.spd_to_front_str = float(ms.group(1)) / 100.0
        m.spd_to_back_str = float(ms.group(2)) / 100.0

    mu = re.search(r"每次施放终结技[^。]*?幸运一击率提高\s*([0-9.]+)%", d)
    if mu:
        m.ult_lucky_rate_stack = float(mu.group(1)) / 100.0

    ml = re.search(r"生命值降低至[^。]*?50%[^。]*?([0-9.]+)%\s*防御力的护盾", d)
    if ml:
        m.on_low_hp_shield_def = float(ml.group(1)) / 100.0

    mi = re.search(r"对我方目标施放技能[^。]*?前台强度提高\s*([0-9.]+)%", d)
    if mi:
        m.on_skill_ally_front_str = float(mi.group(1)) / 100.0
        mr = re.search(r"([0-9.]+)%\s*伤害减免", d)
        if mr:
            m.on_skill_ally_dmg_red = float(mr.group(1)) / 100.0

    mv = re.search(r"受到的伤害提高\s*([0-9.]+)%", d)
    if mv:
        m.on_hit_vuln = float(mv.group(1)) / 100.0
    md = re.search(r"防御力降低\s*([0-9.]+)%", d)
    if md:
        m.on_hit_def_shred = float(md.group(1)) / 100.0

    if any(k in d for k in ("我方全体", "同排角色", "相邻我方")):
        mt_dmg = re.search(r"(?:我方全体|同排|相邻)[^。]*?(?:伤害增幅|造成的伤害提高)\s*([0-9.]+)%", d)
        if mt_dmg:
            m.team_dmg_boost = float(mt_dmg.group(1)) / 100.0
        mt_spd = re.search(r"(?:我方全体|同排|相邻)[^。]*?速度(?:增幅)?(?:提高)?\s*([0-9.]+)%", d)
        if mt_spd:
            m.team_spd_pct = float(mt_spd.group(1)) / 100.0
        mt_str = re.search(r"(?:我方全体|同排|相邻)[^。]*?前台强度(?:提高)?\s*([0-9.]+)%", d)
        if mt_str:
            m.team_front_str = float(mt_str.group(1)) / 100.0

    if any(k in d for k in ("每次攻击", "每次施放", "每回合")):
        ma_str = re.search(r"(?:前台强度|攻击力|伤害增幅)(?:提高)?\s*([0-9.]+)%", d)
        if ma_str and m.ult_lucky_rate_stack <= 0:
            m.on_attack_str_stack = min(0.12, float(ma_str.group(1)) / 100.0)
        ma_spd = re.search(r"速度(?:提高)?\s*([0-9.]+)%", d)
        if ma_spd:
            m.on_attack_spd_stack = min(0.08, float(ma_spd.group(1)) / 100.0)

    m_ex = re.search(r"生命值低于\s*([0-9.]+)%[^。]*?(?:直接消灭|斩杀)", d)
    if m_ex:
        m.execute_hp_pct = float(m_ex.group(1)) / 100.0
    if "无法战斗" in d and ("回复" in d or "免疫" in d):
        m.revive_once = True
    m_ela = re.search(r"([0-9.]+)%[^。]*?欢愉伤害", d)
    if m_ela:
        m.extra_elation_mult = float(m_ela.group(1)) / 100.0

    # Emblem-specific mechanics parsed from real equipment.json text
    m_dot = re.search(r"([0-9.]+)%\s*攻击力的[^。]*?持续伤害", d)
    if m_dot:
        m.emblem_dot_mult = float(m_dot.group(1)) / 100.0
    m_aheal = re.search(r"行动时为我方全体前台回复等同于装备者生命上限\s*([0-9.]+)%", d)
    if m_aheal:
        m.emblem_action_heal_hp = float(m_aheal.group(1)) / 100.0
    m_pen = re.search(r"每存在\s*1\s*名敌人[^。]*?前/后台强度提高\s*([0-9.]+)%", d)
    if m_pen:
        m.emblem_per_enemy_str = float(m_pen.group(1)) / 100.0
    m_uref = re.search(r"施放终结技后固定恢复\s*([0-9.]+)\s*点能量", d)
    if m_uref:
        m.emblem_ult_energy_refund = float(m_uref.group(1))
    m_adv = re.search(r"行动后行动提前\s*([0-9.]+)%", d)
    if m_adv:
        m.emblem_action_advance = float(m_adv.group(1)) / 100.0
    m_cb = re.search(r"获得\s*([0-9.]+)%\s*基础【连击率】", d)
    if m_cb:
        m.emblem_combo_rate = float(m_cb.group(1)) / 100.0
    m_cbd = re.search(r"连击的额外回合中造成的伤害提高\s*([0-9.]+)%", d)
    if m_cbd:
        m.emblem_combo_dmg = float(m_cbd.group(1)) / 100.0
    m_pa = re.search(r"每有\s*1\s*个友方目标[^。]*?造成的伤害提高\s*([0-9.]+)%", d)
    if m_pa:
        m.emblem_per_ally_dmg = float(m_pa.group(1)) / 100.0
    if "受到敌方目标攻击后" in d and "行动提前" in d:
        m_ca = re.search(r"行动提前\s*([0-9.]+)%", d)
        m_cd = re.search(r"造成的伤害提高\s*([0-9.]+)%", d)
        if m_ca:
            m.emblem_counter_adv = float(m_ca.group(1)) / 100.0
        if m_cd:
            m.emblem_counter_dmg = float(m_cd.group(1)) / 100.0
    m_ish = re.search(r"为我方全体前台提供等同于装备者\s*([0-9.]+)%\s*防御力的护盾", d)
    if m_ish:
        m.emblem_init_shield_def = float(m_ish.group(1)) / 100.0
    m_shd = re.search(r"护盾强度\*([0-9.]+)%\s*的伤害增幅", d)
    if m_shd:
        m.emblem_shield_to_dmg = float(m_shd.group(1)) / 100.0
    m_ht = re.search(r"每点【身高】提高装备者\s*([0-9.]+)%", d)
    if m_ht:
        m.emblem_height_str = float(m_ht.group(1)) / 100.0

    # Special wealth gems (红钻 / 蓝钻 / 财富宝钻)
    if name == "财富宝钻":
        m.front_str_pct = max(m.front_str_pct, 0.25)
        m.back_str_pct = max(m.back_str_pct, 0.25)
        m.hp_pct = max(m.hp_pct, 0.20)
        m.spd_pct = max(m.spd_pct, 0.12)
    elif name in ("红钻", "蓝钻"):
        m.front_str_pct = max(m.front_str_pct, 0.10)
        m.back_str_pct = max(m.back_str_pct, 0.10)

    return m


def _add_mods(dst: EquipModifiers, src: EquipModifiers) -> None:
    dst.front_str_pct += src.front_str_pct
    dst.back_str_pct += src.back_str_pct
    dst.dmg_boost += src.dmg_boost
    dst.hp_pct += src.hp_pct
    dst.def_pct += src.def_pct
    dst.spd_pct += src.spd_pct
    dst.spd_flat += src.spd_flat
    dst.lucky_rate += src.lucky_rate
    dst.lucky_dmg += src.lucky_dmg
    dst.break_eff += src.break_eff
    dst.break_dmg += src.break_dmg
    dst.init_energy += src.init_energy
    dst.energy_regen_pct += src.energy_regen_pct
    dst.dmg_reduction += src.dmg_reduction
    dst.heal_boost += src.heal_boost
    dst.shield_boost += src.shield_boost
    dst.spd_to_front_str += src.spd_to_front_str
    dst.spd_to_back_str += src.spd_to_back_str
    dst.ult_lucky_rate_stack += src.ult_lucky_rate_stack
    dst.on_low_hp_shield_def = max(dst.on_low_hp_shield_def, src.on_low_hp_shield_def)
    dst.on_skill_ally_front_str += src.on_skill_ally_front_str
    dst.on_skill_ally_dmg_red += src.on_skill_ally_dmg_red
    dst.on_hit_vuln += src.on_hit_vuln
    dst.on_hit_def_shred += src.on_hit_def_shred
    dst.team_dmg_boost += src.team_dmg_boost
    dst.team_spd_pct += src.team_spd_pct
    dst.team_front_str += src.team_front_str
    dst.on_attack_spd_stack += src.on_attack_spd_stack
    dst.on_attack_str_stack += src.on_attack_str_stack
    dst.execute_hp_pct = max(dst.execute_hp_pct, src.execute_hp_pct)
    dst.thorns_mult += src.thorns_mult
    dst.revive_once = dst.revive_once or src.revive_once
    dst.extra_elation_mult += src.extra_elation_mult
    dst.emblem_dot_mult += src.emblem_dot_mult
    dst.emblem_action_heal_hp += src.emblem_action_heal_hp
    dst.emblem_per_enemy_str += src.emblem_per_enemy_str
    dst.emblem_ult_energy_refund += src.emblem_ult_energy_refund
    dst.emblem_action_advance += src.emblem_action_advance
    dst.emblem_combo_rate += src.emblem_combo_rate
    dst.emblem_combo_dmg += src.emblem_combo_dmg
    dst.emblem_per_ally_dmg += src.emblem_per_ally_dmg
    dst.emblem_counter_adv += src.emblem_counter_adv
    dst.emblem_counter_dmg += src.emblem_counter_dmg
    dst.emblem_init_shield_def += src.emblem_init_shield_def
    dst.emblem_shield_to_dmg += src.emblem_shield_to_dmg
    dst.emblem_height_str += src.emblem_height_str


def load_item_registry() -> Dict[str, EquipModifiers]:
    global _ITEM_CACHE
    if _ITEM_CACHE is not None:
        return _ITEM_CACHE

    doc = json.loads(_EQUIP_PATH.read_text(encoding="utf-8"))
    reg: Dict[str, EquipModifiers] = {}

    # 1. Base items (8)
    base_items = doc.get("base_items") or {}
    for name, info in base_items.items():
        m = _parse_item_desc(name, str(info.get("description") or ""))
        if name == "折叠小刀" and m.front_str_pct == 0:
            m.front_str_pct = 0.10
        elif name == "量产型装甲" and m.hp_pct == 0:
            m.hp_pct = 0.10
            m.def_pct = 0.10
        elif name == "轮滑鞋" and m.spd_pct == 0 and m.spd_flat == 0:
            m.spd_pct = 0.08
        reg[name] = m

    # 2. Advanced items (36): inherit component base stats + own passive
    adv_items = doc.get("advanced_items") or {}
    for name, info in adv_items.items():
        m = _parse_item_desc(name, str(info.get("description") or ""))
        for comp in (info.get("components") or ()):
            if comp in reg:
                _add_mods(m, reg[comp])
        reg[name] = m

    # 3. Emblems (21)
    emblems = doc.get("emblems") or {}
    for name, info in emblems.items():
        m = _parse_item_desc(name, str(info.get("description") or ""))
        reg[name] = m

    # 4. Codex items (179: meals, special modules, gems, hacker mods, etc.)
    for entry in (doc.get("codex") or ()):
        if not isinstance(entry, dict):
            continue
        cname = str(entry.get("name") or "").strip()
        if not cname or cname in reg:
            continue
        reg[cname] = _parse_item_desc(cname, str(entry.get("description") or ""))

    for gem in ("财富宝钻", "红钻", "蓝钻"):
        if gem not in reg:
            reg[gem] = _parse_item_desc(gem, "")

    _ITEM_CACHE = reg
    return reg


def aggregate_unit_equips(item_names: Iterable[str]) -> EquipModifiers:
    reg = load_item_registry()
    names = tuple(str(x) for x in (item_names or ()) if x)
    total = EquipModifiers(raw_names=names)
    for nm in names:
        # Handle BOTH suffix '·特权' (produced by environment.py) and prefix '特权·'
        clean = nm.replace("·特权", "").replace("特权·", "").strip()
        mod = reg.get(nm) or reg.get(clean)
        if mod is not None:
            _add_mods(total, mod)
            if "特权" in nm:
                total.front_str_pct += mod.front_str_pct * 0.35
                total.back_str_pct += mod.back_str_pct * 0.35
                total.dmg_boost += mod.dmg_boost * 0.35
                total.hp_pct += mod.hp_pct * 0.35
                total.spd_pct += mod.spd_pct * 0.25
    return total
