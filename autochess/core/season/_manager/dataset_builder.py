"""core/season/_manager/dataset_builder.py - Tier-1 静态羁绊与角色底表构建器"""
from __future__ import annotations
from typing import Dict, List, Tuple
from core.season.dynamic_schema import StaticChampionData, StaticSynergyDefinition, SynergyTierDefinition, SynergyTierQuality
from core.season.schema import PositioningMode, SeasonManifest
_POS_MAP = {PositioningMode.FRONT_ONLY: "front", PositioningMode.BACK_ONLY: "back", PositioningMode.DUAL_ROLE: "flex"}
def _tier_quality(idx: int, total: int) -> SynergyTierQuality:
    if total == 1: return SynergyTierQuality.GOLD
    if idx == 1: return SynergyTierQuality.BRONZE
    if idx == total: return SynergyTierQuality.PRISMATIC if total >= 4 else SynergyTierQuality.GOLD
    if idx == 2: return SynergyTierQuality.SILVER
    if idx == 3: return SynergyTierQuality.GOLD
    return SynergyTierQuality.PRISMATIC
def build_static_synergy_dataset(manifest: SeasonManifest) -> Tuple[Dict[str, StaticSynergyDefinition], Dict[str, StaticChampionData]]:
    """基于 SeasonManifest 动态构建 Tier-1 静态底表"""
    bond_members: Dict[str, List[str]] = {b_name: [] for b_name in manifest.bonds}; champions: Dict[str, StaticChampionData] = {}
    for char_name, c_cfg in manifest.characters.items():
        c_bonds = list(c_cfg.multi_bonds)
        if c_cfg.independent_bond and c_cfg.independent_bond not in c_bonds: c_bonds.append(c_cfg.independent_bond)
        for b_name in c_bonds:
            if b_name in bond_members: bond_members[b_name].append(char_name)
        champions[char_name] = StaticChampionData( char_id=c_cfg.char_id, name=c_cfg.name, cost=min(7, max(1, int(c_cfg.cost))), bonds=c_bonds, preferred_position=_POS_MAP.get(c_cfg.position_mode, "flex"))
    synergies: Dict[str, StaticSynergyDefinition] = {}
    for bond_name, b_cfg in manifest.bonds.items():
        bps = sorted({int(x) for x in b_cfg.breakpoints if int(x) > 0})
        if not bps: bps = [1] if b_cfg.category == "INDEPENDENT" else [2, 4, 6]
        total_bps = len(bps)
        tier_defs = {idx: SynergyTierDefinition(tier_level=idx, required_count=req, quality=_tier_quality(idx, total_bps)) for idx, req in enumerate(bps, start=1)}
        synergies[bond_name] = StaticSynergyDefinition( synergy_id=b_cfg.bond_id, name=bond_name, breakpoints=bps, member_character_ids=bond_members.get(bond_name, []), tier_definitions=tier_defs)
    return synergies, champions
