# -*- coding: utf-8 -*-
"""
core/season/_manager/dataset_builder.py - Tier-1 静态羁绊与角色底表构建器
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from core.season.dynamic_schema import (
    StaticChampionData,
    StaticSynergyDefinition,
    SynergyTierDefinition,
    SynergyTierQuality,
)
from core.season.schema import PositioningMode, SeasonManifest


def build_static_synergy_dataset(
    manifest: SeasonManifest,
) -> Tuple[Dict[str, StaticSynergyDefinition], Dict[str, StaticChampionData]]:
    """基于 SeasonManifest 动态构建 Tier-1 静态底表"""
    bond_members: Dict[str, List[str]] = {b_name: [] for b_name in manifest.bonds}
    champions: Dict[str, StaticChampionData] = {}
    pos_map = {
        PositioningMode.FRONT_ONLY: "front",
        PositioningMode.BACK_ONLY: "back",
        PositioningMode.DUAL_ROLE: "flex",
    }

    for char_name, c_cfg in manifest.characters.items():
        c_bonds = list(c_cfg.multi_bonds)
        if c_cfg.independent_bond and c_cfg.independent_bond not in c_bonds:
            c_bonds.append(c_cfg.independent_bond)
        for b_name in c_bonds:
            if b_name in bond_members:
                bond_members[b_name].append(char_name)
        champions[char_name] = StaticChampionData(
            char_id=c_cfg.char_id,
            name=c_cfg.name,
            cost=min(7, max(1, int(c_cfg.cost))),
            bonds=c_bonds,
            preferred_position=pos_map.get(c_cfg.position_mode, "flex"),
        )

    synergies: Dict[str, StaticSynergyDefinition] = {}
    for bond_name, b_cfg in manifest.bonds.items():
        bps = sorted({int(x) for x in b_cfg.breakpoints if int(x) > 0})
        if not bps:
            bps = [1] if b_cfg.category == "INDEPENDENT" else [2, 4, 6]
        tier_defs: Dict[int, SynergyTierDefinition] = {}
        total_bps = len(bps)
        for idx, req in enumerate(bps, start=1):
            if total_bps == 1:
                quality = SynergyTierQuality.GOLD
            elif idx == 1:
                quality = SynergyTierQuality.BRONZE
            elif idx == total_bps:
                quality = SynergyTierQuality.PRISMATIC if total_bps >= 4 else SynergyTierQuality.GOLD
            elif idx == 2:
                quality = SynergyTierQuality.SILVER
            elif idx == 3:
                quality = SynergyTierQuality.GOLD
            else:
                quality = SynergyTierQuality.PRISMATIC
            tier_defs[idx] = SynergyTierDefinition(
                tier_level=idx,
                required_count=req,
                quality=quality,
            )
        synergies[bond_name] = StaticSynergyDefinition(
            synergy_id=b_cfg.bond_id,
            name=bond_name,
            breakpoints=bps,
            member_character_ids=bond_members.get(bond_name, []),
            tier_definitions=tier_defs,
        )

    return synergies, champions
