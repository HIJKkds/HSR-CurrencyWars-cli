# -*- coding: utf-8 -*-
"""cw_sim - Standalone Currency Wars S2 simulation framework backed by data-driven cw_sim.combat."""
from __future__ import annotations

from cw_sim.agents import DEFAULT_POLICY_DNA, HeuristicSelfPlayAgent, RandomBaselineAgent
from cw_sim.auto_battle import (
    get_difficulty_plane_scale,
    get_enemy_difficulty_scale,
    initial_enemy_difficulty_for_rank,
    resolve_sim_battle,
)
from cw_sim.card_pool import SharedCardPool
from cw_sim.combat import resolve_combat_battle, run_combat_battle
from cw_sim.combat_model import DualAxisCombatModel
from cw_sim.data_loader import SimDataBundle, load_sim_data
from cw_sim.environment import StandaloneCurrencyWarEnv
from cw_sim.schemas import (
    REALISM_PRESETS,
    CharacterSpec,
    CombatReport,
    SimActiveModifiers,
    SimConfig,
    SimMatchSummary,
    SimMineralOrb,
    SimRealismConfig,
    SimRoundTrace,
    SimShopSlot,
    SimUnit,
    resolve_realism_config,
)

__all__ = [
    "CharacterSpec",
    "CombatReport",
    "DEFAULT_POLICY_DNA",
    "DualAxisCombatModel",
    "HeuristicSelfPlayAgent",
    "REALISM_PRESETS",
    "RandomBaselineAgent",
    "SharedCardPool",
    "SimActiveModifiers",
    "SimConfig",
    "SimDataBundle",
    "SimMatchSummary",
    "SimMineralOrb",
    "SimRealismConfig",
    "SimRoundTrace",
    "SimShopSlot",
    "SimUnit",
    "StandaloneCurrencyWarEnv",
    "get_difficulty_plane_scale",
    "get_enemy_difficulty_scale",
    "initial_enemy_difficulty_for_rank",
    "load_sim_data",
    "resolve_combat_battle",
    "resolve_realism_config",
    "resolve_sim_battle",
    "run_combat_battle",
]
