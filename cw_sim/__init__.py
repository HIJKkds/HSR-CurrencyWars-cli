# -*- coding: utf-8 -*-
"""
cw_sim - 独立货币战争仿真测试与模型自我迭代框架（100% 脱离 autochess 运行，纯 Python 标准库）
"""
from cw_sim.agents import DEFAULT_POLICY_DNA, HeuristicSelfPlayAgent, RandomBaselineAgent
from cw_sim.calibrator import evaluate_calibration_suite
from cw_sim.card_pool import SharedCardPool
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
from cw_sim.self_iterate import (
    fit_model_from_episodes,
    realism_from_intensity,
    run_self_iteration,
    update_difficulty_intensity,
)
from cw_sim.self_play import (
    aggregate_summaries,
    compare_dna,
    evolve_policy_dna,
    export_self_play_dataset,
    run_batch,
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
    "aggregate_summaries",
    "compare_dna",
    "evaluate_calibration_suite",
    "evolve_policy_dna",
    "export_self_play_dataset",
    "fit_model_from_episodes",
    "load_sim_data",
    "realism_from_intensity",
    "resolve_realism_config",
    "run_batch",
    "run_self_iteration",
    "update_difficulty_intensity",
]
