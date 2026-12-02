# -*- coding: utf-8 -*-
"""
autochess/sim - 货币战争无头运营/宏观博弈仿真测试框架
"""
from sim.calibrator import evaluate_community_benchmarks, load_community_samples
from sim.card_pool import SharedCardPool
from sim.combat_evaluator import CombatEvaluator
from sim.data_loader import CharacterSpec, SimDataBundle, load_sim_data
from sim.environment import CurrencyWarSimEnv
from sim.policy_adapter import RealPolicySimAgent
from sim.runner import aggregate_summaries, compare_configs, run_simulation_batch
from sim.schemas import (
    SimActiveModifiers,
    SimConfig,
    SimMatchSummary,
    SimRoundTrace,
    SimShopSlot,
    SimUnit,
)

__all__ = [
    "CharacterSpec",
    "CombatEvaluator",
    "CurrencyWarSimEnv",
    "RealPolicySimAgent",
    "SharedCardPool",
    "SimActiveModifiers",
    "SimConfig",
    "SimDataBundle",
    "SimMatchSummary",
    "SimRoundTrace",
    "SimShopSlot",
    "SimUnit",
    "aggregate_summaries",
    "compare_configs",
    "evaluate_community_benchmarks",
    "load_community_samples",
    "load_sim_data",
    "run_simulation_batch",
]
