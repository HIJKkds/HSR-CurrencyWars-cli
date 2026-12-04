# -*- coding: utf-8 -*-
"""Compact smoke & mechanics regression suite for cw_sim."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_load_and_run_episode():
    from cw_sim.agents import HeuristicSelfPlayAgent
    from cw_sim.data_loader import load_sim_data
    from cw_sim.environment import SimConfig, SimEnvironment

    bundle = load_sim_data()
    assert len(bundle.characters) >= 50 and len(bundle.bond_tiers) >= 20
    env = SimEnvironment(bundle, SimConfig(difficulty="standard", seed=42))
    agent = HeuristicSelfPlayAgent()
    rounds = 0
    while not env.done and rounds < 40:
        env.step_round(agent)
        rounds += 1
    assert env.done and rounds > 0


def test_combat_and_guide_prior_and_cli():
    from cw_sim.combat_model import CombatModel
    from cw_sim.data_loader import load_sim_data
    from cw_sim.guide_prior import build_guide_structure_prior

    bundle = load_sim_data()
    assert CombatModel(bundle) is not None
    assert callable(build_guide_structure_prior)
    res = subprocess.run([sys.executable, "-m", "cw_sim.cli", "--help"], cwd=str(ROOT), capture_output=True, text=True, timeout=15)
    assert res.returncode == 0
