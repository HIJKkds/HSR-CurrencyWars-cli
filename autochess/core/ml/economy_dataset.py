# -*- coding: utf-8 -*-
"""core/ml/economy_dataset.py - cw_sim self-play economy trajectory collector with AWR outcome weighting."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
for _p in (str(PROJECT_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.ml.feature_extractor import (
    ECONOMY_ACTIONS,
    ECONOMY_FEATURE_NAMES,
    extract_economy_macro_features,
)
from cw_sim.agents import DEFAULT_POLICY_DNA, HeuristicSelfPlayAgent
from cw_sim.combat_model import DualAxisCombatModel
from cw_sim.data_loader import SimDataBundle, load_sim_data
from cw_sim.environment import StandaloneCurrencyWarEnv
from cw_sim.schemas import SimConfig, SimMatchSummary

ACTION_HOLD_CLOSE = ECONOMY_ACTIONS.index("hold_close")
ACTION_BUY_EXP = ECONOMY_ACTIONS.index("buy_exp")
ACTION_REFRESH_SHOP = ECONOMY_ACTIONS.index("refresh_shop")
ACTION_OPEN_SHOP = ECONOMY_ACTIONS.index("open_shop")
ACTION_BUY_CARD = ECONOMY_ACTIONS.index("buy_card")

DEFAULT_ECONOMY_OUT_PATH = PROJECT_ROOT / "data" / "ml" / "economy_trajectories.npz"

# Diverse economy archetypes spanning healthy econ, low-HP stabilization, pair reroll, and tempo push.
ECONOMY_ARCHETYPES: Dict[str, Dict[str, float]] = {
    "balanced_smart": {
        "interest_floor_early": 30.0,
        "interest_floor_mid": 40.0,
        "interest_floor_late": 10.0,
        "panic_hp_threshold": 36.0,
        "exp_aggressiveness": 0.62,
        "roll_aggressiveness": 0.55,
        "roll_before_exp_hp": 42.0,
        "roll_before_exp_star": 1.45,
        "pair_roll_bonus": 0.35,
        "buy_threshold": 115.0,
        "exp_cap_p1": 6.0,
        "exp_cap_p2": 8.0,
        "exp_cap_p3": 9.0,
    },
    "low_hp_stabilizer": {
        "interest_floor_early": 20.0,
        "interest_floor_mid": 20.0,
        "interest_floor_late": 0.0,
        "panic_hp_threshold": 45.0,
        "exp_aggressiveness": 0.56,
        "roll_aggressiveness": 0.72,
        "roll_before_exp_hp": 48.0,
        "roll_before_exp_star": 1.55,
        "pair_roll_bonus": 0.50,
        "buy_threshold": 110.0,
        "exp_cap_p1": 6.0,
        "exp_cap_p2": 8.0,
        "exp_cap_p3": 9.0,
    },
    "fast_8_econ": {
        "interest_floor_early": 30.0,
        "interest_floor_mid": 50.0,
        "interest_floor_late": 20.0,
        "panic_hp_threshold": 30.0,
        "exp_aggressiveness": 0.78,
        "roll_aggressiveness": 0.45,
        "roll_before_exp_hp": 34.0,
        "roll_before_exp_star": 1.30,
        "pair_roll_bonus": 0.25,
        "buy_threshold": 118.0,
        "exp_cap_p1": 6.0,
        "exp_cap_p2": 8.0,
        "exp_cap_p3": 10.0,
    },
    "pair_reroll_tempo": {
        "interest_floor_early": 10.0,
        "interest_floor_mid": 20.0,
        "interest_floor_late": 0.0,
        "panic_hp_threshold": 42.0,
        "exp_aggressiveness": 0.48,
        "roll_aggressiveness": 0.80,
        "roll_before_exp_hp": 48.0,
        "roll_before_exp_star": 1.70,
        "pair_roll_bonus": 0.65,
        "buy_threshold": 108.0,
        "exp_cap_p1": 5.0,
        "exp_cap_p2": 8.0,
        "exp_cap_p3": 9.0,
    },
    "greedy_50_interest": {
        "interest_floor_early": 40.0,
        "interest_floor_mid": 50.0,
        "interest_floor_late": 20.0,
        "panic_hp_threshold": 28.0,
        "exp_aggressiveness": 0.70,
        "roll_aggressiveness": 0.50,
        "roll_before_exp_hp": 35.0,
        "roll_before_exp_star": 1.35,
        "pair_roll_bonus": 0.20,
        "buy_threshold": 122.0,
        "exp_cap_p1": 6.0,
        "exp_cap_p2": 8.0,
        "exp_cap_p3": 9.0,
    },
    "aggressive_push": {
        "interest_floor_early": 0.0,
        "interest_floor_mid": 10.0,
        "interest_floor_late": 0.0,
        "panic_hp_threshold": 35.0,
        "exp_aggressiveness": 0.88,
        "roll_aggressiveness": 0.55,
        "roll_before_exp_hp": 30.0,
        "roll_before_exp_star": 1.25,
        "pair_roll_bonus": 0.25,
        "buy_threshold": 112.0,
        "exp_cap_p1": 6.0,
        "exp_cap_p2": 8.0,
        "exp_cap_p3": 10.0,
    },
}

PRESSURE_REGIMES: Tuple[Tuple[str, str, Dict[str, Any]], ...] = (
    ("realistic", "realistic", {}),
    ("harsh", "harsh", {}),
    ("harsh_245", "harsh", {"enemy_ehp_soft_mult": 2.45}),
    ("harsh_285", "harsh", {"enemy_ehp_soft_mult": 2.85}),
)


def compute_env_board_stats(env: Any, agent: Optional[HeuristicSelfPlayAgent] = None, plane: int = 1) -> Dict[str, Any]:
    """Extract board/bench star quality, pair count, carry star, and deployable bench count from cw_sim env."""
    field_units = list(getattr(env, "field_units", ()) or ())
    bench_units = list(getattr(env, "bench_units", ()) or ())
    field_names = {u.role_name for u in field_units}
    deployable_bench = sum(1 for u in bench_units if u.role_name not in field_names)
    avg_board_star = (
        sum(max(1, int(u.star)) for u in field_units) / float(len(field_units))
        if field_units else 1.0
    )
    one_star_counts: Dict[str, int] = {}
    max_star_by_role: Dict[str, int] = {}
    for u in field_units + bench_units:
        rn = u.role_name
        st = max(1, int(u.star))
        max_star_by_role[rn] = max(max_star_by_role.get(rn, 0), st)
        if st == 1:
            one_star_counts[rn] = one_star_counts.get(rn, 0) + 1
    pair_count = sum(1 for rn, cnt in one_star_counts.items() if cnt >= 2 and max_star_by_role.get(rn, 1) < 3)

    primary_carry_star = 1
    if agent is not None and field_units:
        try:
            pc = agent._get_primary_carry_unit(env, plane=plane)
            if pc is not None:
                primary_carry_star = max(1, int(pc.star))
        except Exception:
            primary_carry_star = max((int(u.star) for u in field_units), default=1)
    elif field_units:
        primary_carry_star = max((int(u.star) for u in field_units), default=1)

    return {
        "deployable_bench_count": deployable_bench,
        "avg_board_star": avg_board_star,
        "primary_carry_star": primary_carry_star,
        "pair_count": pair_count,
    }


def _perturb_profile(base: Mapping[str, float], rng: random.Random, jitter: float = 0.12) -> Dict[str, float]:
    out = dict(base)
    bounds = {
        "interest_floor_early": (0.0, 50.0),
        "interest_floor_mid": (0.0, 50.0),
        "interest_floor_late": (0.0, 30.0),
        "panic_hp_threshold": (18.0, 58.0),
        "exp_aggressiveness": (0.15, 0.95),
        "roll_aggressiveness": (0.15, 0.95),
        "roll_before_exp_hp": (20.0, 62.0),
        "roll_before_exp_star": (1.10, 1.85),
        "pair_roll_bonus": (0.0, 0.80),
        "buy_threshold": (98.0, 132.0),
    }
    for k, (lo, hi) in bounds.items():
        if k in out:
            span = hi - lo
            out[k] = round(max(lo, min(hi, float(out[k]) + rng.gauss(0.0, span * jitter))), 3)
    return out


class EconomyTrajectoryCollectorAgent(HeuristicSelfPlayAgent):
    """Instrumented cw_sim agent that logs 26-dim macro economy decisions for v2.1 training."""

    def __init__(self, econ_profile: Mapping[str, float], archetype: str = "balanced_smart") -> None:
        dna = dict(DEFAULT_POLICY_DNA)
        for k in ("buy_threshold", "interest_floor_early", "interest_floor_mid", "panic_hp_threshold",
                  "exp_aggressiveness", "roll_aggressiveness"):
            if k in econ_profile:
                dna[k] = float(econ_profile[k])
        super().__init__(dna=dna)
        self.econ_profile = dict(econ_profile)
        self.archetype = str(archetype)
        self.steps: List[Dict[str, Any]] = []

    def _build_macro(
        self,
        env: Any,
        *,
        stage_id: str,
        plane: int,
        node_type: str,
        shop_open: bool,
        round_shop_opened: bool,
        best_margin: float = 0.0,
        good_count: int = 0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        stats = compute_env_board_stats(env, self, plane=plane)
        exp_cost = int(env.bundle.economy.get("buy_exp_cost", 4))
        eff_reroll = 0 if env.modifiers.free_refreshes_banked > 0 else int(env.refresh_cost)
        is_boss = node_type in ("boss", "final") or stage_id in ("1-7", "2-7", "3-7", "3-8")
        is_enc = node_type == "encounter"
        vec = extract_economy_macro_features(
            gold=int(env.gold),
            hp=int(env.hp),
            stage_plane=int(plane),
            stage_code=str(stage_id),
            current_pop=int(env.current_pop),
            max_pop=int(env.max_pop),
            max_level=int(env.max_level),
            exp_cost=exp_cost,
            reroll_cost=eff_reroll,
            bench_count=len(env.bench_units),
            deployable_bench_count=int(stats["deployable_bench_count"]),
            avg_board_star=float(stats["avg_board_star"]),
            primary_carry_star=int(stats["primary_carry_star"]),
            pair_count=int(stats["pair_count"]),
            is_boss_or_final=is_boss,
            is_encounter=is_enc,
            shop_open=shop_open,
            round_shop_opened=round_shop_opened,
            shop_best_card_margin=best_margin,
            shop_buyable_good_count=good_count,
        )
        return vec, stats

    def _log_step(self, vec: np.ndarray, action_id: int, mask: Sequence[float], round_index: int, plane: int) -> None:
        self.steps.append({
            "x": vec.astype(np.float32, copy=True),
            "y": int(action_id),
            "mask": np.asarray(mask, dtype=np.float32),
            "round_index": int(round_index),
            "plane": int(plane),
        })

    def act_prep(self, env: Any, *, stage_id: str, plane: int, node_type: str) -> List[str]:
        acts: List[str] = []
        self._excluded_equip_roles.clear()
        acts.extend(self._optimize_board(env, plane))
        self._update_main_bond(env)

        prof = self.econ_profile
        buy_thresh = float(prof.get("buy_threshold", self.dna["buy_threshold"]))
        is_final = (plane == 3 and env.round_index >= len(env.bundle.stage_flow) - 2) or stage_id in ("3-7", "3-8")
        panic = (env.hp <= float(prof.get("panic_hp_threshold", 35.0))) or is_final
        if panic:
            gold_floor = 0
        elif plane == 1:
            gold_floor = int(prof.get("interest_floor_early", 20.0))
        elif plane == 2:
            gold_floor = int(prof.get("interest_floor_mid", 30.0))
        else:
            gold_floor = int(prof.get("interest_floor_late", 10.0))

        exp_cost = int(env.bundle.economy.get("buy_exp_cost", 4))
        eff_reroll = 0 if env.modifiers.free_refreshes_banked > 0 else int(env.refresh_cost)

        # Prep-phase decision: whether to enter shop at start of round
        prep_vec, prep_stats = self._build_macro(
            env, stage_id=stage_id, plane=plane, node_type=node_type,
            shop_open=False, round_shop_opened=False,
        )
        skip_opening_save = (
            plane == 1 and env.round_index <= 2 and env.current_pop >= 3
            and env.current_pop >= env.max_pop and env.gold < 10 and eff_reroll > 0
        )
        enter_shop = (not skip_opening_save) and (
            env.gold >= 1 or eff_reroll == 0 or env.current_pop < env.max_pop
        )
        self._log_step(
            prep_vec,
            ACTION_OPEN_SHOP if enter_shop else ACTION_HOLD_CLOSE,
            [1.0, 0.0, 0.0, 1.0, 0.0],
            env.round_index,
            plane,
        )

        if enter_shop:
            for _ in range(env.config.max_shop_steps_per_round):
                if getattr(env, "prep_budget_exhausted", False):
                    break
                self._update_main_bond(env)
                field_names = {u.role_name for u in env.field_units}
                avail_slots = [
                    s for s in env.shop_slots
                    if not s.purchased and not getattr(s, "ocr_missed", False) and s.cost <= env.gold
                ]
                st_step = self._build_env_state(env, plane)
                scored_slots: List[Tuple[float, Any]] = [
                    (self._score_role(s.role_name, env, plane=plane, _state=st_step), s)
                    for s in avail_slots
                ]
                scored_slots.sort(key=lambda x: x[0], reverse=True)
                need_pop = env.current_pop + len(env.bench_units) < env.max_pop
                good_slots = [
                    (sc, s) for sc, s in scored_slots
                    if (sc >= buy_thresh or (s.role_name in field_names and sc >= buy_thresh - 20.0) or (need_pop and s.cost <= 2))
                ]
                best_margin = ((scored_slots[0][0] - buy_thresh) / 35.0) if scored_slots else -0.5

                # Evaluate buy vs hold when good shop cards exist
                if good_slots:
                    shop_vec, _ = self._build_macro(
                        env, stage_id=stage_id, plane=plane, node_type=node_type,
                        shop_open=True, round_shop_opened=True,
                        best_margin=best_margin, good_count=len(good_slots),
                    )
                    top_sc, top_slot = good_slots[0]
                    breaks_int = (
                        (not panic) and env.gold >= 10 and (env.gold // 10) > ((env.gold - top_slot.cost) // 10)
                        and env.gold <= gold_floor + 5
                    )
                    must_buy = (top_sc >= buy_thresh + 22.0) or (top_slot.role_name in field_names) or need_pop
                    should_buy_card = (not breaks_int) or must_buy
                    can_e = 1.0 if (not is_final and env.level < env.max_level and env.gold >= exp_cost) else 0.0
                    eff_r = 0 if env.modifiers.free_refreshes_banked > 0 else int(env.refresh_cost)
                    can_r = 1.0 if env.gold >= eff_r else 0.0
                    if should_buy_card:
                        bought_any = False
                        st_dirty = False
                        for sc, slot in good_slots:
                            if getattr(env, "prep_budget_exhausted", False):
                                break
                            if slot.cost > env.gold:
                                continue
                            if st_dirty:
                                st_step = self._build_env_state(env, plane)
                                st_dirty = False
                            if len(env.bench_units) >= env.config.bench_size and not env.can_immediate_merge(slot.role_name):
                                worst_b = min(env.bench_units, key=lambda u: self._score_unit(u, env, plane=plane, _state=st_step))
                                if sc > self._score_unit(worst_b, env, plane=plane, _state=st_step) + 12.0:
                                    env.sell_unit(worst_b.uid)
                                    acts.append(f"sell:{worst_b.role_name}")
                                    st_dirty = True
                                else:
                                    continue
                            if env.buy_shop_slot(slot.slot_idx):
                                acts.append(f"buy:{slot.role_name}")
                                bought_any = True
                                st_dirty = True
                                acts.extend(self._optimize_board(env, plane))
                        if bought_any:
                            self._log_step(shop_vec, ACTION_BUY_CARD, [1.0, can_e, can_r, 0.0, 1.0], env.round_index, plane)
                            continue
                    else:
                        self._log_step(shop_vec, ACTION_HOLD_CLOSE, [1.0, can_e, can_r, 0.0, 1.0], env.round_index, plane)
                        break

                # Macro economy decision: buy_exp vs refresh_shop vs hold_close
                eff_r = 0 if env.modifiers.free_refreshes_banked > 0 else int(env.refresh_cost)
                can_exp = (not is_final) and (env.level < env.max_level) and (env.gold >= exp_cost)
                can_ref = (env.gold >= eff_r)
                macro_vec, stats = self._build_macro(
                    env, stage_id=stage_id, plane=plane, node_type=node_type,
                    shop_open=True, round_shop_opened=True,
                    best_margin=min(0.0, best_margin), good_count=0,
                )
                mask = [1.0, 1.0 if can_exp else 0.0, 1.0 if can_ref else 0.0, 0.0, 0.0]

                # Free refresh always taken unless urgent exp with full bench waiting
                if eff_r == 0 and can_ref:
                    if env.refresh_shop(free=False):
                        self._log_step(macro_vec, ACTION_REFRESH_SHOP, mask, env.round_index, plane)
                        acts.append("refresh")
                        continue

                exp_cap = int(prof.get(f"exp_cap_p{plane}", 8.0))
                if plane == 3 and env.hp >= 48 and float(stats["avg_board_star"]) >= 1.40:
                    exp_cap = max(exp_cap, 9)
                avg_star = float(stats["avg_board_star"])
                pairs = int(stats["pair_count"])
                bench_wait = int(stats["deployable_bench_count"]) > 0 and env.current_pop >= env.max_pop
                roll_hp_thresh = float(prof.get("roll_before_exp_hp", 42.0))
                roll_star_thresh = float(prof.get("roll_before_exp_star", 1.45))

                prefer_roll_first = bool(
                    is_final
                    or env.level >= exp_cap
                    or (env.hp <= roll_hp_thresh and env.level >= 5 and (avg_star < roll_star_thresh or not bench_wait))
                    or (pairs >= 2 and avg_star < roll_star_thresh and env.level >= 6 and env.hp <= 65)
                )

                eff_exp_floor = 0 if (bench_wait and env.hp <= 45) else gold_floor
                want_exp = (
                    can_exp
                    and (env.gold - exp_cost >= eff_exp_floor)
                    and (env.level < exp_cap or (plane == 3 and env.level < 9 and env.hp >= 42 and env.gold >= 24))
                    and (env.rng.random() < float(prof.get("exp_aggressiveness", 0.62)) or env.level < 5 or bench_wait or (plane == 3 and env.level == 8 and env.hp >= 48))
                )
                roll_prob = min(0.98, float(prof.get("roll_aggressiveness", 0.55)) + (float(prof.get("pair_roll_bonus", 0.35)) if pairs >= 2 else 0.0))
                eff_roll_floor = 0 if (panic or (env.hp <= roll_hp_thresh and avg_star < roll_star_thresh)) else gold_floor
                want_roll = (
                    can_ref
                    and (env.gold - eff_r >= eff_roll_floor)
                    and (panic or prefer_roll_first or env.level >= 7 or env.rng.random() < roll_prob)
                )

                chosen = ACTION_HOLD_CLOSE
                if prefer_roll_first:
                    if want_roll and env.refresh_shop(free=False):
                        chosen = ACTION_REFRESH_SHOP
                        acts.append("refresh")
                    elif want_exp and env.buy_exp():
                        chosen = ACTION_BUY_EXP
                        acts.append(f"buy_exp:Lv{env.level}")
                        acts.extend(self._optimize_board(env, plane))
                else:
                    if want_exp and env.buy_exp():
                        chosen = ACTION_BUY_EXP
                        acts.append(f"buy_exp:Lv{env.level}")
                        acts.extend(self._optimize_board(env, plane))
                    elif want_roll and env.refresh_shop(free=False):
                        chosen = ACTION_REFRESH_SHOP
                        acts.append("refresh")

                self._log_step(macro_vec, chosen, mask, env.round_index, plane)
                if chosen == ACTION_HOLD_CLOSE:
                    break

        acts.extend(self._optimize_board(env, plane))
        gold_before_sell = int(env.gold)
        if plane >= 2 and env.bench_units and not getattr(env, "prep_budget_exhausted", False):
            primary_carry = self._get_primary_carry_unit(env, plane=plane)
            if primary_carry is not None:
                for bu in list(env.bench_units):
                    if getattr(env, "prep_budget_exhausted", False):
                        break
                    sp_b = env.bundle.characters.get(bu.role_name)
                    if sp_b is not None and not bu.equipped_items and self._is_unrelated_pure_carry(bu.role_name, sp_b, primary_carry):
                        if env.sell_unit(bu.uid):
                            acts.append(f"sell_unrel_carry:{bu.role_name}")

        # Post-shop prep decision (teaches when NOT to re-open shop vs when newly gained gold justifies re-open)
        post_vec, _ = self._build_macro(
            env, stage_id=stage_id, plane=plane, node_type=node_type,
            shop_open=False, round_shop_opened=True,
        )
        gained = int(env.gold) - gold_before_sell
        reopen_worth = (
            gained >= 2 and (
                (panic and env.gold >= 4)
                or (env.gold - exp_cost >= gold_floor and env.level < int(prof.get(f"exp_cap_p{plane}", 8.0)))
            )
        )
        self._log_step(
            post_vec,
            ACTION_OPEN_SHOP if reopen_worth else ACTION_HOLD_CLOSE,
            [1.0, 0.0, 0.0, 1.0, 0.0],
            env.round_index,
            plane,
        )

        acts.extend(self._manage_equipment(env, plane))
        return acts


_WORKER_BUNDLE_CACHE: Dict[str, Tuple[SimDataBundle, DualAxisCombatModel]] = {}


def _collect_chunk_worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    data_dir = str(payload.get("data_dir") or "")
    cached = _WORKER_BUNDLE_CACHE.get(data_dir)
    if cached is None:
        b = load_sim_data(Path(data_dir)) if data_dir else load_sim_data()
        cached = (b, DualAxisCombatModel(b))
        _WORKER_BUNDLE_CACHE[data_dir] = cached
    bundle, cm = cached

    episodes_out: List[Dict[str, Any]] = []
    for job in payload["jobs"]:
        seed = int(job["seed"])
        archetype = str(job["archetype"])
        regime_name = str(job["regime_name"])
        realism = str(job["realism"])
        realism_overrides = dict(job.get("realism_overrides") or {})
        rng = random.Random(seed * 31 + 17)
        prof = _perturb_profile(ECONOMY_ARCHETYPES[archetype], rng, jitter=0.10)
        agent = EconomyTrajectoryCollectorAgent(prof, archetype=archetype)
        cfg = SimConfig(
            difficulty="A8_20",
            seed=seed,
            record_traces=True,
            realism=realism,
            realism_overrides=realism_overrides,
        )
        env = StandaloneCurrencyWarEnv(cfg, bundle=bundle, combat_model=cm)
        summary: SimMatchSummary = env.run_episode(agent)
        # Compute match fitness
        cleared_v = 1.0 if summary.cleared else 0.0
        sss_v = 1.0 if summary.rank_grade == "SSS" else 0.0
        surv_ratio = float(summary.rounds_played) / float(max(1, len(bundle.stage_flow)))
        ep_fitness = (
            cleared_v * 55.0 + sss_v * 20.0 + float(summary.final_hp) * 0.40
            + float(summary.wins) * 0.70 + surv_ratio * 15.0
        )
        trace_by_round = {int(t.round_index): t for t in (summary.traces or ())}
        step_x: List[np.ndarray] = []
        step_y: List[int] = []
        step_m: List[np.ndarray] = []
        step_ret: List[float] = []
        step_plane: List[int] = []
        for st in agent.steps:
            t = trace_by_round.get(int(st["round_index"]))
            next_bonus = 0.0
            if t is not None and t.combat is not None:
                next_bonus = (6.0 if t.combat.won else -4.0) - 0.30 * float(t.combat.hp_loss)
            step_x.append(st["x"])
            step_y.append(st["y"])
            step_m.append(st["mask"])
            step_ret.append(ep_fitness + next_bonus)
            step_plane.append(int(st["plane"]))
        episodes_out.append({
            "seed": seed,
            "archetype": archetype,
            "regime": regime_name,
            "cleared": bool(summary.cleared),
            "final_hp": int(summary.final_hp),
            "fitness": float(ep_fitness),
            "exp_buys": int(summary.total_exp_buys),
            "refreshes": int(summary.total_refreshes),
            "X": np.stack(step_x, axis=0) if step_x else np.zeros((0, len(ECONOMY_FEATURE_NAMES)), dtype=np.float32),
            "y": np.asarray(step_y, dtype=np.int64),
            "mask": np.stack(step_m, axis=0) if step_m else np.zeros((0, len(ECONOMY_ACTIONS)), dtype=np.float32),
            "ret": np.asarray(step_ret, dtype=np.float32),
            "plane": np.asarray(step_plane, dtype=np.int32),
        })
    return {"episodes": episodes_out}


def apply_interest_awareness_shaping(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
) -> np.ndarray:
    """Smooth AWR interest-efficiency weight shaping on the 26-dim macro economy dataset.

    Teaches the neural economy head to naturally prefer interest preservation when HP is
    healthy (hp >= 55) and gold is still building (< 50) in planes 1-2, while keeping full
    aggression for low-HP stabilization (hp < 45), 50+ surplus gold, plane 3, or boss/final.
    """
    out = np.asarray(w, dtype=np.float32).copy()
    if X.ndim != 2 or X.shape[1] < 24 or len(out) != len(X):
        return out
    _idx = {name: i for i, name in enumerate(MACRO_FEATURE_NAMES)}
    gold_norm = X[:, _idx.get("gold_norm", 0)]
    excess_int = X[:, _idx.get("excess_above_interest", 3)]
    free_ref = X[:, _idx.get("free_refresh_avail", 7)] > 0.5
    hp_norm = X[:, _idx.get("hp_norm", 8)]
    plane_12 = X[:, _idx.get("stage_plane_norm", 11)] <= 0.70
    not_boss = X[:, _idx.get("is_boss_or_final", 14)] < 0.75
    no_free_pop = X[:, _idx.get("has_free_pop_slot", 16)] < 0.5
    shop_open = X[:, _idx.get("shop_open", 22)] > 0.5
    round_opened = X[:, _idx.get("round_shop_opened", 23)] > 0.5

    healthy_mid = (hp_norm >= 0.55) & plane_12 & not_boss

    # 1) Healthy HP + low/mid gold (< 50): gently prefer interest preservation over blind rerolls
    m_low_roll = healthy_mid & shop_open & (~free_ref) & (gold_norm < 0.60) & (y == ACTION_REFRESH_SHOP)
    out[m_low_roll] *= 0.25
    m_mid_break_roll = (
        healthy_mid & shop_open & (~free_ref)
        & (gold_norm >= 0.60) & (gold_norm < 1.0) & (excess_int < 0.30)
        & (y == ACTION_REFRESH_SHOP)
    )
    out[m_mid_break_roll] *= 0.25

    m_low_hold = healthy_mid & shop_open & (~free_ref) & (gold_norm < 0.60) & (y == ACTION_HOLD_CLOSE)
    out[m_low_hold] *= 1.75
    m_mid_hold = healthy_mid & shop_open & (~free_ref) & (gold_norm >= 0.60) & (gold_norm < 1.0) & (excess_int < 0.30) & (y == ACTION_HOLD_CLOSE)
    out[m_mid_hold] *= 1.75

    m_exp_break = healthy_mid & shop_open & (gold_norm < 1.0) & (excess_int < 0.40) & (y == ACTION_BUY_EXP)
    out[m_exp_break] *= 0.65

    # 2) Above 50-gold interest cap (>= 52g): spend surplus above 50 on EXP / rolling instead of over-hoarding
    m_surplus_spend = shop_open & (gold_norm >= 1.04) & ((y == ACTION_BUY_EXP) | (y == ACTION_REFRESH_SHOP))
    out[m_surplus_spend] *= 1.35
    m_surplus_hold = shop_open & (gold_norm >= 1.04) & (y == ACTION_HOLD_CLOSE)
    out[m_surplus_hold] *= 0.65

    # 3) Low-HP stabilization (hp <= 35, gold >= 10): keep crisp urgency to roll/spend rather than dying with gold
    m_low_hp_roll = shop_open & (hp_norm <= 0.35) & (gold_norm >= 0.20) & (y == ACTION_REFRESH_SHOP)
    out[m_low_hp_roll] *= 1.40
    m_low_hp_hold = shop_open & (hp_norm <= 0.35) & (gold_norm >= 0.20) & (y == ACTION_HOLD_CLOSE)
    out[m_low_hp_hold] *= 0.70

    # 4) Prep phase reopen_shop after small gold gain at healthy HP & < 40g
    m_reopen_waste = healthy_mid & (~shop_open) & round_opened & no_free_pop & (gold_norm < 0.80) & (y == ACTION_OPEN_SHOP)
    out[m_reopen_waste] *= 0.45
    m_reopen_hold = healthy_mid & (~shop_open) & round_opened & no_free_pop & (gold_norm < 0.80) & (y == ACTION_HOLD_CLOSE)
    out[m_reopen_hold] *= 1.35

    return np.clip(out, 0.05, 12.0).astype(np.float32)


def collect_economy_dataset(
    *,
    episodes: int = 960,
    base_seed: int = 10000,
    workers: int = 8,
    val_ratio: float = 0.15,
    awr_beta: float = 0.85,
    out_path: Path = DEFAULT_ECONOMY_OUT_PATH,
) -> Dict[str, Any]:
    """Run diverse cw_sim matches, apply AWR outcome filtering/weighting, and save train/val .npz."""
    t0 = time.perf_counter()
    archetype_names = list(ECONOMY_ARCHETYPES.keys())
    jobs: List[Dict[str, Any]] = []
    for i in range(int(episodes)):
        arch = archetype_names[i % len(archetype_names)]
        reg_name, realism, overrides = PRESSURE_REGIMES[(i // len(archetype_names)) % len(PRESSURE_REGIMES)]
        jobs.append({
            "seed": int(base_seed) + i,
            "archetype": arch,
            "regime_name": reg_name,
            "realism": realism,
            "realism_overrides": overrides,
        })

    n_workers = max(1, min(int(workers or 1), os.cpu_count() or 1, len(jobs)))
    chunks: List[List[Dict[str, Any]]] = [[] for _ in range(n_workers)]
    for idx, j in enumerate(jobs):
        chunks[idx % n_workers].append(j)
    payloads = [{"jobs": ch, "data_dir": ""} for ch in chunks if ch]

    all_eps: List[Dict[str, Any]] = []
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for part in pool.map(_collect_chunk_worker, payloads):
                all_eps.extend(part["episodes"])
    else:
        for p in payloads:
            all_eps.extend(_collect_chunk_worker(p)["episodes"])

    # Compute bucket (regime, plane) return baselines for AWR advantage
    bucket_rets: Dict[Tuple[str, int], List[float]] = defaultdict(list)
    arch_stats: Dict[str, Dict[str, float]] = defaultdict(lambda: {"n": 0.0, "cleared": 0.0, "hp": 0.0, "fitness": 0.0})
    for ep in all_eps:
        st = arch_stats[ep["archetype"]]
        st["n"] += 1.0
        st["cleared"] += 1.0 if ep["cleared"] else 0.0
        st["hp"] += float(ep["final_hp"])
        st["fitness"] += float(ep["fitness"])
        for pl, rv in zip(ep["plane"].tolist(), ep["ret"].tolist()):
            bucket_rets[(ep["regime"], int(pl))].append(float(rv))

    bucket_mean_std: Dict[Tuple[str, int], Tuple[float, float]] = {}
    for bk, vals in bucket_rets.items():
        arr = np.asarray(vals, dtype=np.float32)
        bucket_mean_std[bk] = (float(arr.mean()), max(1.0, float(arr.std())))

    # Deterministic seed split (train vs val strictly by match seed)
    all_eps.sort(key=lambda e: int(e["seed"]))
    val_mod = max(2, int(round(1.0 / max(0.05, float(val_ratio)))))

    tr_X, tr_y, tr_m, tr_w = [], [], [], []
    va_X, va_y, va_m, va_w = [], [], [], []
    kept_steps = 0
    total_steps = 0

    for idx, ep in enumerate(all_eps):
        is_val = (idx % val_mod == 0)
        X = ep["X"]
        y = ep["y"]
        m = ep["mask"]
        ret = ep["ret"]
        pl = ep["plane"]
        n_s = len(y)
        total_steps += n_s
        if n_s == 0:
            continue
        reg = ep["regime"]
        cleared = bool(ep["cleared"])
        adv = np.zeros((n_s,), dtype=np.float32)
        for j in range(n_s):
            mu, sd = bucket_mean_std[(reg, int(pl[j]))]
            adv[j] = (float(ret[j]) - mu) / sd

        # Outcome filtering: keep top/positive-advantage or cleared trajectories
        keep = (adv >= -0.05) | (cleared and (adv >= -0.35))
        if not np.any(keep):
            continue
        kept_steps += int(np.sum(keep))
        w = np.clip(np.exp(float(awr_beta) * np.clip(adv[keep], -1.5, 2.5)), 0.25, 6.0).astype(np.float32)
        if is_val:
            va_X.append(X[keep])
            va_y.append(y[keep])
            va_m.append(m[keep])
            va_w.append(w)
        else:
            tr_X.append(X[keep])
            tr_y.append(y[keep])
            tr_m.append(m[keep])
            tr_w.append(w)

    X_train = np.concatenate(tr_X, axis=0).astype(np.float32)
    y_train = np.concatenate(tr_y, axis=0).astype(np.int64)
    mask_train = np.concatenate(tr_m, axis=0).astype(np.float32)
    w_train = np.concatenate(tr_w, axis=0).astype(np.float32)

    X_val = np.concatenate(va_X, axis=0).astype(np.float32)
    y_val = np.concatenate(va_y, axis=0).astype(np.int64)
    mask_val = np.concatenate(va_m, axis=0).astype(np.float32)
    w_val = np.concatenate(va_w, axis=0).astype(np.float32)

    # Gentle inverse-sqrt class-frequency balancing on training weights (capped [0.55, 2.2])
    counts = np.bincount(y_train, minlength=len(ECONOMY_ACTIONS)).astype(np.float32)
    mean_c = float(np.mean(counts[counts > 0])) if np.any(counts > 0) else 1.0
    cls_scale = np.ones((len(ECONOMY_ACTIONS),), dtype=np.float32)
    for cid in range(len(ECONOMY_ACTIONS)):
        if counts[cid] > 0:
            cls_scale[cid] = float(np.clip(math.sqrt(mean_c / float(counts[cid])), 0.55, 2.20))
    w_train = (w_train * cls_scale[y_train]).astype(np.float32)
    w_train = apply_interest_awareness_shaping(X_train, y_train, w_train)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        X_train=X_train, y_train=y_train, mask_train=mask_train, w_train=w_train,
        X_val=X_val, y_val=y_val, mask_val=mask_val, w_val=w_val,
    )

    arch_summary = {
        k: {
            "episodes": int(v["n"]),
            "clear_rate": round(v["cleared"] / max(1.0, v["n"]), 4),
            "avg_hp": round(v["hp"] / max(1.0, v["n"]), 2),
            "avg_fitness": round(v["fitness"] / max(1.0, v["n"]), 2),
        }
        for k, v in sorted(arch_stats.items())
    }
    tr_dist = {ECONOMY_ACTIONS[i]: int(counts[i]) for i in range(len(ECONOMY_ACTIONS))}
    va_counts = np.bincount(y_val, minlength=len(ECONOMY_ACTIONS))
    va_dist = {ECONOMY_ACTIONS[i]: int(va_counts[i]) for i in range(len(ECONOMY_ACTIONS))}

    return {
        "out_path": str(out_path),
        "episodes": int(episodes),
        "total_steps": int(total_steps),
        "kept_steps": int(kept_steps),
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "train_action_dist": tr_dist,
        "val_action_dist": va_dist,
        "class_balance_scale": {ECONOMY_ACTIONS[i]: round(float(cls_scale[i]), 3) for i in range(len(ECONOMY_ACTIONS))},
        "archetype_summary": arch_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Collect cw_sim self-play economy trajectories with AWR weighting")
    p.add_argument("--episodes", type=int, default=960)
    p.add_argument("--base-seed", type=int, default=10000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=str, default=str(DEFAULT_ECONOMY_OUT_PATH))
    args = p.parse_args(argv)
    rep = collect_economy_dataset(
        episodes=args.episodes, base_seed=args.base_seed, workers=args.workers, out_path=Path(args.out),
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
