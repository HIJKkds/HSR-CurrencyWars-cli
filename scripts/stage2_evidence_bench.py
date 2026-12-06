# -*- coding: utf-8 -*-
"""Stage-2 evidence bench: forced-carry and bond-locked A8_20 rollouts.

Produces hard counter-evidence for the distilled knowledge file:
  * carry_forced  : "if this role MUST be the single absolute main carry, what clear rate does A8_20 give?"
  * bond_locked   : "if the main bond is forced to X, what clear rate does A8_20 give?"  (trap bonds vs proven bonds)

Usage (repo root):
  python scripts/stage2_evidence_bench.py --run-dir cw_sim/outputs/llm_stage2_run --episodes 120
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cw_sim.agents import DEFAULT_POLICY_DNA, HeuristicSelfPlayAgent  # noqa: E402
from cw_sim.data_loader import load_sim_data  # noqa: E402
from cw_sim.environment import SimConfig, SimEnvironment  # noqa: E402


def _wilson_lb(wins: int, total: int, z: float = 1.28) -> float:
    import math

    if total <= 0:
        return 0.0
    p = wins / float(total)
    center = p + z * z / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return round(max(0.0, (center - margin) / (1.0 + z * z / total)), 4)


class _CarryForcedAgent(HeuristicSelfPlayAgent):
    """Force one role to be the single absolute main carry (buy / deploy / keep it)."""

    def __init__(self, target: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._target = target

    def _score_role(self, role_name: str, env: Any, *, plane: int, _state: Optional[Any] = None) -> float:
        base = super()._score_role(role_name, env, plane=plane, _state=_state)
        return base + (70.0 if role_name == self._target else 0.0)

    def _is_unrelated_pure_carry(self, role_name: str, spec: Any, primary_carry: Any) -> bool:
        if role_name == self._target:
            return False
        return super()._is_unrelated_pure_carry(role_name, spec, primary_carry)

    def _get_primary_carry_unit(self, env: Any, *, plane: int, _state: Optional[Any] = None) -> Optional[Any]:
        st = _state if (_state is not None and _state.plane == int(plane)) else self._build_env_state(env, plane)
        for unit in st.units:
            if unit.role_name == self._target:
                self.locked_carry = self._target
                return unit
        return super()._get_primary_carry_unit(env, plane=plane, _state=st)


class _BondLockedAgent(HeuristicSelfPlayAgent):
    """Force the main bond (shopping / strategy / halo steering) to one bond."""

    def __init__(self, bond: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._forced_bond = bond

    def _update_main_bond(self, env: Any) -> None:
        super()._update_main_bond(env)
        if self._forced_bond:
            self.main_bond = self._forced_bond


def _run_episodes(agent_factory, *, episodes: int, base_seed: int, bundle: Any, config_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    wins = 0
    sss = 0
    hp_total = 0.0
    rounds_total = 0
    grades: Dict[str, int] = {}
    for i in range(int(episodes)):
        cfg = SimConfig(seed=int(base_seed) + i, **config_kwargs)
        env = SimEnvironment(bundle, cfg)
        summary = env.run_episode(agent_factory())
        wins += 1 if summary.cleared else 0
        sss += 1 if str(summary.rank_grade) == "SSS" else 0
        hp_total += float(summary.final_hp)
        rounds_total += int(summary.rounds_played)
        grades[str(summary.rank_grade)] = grades.get(str(summary.rank_grade), 0) + 1
    n = max(1, int(episodes))
    return {
        "episodes": int(episodes),
        "clears": wins,
        "clear_rate": round(wins / float(n), 4),
        "wilson_lb": _wilson_lb(wins, int(episodes)),
        "sss_rate": round(sss / float(n), 4),
        "avg_final_hp": round(hp_total / n, 2),
        "avg_rounds": round(rounds_total / n, 2),
        "grade_histogram": dict(sorted(grades.items())),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-2 forced-carry / bond-locked evidence bench")
    parser.add_argument("--run-dir", type=str, default=str(ROOT / "cw_sim" / "outputs" / "llm_stage2_run"))
    parser.add_argument("--episodes", type=int, default=120, help="episodes per forced target")
    parser.add_argument("--bond-episodes", type=int, default=90, help="episodes per locked bond")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    out_path = Path(args.out) if args.out else run_dir / "bench_evidence.json"
    bundle = load_sim_data()
    best_path = run_dir / "best_model.json"
    best = json.loads(best_path.read_text(encoding="utf-8")) if best_path.is_file() else {}
    dna: Dict[str, float] = dict(DEFAULT_POLICY_DNA)
    for k, v in (best.get("dna") or {}).items():
        if k in dna:
            dna[k] = float(v)
    learned = best.get("learned_model") or None
    realism_params = best.get("final_realism_params") or {}
    config_kwargs = {"difficulty": "A8_20", "realism": "realistic", "realism_overrides": dict(realism_params)}

    chars = bundle.characters
    # Candidate carries: every role that the sim data marks as viable late carry, plus the shipped trap candidates.
    viable = sorted(n for n, sp in chars.items() if ("主c" in sp.role_types or "输出" in sp.role_types))
    forced_targets: List[str] = []
    priority = ["遐蝶", "阿格莱雅", "万敌", "大黑塔", "那刻夏", "黄泉", "丹恒·饮月", "镜流",
                "银狼LV.999", "绯英", "景元", "白厄", "姬子·启行", "飞霄", "不死途", "流萤"]
    for name in priority:
        if name in chars and name not in forced_targets:
            forced_targets.append(name)
    for name in viable:
        if len(forced_targets) >= 18:
            break
        if name not in forced_targets:
            forced_targets.append(name)

    bond_list = ["连击", "召唤", "追击", "群攻", "欢愉", "反击", "击破", "持续伤害",
                 "奇兽花园", "幻月游戏", "开拓银轨", "千星商会"]
    bond_list = [b for b in bond_list if b in bundle.bond_tiers]

    t0 = time.perf_counter()
    report: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_run": str(run_dir),
        "settings": {"difficulty": "A8_20", "realism": "realistic", "realism_overrides": realism_params,
                     "carry_episodes": int(args.episodes), "bond_episodes": int(args.bond_episodes),
                     "base_seed": int(args.seed), "dna_source": "best_model.json" if best else "DEFAULT_POLICY_DNA"},
        "carry_forced": {},
        "bond_locked": {},
    }

    for idx, name in enumerate(forced_targets):
        sp = chars[name]
        stats = _run_episodes(
            lambda name=name: _CarryForcedAgent(name, dna=dict(dna), learned_model=learned),
            episodes=args.episodes,
            base_seed=int(args.seed) + idx * 10000,
            bundle=bundle,
            config_kwargs=config_kwargs,
        )
        stats.update({"cost": int(sp.cost), "bonds": list(sp.bonds), "role_types": list(sp.role_types)})
        report["carry_forced"][name] = stats
        print("[carry] %-12s clear=%.3f wlb=%.3f hp=%.1f" % (name, stats["clear_rate"], stats["wilson_lb"], stats["avg_final_hp"]), flush=True)

    for idx, bond in enumerate(bond_list):
        stats = _run_episodes(
            lambda bond=bond: _BondLockedAgent(bond, dna=dict(dna), learned_model=learned),
            episodes=args.bond_episodes,
            base_seed=int(args.seed) + 500000 + idx * 10000,
            bundle=bundle,
            config_kwargs=config_kwargs,
        )
        report["bond_locked"][bond] = stats
        print("[bond ] %-8s clear=%.3f wlb=%.3f hp=%.1f" % (bond, stats["clear_rate"], stats["wilson_lb"], stats["avg_final_hp"]), flush=True)

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[OK] wrote %s (%.1fs)" % (out_path, report["elapsed_sec"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
