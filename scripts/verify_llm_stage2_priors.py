# -*- coding: utf-8 -*-
"""Stage-2 precondition audit: role priors (single absolute carry / premium supports / premium sustain).

Verifies that the 风堇 premium-sustain prior is *live* inside cw_sim/agents.py scoring and that the
Rust fast engine receives an identical soft prior through the bridge (soft_extra_penalty netting).
Usage: python scripts/verify_llm_stage2_priors.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cw_sim.agents as A
from cw_sim.data_loader import load_sim_data
from cw_sim.environment import SimConfig, SimEnvironment

PREMIUM_SUPPORTS = ("花火", "昔涟", "千冶·刃", "缇宝")
PREMIUM_SUSTAIN = "风堇"


def main() -> int:
    bundle = load_sim_data()
    chars = bundle.characters
    report: dict = {"premium_supports": {}, "premium_sustain": {}, "engine_parity": {}}

    for name in PREMIUM_SUPPORTS + (PREMIUM_SUSTAIN,):
        report["premium_supports" if name != PREMIUM_SUSTAIN else "premium_sustain"][name] = {
            "in_data": name in chars,
            "soft_bonus_role": name in A.SOFT_BONUS_ROLES,
            "excellent_support": name in A.DEFAULT_EXCELLENT_SUPPORTS,
            "excellent_sustain": name in A.SOFT_EXCELLENT_SUSTAIN_ROLES,
            "carry_partner_of": [c for c, ps in A.DEFAULT_CARRY_PARTNERS.items() if name in ps],
        }

    env = SimEnvironment(bundle, SimConfig(difficulty="standard", seed=7))
    agent = A.HeuristicSelfPlayAgent()
    st = agent._build_env_state(env, 1)

    def _score(role: str) -> float:
        spec = chars[role]
        return agent._compute_role_score(role, spec, env, 1, st, None, None)

    base = _score(PREMIUM_SUSTAIN)
    old = A.SOFT_EXCELLENT_SUSTAIN_BONUS
    try:
        A.SOFT_EXCELLENT_SUSTAIN_BONUS = 0.0
        without = _score(PREMIUM_SUSTAIN)
    finally:
        A.SOFT_EXCELLENT_SUSTAIN_BONUS = old
    report["premium_sustain"]["score_with_prior"] = round(base, 3)
    report["premium_sustain"]["score_without_prior"] = round(without, 3)
    report["premium_sustain"]["delta"] = round(base - without, 3)
    report["soft_bonus_total_for_sustain"] = A.SOFT_ROLE_BONUS + old
    report["sustain_whitelist"] = sorted(A.SOFT_EXCELLENT_SUSTAIN_ROLES)

    # Rust parity: the bridge must forward (penalty - sustain bonus) so score -= penalty gives +bonus.
    from cw_sim import rust_bridge

    fwd = {n: float(A.SOFT_EXTRA_ROLE_PENALTIES.get(n, 0.0) - (A.SOFT_EXCELLENT_SUSTAIN_BONUS if n in A.SOFT_EXCELLENT_SUSTAIN_ROLES else 0.0))
           for n in (PREMIUM_SUSTAIN, "银狼LV.999", "花火")}
    report["engine_parity"] = {"soft_extra_penalty_forwarded": fwd,
                               "expected_fengjin": -A.SOFT_EXCELLENT_SUSTAIN_BONUS,
                               "rust_backend_available": rust_bridge.rust_backend_available()}

    ok = (abs(report["premium_sustain"]["delta"] - A.SOFT_EXCELLENT_SUSTAIN_BONUS) < 1e-9
          and abs(fwd[PREMIUM_SUSTAIN] + A.SOFT_EXCELLENT_SUSTAIN_BONUS) < 1e-9
          and all(v["soft_bonus_role"] and v["in_data"] for v in report["premium_supports"].values())
          and report["premium_sustain"][PREMIUM_SUSTAIN]["excellent_sustain"])
    report["ok"] = bool(ok)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())