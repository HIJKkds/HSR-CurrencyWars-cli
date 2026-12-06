# -*- coding: utf-8 -*-
"""Strict self-check for the user-hard-constrained stage-2 distilled artifacts.

Verifies (no third-stage training, read-only):
  * llm_distilled_lineups.jsonl parses via core.ml.schema.load_lineup_records_jsonl
  * self_play_prior.json passes validate_self_play_prior_payload -> (True, [])
  * premium supports / premium sustain are positive S~S+ priors in BOTH files
  * every non-exempt <=3-cost carry is penalized in role_prior_weights, the
    absolute_carry_shortlist, weak_late_carry_roles and self_play_prior role_bias
  * 银狼LV.999 is strongly negative, weak-listed and never in the shortlist front
  * the six exempt low-cost carries stay unpenalized
  * lineups contain no 幻月游戏/奇兽花园 core and no 星琼/羁绊链路 farm traps

Usage: python scripts/verify_distilled_artifacts.py
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / 'autochess')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

KNOWLEDGE = ROOT / 'autochess/data/ml/models/llm_distilled_knowledge.json'
LINEUPS = ROOT / 'autochess/data/ml/llm_distilled_lineups.jsonl'
PRIOR = ROOT / 'autochess/data/ml/models/self_play_prior.json'

REQUIRED_BLOCKS: Tuple[str, ...] = (
    'role_prior_weights', 'essential_combos', 'role_equipment_priorities',
    'strategy_and_halo_choices', 'early_to_late_transitions', 'official_guide_traps',
)
PREMIUM_SUPPORTS: Tuple[str, ...] = ('花火', '昔涟', '千冶·刃', '缇宝')
PREMIUM_SUSTAIN = '风堇'
EXEMPT_CARRIES: Tuple[str, ...] = ('瓦尔特', '那刻夏', '景元', '绯英', '大黑塔', '遐蝶')
EXPECTED_PENALIZED: Tuple[str, ...] = (
    '万敌', '乱破', '大丽花', '托帕&账账', '桂乃芬', '椒丘',
    '波提欧', '流萤', '海瑟音', '银狼LV.999', '镜流', '飞霄',
)
SILVER_WOLF = '银狼LV.999'
TRAP_BONDS = ('幻月游戏', '奇兽花园')
FARM_KEYWORDS = ('星琼', '羁绊链路', '速刷羁绊', '刷羁绊', '解锁16羁绊', '一把拿满')
PENALIZED_SIM_MAX = 9.0
PENALIZED_OFFICIAL_MAX = 9.0

PROBLEMS: List[str] = []


def check(cond: Any, msg: str) -> None:
    if not cond:
        PROBLEMS.append(msg)


def p(*args: Any) -> None:
    print(*args)


def load() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    knowledge = json.loads(KNOWLEDGE.read_text(encoding='utf-8'))
    prior = json.loads(PRIOR.read_text(encoding='utf-8'))
    return knowledge, prior


def verify_lineups() -> List[Any]:
    from core.ml.schema import load_lineup_records_jsonl

    records = load_lineup_records_jsonl(LINEUPS)
    check(len(records) > 0, 'lineups: no records parsed')
    sims = [r for r in records if r.source == 'cw_sim_selfplay_stage2']
    check(len(sims) > 0, 'lineups: no cw_sim self-play records')
    for r in sims:
        check(r.final_stage is not None, 'lineups: sim %s missing final_stage' % r.post_id)
        if r.final_stage is not None:
            check(len(r.final_stage.carry_names()) == 1,
                  'lineups: sim %s is not single-carry' % r.post_id)
        for stage_name in ('early_stage', 'mid_stage'):
            check(getattr(r, stage_name) is not None, 'lineups: sim %s missing %s' % (r.post_id, stage_name))
        for bond in TRAP_BONDS:
            check(bond != str(r.main_bond or ''), 'lineups: trap bond %s in %s' % (bond, r.post_id))
        blob = '%s %s' % (r.title or '', r.description or '')
        for kw in FARM_KEYWORDS:
            check(kw not in blob, 'lineups: farm keyword %s in %s' % (kw, r.post_id))
    raw = [json.loads(x) for x in LINEUPS.read_text(encoding='utf-8').splitlines() if x.strip()]
    for rec in raw:
        for bond in TRAP_BONDS:
            check(bond != str(rec.get('main_bond') or ''), 'lineups: trap bond core in %s' % rec.get('post_id'))
    off = [x for x in raw if x.get('source') != 'cw_sim_selfplay_stage2']
    sim = [x for x in raw if x.get('source') == 'cw_sim_selfplay_stage2']
    off_clean = [float(x.get('quality_weight') or 0) for x in off if not x.get('calibration_tags')]
    off_pen = [float(x.get('quality_weight') or 0) for x in off if x.get('calibration_tags')]
    sim_ok = [float(x.get('quality_weight') or 0) for x in sim if not x.get('carry_penalized')]
    sim_pen = [float(x.get('quality_weight') or 0) for x in sim if x.get('carry_penalized')]
    check(bool(sim_ok), 'lineups: no structural sim records')
    check(bool(sim_pen), 'lineups: no penalized-carry sim records')
    if sim_ok:
        check(max(sim_ok) >= 12.0, 'lineups: structural sim quality max < 12 (%.2f)' % max(sim_ok))
    if sim_pen:
        check(max(sim_pen) <= PENALIZED_SIM_MAX,
              'lineups: penalized sim quality max %.2f > %.1f' % (max(sim_pen), PENALIZED_SIM_MAX))
    if off_pen:
        check(max(off_pen) <= PENALIZED_OFFICIAL_MAX,
              'lineups: penalized official quality max %.2f > %.1f' % (max(off_pen), PENALIZED_OFFICIAL_MAX))
    if off_clean and sim_ok:
        med = statistics.median(off_clean)
        check(max(sim_ok) > med + 3.0,
              'lineups: structural sim (%.2f) not clearly above official median (%.2f)' % (max(sim_ok), med))
    p('[OK] lineups: %d records (%d official-kept, %d sim), round-trip parsed; structural sim qw max=%.2f, penalized sim max=%.2f, official median=%.2f'
      % (len(records), len(off), len(sim), max(sim_ok or [0]), max(sim_pen or [0]), statistics.median(off_clean or [0])))
    return records


def verify_prior(prior: Dict[str, Any]) -> None:
    from core.decision.lineup_model_scorer import validate_self_play_prior_payload

    ok, problems = validate_self_play_prior_payload(prior)
    check(ok and not problems, 'prior: validate_self_play_prior_payload -> %s' % (problems,))
    p('[OK] prior: validate_self_play_prior_payload -> (%s, %s)' % (ok, problems))


def verify_knowledge(knowledge: Dict[str, Any], prior: Dict[str, Any]) -> None:
    for block in REQUIRED_BLOCKS:
        check(block in knowledge, 'knowledge: missing block %s' % block)
    rp = knowledge.get('role_prior_weights') or {}
    roles: Dict[str, Dict[str, Any]] = rp.get('roles') or {}
    prior_bias: Dict[str, float] = prior.get('role_bias') or {}
    weak_k = set(rp.get('weak_late_carry_roles') or ())
    weak_p = set(prior.get('weak_late_carry_roles') or ())
    shortlist = rp.get('absolute_carry_shortlist') or []

    for name in PREMIUM_SUPPORTS:
        row = roles.get(name) or {}
        check(float(row.get('weight') or 0) >= 78.0, '%s: knowledge weight < S tier' % name)
        check(str(row.get('tier')) in ('S', 'S+'), '%s: knowledge tier %s not S~S+' % (name, row.get('tier')))
        check(float(row.get('sim_role_bias') or 0) >= 8.0, '%s: knowledge role_bias not significantly positive' % name)
        check(float(prior_bias.get(name) or 0) >= 8.0, '%s: prior role_bias not significantly positive' % name)
    sustain = roles.get(PREMIUM_SUSTAIN) or {}
    check(float(sustain.get('weight') or 0) >= 88.0, '%s: knowledge weight < S+' % PREMIUM_SUSTAIN)
    check(str(sustain.get('tier')) == 'S+', '%s: knowledge tier %s != S+' % (PREMIUM_SUSTAIN, sustain.get('tier')))
    check(float(prior_bias.get(PREMIUM_SUSTAIN) or 0) >= 9.0, '%s: prior role_bias not strongly positive' % PREMIUM_SUSTAIN)

    penalized_actual = {n for n, v in roles.items() if v.get('penalized_low_cost_carry')}
    check(penalized_actual == set(EXPECTED_PENALIZED),
          'knowledge: penalized set mismatch: extra=%s missing=%s'
          % (sorted(penalized_actual - set(EXPECTED_PENALIZED)), sorted(set(EXPECTED_PENALIZED) - penalized_actual)))
    top10 = [str(r.get('name')) for r in shortlist[:10]]
    for name in EXPECTED_PENALIZED:
        row = roles.get(name) or {}
        check(float(row.get('weight') or 0) <= 55.0, '%s: weight %.2f above low-cost carry cap' % (name, float(row.get('weight') or 0)))
        check(float(row.get('sim_role_bias') or 0) < 0.0, '%s: knowledge role_bias must be negative' % name)
        check(name in weak_k, '%s: missing from role_prior_weights.weak_late_carry_roles' % name)
        check(name in weak_p, '%s: missing from self_play_prior.weak_late_carry_roles' % name)
        check(float(prior_bias.get(name) or 0) < 0.0, '%s: prior role_bias must be negative' % name)
        check(name not in top10, '%s: still in absolute_carry_shortlist top10' % name)
    sw = roles.get(SILVER_WOLF) or {}
    check(float(sw.get('weight') or 0) < 32.0, '%s: weight %.2f not < 32' % (SILVER_WOLF, float(sw.get('weight') or 0)))
    check(float(sw.get('sim_role_bias') or 0) <= -8.0, '%s: knowledge role_bias %.2f not <= -8' % (SILVER_WOLF, float(sw.get('sim_role_bias') or 0)))
    check(float(prior_bias.get(SILVER_WOLF) or 0) <= -8.0, '%s: prior role_bias %.2f not <= -8' % (SILVER_WOLF, float(prior_bias.get(SILVER_WOLF) or 0)))
    sw_positions = [i + 1 for i, r in enumerate(shortlist) if r.get('name') == SILVER_WOLF]
    check(not sw_positions or min(sw_positions) > 10, '%s: appears at shortlist row %s' % (SILVER_WOLF, sw_positions))

    for name in EXEMPT_CARRIES:
        row = roles.get(name) or {}
        check(name not in weak_k and name not in weak_p, '%s: exempt carry wrongly weak-listed' % name)
        check(not row.get('penalized_low_cost_carry'), '%s: exempt carry wrongly penalized' % name)
        check(str(row.get('role_class')) == 'carry', '%s: exempt carry not classified as carry' % name)

    check(all(str(r.get('rank_band')) == 'main' for r in shortlist[:10]),
          'knowledge: shortlist top10 contains demoted rows')
    check(all(not r.get('demoted') for r in shortlist[:10]), 'knowledge: shortlist top10 marked demoted')

    templates = (knowledge.get('early_to_late_transitions') or {}).get('templates') or []
    check(bool(templates), 'knowledge: no early->late transition templates')
    for t in templates:
        check(bool(t.get('early_lineup')) and bool(t.get('mid_lineup')) and bool(t.get('late_lineup')),
              'knowledge: transition %s missing a stage' % t.get('primary_carry'))
    combos = (knowledge.get('essential_combos') or {}).get('by_carry') or []
    check(bool(combos), 'knowledge: essential_combos empty')
    check(all(str(c.get('carry_status')) != 'support_or_sustain' for c in combos),
          'knowledge: non-carry in essential_combos')

    p('')
    p('%-12s %8s %5s %9s %9s %9s  %s' % ('role', 'k_weight', 'tier', 'k_bias', 'prior_bias', 'penalty', 'status'))
    for name in (PREMIUM_SUPPORTS + (PREMIUM_SUSTAIN,) + EXEMPT_CARRIES + (SILVER_WOLF,) + EXPECTED_PENALIZED):
        row = roles.get(name) or {}
        p('%-12s %8.1f %5s %+9.3f %+9.3f %9.1f  %s' % (
            name, float(row.get('weight') or 0), str(row.get('tier')),
            float(row.get('sim_role_bias') or 0), float(prior_bias.get(name) or 0),
            float(row.get('low_cost_carry_penalty') or 0), str(row.get('carry_status'))))
    p('')
    p('top10 absolute_carry_shortlist:')
    for i, r in enumerate(shortlist[:10], 1):
        p('  %2d. %-10s w=%.1f %-3s cost=%s bias=%+.2f'
          % (i, r.get('name'), float(r.get('weight') or 0), str(r.get('tier')), r.get('cost'), float(r.get('sim_role_bias') or 0)))


def main() -> int:
    knowledge, prior = load()
    verify_lineups()
    verify_prior(prior)
    verify_knowledge(knowledge, prior)
    p('')
    if PROBLEMS:
        p('[FAIL] %d problem(s):' % len(PROBLEMS))
        for msg in PROBLEMS:
            p('  - %s' % msg)
        return 1
    p('[PASS] all user hard constraints satisfied')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())