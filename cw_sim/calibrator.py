from __future__ import annotations; import json, math, os, random; from collections import Counter, defaultdict; from pathlib import Path; from typing import Any, Dict, List, Optional, Sequence, Tuple
from cw_sim.combat_model import DualAxisCombatModel; from cw_sim.data_loader import SimDataBundle, load_sim_data; from cw_sim.schemas import SimActiveModifiers, SimUnit
_ENV_LIVE_LOG_DIR = os.environ.get('CW_LIVE_LOG_DIR')
DEFAULT_LIVE_LOG_DIR: Path = Path(_ENV_LIVE_LOG_DIR).expanduser() if _ENV_LIVE_LOG_DIR else Path(__file__).resolve().parents[1] / 'autochess' / 'data' / 'ml' / 'live_match_logs'
LIVE_LOG_SIM_EPISODES = 16; LIVE_LOG_MAX_KS = 0.35; LIVE_LOG_MAX_BIAS = 0.45; LIVE_LOG_MAX_WIN_RATE_GAP = 0.2; LIVE_LOG_GATING_AXES = ('gold', 'pop', 'combat_win_rate')
LIVE_LOG_DIAGNOSTIC_AXES = ('hp', 'hp_delta_combat', 'bonds_per_record', 'rounds_per_match'); POS_MIN_WIN_PROB, POS_MAX_CLEAR_TIME_RATIO, NEG_MAX_WIN_PROB, MIN_SEPARATION_GAP = (0.85, 0.8, 0.35, 0.7)
_CONCENTRATION_CARRY, _CONCENTRATION_SINK = (('遐蝶', 3), ('真珠', 2)); _CONCENTRATION_CORE = (('刃', 2), ('风堇', 2), ('昔涟', 2)); _CONCENTRATION_FILLERS = (('长夜月', 2), ('火花', 2), ('灵砂', 2))
_CONCENTRATION_ITEM_BUDGET = 12; _CHARACTER_ALIASES: Dict[str, str] = {'开拓者': '开拓者·欢愉', '三月七': '三月七·巡猎'}
def _resolve_spec(bundle: SimDataBundle, role_name: str) -> Optional[Any]:
    raw = str(role_name or '').strip()
    if not raw: return None
    resolver = getattr(bundle, 'resolve_character', None)
    if callable(resolver):
        try: spec = resolver(raw)
        except Exception: spec = None
        if spec is not None: return spec
    for cand in (raw, raw.replace('•', '·'), raw.replace('·', '•'), _CHARACTER_ALIASES.get(raw)):
        spec = bundle.characters.get(cand) if cand else None
        if spec is not None: return spec
    head = raw.split('·', 1)[0]
    for full_name in sorted(bundle.characters):
        if full_name.split('·', 1)[0] == head: return bundle.characters[full_name]
    return None
def _build_unit(bundle: SimDataBundle, uid: int, role_name: str, star: int, item_count: int, *, zone: Optional[str]=None) -> SimUnit:
    spec = _resolve_spec(bundle, role_name); pref_row = spec.preferred_row if spec else 'front'; rec = list(spec.recommended_items) if spec else []
    eff_zone = zone if zone in ('front', 'back') else ('back' if pref_row == 'back' else 'front')
    return SimUnit(uid=uid, role_name=spec.name if spec else role_name, cost=spec.cost if spec else 3, star=star, bonds=spec.bonds if spec else (), role_types=spec.role_types if spec else (),
             preferred_row=pref_row, zone=eff_zone, slot_idx=uid - 1, equipped_items=[rec[k] if k < len(rec) else f'进阶装备_{k}' for k in range(max(0, int(item_count)))])
def _build_sample_units(bundle: SimDataBundle, lineup: Sequence[Dict[str, Any]]) -> List[SimUnit]:
    entries = list(lineup or ())
    specs = [_resolve_spec(bundle, str(u.get('role_name') or '')) for u in entries]
    pc_idx: Optional[int] = None; pc_key: Tuple[int, int, int, int] = (-1, -1, -1, -1)
    for i, (u, sp) in enumerate(zip(entries, specs)):
        rts = sp.role_types if sp else ()
        if ('主c' in rts) or ('输出' in rts):
            key = (int(u.get('item_count', 0) or 0), int(u.get('star', 2) or 2), int(sp.cost if sp else 3), -i)
            if key > pc_key:
                pc_key = key; pc_idx = i
    units: List[SimUnit] = []
    for i, (u, sp) in enumerate(zip(entries, specs)):
        rts = sp.role_types if sp else ()
        pref_row = sp.preferred_row if sp else 'front'
        is_carry = ('主c' in rts) or ('输出' in rts)
        zone = 'back' if (pref_row == 'back' or (pref_row == 'both' and is_carry and pc_idx is not None and i != pc_idx)) else 'front'
        units.append(_build_unit(bundle, i + 1, str(u.get('role_name') or ''), int(u.get('star', 2) or 2), int(u.get('item_count', 0) or 0), zone=zone))
    return units
def _sample_modifiers(bundle: SimDataBundle, sample: Dict[str, Any]) -> SimActiveModifiers:
    mods = SimActiveModifiers(selected_adventure=sample.get('adventure'), selected_env='calibration_env', selected_strategies=['s1', 's2', 's3'], selected_halos=[(f'h{k}', r) for k,
             r in enumerate(sample.get('halo_targets') or [])], active_affixes=list(sample.get('affixes') or []))
    for af in mods.active_affixes:
        eff = bundle.affix_effects.get(af, {})
        for key in ('boss_enemy_mult', 'enemy_hp_mult', 'enemy_atk_mult'):
            if eff.get(key): setattr(mods, key, getattr(mods, key) * float(eff[key]))
    return mods
def build_concentration_board(bundle: SimDataBundle, carry_items: int) -> Tuple[List[SimUnit], int]:
    k = max(0, min(3, int(carry_items))); layout = [(_CONCENTRATION_CARRY[0], _CONCENTRATION_CARRY[1], k)]; layout += [(name, star, 0) for name, star in _CONCENTRATION_CORE]
    layout += [(name, star, 3) for name, star in _CONCENTRATION_FILLERS]; layout.append((_CONCENTRATION_SINK[0], _CONCENTRATION_SINK[1], _CONCENTRATION_ITEM_BUDGET - 9 - k))
    units = [_build_unit(bundle, i + 1, name, star, cnt) for i, (name, star, cnt) in enumerate(layout)]; return (units, sum((len(u.equipped_items) for u in units)))
def evaluate_concentration_sweep(bundle: Optional[SimDataBundle]=None, model: Optional[DualAxisCombatModel]=None, *, max_carry_items: int=3) -> Dict[str, Any]:
    data = bundle or load_sim_data(); cm = model or DualAxisCombatModel(data); rng = random.Random(2026); mods = SimActiveModifiers(selected_env='env', selected_strategies=['s1', 's2'])
    rows: List[Dict[str, Any]] = []
    for k in range(0, max(1, int(max_carry_items)) + 1):
        units, total_items = build_concentration_board(data, k); rep = cm.resolve_battle(stage_id='3-7', plane=3, node_type='boss', difficulty='A8_20', field_units=units, modifiers=mods, rng=rng)
        rows.append({'carry_items': k, 'carry_item_share': round(k / 3.0, 3), 'total_items': total_items, 'team_dps': rep.team_dps, 'team_ehp': rep.team_ehp, 'clear_time_ratio': rep.clear_time_ratio,
                 'win_prob': rep.win_prob})
    probs = [r['win_prob'] for r in rows]
    return {'board': '遐蝶3★(主C) + 刃/风堇/昔涟 + 长夜月/火花/灵砂/真珠(1费挂件)', 'item_budget_constant': len({r['total_items'] for r in rows}) == 1, 'total_items': rows[0]['total_items'], 'rows': rows,
             'monotonic_in_win_prob': bool(all((b >= a - 1e-09 for a, b in zip(probs, probs[1:])))), 'scattered_win_prob': probs[0], 'concentrated_win_prob': probs[-1],
             'concentration_spread': round(probs[-1] - probs[0], 4)}
def evaluate_subcarry_positioning_check(bundle: Optional[SimDataBundle]=None, model: Optional[DualAxisCombatModel]=None) -> Dict[str, Any]:
    data = bundle or load_sim_data(); cm = model or DualAxisCombatModel(data); rng = random.Random(2026)
    mods = SimActiveModifiers(selected_env='env', selected_strategies=['s1', 's2'])
    base_roster = (('那刻夏', 3, 3, 'front'), ('星期日', 2, 1, 'back'), ('花火', 2, 1, 'front'), ('风堇', 2, 1, 'front'), ('昔涟', 2, 1, 'front'), ('寒鸦', 2, 0, 'back'), ('白露', 2, 0, 'back'))
    front_units = [_build_unit(data, i + 1, n, st, it, zone=z) for i, (n, st, it, z) in enumerate(base_roster)] + [_build_unit(data, 8, '镜流', 2, 0, zone='front')]
    back_units = [_build_unit(data, i + 1, n, st, it, zone=z) for i, (n, st, it, z) in enumerate(base_roster)] + [_build_unit(data, 8, '镜流', 2, 0, zone='back')]
    rep_f = cm.resolve_battle(stage_id='3-7', plane=3, node_type='boss', difficulty='A8_20', field_units=front_units, modifiers=mods, rng=rng)
    rep_b = cm.resolve_battle(stage_id='3-7', plane=3, node_type='boss', difficulty='A8_20', field_units=back_units, modifiers=mods, rng=rng)
    f_hijack = float(rep_f.breakdown.get('front_subcarry_hijack_count', 0.0) or 0.0)
    b_hijack = float(rep_b.breakdown.get('front_subcarry_hijack_count', 0.0) or 0.0)
    dps_gain = round(rep_b.team_dps - rep_f.team_dps, 2)
    power_gain = round(rep_b.team_power - rep_f.team_power, 2)
    passed = bool((f_hijack >= 1.0) and (b_hijack == 0.0) and (dps_gain > 0.0) and (power_gain > 0.0) and (rep_b.win_prob >= POS_MIN_WIN_PROB) and (rep_b.win_prob >= rep_f.win_prob - 1e-09))
    return {'pair': '那刻夏(3★主C前排) + 镜流(2★前后排副C)', 'subcarry_in_front': {'team_dps': rep_f.team_dps, 'team_ehp': rep_f.team_ehp, 'team_power': rep_f.team_power, 'win_prob': rep_f.win_prob, 'front_subcarry_hijack_count': f_hijack}, 'subcarry_in_back': {'team_dps': rep_b.team_dps, 'team_ehp': rep_b.team_ehp, 'team_power': rep_b.team_power, 'win_prob': rep_b.win_prob, 'front_subcarry_hijack_count': b_hijack}, 'dps_gain': dps_gain, 'power_gain': power_gain, 'passed': passed}
def evaluate_calibration_suite(bundle: Optional[SimDataBundle]=None, model: Optional[DualAxisCombatModel]=None, *, live_log_dir: Optional[Any]=None, live_logs: Optional[Sequence[Dict[str, Any]]]=None,
         live_sim_episodes: int=LIVE_LOG_SIM_EPISODES) -> Dict[str, Any]:
    data = bundle or load_sim_data(); cm = model or DualAxisCombatModel(data); rng = random.Random(2026); specs = list(data.characters.values())
    carries = [s for s in specs if '主c' in s.role_types or '输出' in s.role_types]; base = SimActiveModifiers(selected_env='env', selected_strategies=['s1', 's2'])
    mk = lambda i, s, star, n: _build_unit(data, i + 1, s.name, star, n); scattered, _ = build_concentration_board(data, 0)
    neg_cases = (('neg_1star_ragtag', '全 1★ 低费杂牌（无升星/无成装）', [mk(i, s, 1, 0) for i, s in enumerate([s for s in specs if s.cost <= 2][:8])]), ('neg_no_carry_support_only', '纯辅助无主 C（打不死怪）', [mk(i, s, 2,
             1) for i, s in enumerate([s for s in specs if s not in carries][:8])]), ('neg_no_sustain_glass', '8 个纯输出 0 生存（无治疗/无守护，EHP 崩溃）', [mk(i, s, 2, 1) for i,
             s in enumerate([s for s in carries if '生存' not in s.role_types][:8])]), ('neg_underpop_5units', '缺人口 5 单位（前排与羁绊全断档）', [mk(i, s, 2, 1) for i, s in enumerate(specs[:5])]),
             ('neg_scattered_items', '装备散乱平摊给 1 费挂件（主 C 裸装，同 12 件总量）', scattered))
    cases = [('pos', str(s.get('id')), '', _build_sample_units(data, s.get('lineup') or []), _sample_modifiers(data, s), str(s.get('difficulty_tier') or 'A8_20')) for s in data.community_samples]
    cases += [('neg', name, desc, units, base, 'A8_20') for name, desc, units in neg_cases]; positives: List[Dict[str, Any]] = []; negatives: List[Dict[str, Any]] = []
    for kind, cid, desc, units, mods, diff in cases:
        rep = cm.resolve_battle(stage_id='3-7', plane=3, node_type='boss', difficulty=diff, field_units=units, modifiers=mods, rng=rng)
        if kind == 'pos':
            positives.append({'id': cid, 'difficulty': diff, 'win_prob': rep.win_prob, 'clear_time_ratio': rep.clear_time_ratio, 'team_dps': rep.team_dps, 'team_ehp': rep.team_ehp,
                     'team_power': rep.team_power, 'enemy_power': rep.enemy_power, 'passed': bool(rep.win_prob >= POS_MIN_WIN_PROB and rep.clear_time_ratio <= POS_MAX_CLEAR_TIME_RATIO),
                     'breakdown': rep.breakdown})
        else:
            negatives.append({'id': cid, 'desc': desc, 'units': len(units), 'items': sum((len(u.equipped_items) for u in units)), 'win_prob': rep.win_prob, 'clear_time_ratio': rep.clear_time_ratio,
                     'team_dps': rep.team_dps, 'team_ehp': rep.team_ehp, 'team_power': rep.team_power, 'enemy_power': rep.enemy_power, 'survival_ratio': rep.breakdown.get('survival_ratio'),
                     'survival_factor': rep.breakdown.get('survival_factor'), 'passed': bool(rep.win_prob <= NEG_MAX_WIN_PROB)})
    pos_avg = sum((p['win_prob'] for p in positives)) / max(1, len(positives)); neg_avg = sum((n['win_prob'] for n in negatives)) / max(1, len(negatives)); sep = pos_avg - neg_avg
    sweep = evaluate_concentration_sweep(data, cm); subcarry_check = evaluate_subcarry_positioning_check(data, cm); positives_ok = all((p['passed'] for p in positives)); negatives_ok = all((n['passed'] for n in negatives))
    live_cal = evaluate_live_log_calibration(live_logs, bundle=data, dir_path=live_log_dir, sim_episodes=live_sim_episodes)
    static_passed = bool(positives_ok and negatives_ok and (pos_avg >= POS_MIN_WIN_PROB) and (neg_avg <= NEG_MAX_WIN_PROB) and (sep >= MIN_SEPARATION_GAP) and sweep['monotonic_in_win_prob'] and subcarry_check['passed'])
    live_verdict = live_cal.get('passed')
    return {'positive_avg_win_prob': round(pos_avg, 4), 'negative_avg_win_prob': round(neg_avg, 4), 'separation_gap': round(sep, 4),
             'worst_positive_win_prob': round(min((p['win_prob'] for p in positives)), 4), 'max_positive_clear_time_ratio': round(max((p['clear_time_ratio'] for p in positives)), 4),
             'worst_negative_win_prob': round(max((n['win_prob'] for n in negatives)), 4), 'thresholds': {'pos_min_win_prob': POS_MIN_WIN_PROB, 'pos_max_clear_time_ratio': POS_MAX_CLEAR_TIME_RATIO,
             'neg_max_win_prob': NEG_MAX_WIN_PROB, 'min_separation_gap': MIN_SEPARATION_GAP}, 'all_positives_passed': bool(positives_ok), 'all_negatives_passed': bool(negatives_ok),
             'concentration_sweep': sweep, 'subcarry_positioning': subcarry_check, 'calibration_passed': bool(static_passed and (live_verdict is None or bool(live_verdict))), 'calibration_passed_without_live_logs': bool(static_passed),
             'live_log_calibration': live_cal, 'evidence_sources': {'positive_samples': len(positives), 'negative_samples': len(negatives), 'concentration_sweep_rows': len(sweep.get('rows') or ()),
             'live_match_logs': {'available': bool(live_cal.get('available')), 'matches': int(live_cal.get('matches') or 0), 'records': int(live_cal.get('records') or 0),
             'reason': live_cal.get('reason')}}, 'positives': positives, 'negatives': negatives}
def _resolve_live_log_dir(dir_path: Optional[Any]=None) -> Path: return Path(DEFAULT_LIVE_LOG_DIR) if dir_path is None else Path(dir_path).expanduser()
def load_live_match_logs(dir_path: Optional[Any]=None) -> List[Dict[str, Any]]:
    root = _resolve_live_log_dir(dir_path)
    try:
        if not root.is_dir(): return []
        files = sorted(root.glob('*.jsonl'))
    except OSError: return []
    records: List[Dict[str, Any]] = []
    for path in files:
        try: text = path.read_text(encoding='utf-8-sig', errors='replace')
        except OSError: continue
        for line_no, raw_line in enumerate(text.splitlines(), 1):
            line = raw_line.strip()
            if not line: continue
            try: obj = json.loads(line)
            except (json.JSONDecodeError, ValueError, TypeError): continue
            if isinstance(obj, dict): records.append(dict(obj, _source_file=path.name, _line_no=line_no))
    return records
def _num(value: Any, cast: Any) -> Optional[Any]:
    try: return None if value is None or isinstance(value, bool) else cast(value)
    except (TypeError, ValueError): return None
_as_int = lambda value: _num(value, int); _as_float = lambda value: _num(value, float)
def _stage_plane(stage: Any) -> int:
    try: return int(str(stage or '').split('-', 1)[0])
    except (TypeError, ValueError): return 0
def _quantile(values: Sequence[float], q: float) -> Optional[float]:
    if not values: return None
    xs = sorted((float(v) for v in values))
    if len(xs) == 1: return round(xs[0], 4)
    pos = (len(xs) - 1) * max(0.0, min(1.0, float(q))); lo, hi = (int(math.floor(pos)), int(math.ceil(pos)))
    if lo == hi: return round(xs[lo], 4)
    frac = pos - lo; return round(xs[lo] * (1.0 - frac) + xs[hi] * frac, 4)
def _quantile_summary(values: Sequence[float]) -> Dict[str, Any]:
    if not values: return {'n': 0}
    return {'n': len(values), 'q10': _quantile(values, 0.1), 'q50': _quantile(values, 0.5), 'q90': _quantile(values, 0.9), 'mean': round(sum((float(v) for v in values)) / len(values), 4)}
def _ks_two_sample(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    if not a or not b: return None
    xs, ys = (sorted((float(v) for v in a)), sorted((float(v) for v in b))); n, m, i, j, best = (len(xs), len(ys), 0, 0, 0.0)
    while i < n or j < m:
        cur = xs[i] if j >= m else ys[j] if i >= n else xs[i] if xs[i] <= ys[j] else ys[j]
        while i < n and xs[i] <= cur: i += 1
        while j < m and ys[j] <= cur: j += 1
        gap = abs(i / float(n) - j / float(m)); best = gap if gap > best else best
    return round(best, 4)
def _axis_report(name: str, live: Sequence[float], sim: Sequence[float], *, gating: bool) -> Dict[str, Any]:
    out: Dict[str, Any] = {'axis': name, 'gating': bool(gating), 'live_n': len(live), 'sim_n': len(sim), 'live_quantiles': _quantile_summary(live), 'sim_quantiles': _quantile_summary(sim)}
    out['ks'] = _ks_two_sample(live, sim); ql, qs = (out['live_quantiles'], out['sim_quantiles']); out['median_gap'] = out['normalized_gap'] = None
    if ql.get('n') and qs.get('n'):
        median_gap = abs(float(ql['q50']) - float(qs['q50'])); spread = max(abs(float(qs['q90']) - float(qs['q10'])), abs(float(ql['q90']) - float(ql['q10'])), abs(float(qs['q50'])) * 0.25, 1e-06)
        out['median_gap'], out['normalized_gap'] = (round(median_gap, 4), round(median_gap / spread, 4))
    return out
def _blank_stats() -> Dict[str, Any]:
    return {'hp': [], 'gold': [], 'pop': [], 'pop_cap': [], 'hp_delta': [], 'bonds': [], 'rounds': [], 'final_hp': [], 'hp_by_plane': defaultdict(list), 'gold_by_plane': defaultdict(list),
             'bonds_c': Counter(), 'outcomes': Counter(), 'grades': Counter()}
def _stats_report(d: Dict[str, Any], *, matches: int, prep: int, combat: int) -> Dict[str, Any]:
    total = sum(d['outcomes'].values()); win_rate = d['outcomes'].get('win', 0) / total if total else None; q = lambda key: _quantile_summary(d[key])
    return {'matches': matches, 'prep_records': prep, 'combat_records': combat, 'hp': q('hp'), 'gold': q('gold'), 'pop': q('pop'), 'pop_cap': q('pop_cap'), 'hp_delta': q('hp_delta'),
             'bonds_per_record': q('bonds'), 'rounds_per_match': q('rounds'), 'final_hp': q('final_hp'), 'combat_win_rate': round(win_rate, 4) if win_rate is not None else None,
             'outcomes': dict(d['outcomes']), 'grades': dict(d['grades']), 'top_bonds': [[b, int(c)] for b, c in d['bonds_c'].most_common(15)], 'hp_by_plane': {int(k): _quantile_summary(v) for k,
             v in sorted(d['hp_by_plane'].items()) if v}, 'gold_by_plane': {int(k): _quantile_summary(v) for k, v in sorted(d['gold_by_plane'].items()) if v}, '_series': dict(zip(('hp', 'gold', 'pop',
             'hp_delta_combat', 'rounds_per_match', 'bonds_per_record'), (d['hp'], d['gold'], d['pop'], d['hp_delta'], d['rounds'], d['bonds'])))}
def _collect(obs) -> Tuple[Dict[str, Any], int, int]:
    d = _blank_stats(); prep = combat = 0
    for o in obs:
        if 'rounds' in o: d['rounds'].append(o['rounds'])
        elif 'outcome' in o:
            combat += 1
            if o['delta'] is not None: d['hp_delta'].append(o['delta'])
            if o['outcome']: d['outcomes'][o['outcome']] += 1
        elif 'grade' in o:
            if o['grade']: d['grades'][str(o['grade'])] += 1
            if o['final_hp'] is not None: d['final_hp'].append(o['final_hp'])
        else:
            prep += 1
            for key, bucket in (('hp', 'hp'), ('gold', 'gold')):
                if o[key] is not None:
                    d[bucket].append(o[key]); d[bucket + '_by_plane'][o['plane']].append(o[key])
            if o['pop'] is not None: d['pop'].append(o['pop'])
            if o['cap'] is not None: d['pop_cap'].append(o['cap'])
            if o['bonds'] is not None:
                valid = [str(k) for k, v in o['bonds'].items() if (_as_int(v) or 0) > 0]; d['bonds_c'].update(valid); d['bonds'].append(float(len(valid)))
    return (d, prep, combat)
def _live_obs(by_match):
    ok = lambda v, lo, hi: float(v) if v is not None and lo <= v <= hi else None
    for _key, group in sorted(by_match.items()):
        rows = sorted(group, key=lambda r: _as_int(r.get('seq')) or 0)
        if not rows: continue
        stages, combat = (set(), 0)
        for rec in rows:
            event = str(rec.get('event') or '')
            if event == 'prep_decision':
                stage, pop, bonds = (rec.get('stage'), rec.get('pop'), rec.get('active_bonds'))
                if stage: stages.add(str(stage))
                has_pop = isinstance(pop, (list, tuple))
                yield {'plane': _stage_plane(stage), 'hp': ok(_as_int(rec.get('hp')), 1, 100), 'gold': ok(_as_int(rec.get('gold')), 0, 200), 'pop': ok(_as_int(pop[0]), 0,
                         12) if has_pop and pop else None, 'cap': ok(_as_int(pop[1]), 0, 12) if has_pop and len(pop) > 1 else None, 'bonds': bonds if isinstance(bonds, dict) else None}
            elif event == 'combat_result':
                combat += 1; delta = _as_int(rec.get('hp_delta'))
                if delta is None:
                    before, after = (_as_int(rec.get('hp_before')), _as_int(rec.get('hp_after'))); delta = None if before is None or after is None else after - before
                yield {'delta': ok(delta, -100, 100), 'outcome': {'win': 'win', 'lose': 'lose', 'loss': 'lose', 'draw': 'draw'}.get(str(rec.get('round_outcome') or '').strip().lower())}
            elif event == 'match_label': yield {'grade': rec.get('grade'), 'final_hp': ok(_as_int(rec.get('final_hp')), 0, 100)}
        yield {'rounds': float(len(stages)) if stages else float(combat)}
def summarize_live_log_traces(logs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_match: Dict[str, List[Dict[str, Any]]] = {}
    for rec in logs or ():
        if isinstance(rec, dict): by_match.setdefault(str(rec.get('_source_file') or rec.get('match_id') or 'unknown'), []).append(rec)
    d, prep, combat = _collect(_live_obs(by_match)); return _stats_report(d, matches=len(by_match), prep=prep, combat=combat)
def _sim_obs(rows):
    ok = lambda v, lo, hi: v if v is not None and lo <= v <= hi else None
    for s in rows:
        traces = list(getattr(s, 'traces', None) or ())
        for tr in traces:
            plane = int(getattr(tr, 'plane', 0) or 0)
            field_units = getattr(tr, 'field_units', None)
            deployed = float(len(field_units)) if isinstance(field_units, (list, tuple)) else _as_float(getattr(tr, 'level', None))
            yield {'plane': plane, 'hp': ok(_as_float(getattr(tr, 'hp_after', None)), 0, 100), 'gold': ok(_as_float(getattr(tr, 'gold_end', None)), 0, 200), 'pop': ok(deployed, 0, 12),
                     'cap': ok(_as_float(getattr(tr, 'level', None)), 0, 12), 'bonds': getattr(tr, 'active_bonds', None) if isinstance(getattr(tr, 'active_bonds', None), dict) else None}
            battle = getattr(tr, 'combat', None)
            if battle is not None:
                before, after = (_as_float(getattr(tr, 'hp_before', None)), _as_float(getattr(tr, 'hp_after', None)))
                yield {'delta': None if before is None or after is None else after - before, 'outcome': 'win' if bool(getattr(battle, 'won', False)) else 'lose'}
        yield {'rounds': float(len(traces))}; yield {'grade': getattr(s, 'rank_grade', None), 'final_hp': ok(_as_float(getattr(s, 'final_hp', None)), 0, 100)}
def summarize_sim_traces(summaries: Sequence[Any]) -> Dict[str, Any]:
    rows = list(summaries or ()); d, prep, combat = _collect(_sim_obs(rows)); return _stats_report(d, matches=len(rows), prep=prep, combat=combat)
def _run_reference_sim(bundle: SimDataBundle, *, episodes: int, difficulty: str, base_seed: int) -> Optional[List[Any]]:
    try:
        from cw_sim.self_play import run_batch
        res = run_batch(episodes=max(1, int(episodes)), base_seed=int(base_seed), difficulty=str(difficulty), realism='realistic', record_traces=True, workers=1, bundle=bundle)
        return list(res.get('summaries') or ())
    except Exception: return None
def evaluate_live_log_calibration(logs: Optional[Sequence[Dict[str, Any]]]=None, *, bundle: Optional[SimDataBundle]=None, dir_path: Optional[Any]=None, sim_summaries: Optional[Sequence[Any]]=None,
         sim_episodes: int=LIVE_LOG_SIM_EPISODES, difficulty: str='A8_20', base_seed: int=7654321) -> Dict[str, Any]:
    result: Dict[str, Any] = {'available': False, 'reason': '', 'log_dir': str(_resolve_live_log_dir(dir_path)), 'matches': 0, 'records': 0, 'live_stats': {}, 'sim_stats': {}, 'axes': {},
             'metrics': {}, 'thresholds': {'max_ks': LIVE_LOG_MAX_KS, 'max_bias': LIVE_LOG_MAX_BIAS, 'max_win_rate_gap': LIVE_LOG_MAX_WIN_RATE_GAP, 'gating_axes': list(LIVE_LOG_GATING_AXES)},
             'passed': None}
    if logs is None: logs = load_live_match_logs(dir_path)
    records = [r for r in logs or () if isinstance(r, dict)]; result['records'] = len(records)
    if not records:
        result['reason'] = 'no_live_logs'; return result
    live = summarize_live_log_traces(records); result['live_stats'] = {k: v for k, v in live.items() if k != '_series'}; result['matches'] = int(live.get('matches') or 0)
    if not live.get('matches') or not live.get('_series', {}).get('hp'):
        result['reason'] = 'no_usable_live_traces'; return result
    result['available'] = True; data = bundle or load_sim_data()
    rows = list(sim_summaries) if sim_summaries is not None else _run_reference_sim(data, episodes=sim_episodes, difficulty=difficulty, base_seed=base_seed)
    if not rows:
        result['reason'] = 'sim_reference_unavailable'; return result
    sim = summarize_sim_traces(rows); result['sim_stats'] = {k: v for k, v in sim.items() if k != '_series'}; live_series, sim_series = (live['_series'], sim['_series'])
    axes: Dict[str, Dict[str, Any]] = {axis: _axis_report(axis, live_series.get(axis) or (), sim_series.get(axis) or (), gating=axis in LIVE_LOG_GATING_AXES) for axis in ('hp', 'gold', 'pop',
             'bonds_per_record', 'rounds_per_match', 'hp_delta_combat')}
    live_wr, sim_wr = (live.get('combat_win_rate'), sim.get('combat_win_rate')); wr_gap = abs(float(live_wr) - float(sim_wr)) if live_wr is not None and sim_wr is not None else None
    axes['combat_win_rate'] = {'axis': 'combat_win_rate', 'gating': True, 'live_value': live_wr, 'sim_value': sim_wr, 'abs_gap': round(wr_gap, 4) if wr_gap is not None else None}
    result['axes'] = axes; gating_ks = [axes[a]['ks'] for a in LIVE_LOG_GATING_AXES if a in axes and axes[a].get('ks') is not None]
    gating_gaps = [axes[a]['normalized_gap'] for a in LIVE_LOG_GATING_AXES if a in axes and axes[a].get('normalized_gap') is not None]; max_ks = round(max(gating_ks), 4) if gating_ks else None
    bias_score = round(sum(gating_gaps) / len(gating_gaps), 4) if gating_gaps else None; ks_ok = max_ks is None or max_ks <= LIVE_LOG_MAX_KS
    bias_ok = bias_score is None or bias_score <= LIVE_LOG_MAX_BIAS; wr_ok = wr_gap is None or wr_gap <= LIVE_LOG_MAX_WIN_RATE_GAP
    result['metrics'] = {'max_ks': max_ks, 'bias_score': bias_score, 'combat_win_rate_gap': round(wr_gap, 4) if wr_gap is not None else None, 'ks_ok': bool(ks_ok), 'bias_ok': bool(bias_ok),
             'win_rate_ok': bool(wr_ok), 'live_hp_delta_median': axes['hp_delta_combat']['live_quantiles'].get('q50'), 'sim_hp_delta_median': axes['hp_delta_combat']['sim_quantiles'].get('q50'),
             'live_rounds_median': axes['rounds_per_match']['live_quantiles'].get('q50'), 'sim_rounds_median': axes['rounds_per_match']['sim_quantiles'].get('q50')}
    round_replay = evaluate_round_replay_accuracy(records, bundle=data)
    result['round_replay'] = round_replay
    replay_ok = (round_replay.get('passed') is None) or bool(round_replay.get('passed'))
    result['passed'] = bool(ks_ok and bias_ok and wr_ok and replay_ok); return result


LIVE_ROUND_MIN_WIN_ACCURACY = 0.82
LIVE_ROUND_MAX_HP_MAE = 6.0

def _build_live_units(bundle: SimDataBundle, front: Sequence[Dict[str, Any]], back: Sequence[Dict[str, Any]]) -> List[SimUnit]:
    units: List[SimUnit] = []
    uid = 1
    for zone, arr in (("front", front or ()), ("back", back or ())):
        for raw in arr:
            if not isinstance(raw, dict):
                continue
            role = str(raw.get("role") or raw.get("role_name") or "").strip()
            if not role:
                continue
            spec = _resolve_spec(bundle, role)
            if spec is None and bool(raw.get("is_partner_unit")):
                continue
            raw_star = _as_int(raw.get("star"))
            star = max(1, min(3, raw_star if raw_star is not None and raw_star > 0 else 1))
            eqs = [str(x) for x in (raw.get("equipments") or raw.get("items") or ()) if str(x).strip()]
            units.append(SimUnit(
                uid=uid,
                role_name=spec.name if spec else role,
                cost=spec.cost if spec else 2,
                star=star,
                bonds=spec.bonds if spec else (),
                role_types=spec.role_types if spec else (),
                preferred_row=spec.preferred_row if spec else zone,
                zone=zone,
                slot_idx=uid - 1,
                equipped_items=eqs[:3],
            ))
            uid += 1
    return units

def evaluate_round_replay_accuracy(
    logs: Sequence[Dict[str, Any]],
    *,
    bundle: Optional[SimDataBundle] = None,
    model: Optional[DualAxisCombatModel] = None,
    difficulty: str = "A8_20",
    account_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    data = bundle or load_sim_data()
    cm = model or DualAxisCombatModel(data)
    rng = random.Random(2026)
    stage_node_map = {str(s.get("stage_id")): str(s.get("node_type") or "combat") for s in data.stage_flow}
    best_prep_by_stage: Dict[Tuple[str, str], Dict[str, Any]] = {}
    last_prep_by_match: Dict[str, Dict[str, Any]] = {}
    for rec in logs or ():
        if not isinstance(rec, dict) or str(rec.get("event") or "").strip() != "prep_decision":
            continue
        mkey = str(rec.get("_source_file") or rec.get("match_id") or "default")
        units = _build_live_units(data, rec.get("front_units") or [], rec.get("back_units") or [])
        if units:
            last_prep_by_match[mkey] = rec
            st = str(rec.get("stage") or "").strip()
            if st:
                prev = best_prep_by_stage.get((mkey, st))
                prev_n = len(_build_live_units(data, prev.get("front_units") or [], prev.get("back_units") or [])) if prev else 0
                if len(units) >= prev_n:
                    best_prep_by_stage[(mkey, st)] = rec

    total = 0
    correct = 0
    hp_errors: List[float] = []
    for rec in logs or ():
        if not isinstance(rec, dict):
            continue
        mkey = str(rec.get("_source_file") or rec.get("match_id") or "default")
        ev = str(rec.get("event") or "").strip()
        board = rec.get("field_units") or rec.get("board") or rec.get("lineup")
        outcome = str(rec.get("round_outcome") or "").strip().lower()
        if ev == "combat_result" or outcome in ("win", "lose", "loss"):
            if outcome not in ("win", "lose", "loss"):
                continue
            prev_st = str(rec.get("prev_stage") or "")
            next_st = str(rec.get("next_stage") or "")
            dur = _as_float(rec.get("combat_duration_s"))
            if prev_st and next_st and prev_st == next_st and dur is not None and dur < 6.0:
                continue
            if isinstance(board, list) and board:
                units = _build_sample_units(data, board)
                stage_id = str(rec.get("stage") or rec.get("stage_id") or prev_st or "1-1")
                mods = _sample_modifiers(data, rec)
            else:
                prep = best_prep_by_stage.get((mkey, prev_st)) or last_prep_by_match.get(mkey)
                if not prep:
                    continue
                units = _build_live_units(data, prep.get("front_units") or [], prep.get("back_units") or [])
                if not units:
                    continue
                stage_id = str(prev_st or prep.get("stage") or "1-1")
                mods = _sample_modifiers(data, {**prep, **rec})
            actual_won = (outcome == "win")
            hp_delta = _as_int(rec.get("hp_delta"))
            if hp_delta is None:
                b_hp, a_hp = _as_int(rec.get("hp_before")), _as_int(rec.get("hp_after"))
                if b_hp is not None and a_hp is not None:
                    hp_delta = a_hp - b_hp
            plane = max(1, _stage_plane(stage_id))
            node_type = str(rec.get("node_type") or stage_node_map.get(stage_id, "combat"))
            rep = cm.resolve_battle(
                stage_id=stage_id, plane=plane, node_type=node_type,
                difficulty=str(rec.get("difficulty") or difficulty),
                field_units=units, modifiers=mods, rng=rng,
                account_profile=account_profile,
            )
            pred_won = (rep.win_prob >= 0.5)
            total += 1
            if pred_won == actual_won:
                correct += 1
            if hp_delta is not None:
                pred_delta = 0.0 if pred_won else -float(rep.hp_loss)
                actual_loss_delta = 0.0 if actual_won and hp_delta > 0 else float(hp_delta)
                hp_errors.append(abs(pred_delta - actual_loss_delta))
    if total == 0:
        return {"available": False, "rounds": 0, "win_accuracy": None, "hp_delta_mae": None, "passed": None}
    win_acc = round(correct / float(total), 4)
    mae = round(sum(hp_errors) / float(len(hp_errors)), 4) if hp_errors else None
    passed = bool(win_acc >= LIVE_ROUND_MIN_WIN_ACCURACY and (mae is None or mae <= LIVE_ROUND_MAX_HP_MAE))
    return {
        "available": True,
        "rounds": total,
        "win_accuracy": win_acc,
        "hp_delta_mae": mae,
        "thresholds": {"min_win_accuracy": LIVE_ROUND_MIN_WIN_ACCURACY, "max_hp_mae": LIVE_ROUND_MAX_HP_MAE},
        "passed": passed,
    }

def evaluate_parity_check(bundle: Optional[SimDataBundle] = None) -> Dict[str, Any]:
    from cw_sim.environment import StandaloneCurrencyWarEnv
    env = StandaloneCurrencyWarEnv(bundle=bundle or load_sim_data())
    obs = env.start_episode(seed=42)
    vec = obs.get("parity_features_148") or []
    finite_ok = all(isinstance(v, (int, float)) and math.isfinite(v) and 0.0 <= float(v) <= 1.0 for v in vec)
    return {"feature_dim": len(vec), "expected_dim": 148, "finite_and_bounded": finite_ok, "passed": bool(len(vec) == 148 and finite_ok)}
