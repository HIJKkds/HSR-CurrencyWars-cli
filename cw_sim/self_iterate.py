from __future__ import annotations; import json, math, os, random, time; from collections import Counter, defaultdict; from concurrent.futures import ProcessPoolExecutor
from itertools import combinations; from pathlib import Path; from typing import Any, Dict, List, Optional, Sequence, Tuple; from cw_sim.agents import DEFAULT_CARRY_PARTNERS, DEFAULT_POLICY_DNA
from cw_sim.combat_model import _NON_COMBAT_SHARED_BONDS, SPECIALIST_SUPPORT_RULES, UNIVERSAL_SUPPORT_ROLES, canonical_affix_name, is_pure_carry_roles, is_viable_late_carry
from cw_sim.data_loader import SimDataBundle, load_sim_data; from cw_sim.guide_prior import evaluate_ally_context_compatibility; from cw_sim.schemas import SimMatchSummary
from cw_sim.self_play import _mutate_dna, episode_outcome_reward, export_ranking_pairs, run_batch; _ANCHOR_X = (0.0, 0.5, 1.0, 1.5, 2.5, 4.0)
_ANCHOR_COLS = {'action_budget': (20.0, 18.0, 16.0, 14.0, 13.0, 12.0), 'shop_ocr_miss_prob': (0.0, 0.03, 0.04, 0.05, 0.05, 0.05), 'drag_fail_prob': (0.0, 0.03, 0.04, 0.05, 0.05, 0.05), 'modal_ocr_noise_prob': (0.0, 0.05, 0.07, 0.08, 0.08, 0.08),
         'mineral_miss_prob': (0.0, 0.03, 0.04, 0.05, 0.05, 0.05), 'equip_misplace_prob': (0.0, 0.04, 0.05, 0.06, 0.06, 0.06), 'auto_battle_efficiency': (1.0, 1.0, 1.0, 1.0, 1.0, 1.0), 'enemy_ehp_soft_mult': (1.5, 1.65, 1.85, 2.0, 3.2, 5.0)}
_ANCHORS: Tuple[Tuple[float, Dict[str, float]], ...] = tuple(((x, {k: col[i] for k, col in _ANCHOR_COLS.items()}) for i, x in enumerate(_ANCHOR_X)))
def _lerp_anchor(intensity: float, key: str) -> float:
    x = max(0.0, min(4.0, float(intensity)))
    for (x0, d0), (x1, d1) in zip(_ANCHORS, _ANCHORS[1:]):
        if x <= x1:
            t = (x - x0) / max(1e-09, x1 - x0); return d0[key] + t * (d1[key] - d0[key])
    return _ANCHORS[-1][1][key]
def realism_from_intensity(intensity: float) -> Dict[str, Any]:
    x = round(max(0.0, min(4.0, float(intensity))), 4)
    if x <= 0.02: auto_affix, budget, soft_ehp = (0, 0.0, 1.0)
    else:
        auto_affix = 4; budget = round(max(12.0, _lerp_anchor(x, 'action_budget')), 2); soft_ehp = round(_lerp_anchor(x, 'enemy_ehp_soft_mult'), 4)
    return {'name': f'soft_ehp_{soft_ehp:.2f}x', 'auto_affix_count': auto_affix, 'action_budget_per_round': budget, **{k: round(_lerp_anchor(x, k), 4) for k in ('shop_ocr_miss_prob', 'drag_fail_prob',
             'modal_ocr_noise_prob', 'mineral_miss_prob', 'equip_misplace_prob')}, 'auto_battle_efficiency': 1.0, 'enemy_ehp_soft_mult': soft_ehp}
def update_difficulty_intensity(current_intensity: float, observed_clear_rate: float, *, target_clear_rate: float=0.5, deadband: float=0.025, kp: float=0.65, max_step: float=0.09,
         min_intensity: float=0.05, max_intensity: float=4.0) -> Tuple[float, float]:
    err = float(observed_clear_rate) - float(target_clear_rate)
    if abs(err) <= deadband: return (round(current_intensity, 4), 0.0)
    delta = max(-max_step, min(max_step, kp * err)); nxt = max(min_intensity, min(max_intensity, float(current_intensity) + delta)); return (round(nxt, 4), round(nxt - float(current_intensity), 4))
def _effective_summary_affixes(raw_affixes: Sequence[str]) -> List[str]:
    canon = [canonical_affix_name(a) for a in raw_affixes or () if str(a or '').strip()]
    if '吸星魔王' in canon: canon = canon[canon.index('吸星魔王') + 1:]
    return canon
def empty_learned_model() -> Dict[str, Any]: return {k: {} for k in _MODEL_FIELDS}
def _wilson_lb(wins: int, total: int, z: float=1.28) -> float:
    if total <= 0: return 0.0
    p = wins / float(total); center = p + z * z / (2.0 * total); margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return round(max(0.0, (center - margin) / (1.0 + z * z / total)), 4)
COMBO_MIN_SAMPLES = 30; COMBO_BIAS_CAP = 8.0; COMBO_BIAS_SCALE = 40.0; MODAL_MIN_TOTAL_SAMPLES = 30; MODAL_BIAS_CAP = 8.0; SEED_SPLIT_RATIOS = (0.6, 0.2, 0.2); FREE_EXPLORATION_RATIO = 0.25
class _SeedSplitDict(dict):
    _ALIAS = {'train_seeds': 'train', 'val_seeds': 'val', 'test_seeds': 'test'}
    @classmethod
    def _canon(cls, key: Any) -> str:
        k = str(key); return cls._ALIAS.get(k, k)
    def __getitem__(self, key: Any) -> frozenset: return super().__getitem__(self._canon(key))
    def get(self, key: Any, default: Any=None) -> Any: return super().get(self._canon(key), default)
    def __contains__(self, key: Any) -> bool: return super().__contains__(self._canon(key))
    def as_lists(self) -> Dict[str, List[int]]: return {str(k): sorted((int(v) for v in rows)) for k, rows in self.items()}
def build_seed_splits(seed: int, episodes: int, *, train_seeds: Optional[Sequence[int]]=None, val_seeds: Optional[Sequence[int]]=None, test_seeds: Optional[Sequence[int]]=None) -> _SeedSplitDict:
    total = max(3, int(episodes)); pool = [int(seed) * 1000003 + i for i in range(total)]
    explicit = [(name, {int(s) for s in vals}) for name, vals in (('train', train_seeds), ('val', val_seeds), ('test', test_seeds)) if vals is not None]
    for (name_a, set_a), (name_b, set_b) in combinations(explicit, 2):
        overlap = set_a & set_b
        if overlap: raise ValueError('seed %d appears in both %s and %s (train/val/test seeds must be pairwise disjoint)' % (min(overlap), name_a, name_b))
    _r_train, r_val, r_test = SEED_SPLIT_RATIOS; n_val = max(1, int(round(total * r_val))); n_test = max(1, int(round(total * r_test))); n_train = max(1, total - n_val - n_test)
    splits = _SeedSplitDict(); splits['train'] = frozenset((int(s) for s in train_seeds)) if train_seeds is not None else frozenset(pool[:n_train])
    splits['val'] = frozenset((int(s) for s in val_seeds)) if val_seeds is not None else frozenset(pool[n_train:n_train + n_val])
    splits['test'] = frozenset((int(s) for s in test_seeds)) if test_seeds is not None else frozenset(pool[n_train + n_val:])
    if splits['train'] & splits['val'] or splits['train'] & splits['test'] or splits['val'] & splits['test']: raise ValueError('generated seed splits overlap; refusing to leak train into val/test')
    return splits
def _role_flags(chars: Dict[str, Any], name: str) -> Tuple[bool, bool, bool, bool]:
    sp = chars.get(name)
    if sp is None: return (False, False, False, False)
    rts, bs = (set(sp.role_types), set(sp.bonds)); return ('主c' in rts or '输出' in rts, '辅助' in rts, '生存' in rts or bool({'治疗', '守护'} & bs), is_pure_carry_roles(sp.role_types, sp.bonds))
def _pick_carry(chars: Dict[str, Any], board: Sequence[Tuple[str, float, int, int]]) -> Optional[str]:
    cands = [it for it in board if _role_flags(chars, it[0])[0]]
    if not cands: return None
    def _key(it):
        sp = chars.get(it[0]); viable = sp is not None and is_viable_late_carry(it[0], it[3], sp.role_types, sp.bonds)
        return (1 if viable else 0, it[1], it[2], 1 if _role_flags(chars, it[0])[3] else 0, it[3], it[0])
    return max(cands, key=_key)[0]
class _Acc:
    __slots__ = ('s', 'c', 'sa', 'ca', 'sb', 'cb')
    def __init__(self): self.s, self.c, self.sa, self.ca, self.sb, self.cb = (defaultdict(float) for _ in range(6))
    def add(self, key: str, z: float, w: float, half: int) -> None:
        self.s[key] += z * w; self.c[key] += w; sums, cnts = (self.sa, self.ca) if half == 0 else (self.sb, self.cb); sums[key] += z * w; cnts[key] += w
    def total(self) -> float: return sum((float(v) for v in self.c.values()))
_MODEL_FIELDS = ('role_bias', 'bond_bias', 'synergy_bias', 'combo_bias', 'env_bias', 'strategy_bias', 'halo_bias', 'env_bond_bias', 'bond_strategy_bias', 'bond_halo_bias', 'affix_bond_bias',
         'affix_role_bias')
_ACC_FIELDS = tuple((f for f in _MODEL_FIELDS if f != 'combo_bias'))
def _accumulate(summaries: Sequence[SimMatchSummary], chars: Dict[str, Any], *, recency_gamma: Optional[float], pair_ok, marginal_k: float) -> Dict[str, _Acc]:
    n = len(summaries); rewards = [episode_outcome_reward(s) for s in summaries]; mean_r = sum(rewards) / n; std_r = max(0.18, math.sqrt(sum(((r - mean_r) ** 2 for r in rewards)) / max(1, n)))
    accs = {name: _Acc() for name in _ACC_FIELDS}; triads: List[Tuple[int, float, float, str, List[str]]] = []
    for idx, (s, rew) in enumerate(zip(summaries, rewards)):
        ep_w = recency_gamma ** max(0, n - 1 - idx) if recency_gamma is not None else 1.0; half = idx % 2; z = max(-3.0, min(3.0, (rew - mean_r) / std_r))
        board: List[Tuple[str, float, int, int]] = []; seen: set = set()
        for u in s.final_board:
            role = str(u.get('role_name') or u.get('role') or '').strip()
            if not role: continue
            sp = chars.get(role); star = float(u.get('star', 1) or 1); accs['role_bias'].add(role, z, ep_w * (1.0 + 0.25 * (star - 1.0)), half)
            if role not in seen:
                seen.add(role); board.append((role, star, len(u.get('items') or u.get('equipped_items') or ()), int(u.get('cost') or (sp.cost if sp else 1))))
        for bond, cnt in (s.final_bonds or {}).items():
            if int(cnt) >= 2 and bond != '奇兽花园': accs['bond_bias'].add(bond, z, ep_w * (1.0 + 0.15 * min(6, int(cnt) - 2)), half)
        mb = str(s.main_bond or '').strip(); mb_ok = bool(mb) and mb != '奇兽花园'; env = str(s.selected_env or '').strip()
        if env:
            accs['env_bias'].add(env, z, ep_w, half)
            if mb_ok: accs['env_bond_bias'].add(f'{env}|{mb}', z, ep_w, half)
        for st_name in s.selected_strategies or ():
            st = str(st_name or '').strip()
            if not st: continue
            accs['strategy_bias'].add(st, z, ep_w, half)
            if mb_ok: accs['bond_strategy_bias'].add(f'{mb}|{st}', z, ep_w, half)
        for h_item in getattr(s, 'selected_halos', None) or ():
            halo = str(h_item[0] if isinstance(h_item, (list, tuple)) and h_item else h_item or '').strip()
            if not halo: continue
            accs['halo_bias'].add(halo, z, ep_w, half)
            if mb_ok: accs['bond_halo_bias'].add(f'{mb}|{halo}', z, ep_w, half)
        for af in _effective_summary_affixes(getattr(s, 'affixes', None) or ()):
            if mb_ok: accs['affix_bond_bias'].add(f'{af}|{mb}', z, ep_w, half)
            for item in board: accs['affix_role_bias'].add(f'{af}|{item[0]}', z, ep_w, half)
        primary = _pick_carry(chars, board)
        if primary is not None:
            allies = [it[0] for it in board if it[0] != primary and pair_ok(chars, primary, it[0], mb)]
            if allies: triads.append((half, ep_w, z, primary, allies))
    role_acc, syn_acc = (accs['role_bias'], accs['synergy_bias']); marginal = {r: role_acc.s[r] / (role_acc.c[r] + marginal_k) for r in role_acc.c}
    for half, ep_w, z, primary, allies in triads:
        mc = marginal.get(primary, 0.0)
        for ally in allies:
            residual = z - 0.65 * mc - 0.65 * marginal.get(ally, 0.0); syn_acc.add(f'{primary}|{ally}' if primary < ally else f'{ally}|{primary}', residual, ep_w, half)
    return accs
def _pair_ok_fit(chars: Dict[str, Any], carry: str, ally: str, _mb: str='') -> bool:
    if carry == ally: return False
    c_ic, _c_sup, _c_sus, _c_pure = _role_flags(chars, carry); _a_ic, a_sup, a_sus, a_pure = _role_flags(chars, ally)
    if not c_ic or a_pure or (not (a_sup or a_sus)): return False
    if ally in DEFAULT_CARRY_PARTNERS.get(carry, ()): return True
    rule = SPECIALIST_SUPPORT_RULES.get(ally)
    if rule is not None and carry in rule['targets']: return True
    if ally in UNIVERSAL_SUPPORT_ROLES or a_sus: return True
    sp_c, sp_a = (chars.get(carry), chars.get(ally)); return bool(sp_c is not None and sp_a is not None and set(sp_c.bonds) - _NON_COMBAT_SHARED_BONDS & set(sp_a.bonds) - _NON_COMBAT_SHARED_BONDS)
def _pair_ok_distill(chars: Dict[str, Any], carry: str, ally: str, main_bond: str, guide_prior: Any) -> bool:
    if carry == ally: return False
    c_ic, _c_sup, _c_sus, _c_pure = _role_flags(chars, carry); _a_ic, a_sup, a_sus, a_pure = _role_flags(chars, ally)
    if not c_ic or a_pure or (not (a_sup or a_sus)): return False
    sp_c, sp_a = (chars.get(carry), chars.get(ally)); shares_b = bool(sp_c is not None and sp_a is not None and set(sp_c.bonds) - _NON_COMBAT_SHARED_BONDS & set(sp_a.bonds) - _NON_COMBAT_SHARED_BONDS)
    compat = evaluate_ally_context_compatibility(guide_prior, ally, primary_carry=carry, main_bond=main_bond, shares_combat_bond=shares_b, is_sustain=a_sus)
    if compat['status'] == 'mismatch': return False
    if compat['status'] in ('universal', 'matched') or shares_b or a_sus: return True
    if ally in DEFAULT_CARRY_PARTNERS.get(carry, ()): return True
    rule = SPECIALIST_SUPPORT_RULES.get(ally)
    if rule is not None and carry in rule['targets']: return True
    return ally in UNIVERSAL_SUPPORT_ROLES
def sample_free_exploration_candidates(data: SimDataBundle, episodes: int, *, seed: int=0, ratio: float=FREE_EXPLORATION_RATIO) -> List[Dict[str, Any]]:
    rng = random.Random(int(seed) ^ 24301); chars = data.characters or {}; carries = [n for n, s in chars.items() if '主c' in s.role_types or '输出' in s.role_types or '主攻' in s.role_types]
    supports = [n for n, s in chars.items() if '辅助' in s.role_types]; sustains = [n for n, s in chars.items() if '生存' in s.role_types or {'治疗', '守护'} & set(s.bonds)]
    if not (carries and supports and sustains): return []
    guide_bonds: set = set(); gp = getattr(data, 'guide_prior', None) or {}
    for key in ('bond_stats', 'bond_rank', 'archetypes'):
        section = gp.get(key) if isinstance(gp, dict) else None
        if isinstance(section, dict): guide_bonds.update((str(k) for k in section))
        elif isinstance(section, list):
            for row in section:
                if isinstance(row, dict):
                    nm = row.get('bond') or row.get('name')
                    if nm: guide_bonds.add(str(nm))
    out: List[Dict[str, Any]] = []
    for _ in range(max(1, int(round(max(1, int(episodes)) * float(ratio))))):
        pc = rng.choice(carries); sup = rng.choice([n for n in supports if n != pc] or list(supports)); sus = rng.choice([n for n in sustains if n not in (pc, sup)] or list(sustains))
        bonds = list(chars[pc].bonds) if pc in chars else []
        out.append({'carry': pc, 'support': sup, 'sustain': sus, 'combo': f'{pc}+{sup}+{sus}', 'main_bond': bonds[0] if bonds else '', 'source': 'free_exploration',
                 'covered_by_guide': bool(set(bonds) & guide_bonds)})
    return out
def discover_high_winrate_combos(summaries: Sequence[SimMatchSummary], bundle: Optional[SimDataBundle]=None, *, min_archetype_n: int=5, min_triad_n: int=4, min_combo_n: int=COMBO_MIN_SAMPLES,
         include_free_exploration: bool=True) -> Dict[str, Any]:
    data = bundle or load_sim_data(); chars = data.characters; n_total = len(summaries)
    if n_total == 0: return {'total_episodes': 0, 'overall_clear_rate': 0.0, 'top_carry_archetypes': [], 'top_triad_combos': [], 'top_full_lineups': [], 'combo_bias': {}}
    overall_rate = sum((1 for s in summaries if s.cleared)) / float(n_total); role_wins: Counter = Counter(); role_apps: Counter = Counter()
    arch_stats, triad_stats = (defaultdict(list), defaultdict(list)); guide_prior = getattr(data, 'guide_prior', None) or {}
    for s in summaries:
        board, seen = ([], set())
        for u in s.final_board:
            r = str(u.get('role_name') or u.get('role') or '').strip()
            if not r or r in seen: continue
            seen.add(r); sp = chars.get(r); board.append((r, int(u.get('star', 1) or 1), len(u.get('items') or u.get('equipped_items') or ()), int(u.get('cost') or (sp.cost if sp else 1))))
            role_apps[r] += 1
            if s.cleared: role_wins[r] += 1
        primary = _pick_carry(chars, board)
        if primary is None: continue
        mb = str(s.main_bond or '').strip()
        if not mb and chars.get(primary):
            non_trap = [b for b in chars[primary].bonds if '陷阱' not in data.bond_types.get(b, ())]; mb = non_trap[0] if non_trap else ''
        arch_stats[primary, mb].append((bool(s.cleared), int(s.final_hp), sorted(seen))); pc_sp = chars.get(primary)
        pc_cb = set(pc_sp.bonds) - _NON_COMBAT_SHARED_BONDS if pc_sp is not None else set(); supports, sustains = ([], [])
        for r, _st, _eq, _cost in board:
            if r == primary: continue
            sp = chars.get(r)
            if sp is None: continue
            rts, bset = (set(sp.role_types), set(sp.bonds)); is_sus = '生存' in rts or bool({'治疗', '守护'} & bset)
            is_sup = '辅助' in rts or (not is_pure_carry_roles(sp.role_types, sp.bonds) and (not is_sus))
            if is_sus: sustains.append(r)
            elif is_sup:
                compat = evaluate_ally_context_compatibility(guide_prior, r, primary_carry=primary, main_bond=mb, shares_combat_bond=bool(pc_cb & bset - _NON_COMBAT_SHARED_BONDS), is_sustain=False)
                if compat['status'] != 'mismatch': supports.append(r)
        for sup in supports[:4]:
            for sus in sustains[:2]: triad_stats[primary, sup, sus].append((bool(s.cleared), int(s.final_hp)))
    top_archetypes: List[Dict[str, Any]] = []; top_lineups: List[Dict[str, Any]] = []
    for (primary, mb), rows in arch_stats.items():
        tot = len(rows)
        if tot < min_archetype_n: continue
        wins = sum((1 for c, _hp, _b in rows if c)); avg_hp = round(sum((hp for _c, hp, _b in rows)) / tot, 1); wlb = _wilson_lb(wins, tot)
        top_archetypes.append({'primary_carry': primary, 'main_bond': mb, 'n': tot, 'clears': wins, 'clear_rate': round(wins / tot, 4), 'wilson_lb': wlb,
                 'lift_vs_avg': round(wins / tot - overall_rate, 4), 'avg_hp': avg_hp})
        win_boards = [b for c, hp, b in sorted(rows, key=lambda x: (-int(x[0]), -x[1])) if c]
        if win_boards:
            freq = Counter((r for b in win_boards for r in b))
            top_lineups.append({'primary_carry': primary, 'main_bond': mb, 'n': tot, 'clear_rate': round(wins / tot, 4), 'wilson_lb': wlb, 'avg_hp': avg_hp, 'core_board': [r for r,
                     _cnt in freq.most_common(7)]})
    top_triads: List[Dict[str, Any]] = []; combo_bias: Dict[str, float] = {}
    for (primary, sup, sus), rows in triad_stats.items():
        tot = len(rows)
        if tot < min_triad_n: continue
        wins = sum((1 for c, _hp in rows if c)); cr = wins / float(tot); wlb = _wilson_lb(wins, tot)
        expected = (role_wins[primary] / max(1, role_apps[primary]) + role_wins[sup] / max(1, role_apps[sup]) + role_wins[sus] / max(1, role_apps[sus])) / 3.0; lift = cr - expected
        top_triads.append({'carry': primary, 'support': sup, 'sustain': sus, 'combo': f'{primary}+{sup}+{sus}', 'n': tot, 'clears': wins, 'clear_rate': round(cr, 4), 'wilson_lb': wlb,
                 'lift_over_marginals': round(lift, 4), 'avg_hp': round(sum((hp for _c, hp in rows)) / tot, 1)})
        if tot >= max(COMBO_MIN_SAMPLES, int(min_combo_n)) and wlb > overall_rate:
            raw_lift = max(0.0, lift); bias_val = round(min(COMBO_BIAS_CAP, max(0.0, raw_lift * wlb * COMBO_BIAS_SCALE)), 2)
            if bias_val > 0.0:
                key = '+'.join(sorted((primary, sup, sus))); combo_bias[key] = max(combo_bias.get(key, 0.0), bias_val)
    top_archetypes.sort(key=lambda x: (-x['wilson_lb'], -x['clear_rate'], -x['n'])); top_lineups.sort(key=lambda x: (-x['wilson_lb'], -x['clear_rate'], -x['n']))
    top_triads.sort(key=lambda x: (-x['wilson_lb'], -x['lift_over_marginals'], -x['n']))
    if len(combo_bias) > 40: combo_bias = dict(sorted(combo_bias.items(), key=lambda kv: (-kv[1], kv[0]))[:40])
    free_exploration = sample_free_exploration_candidates(data, n_total, seed=n_total) if include_free_exploration else []
    return {'total_episodes': n_total, 'overall_clear_rate': round(overall_rate, 4), 'top_carry_archetypes': top_archetypes[:16], 'top_triad_combos': top_triads[:24],
             'top_full_lineups': top_lineups[:12], 'combo_bias': combo_bias, 'free_exploration_candidates': free_exploration}
def build_free_exploration_model(candidates: Sequence[Dict[str, Any]], bundle: Optional[SimDataBundle]=None, *, explore_scale: float=18.0) -> Dict[str, Any]:
    model = empty_learned_model(); role_bonus: Dict[str, float] = {}; bond_bonus: Dict[str, float] = {}; chars = getattr(bundle, 'characters', {}) if bundle is not None else {}
    for cand in candidates or ():
        if not isinstance(cand, dict): continue
        for key, weight in (('carry', 1.0), ('support', 0.72), ('sustain', 0.72)):
            name = str(cand.get(key) or '').strip()
            if not name: continue
            role_bonus[name] = round(max(role_bonus.get(name, 0.0), explore_scale * weight), 2)
        carry_sp = chars.get(str(cand.get('carry') or ''), None) if chars else None
        for bond in (carry_sp.bonds if carry_sp is not None else ()) or ():
            b = str(bond or '')
            if b and b != '奇兽花园': bond_bonus[b] = round(max(bond_bonus.get(b, 0.0), explore_scale * 0.8), 2)
        main_bond = str(cand.get('main_bond') or '')
        if main_bond and main_bond != '奇兽花园': bond_bonus[main_bond] = round(max(bond_bonus.get(main_bond, 0.0), explore_scale * 0.85), 2)
    model['explore_role_bonus'] = role_bonus; model['explore_bond_bonus'] = bond_bonus
    model['free_exploration'] = {'source': 'free_exploration', 'guide_prior_used': False, 'candidates': len(list(candidates or ())), 'roles': len(role_bonus), 'bonds': len(bond_bonus)}; return model
def build_ucb_exploration_model(base_model: Dict[str, Any], accumulated_summaries: Sequence[SimMatchSummary], bundle: SimDataBundle, *, explore_scale: float=16.0) -> Dict[str, Any]:
    carry_counts: Counter = Counter(); bond_counts: Counter = Counter(); total_eps = max(1, len(accumulated_summaries))
    for s in accumulated_summaries:
        for u in s.final_board:
            r = str(u.get('role_name') or u.get('role') or '').strip()
            if r: carry_counts[r] += 1
        if s.main_bond: bond_counts[s.main_bond] += 1
    log_n = math.log(total_eps + 2.0); explore_role: Dict[str, float] = {}
    for rname, sp in bundle.characters.items():
        if '主c' in sp.role_types or '输出' in sp.role_types:
            if is_viable_late_carry(rname, sp.cost, sp.role_types, sp.bonds): cost_boost = 1.5 if sp.cost >= 4 else 1.25 if sp.cost == 3 else 0.95
            else: cost_boost = 0.2
            bonus = explore_scale * cost_boost * math.sqrt(log_n / (carry_counts.get(rname, 0) + 1.5)); explore_role[rname] = round(min(explore_scale * 1.9, bonus), 2)
    explore_bond: Dict[str, float] = {}
    for bname in bundle.bond_tiers:
        if bname == '奇兽花园' or '陷阱' in bundle.bond_types.get(bname, ()): continue
        bonus = explore_scale * 0.85 * math.sqrt(log_n / (bond_counts.get(bname, 0) + 2.0)); explore_bond[bname] = round(min(explore_scale * 1.15, bonus), 2)
    return {'role_bias': dict(base_model.get('role_bias') or {}), 'bond_bias': dict(base_model.get('bond_bias') or {}), 'synergy_bias': dict(base_model.get('synergy_bias') or {}),
             'combo_bias': dict(base_model.get('combo_bias') or {}), 'explore_role_bonus': explore_role, 'explore_bond_bonus': explore_bond}
_C = MODAL_BIAS_CAP; _T = MODAL_MIN_TOTAL_SAMPLES
_FIT_SPEC = {'role_bias': (16.0, 8.0, -26.0, 30.0, 2.0, None, 0.0), 'bond_bias': (13.0, 10.0, -20.0, 24.0, 2.0, None, 0.0), 'synergy_bias': (14.0, 14.0, -16.0, 22.0, 5.0, 60, 0.0), 'combo_bias': (0.0,
         0.0, 0.0, 0.0, 0.0, None, 0.0), 'env_bias': (12.0, 8.0, -_C, _C, 2.0, 72, _T), 'strategy_bias': (12.0, 10.0, -_C, _C, 2.0, 150, _T), 'halo_bias': (12.0, 8.0, -_C, _C, 2.0, 82, _T),
         'env_bond_bias': (12.0, 8.0, -_C, _C, 2.0, 120, _T), 'bond_strategy_bias': (12.0, 8.0, -_C, _C, 2.0, 160, _T), 'bond_halo_bias': (12.0, 8.0, -_C, _C, 2.0, 120, _T), 'affix_bond_bias': (12.0,
         10.0, -_C, _C, 3.0, 160, _T), 'affix_role_bias': (11.0, 12.0, -_C, _C, 4.0, 200, _T)}
_DISTILL_SPEC = {'role_bias': (18.0, 14.0, -28.0, 32.0, 'min_role_cnt', None, 0.0), 'bond_bias': (15.0, 16.0, -22.0, 26.0, 'min_bond_cnt', None, 0.0), 'synergy_bias': (15.0, 18.0, -16.0, 24.0,
         'min_syn_cnt', 60, 0.0), 'combo_bias': (0.0, 0.0, 0.0, 0.0, 0.0, None, 0.0), 'env_bias': (14.0, 10.0, -_C, _C, 3.0, 72, _T), 'strategy_bias': (14.0, 12.0, -_C, _C, 3.0, 160, _T),
         'halo_bias': (14.0, 10.0, -_C, _C, 3.0, 82, _T), 'env_bond_bias': (14.0, 10.0, -_C, _C, 3.0, 120, _T), 'bond_strategy_bias': (14.0, 10.0, -_C, _C, 3.0, 160, _T), 'bond_halo_bias': (14.0,
         10.0, -_C, _C, 3.0, 120, _T), 'affix_bond_bias': (13.0, 12.0, -_C, _C, 4.0, 160, _T), 'affix_role_bias': (12.0, 14.0, -_C, _C, 5.0, 200, _T)}
_EMPTY_FIT_KEYS = ('role_bias', 'bond_bias', 'synergy_bias', 'combo_bias', 'env_bias', 'strategy_bias', 'halo_bias', 'env_bond_bias', 'bond_strategy_bias', 'bond_halo_bias')
def fit_model_from_episodes(summaries: Sequence[SimMatchSummary], prev_model: Optional[Dict[str, Any]]=None, *, bundle: Optional[SimDataBundle]=None, lr: float=0.35, decay: float=0.92) -> Dict[str,
         Any]:
    prev = prev_model or empty_learned_model()
    if not summaries: return {k: dict(prev.get(k) or {}) for k in _EMPTY_FIT_KEYS}
    data = bundle or load_sim_data(); accs = _accumulate(summaries, data.characters, recency_gamma=None, pair_ok=_pair_ok_fit, marginal_k=8.0)
    def _blend(prev_map: Dict[str, float], acc: _Acc, scale, prior_k, lo, hi, min_cnt=1.0, top_k=None, min_total=0.0):
        if min_total > 0.0 and acc.total() < float(min_total): return dict(prev_map)
        merged: Dict[str, float] = {}
        for k in sorted(set(prev_map.keys()) | set(acc.s.keys())):
            old_v = float(prev_map.get(k, 0.0)) * decay; c = float(acc.c.get(k, 0.0))
            if c >= min_cnt: val = old_v * (1.0 - lr) + scale * (float(acc.s.get(k, 0.0)) / (c + prior_k)) * lr
            else: val = old_v
            val = round(max(lo, min(hi, val)), 3)
            if abs(val) >= 0.05: merged[k] = val
        if top_k is not None and len(merged) > top_k: merged = dict(sorted(sorted(merged.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:top_k], key=lambda kv: kv[0]))
        return merged
    discovered_now = discover_high_winrate_combos(summaries, bundle=data, min_archetype_n=3, min_triad_n=3); combo_decay = max(float(decay), 0.97) if len(summaries) < 80 else float(decay); prev_combos = {str(k): float(v) * combo_decay for k, v in (prev.get('combo_bias') or {}).items()}
    for ck, cv in (discovered_now.get('combo_bias') or {}).items(): prev_combos[ck] = round(prev_combos.get(ck, 0.0) * (1.0 - lr) + float(cv) * lr, 3)
    merged_combos = {k: round(min(COMBO_BIAS_CAP, v), 3) for k, v in sorted(prev_combos.items(), key=lambda kv: (-kv[1], kv[0]))[:40] if v >= 1.0}; out: Dict[str, Dict[str, float]] = {}
    for name, spec in _FIT_SPEC.items(): out[name] = merged_combos if name == 'combo_bias' else _blend(prev.get(name) or {}, accs[name], *spec)
    return out
def blend_learned_models(model_a: Dict[str, Any], model_b: Dict[str, Any], *, alpha: float=0.5) -> Dict[str, Any]:
    a_w = max(0.0, min(1.0, 1.0 - float(alpha))); b_w = 1.0 - a_w; out: Dict[str, Dict[str, float]] = {}
    for field in _MODEL_FIELDS:
        ma, mb = (model_a.get(field) or {}, model_b.get(field) or {}); merged: Dict[str, float] = {}
        for k in sorted(set(ma.keys()) | set(mb.keys())):
            v = round(float(ma.get(k, 0.0)) * a_w + float(mb.get(k, 0.0)) * b_w, 3)
            if abs(v) >= 0.05: merged[k] = v
        out[field] = merged
    return out
def distill_model_from_pool(summaries: Sequence[SimMatchSummary], *, bundle: Optional[SimDataBundle]=None, scale_mult: float=1.0, recency_gamma: float=0.9994, min_role_cnt: float=6.0,
         min_bond_cnt: float=6.0, min_syn_cnt: float=8.0, min_combo_n: int=COMBO_MIN_SAMPLES) -> Dict[str, Any]:
    if not summaries: return empty_learned_model()
    data = bundle or load_sim_data(); guide_prior = getattr(data, 'guide_prior', None) or {}
    def pair_ok(chars_, carry, ally, mb): return _pair_ok_distill(chars_, carry, ally, mb, guide_prior)
    accs = _accumulate(summaries, data.characters, recency_gamma=recency_gamma, pair_ok=pair_ok, marginal_k=14.0); sm = max(0.25, float(scale_mult))
    def _shrink(acc: _Acc, scale, prior_k, lo, hi, min_cnt, top_k=None, min_total=0.0):
        if min_total > 0.0 and acc.total() < float(min_total): return {}
        res: Dict[str, float] = {}; half_prior = prior_k * 0.55
        for k, c in acc.c.items():
            if c < min_cnt: continue
            stability = 1.0; ca, cb = (acc.ca.get(k, 0.0), acc.cb.get(k, 0.0))
            if ca >= 2.0 and cb >= 2.0:
                za = acc.sa[k] / (ca + half_prior); zb = acc.sb[k] / (cb + half_prior)
                if za * zb <= 0.0: stability = 0.25
                else:
                    hi_abs = max(abs(za), abs(zb), 1e-06); stability = max(0.45, min(1.0, math.sqrt(abs(za * zb)) / hi_abs))
            v = round(max(lo, min(hi, scale * sm * (acc.s[k] / (c + prior_k)) * stability)), 3)
            if abs(v) >= 0.08: res[k] = v
        if top_k is not None and len(res) > top_k: res = dict(sorted(sorted(res.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:top_k], key=lambda kv: kv[0]))
        return dict(sorted(res.items(), key=lambda kv: kv[0]))
    disc = discover_high_winrate_combos(summaries, bundle=data, min_archetype_n=max(4, int(min_combo_n)), min_triad_n=max(COMBO_MIN_SAMPLES, int(min_combo_n)), min_combo_n=max(COMBO_MIN_SAMPLES,
             int(min_combo_n)))
    combo_bias = {k: round(max(1.0, min(COMBO_BIAS_CAP, float(v) * sm)), 3) for k, v in (disc.get('combo_bias') or {}).items()}
    min_cnts = {'role_bias': min_role_cnt, 'bond_bias': min_bond_cnt, 'synergy_bias': min_syn_cnt}; out: Dict[str, Dict[str, float]] = {}
    for name, spec in _DISTILL_SPEC.items(): out[name] = combo_bias if name == 'combo_bias' else _shrink(accs[name], *spec[:4], min_cnts.get(name, spec[4]), *spec[5:])
    return out
def load_initial_prior(init_prior: Any = True) -> Tuple[Dict[str, float], Dict[str, Any], Optional[float]]:
    """Load self_play_prior.json (+ sibling modal_synergy_prior.json) to warm-start self-iteration."""
    default_dir = Path(__file__).resolve().parent.parent / 'autochess' / 'data' / 'ml' / 'models'
    if isinstance(init_prior, (str, Path)):
        p = Path(init_prior)
        prior_path = (p / 'self_play_prior.json') if p.is_dir() else p
    else:
        prior_path = default_dir / 'self_play_prior.json'
    dna = dict(DEFAULT_POLICY_DNA)
    model = empty_learned_model()
    loaded_intensity: Optional[float] = None
    if prior_path.is_file():
        raw = json.loads(prior_path.read_text(encoding='utf-8'))
        dna_src = raw.get('dna') if isinstance(raw.get('dna'), dict) else raw.get('best_dna')
        if isinstance(dna_src, dict):
            for k, v in dna_src.items():
                if k in dna:
                    dna[k] = float(v)
        for field in _MODEL_FIELDS:
            if isinstance(raw.get(field), dict):
                model[field] = {str(k): float(v) for k, v in raw[field].items()}
        meta = raw.get('metadata') if isinstance(raw.get('metadata'), dict) else {}
        raw_int = raw.get('final_intensity', meta.get('final_intensity'))
        if raw_int is not None:
            loaded_intensity = float(raw_int)
    modal_path = prior_path.parent / 'modal_synergy_prior.json'
    if modal_path.is_file():
        mraw = json.loads(modal_path.read_text(encoding='utf-8'))
        if isinstance(mraw.get('modal_dna'), dict):
            for k, v in mraw['modal_dna'].items():
                if k in dna:
                    dna[k] = float(v)
        for field in _MODEL_FIELDS:
            if isinstance(mraw.get(field), dict) and not model.get(field):
                model[field] = {str(k): float(v) for k, v in mraw[field].items()}
    return dna, model, loaded_intensity


def run_self_iteration(*, iterations: int=10, episodes_per_iter: int=200, population_size: int=6, val_episodes: int=200, difficulty: str='A8_20', target_clear_rate: float=0.5,
         initial_intensity: float=0.48, seed: int=2026, workers: Optional[int]=None, out_dir: Optional[Path]=None, export_final_pairs: bool=True, bundle: Optional[SimDataBundle]=None,
         free_explore_ratio: float=FREE_EXPLORATION_RATIO, train_seeds: Optional[Sequence[int]]=None, val_seeds: Optional[Sequence[int]]=None, test_seeds: Optional[Sequence[int]]=None,
         init_prior: Any=None) -> Dict[str, Any]:
    n_iters, n_train = (max(1, int(iterations)), max(10, int(episodes_per_iter))); n_pop, n_val = (max(2, int(population_size)), max(10, int(val_episodes)))
    n_workers = max(1, min(int(workers) if workers else min(12, os.cpu_count() or 1), os.cpu_count() or 1)); rng = random.Random(int(seed)); data = bundle or load_sim_data()
    if init_prior:
        best_dna, best_model, prior_intensity = load_initial_prior(init_prior)
        eff_init_intensity = prior_intensity if (prior_intensity is not None and abs(float(initial_intensity) - 0.48) < 1e-9) else float(initial_intensity)
    else:
        best_dna, best_model, eff_init_intensity = dict(DEFAULT_POLICY_DNA), empty_learned_model(), float(initial_intensity)
    intensity = round(max(0.05, min(4.0, eff_init_intensity)), 4)
    ctrl_kp = 1.25 if float(target_clear_rate) <= 0.30 else 0.65; ctrl_max_step = 0.35 if float(target_clear_rate) <= 0.30 else 0.09
    norm = lambda values: None if values is None else sorted({int(v) for v in values}); explicit_train, explicit_val, explicit_test = (norm(train_seeds), norm(val_seeds), norm(test_seeds))
    train_base_list = list(explicit_train) if explicit_train else [int(seed) + it * 10000 for it in range(1, n_iters + 2)]; val_base_seed = int(explicit_val[0]) if explicit_val else int(seed) + max(500000, (n_iters + 10) * 10000)
    test_base_seed = int(explicit_test[0]) if explicit_test else val_base_seed + max(400000, (n_iters + 10) * 10000)
    def _expand(bases: Sequence[int], offsets: Sequence[int], count: int) -> set:
        span = max(1, int(count)); return {int(b) + int(off) + k for b in bases for off in offsets for k in range(span)}
    rot_half = max(1, n_val // 2); train_used = _expand(train_base_list, (0, 5000, 7000), n_train); val_used = set(range(val_base_seed, val_base_seed + n_val))
    for _it in range(1, n_iters + 2):
        _rot = val_base_seed + 100000 + _it * 1000; val_used.update(range(_rot, _rot + rot_half))
    test_used = set(range(test_base_seed, test_base_seed + n_val))
    seed_splits = build_seed_splits(int(seed), max(n_train, n_val) + 16, train_seeds=sorted(train_used), val_seeds=sorted(val_used), test_seeds=sorted(test_used))
    if len(seed_splits) != 3: raise ValueError('seed splits must contain exactly train/val/test')
    free_ratio = max(0.0, min(0.5, float(free_explore_ratio))); free_explore_scale = 18.0; free_exploration_summaries: List[SimMatchSummary] = []; free_iteration_stats: List[Dict[str, Any]] = []
    free_candidate_pool: List[Dict[str, Any]] = []
    def _summarize_episodes(rows: Sequence[SimMatchSummary]) -> Dict[str, Any]:
        n = len(rows)
        if n == 0: return {'episodes': 0, 'clear_rate': 0.0, 'sss_rate': 0.0, 'avg_final_hp': 0.0, 'avg_rounds': 0.0}
        fn = float(n)
        return {'episodes': n, 'clear_rate': round(sum((1 for s in rows if s.cleared)) / fn, 4), 'sss_rate': round(sum((1 for s in rows if str(s.rank_grade) == 'SSS')) / fn, 4),
                 'avg_final_hp': round(sum((s.final_hp for s in rows)) / fn, 2), 'avg_rounds': round(sum((int(s.rounds_played) for s in rows)) / fn, 2)}
    def _guide_covered_ratio(cands: Sequence[Dict[str, Any]]) -> float:
        rows = [c for c in cands if isinstance(c, dict)]; return 0.0 if not rows else round(sum((1 for c in rows if c.get('covered_by_guide'))) / float(len(rows)), 4)
    history: List[Dict[str, Any]] = []; all_discovery_summaries: List[SimMatchSummary] = []; t0 = time.perf_counter(); pool_ctx = ProcessPoolExecutor(max_workers=n_workers) if n_workers > 1 else None
    def _run(episodes: int, base_seed: int, dna: Optional[Dict[str, float]]=None, model: Optional[Dict[str, Any]]=None, overrides: Optional[Dict[str, Any]]=None) -> Dict[str, Any]:
        return run_batch(episodes=episodes, base_seed=base_seed, difficulty=difficulty, dna=best_dna if dna is None else dna, learned_model=best_model if model is None else model, realism='realistic',
                 realism_overrides=overrides, workers=n_workers, executor=pool_ctx, bundle=data if pool_ctx is None else None)
    def _m(episodes: int, base_seed: int, dna=None, model=None, overrides=None) -> Dict[str, Any]: return _run(episodes, base_seed, dna, model, overrides)['metrics']
    try:
        init_overrides = realism_from_intensity(intensity); base_anchor = _m(n_val, val_base_seed); base_curr = _m(n_val, val_base_seed, overrides=init_overrides)
        intensity, _ = update_difficulty_intensity(intensity, base_curr['clear_rate'], target_clear_rate=target_clear_rate, deadband=0.025, kp=ctrl_kp, max_step=ctrl_max_step)
        for it in range(1, n_iters + 1):
            it_t0 = time.perf_counter(); cur_overrides = realism_from_intensity(intensity); train_seed = int(train_base_list[(it - 1) % len(train_base_list)])
            if train_seed in (val_base_seed, test_base_seed): raise ValueError('train seed leaked into val/test split: %d' % train_seed)
            explore_eps = max(2, min(n_train // 2, int(round(n_train * 0.35)))); free_eps = max(0, min(max(0, n_train - explore_eps - 2), int(round(n_train * free_ratio))))
            exploit_eps = max(2, n_train - explore_eps - free_eps); train_rollout = _run(exploit_eps, train_seed, overrides=cur_overrides)
            explore_scale = max(6.0, 20.0 * (1.0 - 0.65 * ((it - 1) / max(1, n_iters))))
            ucb_model = build_ucb_exploration_model(best_model, all_discovery_summaries, data, explore_scale=explore_scale)
            explore_rollout = _run(explore_eps, train_seed + 5000, model=ucb_model, overrides=cur_overrides); free_candidates: List[Dict[str, Any]] = []
            if free_eps > 0:
                free_candidates = sample_free_exploration_candidates(data, free_eps, seed=train_seed + 7000, ratio=1.0)
                free_model = build_free_exploration_model(free_candidates, data, explore_scale=free_explore_scale)
                free_rows = list(_run(free_eps, train_seed + 7000, model=free_model, overrides=cur_overrides)['summaries']); free_exploration_summaries.extend(free_rows)
                fs = _summarize_episodes(free_rows)
                free_iteration_stats.append({'episodes': free_eps, 'clear_rate': fs['clear_rate'], 'sss_rate': fs['sss_rate'], 'avg_final_hp': fs['avg_final_hp'], 'avg_rounds': fs['avg_rounds'],
                         'iteration': it, 'train_seed': int(train_seed) + 7000, 'sampled_combos': len({str(c.get('combo') or '') for c in free_candidates}),
                         'guide_covered_ratio': _guide_covered_ratio(free_candidates)})
                free_candidate_pool.extend(free_candidates)
            combined_train_summaries = list(train_rollout['summaries']) + list(explore_rollout['summaries']); all_discovery_summaries.extend(combined_train_summaries)
            train_base_metrics = train_rollout['metrics']; pool_n = len(all_discovery_summaries)
            trained_model = fit_model_from_episodes(combined_train_summaries, best_model, bundle=data, lr=0.38 if it <= 5 else 0.28, decay=0.92)
            pool_distilled_model = distill_model_from_pool(all_discovery_summaries, bundle=data, scale_mult=1.0, min_role_cnt=max(3.0, min(8.0, pool_n * 0.008)), min_bond_cnt=max(3.0, min(8.0,
                     pool_n * 0.008)), min_syn_cnt=max(4.0, min(10.0, pool_n * 0.01)), min_combo_n=max(3, min(5, pool_n // 250))) if it >= 2 and pool_n >= 80 else trained_model
            mut_scale = max(0.06, 0.16 - 0.01 * (it - 1))
            candidates: List[Tuple[str, Dict[str, float], Dict[str, Any]]] = [('champion_keep', dict(best_dna), best_model), ('model_update_only', dict(best_dna), trained_model)]
            if n_pop >= 3 and it >= 2 and (pool_distilled_model is not trained_model) and (pool_distilled_model != trained_model):
                candidates.append(('pool_distilled', dict(best_dna), pool_distilled_model))
            rem_slots = max(0, n_pop - len(candidates))
            for c_idx in range(rem_slots):
                if c_idx == 0 and it >= 2: use_model = pool_distilled_model
                elif c_idx < max(1, rem_slots - 1): use_model = trained_model
                else: use_model = best_model
                candidates.append((f'mut_{c_idx + 1}', _mutate_dna(best_dna, rng, scale=mut_scale), use_model))
            champ_m = _m(n_train, train_seed, best_dna, best_model, cur_overrides)
            scored_cands = [(float(champ_m['fitness_score']), 'champion_keep', champ_m, best_dna, best_model)]
            for label, cand_dna, cand_model in candidates[1:]:
                m = _m(n_train, train_seed, cand_dna, cand_model, cur_overrides); scored_cands.append((float(m['fitness_score']), label, m, cand_dna, cand_model))
            scored_cands.sort(key=lambda x: x[0], reverse=True); top_fit, top_label, top_train_m, cand_dna, cand_model = scored_cands[0]; val_half_a = max(5, n_val // 2)
            val_half_b = max(5, n_val - val_half_a); wa = float(val_half_a) / float(val_half_a + val_half_b); wb = 1.0 - wa; val_rot_seed = val_base_seed + 100000 + it * 1000
            def _eval_dual_val(dna_v: Dict[str, float], model_v: Dict[str, Any]) -> Dict[str, Any]:
                ma = _m(val_half_a, val_base_seed, dna_v, model_v, cur_overrides); mb = _m(val_half_b, val_rot_seed, dna_v, model_v, cur_overrides)
                return {'episodes': val_half_a + val_half_b, 'clear_rate': round(ma['clear_rate'] * wa + mb['clear_rate'] * wb, 4), 'sss_rate': round(ma['sss_rate'] * wa + mb['sss_rate'] * wb, 4),
                         'avg_final_hp': round(ma['avg_final_hp'] * wa + mb['avg_final_hp'] * wb, 2), 'fitness_score': round(ma['fitness_score'] * wa + mb['fitness_score'] * wb, 3),
                         'avg_penalties': ma.get('avg_penalties', {})}
            val_prev = _eval_dual_val(best_dna, best_model)
            if top_label == 'champion_keep': val_cand, accepted = (val_prev, False)
            else:
                val_cand = _eval_dual_val(cand_dna, cand_model)
                accepted = float(val_cand['fitness_score']) > float(val_prev['fitness_score']) + 0.05 or (float(val_cand['clear_rate']) > float(val_prev['clear_rate']) + 0.005 and float(val_cand['fitness_score']) >= float(val_prev['fitness_score']) - 0.25)
            if accepted: best_dna, best_model, active_val = (dict(cand_dna), cand_model, val_cand)
            else: active_val = val_prev
            anchor_val = _m(n_val, val_base_seed)
            next_intensity, delta_intensity = update_difficulty_intensity(intensity, active_val['clear_rate'], target_clear_rate=target_clear_rate, deadband=0.025, kp=ctrl_kp, max_step=ctrl_max_step)
            history.append({'iteration': it, 'train_seed': train_seed, 'train_episodes': n_train, 'val_episodes': n_val, 'intensity': intensity, 'next_intensity': next_intensity,
                     'delta_intensity': delta_intensity, 'realism_params': cur_overrides, 'winner_candidate': top_label, 'accepted': accepted,
                     'train_baseline_clear_rate': train_base_metrics['clear_rate'], 'train_best_clear_rate': top_train_m['clear_rate'], 'train_best_fitness': top_fit,
                     'val_prev_clear_rate': val_prev['clear_rate'], 'val_prev_fitness': val_prev['fitness_score'], 'val_active_clear_rate': active_val['clear_rate'],
                     'val_active_sss_rate': active_val['sss_rate'], 'val_active_avg_hp': active_val['avg_final_hp'], 'val_active_fitness': active_val['fitness_score'],
                     'anchor_realistic_clear_rate': anchor_val['clear_rate'], 'anchor_realistic_sss_rate': anchor_val['sss_rate'], 'anchor_realistic_avg_hp': anchor_val['avg_final_hp'],
                     'anchor_realistic_fitness': anchor_val['fitness_score'], 'avg_penalties': active_val.get('avg_penalties', {}), 'elapsed_sec': round(time.perf_counter() - it_t0, 2)})
            if out_dir is not None:
                print(f"[Iter {it:2d}/{n_iters}] EHPx{cur_overrides.get('enemy_ehp_soft_mult', 1.0):.2f} | train={top_train_m['clear_rate']:.3f} | val={active_val['clear_rate']:.3f} (hp={active_val['avg_final_hp']:.1f}) | anchor={anchor_val['clear_rate']:.3f} | winner={top_label} accepted={accepted} ({time.perf_counter() - it_t0:.1f}s)",
                         flush=True)
            intensity = next_intensity
        final_overrides = realism_from_intensity(intensity); iterative_best_model = best_model; distill_scales = (0.7, 1.0, 1.35, 1.75) if n_val >= 40 else (0.85, 1.25)
        pool_n = len(all_discovery_summaries)
        pool_kw = dict(bundle=data, min_role_cnt=max(4.0, min(10.0, pool_n * 0.006)), min_bond_cnt=max(4.0, min(10.0, pool_n * 0.006)), min_syn_cnt=max(5.0, min(12.0, pool_n * 0.008)),
                 min_combo_n=max(3, min(5, pool_n // 300)))
        pool_base_10 = distill_model_from_pool(all_discovery_summaries, scale_mult=1.0, **pool_kw); distill_candidates: List[Tuple[str, Dict[str, Any]]] = [('iterative_best', iterative_best_model)]
        for sc in distill_scales: distill_candidates.append((f'distill_s{sc:.2f}', pool_base_10 if abs(sc - 1.0) < 1e-06 else distill_model_from_pool(all_discovery_summaries, scale_mult=sc,
                 **pool_kw)))
        if n_val >= 40: distill_candidates.append(('distill_blend50', blend_learned_models(iterative_best_model, pool_base_10, alpha=0.5)))
        distill_val_rows: List[Dict[str, Any]] = []; best_distill_label, best_distill_model, best_distill_fit = ('iterative_best', iterative_best_model, -1000000000.0)
        best_pure_distill_label, best_pure_distill_model, best_pure_distill_fit = ('distill_s1.00', pool_base_10, -1000000000.0)
        for d_label, d_model in distill_candidates:
            dm = _m(n_val, val_base_seed, model=d_model); fit = float(dm['fitness_score'])
            distill_val_rows.append({'label': d_label, 'val_realistic_clear_rate': dm['clear_rate'], 'val_realistic_avg_hp': dm['avg_final_hp'], 'val_realistic_fitness': dm['fitness_score']})
            if fit > best_distill_fit: best_distill_fit, best_distill_label, best_distill_model = (fit, d_label, d_model)
            if d_label != 'iterative_best' and fit > best_pure_distill_fit: best_pure_distill_fit, best_pure_distill_label, best_pure_distill_model = (fit, d_label, d_model)
        if out_dir is not None:
            print(f'[DISTILL] Full pool ({len(all_discovery_summaries)} eps) -> winner={best_distill_label} (val_fit={best_distill_fit:.3f}), best_pure_distill={best_pure_distill_label} (val_fit={best_pure_distill_fit:.3f})',
                     flush=True)
        best_model = best_distill_model; test_base_realistic = _m(n_val, test_base_seed, dict(DEFAULT_POLICY_DNA), empty_learned_model())
        test_iterative_realistic = _m(n_val, test_base_seed, best_dna, iterative_best_model); test_distilled_realistic = _m(n_val, test_base_seed, best_dna, best_pure_distill_model)
        if best_distill_label == 'iterative_best': test_evolved_realistic = test_iterative_realistic
        elif best_distill_label == best_pure_distill_label: test_evolved_realistic = test_distilled_realistic
        else: test_evolved_realistic = _m(n_val, test_base_seed, best_dna, best_model)
        test_evolved_final_curriculum = _m(n_val, test_base_seed, best_dna, best_model, final_overrides)
    finally:
        if pool_ctx is not None: pool_ctx.shutdown(wait=True)
    discovered_combos = discover_high_winrate_combos(all_discovery_summaries, bundle=data, min_archetype_n=max(5, n_train // 40), min_triad_n=max(4, n_train // 50))
    top_roles = sorted(best_model['role_bias'].items(), key=lambda kv: (-kv[1], kv[0]))[:10]; bottom_roles = sorted(best_model['role_bias'].items(), key=lambda kv: (kv[1], kv[0]))[:6]
    top_bonds = sorted(best_model['bond_bias'].items(), key=lambda kv: (-kv[1], kv[0]))[:8]; top_synergies = sorted(best_model['synergy_bias'].items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    top_combos = sorted((best_model.get('combo_bias') or {}).items(), key=lambda kv: (-kv[1], kv[0]))[:12]
    free_branch_roles = sorted({str(u.get('role_name') or u.get('role') or '') for s in free_exploration_summaries for u in s.final_board or () if str(u.get('role_name') or u.get('role') or '')})
    free_branch_bonds = sorted({str(b) for s in free_exploration_summaries for b in s.final_bonds or {}})
    free_disc = discover_high_winrate_combos(free_exploration_summaries, bundle=data, min_archetype_n=COMBO_MIN_SAMPLES, min_triad_n=COMBO_MIN_SAMPLES, min_combo_n=COMBO_MIN_SAMPLES,
             include_free_exploration=False) if free_exploration_summaries else {'combo_bias': {}, 'top_triad_combos': []}
    main_combo_keys = set((discovered_combos.get('combo_bias') or {}).keys()); free_combo_keys = set((free_disc.get('combo_bias') or {}).keys())
    report: Dict[str, Any] = {'config': {'difficulty': difficulty, 'iterations': n_iters, 'episodes_per_iter': n_train, 'population_size': n_pop, 'val_episodes': n_val,
             'target_clear_rate': target_clear_rate, 'initial_intensity': initial_intensity, 'final_intensity': intensity, 'seed': seed, 'workers': n_workers, 'free_explore_ratio': free_ratio,
             'combo_min_samples': COMBO_MIN_SAMPLES, 'combo_bias_cap': COMBO_BIAS_CAP, 'modal_min_total_samples': MODAL_MIN_TOTAL_SAMPLES, 'modal_bias_cap': MODAL_BIAS_CAP},
             'elapsed_sec': round(time.perf_counter() - t0, 2), 'baseline_val_realistic': base_anchor, 'heldout_test_comparison': {'test_seed': test_base_seed, 'test_episodes': n_val,
             'promoted_model_source': best_distill_label, 'baseline_on_realistic': test_base_realistic, 'iterative_on_realistic': test_iterative_realistic,
             'distilled_on_realistic': test_distilled_realistic, 'evolved_on_realistic': test_evolved_realistic,
             'delta_on_realistic': {'clear_rate_diff': round(test_evolved_realistic['clear_rate'] - test_base_realistic['clear_rate'], 4),
             'sss_rate_diff': round(test_evolved_realistic['sss_rate'] - test_base_realistic['sss_rate'], 4),
             'avg_final_hp_diff': round(test_evolved_realistic['avg_final_hp'] - test_base_realistic['avg_final_hp'], 2),
             'fitness_diff': round(test_evolved_realistic['fitness_score'] - test_base_realistic['fitness_score'], 3)}, 'evolved_on_final_curriculum': {'intensity': intensity,
             'realism_params': final_overrides, 'metrics': test_evolved_final_curriculum}}, 'distillation_report': {'pool_episodes': len(all_discovery_summaries),
             'promoted_winner': best_distill_label, 'best_pure_distill': best_pure_distill_label, 'val_candidates': distill_val_rows}, 'best_dna': best_dna,
             'dna_changes_vs_default': {k: {'before': DEFAULT_POLICY_DNA[k], 'after': best_dna[k], 'diff': round(best_dna[k] - DEFAULT_POLICY_DNA[k],
             3)} for k in sorted(DEFAULT_POLICY_DNA) if abs(best_dna[k] - DEFAULT_POLICY_DNA[k]) >= 1e-06}, 'learned_model_highlights': {'role_count': len(best_model['role_bias']),
             'bond_count': len(best_model['bond_bias']), 'synergy_count': len(best_model['synergy_bias']), 'combo_count': len(best_model.get('combo_bias') or {}), 'top_roles': dict(top_roles),
             'bottom_roles': dict(bottom_roles), 'top_bonds': dict(top_bonds), 'top_synergies': dict(top_synergies), 'top_combos': dict(top_combos)}, 'discovered_combinations': discovered_combos,
             'free_exploration': {'enabled': bool(free_ratio > 0.0), 'ratio': free_ratio, 'free_explore_ratio': free_ratio, 'guide_prior_used': False,
             'note': '自由探索分支不继承任何 guide_prior 派生先验，组合从全角色/全羁绊空间采样', 'episodes': len(free_exploration_summaries), 'metrics': _summarize_episodes(free_exploration_summaries),
             'main_branch_metrics': _summarize_episodes(all_discovery_summaries), 'sampled_unique_combos': len({str(c.get('combo') or '') for c in free_candidate_pool}),
             'guide_covered_ratio': _guide_covered_ratio(free_candidate_pool), 'roles_covered': len(free_branch_roles), 'bonds_covered': len(free_branch_bonds), 'role_list': free_branch_roles[:40],
             'bond_list': free_branch_bonds[:40], 'discovered_combos_main_branch': sorted(main_combo_keys)[:20], 'discovered_combos_free_branch': sorted(free_combo_keys)[:20],
             'free_only_combos': sorted(free_combo_keys - main_combo_keys)[:20], 'shared_combos': sorted(free_combo_keys & main_combo_keys)[:20], 'per_iteration': free_iteration_stats},
             'seed_splits': {'train': len(seed_splits['train']), 'val': len(seed_splits['val']), 'test': len(seed_splits['test']), 'pairwise_disjoint': True,
             'train_sample': sorted(seed_splits['train'])[:8], 'val_sample': sorted(seed_splits['val'])[:8], 'test_sample': sorted(seed_splits['test'])[:8],
             'train_base_seeds': [int(b) for b in train_base_list][:24], 'explicit_train': bool(explicit_train), 'explicit_val': bool(explicit_val), 'explicit_test': bool(explicit_test)},
             'history': history}
    if out_dir is not None:
        out_p = Path(out_dir); out_p.mkdir(parents=True, exist_ok=True); (out_p / 'discovered_lineups.json').write_text(json.dumps(discovered_combos, ensure_ascii=False, indent=2), encoding='utf-8')
        (out_p / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        (out_p / 'best_model.json').write_text(json.dumps({'difficulty': difficulty, 'source': best_distill_label, 'final_intensity': intensity, 'final_realism_params': final_overrides,
                 'dna': best_dna, 'learned_model': best_model}, ensure_ascii=False, indent=2), encoding='utf-8')
        (out_p / 'distilled_model.json').write_text(json.dumps({'difficulty': difficulty, 'source': best_pure_distill_label, 'pool_episodes': len(all_discovery_summaries),
                 'final_intensity': intensity, 'final_realism_params': final_overrides, 'dna': best_dna, 'learned_model': best_pure_distill_model}, ensure_ascii=False, indent=2), encoding='utf-8')
        if export_final_pairs:
            pairs_path = out_p / 'ranking_pairs_final.jsonl'
            pairs_rep = export_ranking_pairs(pairs_path, episodes=n_train, base_seed=int(seed) + 777000, difficulty=difficulty, dna=best_dna, learned_model=best_model, realism='realistic',
                     realism_overrides=final_overrides, winner_min_hp=25, loser_max_hp=0, max_pairs_per_stage=16, bundle=data)
            report['exported_pairs'] = {'path': str(pairs_path), 'winners_found': pairs_rep['winners_found'], 'losers_found': pairs_rep['losers_found'], 'rows_written': pairs_rep['rows_written'],
                     'shared_stages': pairs_rep['shared_stages']}
            (out_p / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report
