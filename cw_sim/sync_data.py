# -*- coding: utf-8 -*-
# cw_sim/sync_data.py - snapshot builder: autochess/data (read-only SSOT) -> cw_sim/data/*.json
from __future__ import annotations; import datetime, glob, hashlib, json, os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SRC_DIR, OUT_DIR = (os.path.join(ROOT, 'autochess', 'data'), os.path.join(HERE, 'data')); OVERRIDES_PATH, SCHEMA_VERSION, SEASON = (os.path.join(HERE, 'overrides.yaml'), '2.0', 'season_2')
SOURCE_MAP = {'characters.json': ('bwiki_characters_s2.json', 'role_classifications.json', 'character_equipment.json'), 'bonds.json': ('bonds.json', 'bond_tiers.json', 'bond_classifications.json',
    'bwiki_characters_s2.json'), 'equipment.json': ('equipment_synthesis_tree.json', 'equipment.json'), 'economy_tables.json': ('sim/economy_tables.json',), 'shop_odds.json': ('sim/shop_odds.json',),
    'stage_flow.json': ('sim/stage_flow.json',), 'combat_benchmark.json': ('sim/combat_benchmark.json',), 'affixes.json': ('sim/combat_benchmark.json', 'bwiki_affixes.json'),
    'modals.json': ('investment_environment_weights.json', 'investment_strategy_weights.json', 'protagonist_halo_weights.json', 'protagonist_halo_rules.yaml', 'tea_break_weights.json',
    'chimera_garden_weights.json'), 'bosses.json': ('bwiki_bosses.json',), 'community_samples.json': ('community_lineup_samples/**/samples.json',)}
ROW_MAP, VALID_ROWS = ({'前排': 'front', '后排': 'back', '前后排': 'both'}, ('front', 'back', 'both'))
ALIAS_OVERRIDES = {'开拓者': '开拓者·欢愉', '三月七': '三月七·巡猎', '知更鸟': '知更鸟·晴歌', '砂金': '砂金·戏浪', '刃': '千冶·刃', '千冶': '千冶·刃', '阮•梅': '阮·梅', '阮·梅': '阮·梅', '阮梅': '阮·梅'}
REQUIRED = {'characters.json': ('characters', 'by_cost', 'by_name', 'aliases'), 'bonds.json': ('bonds', 'by_name'), 'equipment.json': ('base_items', 'advanced_items', 'emblems', 'diamonds', 'recipes',
    'tree_by_base_item'), 'economy_tables.json': ('initial_level', 'exp_to_next_level', 'base_round_income', 'win_streak_bonus', 'interest', 'sell_refund_table', 'hard_rules'),
    'shop_odds.json': ('level_cost_odds', 'default_copies_per_card', 'crystal_drop_independent_of_shop', 'shop_slots', 'population_by_level'), 'stage_flow.json': ('stages', 'planes', 'modal_catalog'),
    'combat_benchmark.json': ('difficulty_tiers', 'stage_power_curve', 'hp_loss_rules', 'affix_modifiers', 'adventures', 'rival_factions'), 'modals.json': ('env', 'strategy', 'halo', 'tea_break',
    'chimera', 'supply'), 'affixes.json': ('affixes', 'by_name'), 'bosses.json': ('bosses', 'by_boss_name'), 'community_samples.json': ('samples',)}
_issues = []
def issue(msg):
    if msg not in _issues: _issues.append(msg)
def _s(value): return str(value).strip() if value is not None else ''
def _strs(values): return [_s(v) for v in values or [] if _s(v)]
def _src(*parts): return os.path.join(SRC_DIR, *parts)
def jload(*parts):
    with open(_src(*parts), 'r', encoding='utf-8') as fh: return json.load(fh)
def jload_optional(*parts):
    path = _src(*parts)
    if not os.path.exists(path): issue('missing_optional_source:%s' % '/'.join(parts)); return None
    try:
        with open(path, 'r', encoding='utf-8') as fh: return json.load(fh)
    except (OSError, ValueError) as exc: issue('unreadable_source:%s:%s' % ('/'.join(parts), exc)); return None
def load_overrides(path=OVERRIDES_PATH):
    empty = {'entries': [], 'by_key': {}}
    if not os.path.isfile(path): issue('overrides_missing:%s' % os.path.basename(path)); return empty
    try:
        with open(path, 'r', encoding='utf-8') as fh: text = fh.read()
    except OSError as exc: issue('overrides_unreadable:%s' % exc); return empty
    try:
        import yaml as _yaml; doc = _yaml.safe_load(text)
    except Exception:
        try:
            doc = json.loads(text)
        except ValueError as exc: issue('overrides_unparseable:%s' % exc); return empty
    if not isinstance(doc, dict): issue('overrides_not_mapping'); return empty
    entries = []
    for raw in doc.get('entries') or []:
        if not isinstance(raw, dict): issue('overrides_bad_entry'); continue
        target, key = (_s(raw.get('target')), _s(raw.get('key')))
        if not target or not key: issue('overrides_entry_missing_target_or_key'); continue
        entries.append(dict(id=_s(raw.get('id')) or '%s.%s' % (target, key), target=target, key=key, value=raw.get('value'), reason=_s(raw.get('reason'))))
    return dict(entries=entries, by_key={'%s::%s' % (e['target'], e['key']): e for e in entries}, source=_s(doc.get('source')), schema_version=_s(doc.get('schema_version')))
def override_value(target, key, default=None): entry = OVERRIDES['by_key'].get('%s::%s' % (target, key)); return default if entry is None else entry.get('value')
def overrides_report():
    return [dict(id=e['id'], target=e['target'], key=e['key'], value=e['value'], reason=e['reason'], applied='%s::%s' % (e['target'], e['key']) in OVERRIDES['by_key']) for e in OVERRIDES['entries']]
TEXT_FINGERPRINT_SUFFIXES = ('.json', '.yaml', '.yml', '.md', '.txt')
def _sha256_file(path):
    # Text artifacts are hashed after CRLF -> LF normalisation so a Windows CRLF checkout and a LF
    # checkout fingerprint identically; genuine content drift still changes the digest.
    digest = hashlib.sha256(); pending_cr = False
    text_mode = os.path.splitext(str(path))[1].lower() in TEXT_FINGERPRINT_SUFFIXES
    try:
        with open(path, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                if text_mode:
                    if pending_cr: chunk = b'\r' + chunk
                    pending_cr = chunk.endswith(b'\r')
                    if pending_cr: chunk = chunk[:-1]
                    chunk = chunk.replace(b'\r\n', b'\n')
                digest.update(chunk)
            if text_mode and pending_cr: digest.update(b'\r')
    except OSError: return ''
    return digest.hexdigest()
def _sha256_payload(payload): blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')); return hashlib.sha256(blob.encode('utf-8')).hexdigest()
def source_fingerprints():
    out = {}
    for name in sorted(SOURCE_MAP):
        for rel in SOURCE_MAP[name]:
            if '*' in rel:
                pattern = os.path.join(SRC_DIR, *rel.split('/'))
                for path in sorted(glob.glob(pattern, recursive=True)): out[os.path.relpath(path, SRC_DIR).replace('\\', '/')] = _sha256_file(path)
                continue
            path = os.path.join(SRC_DIR, *rel.split('/')); out[rel] = _sha256_file(path) if os.path.isfile(path) else ''
    return out
COST_BASE_SCORE = {1: 10.0, 2: 15.0, 3: 22.5, 4: 34.0, 5: 50.0}; CARRY_ROLE_TAGS, SUSTAIN_ROLE_TAGS = (('主c', '输出', '主攻', '进攻'), ('生存', '防御'))
ZERO_EQUIP_SLOT_MARK, AHA_NAME, AHA_BOND, AHA_BASE_SCORE_WITH_BOND = ('随便骰子', '星神★阿哈', '欢愉', 130.0)
def _derive_role_strength(cost, role_types, tags):
    rts = set(role_types) | set(tags)
    if any((t in rts for t in CARRY_ROLE_TAGS)): archetype, dps_factor, ehp_factor = ('carry', 1.0, 0.92)
    elif any((t in rts for t in SUSTAIN_ROLE_TAGS)): archetype, dps_factor, ehp_factor = ('sustain', 0.55, 1.18)
    else: archetype, dps_factor, ehp_factor = ('support', 0.72, 1.02)
    base_score = round(float(COST_BASE_SCORE.get(min(5, max(1, int(cost or 1))), 10.0)) * dps_factor, 3)
    return (base_score, dict(archetype=archetype, is_carry=archetype == 'carry', dps_factor=dps_factor, ehp_factor=ehp_factor))
OVERRIDES = load_overrides()
def _row_of(position): return ROW_MAP.get(_s(position), 'both')
def build_characters():
    raw, chars, seen = (jload('bwiki_characters_s2.json'), [], set()); roles = (jload('role_classifications.json') or {}).get('roles', {}); ceq = jload('character_equipment.json')
    for entry in raw:
        name = _s(entry.get('name'))
        if not name: issue('character_without_name'); continue
        if name in seen: issue('duplicate_character:%s' % name); continue
        seen.add(name); rc = entry.get('costs')
        if not isinstance(rc, list): rc = [entry.get('cost')] if entry.get('cost') is not None else []
        rc = sorted({int(c) for c in rc if isinstance(c, (int, float)) and c >= 1}); costs = [c for c in rc if 1 <= c <= 5]
        if not rc: issue('character_without_cost:%s' % name); rc = costs = [1]
        elif not costs: issue('special_tier_character:%s:%s' % (name, rc)); costs = [min(max(rc[0], 1), 5)]
        eq, bonds = (ceq.get(name, {}) or {}, _strs(entry.get('bonds')))
        if not bonds: issue('character_without_bonds:%s' % name)
        rtypes, tags = ([_s(t) for t in roles.get(name) or []], _strs(entry.get('tags'))); base_score, damage_profile = _derive_role_strength(costs[0], rtypes, tags)
        traits = sorted(set(rtypes) | set(tags))
        if ZERO_EQUIP_SLOT_MARK in name: traits.append('zero_equip_slot')
        if name == AHA_NAME: damage_profile = dict(damage_profile, cost_tiers=[int(c) for c in rc], bond_base_score={AHA_BOND: AHA_BASE_SCORE_WITH_BOND})
        chars.append(dict(name=name, cost=int(costs[0]), costs=[int(c) for c in costs], raw_costs=[int(c) for c in rc], bonds=bonds, position=_s(entry.get('position')), row=_row_of(entry.get('position')),
            role_types=rtypes, tags=tags, traits=traits, base_score=base_score, damage_profile=damage_profile, is_advisor=bool(entry.get('is_advisor')),
            recommended_items=_strs(eq.get('optimal_advanced_equipments')), codex_advanced=_strs(eq.get('official_codex_advanced')), codex_emblems=_strs(eq.get('official_codex_emblems'))))
    names = {c['name'] for c in chars}; aliases = {a: t for a, t in ALIAS_OVERRIDES.items() if t in names}; alias_roots = {}
    for c in chars:
        stem = c['name'].split('·', 1)[0].strip() if '·' in c['name'] else ''
        if stem and stem not in names: alias_roots.setdefault(stem, c['name'])
    for alias in sorted(aliases): alias_roots.setdefault(alias, aliases[alias])
    by_cost, by_name = ({}, {})
    for idx, c in enumerate(chars): by_cost.setdefault(str(c['cost']), []).append(c['name']); by_name[c['name']] = idx
    for cost in range(1, 6):
        if not by_cost.get(str(cost)): issue('empty_cost_tier:%d' % cost)
    return dict(schema_version=SCHEMA_VERSION, season=SEASON, count=len(chars), characters=chars, by_cost=by_cost, by_name=by_name, aliases=dict(sorted(aliases.items())),
        alias_roots=dict(sorted(alias_roots.items())))
def build_bonds():
    raw = jload('bonds.json'); tiers = (jload('bond_tiers.json') or {}).get('tiers', {}); cls = (jload('bond_classifications.json') or {}).get('bonds', {}); char_costs = {}
    try:
        for c in jload('bwiki_characters_s2.json'):
            costs = c.get('costs') if isinstance(c.get('costs'), list) else [c.get('cost')]; costs = [int(x) for x in costs if isinstance(x, (int, float))]
            char_costs[_s(c.get('name'))] = min(costs) if costs else 1
    except (OSError, ValueError): pass
    bonds = []
    for b in raw:
        name = _s(b.get('name'))
        if not name: issue('bond_without_name'); continue
        bid = _s(b.get('id')); breakpoints = sorted({int(x) for x in tiers.get(bid) or b.get('breakpoints') or [] if isinstance(x, (int, float))})
        if not breakpoints: issue('bond_without_breakpoints:%s' % name)
        members = [dict(name=_s(m.get('name')), cost=int(m.get('cost') or char_costs.get(_s(m.get('name')), 1))) for m in b.get('characters') or [] if _s(m.get('name'))]
        extra_rules = [dict(desc=_s(e.get('desc')), **{k: v for k, v in e.items() if k not in ('count', 'desc')}) for e in b.get('tier_effects') or [] if e.get('count') is None]
        entry = dict(id=bid, name=name, type=_s(b.get('type')), characters=members, breakpoints=breakpoints, classifications=list(cls.get(name) or []), character_count=len(members),
            max_breakpoint=breakpoints[-1] if breakpoints else 1, description=_s(b.get('description')), tier_effects=[dict(count=int(e.get('count') or 0),
            desc=_s(e.get('desc'))) for e in b.get('tier_effects') or [] if e.get('count') is not None])
        if extra_rules: entry['extra_rules'] = extra_rules
        if b.get('variants'): entry['variants'] = b.get('variants')
        bonds.append(entry)
    by_name = {b['name']: b for b in bonds}
    if len(by_name) != len(bonds): issue('duplicate_bond_name')
    return dict(schema_version=SCHEMA_VERSION, season=SEASON, count=len(bonds), bonds=bonds, by_name=by_name)
def build_equipment():
    tree, codex = (jload('equipment_synthesis_tree.json'), jload('equipment.json')); meta, base = (tree.get('meta', {}) or {}, tree.get('base_items', {}) or {})
    adv, emblems = (tree.get('advanced_items', {}) or {}, tree.get('emblems', {}) or {}); diamonds, special = (tree.get('diamonds', {}) or {}, tree.get('special_recipes', {}) or {})
    base_items = {n: dict(category=_s(v.get('category')) or '简易装备', description=_s(v.get('description'))) for n, v in base.items()}; advanced, recipes = ({}, [])
    for name, v in adv.items():
        comps = _strs(v.get('components')); advanced[name] = dict(components=comps, description=_s(v.get('description')), category=_s(v.get('category')) or '进阶装备')
        if len(comps) == 2: recipes.append({'pair': sorted(comps), 'result': name})
        else: issue('advanced_item_without_two_components:%s' % name)
    emblem_map = {n: dict(category=_s(v.get('category')) or '流派星徽', description=_s(v.get('description')), source=_s(v.get('source'))) for n, v in emblems.items()}
    codex_trim = [dict(name=_s(e.get('name')), category=_s(e.get('category')), description=_s(e.get('description')),
        recommended_characters=_strs(e.get('official_recommended_characters'))) for e in codex if _s(e.get('name'))]
    if int(meta.get('total_basic_items') or 0) != len(base_items): issue('basic_item_count_mismatch:%s!=%s' % (meta.get('total_basic_items'), len(base_items)))
    if int(meta.get('total_advanced_recipes') or 0) != len(recipes): issue('advanced_recipe_count_mismatch:%s!=%s' % (meta.get('total_advanced_recipes'), len(recipes)))
    if int(meta.get('total_emblems') or 0) != len(emblem_map): issue('emblem_count_mismatch:%s!=%s' % (meta.get('total_emblems'), len(emblem_map)))
    return dict(schema_version=SCHEMA_VERSION, season=SEASON, base_items=base_items, recipes=recipes, codex=codex_trim, meta=dict(version=_s(meta.get('version')), description=_s(meta.get('description'))),
        advanced_items=advanced, emblems=emblem_map, tree_by_base_item=tree.get('synthesis_tree_by_base_item', {}) or {}, diamonds={k: dict(description=_s(v.get('description'))) for k, v in diamonds.items()},
        special_recipes={k: dict(name=_s(v.get('name')), category=_s(v.get('category')), description=_s(v.get('description'))) for k, v in special.items()}, counts=dict(base_items=len(base_items),
        advanced_items=len(advanced), emblems=len(emblem_map), recipes=len(recipes), codex=len(codex_trim)))
HARD_RULES = {'initial_level': 3, 'win_streak_bonus': {'1': 1, '2': 2, '3': 3}, 'loss_streak_bonus': None, 'interest': {'step': 10, 'bonus_per_step': 1, 'max_bonus': 5}, 'default_copies_per_card': 9,
    'crystal_drop_independent_of_shop': True, 'shop_slots': 5, 'population_equals_level': True}
def _trio(d): return (int(d.get('step', 0)), int(d.get('bonus_per_step', 0)), int(d.get('max_bonus', 0)))
def build_economy():
    eco = jload('sim', 'economy_tables.json'); ov_initial = int(override_value('economy_tables.json', 'initial_level', HARD_RULES['initial_level']))
    ov_interest = override_value('economy_tables.json', 'interest', HARD_RULES['interest']); ov_streak = override_value('economy_tables.json', 'win_streak_bonus', HARD_RULES['win_streak_bonus'])
    if int(eco.get('initial_level', 0)) != ov_initial: issue('economy_initial_level_violates_hard_rule:%s' % eco.get('initial_level'))
    if {str(k): int(v) for k, v in (eco.get('win_streak_bonus') or {}).items()} != {str(k): int(v) for k, v in ov_streak.items()}:
        issue('economy_win_streak_violates_hard_rule:%s' % eco.get('win_streak_bonus'))
    if _trio(eco.get('interest') or {}) != _trio(ov_interest): issue('economy_interest_violates_hard_rule:%s' % (eco.get('interest') or {}))
    if eco.get('loss_streak_bonus') is not None: issue('economy_loss_streak_must_be_null')
    eco['schema_version'], eco['season'], eco['hard_rules'] = (SCHEMA_VERSION, SEASON, HARD_RULES); eco['win_streak_bonus'] = {str(k): int(v) for k, v in ov_streak.items()}
    eco['interest'] = dict(step=int(ov_interest['step']), bonus_per_step=int(ov_interest['bonus_per_step']), max_bonus=int(ov_interest['max_bonus'])); eco['initial_level'] = ov_initial
    eco['manual_overrides'] = [e['id'] for e in OVERRIDES['entries'] if e['target'] == 'economy_tables.json']
    for key in ('exp_to_next_level', 'base_round_income', 'sell_refund_table', 'buy_exp_cost', 'refresh_cost'):
        if key not in eco: issue('economy_missing:%s' % key)
    lv = eco.get('exp_to_next_level') or {}
    for lvl in range(1, 11):
        if str(lvl) not in lv: issue('economy_exp_missing_level:%d' % lvl)
    return eco
def build_shop_odds():
    odds = jload('sim', 'shop_odds.json'); table = odds.get('level_cost_odds') or {}
    for lvl in range(1, 11):
        row = table.get(str(lvl))
        if not row: issue('shop_odds_missing_level:%d' % lvl); continue
        total = sum((int(row.get(str(c), 0)) for c in range(1, 6)))
        if total != 100: issue('shop_odds_level_%d_sum:%d' % (lvl, total))
    ov_copies = int(override_value('shop_odds.json', 'default_copies_per_card', HARD_RULES['default_copies_per_card']))
    ov_crystal = bool(override_value('shop_odds.json', 'crystal_drop_independent_of_shop', True)); ov_slots = int(override_value('shop_odds.json', 'shop_slots', HARD_RULES['shop_slots']))
    if int(odds.get('default_copies_per_card', 0)) != ov_copies: issue('shop_odds_copies_violates_hard_rule:%s' % odds.get('default_copies_per_card'))
    if odds.get('crystal_drop_independent_of_shop') is not ov_crystal: issue('shop_odds_crystal_independence_violates_hard_rule')
    if int(odds.get('shop_slots', 0)) != ov_slots: issue('shop_odds_slots_violates_hard_rule:%s' % odds.get('shop_slots'))
    odds['schema_version'], odds['season'], odds['hard_rules'] = (SCHEMA_VERSION, SEASON, HARD_RULES)
    odds['default_copies_per_card'], odds['crystal_drop_independent_of_shop'] = (ov_copies, ov_crystal); odds['shop_slots'] = ov_slots
    odds['manual_overrides'] = [e['id'] for e in OVERRIDES['entries'] if e['target'] == 'shop_odds.json']
    if odds.get('population_by_level') != {str(i): i for i in range(1, 11)}: issue('shop_odds_population_estimated_overridden')
    odds['population_by_level'] = {str(i): i for i in range(1, 11)}; odds['population_by_level_source'] = 'user_confirmed_level_equals_pop'; return odds
def _pair(value):
    if not (isinstance(value, (list, tuple)) and len(value) >= 2): return [0, 0]
    try:
        return [int(value[0]), int(value[1])]
    except (TypeError, ValueError): return [0, 0]
def build_stage_flow():
    flow = jload('sim', 'stage_flow.json'); stages = []
    for plane in flow.get('planes') or []:
        pnum = int(plane.get('plane') or 0)
        for st in plane.get('stages') or []:
            sid = _s(st.get('stage_id'))
            try:
                p, r = sid.split('-')
                if int(p) != pnum: issue('stage_plane_mismatch:%s' % sid)
            except ValueError: issue('bad_stage_id:%s' % sid); r = '0'
            drops, node_type = (st.get('expected_drops') or {}, _s(st.get('node_type')))
            stages.append(dict(stage_id=sid, plane=pnum, round_in_plane=int(r), node_type=node_type, node_kind=_s(st.get('node_kind')), is_boss=node_type == 'boss', boss_stage=_s(plane.get('boss_stage')),
                triggers_modal=_strs(st.get('triggers_modal')), expected_drops=dict(equip_piece=_pair(drops.get('equip_piece')), crystal=_pair(drops.get('crystal')), gold=_pair(drops.get('gold')))))
    if len(stages) != 23: issue('stage_count_expected_23_got_%d' % len(stages))
    stages.sort(key=lambda s: (s['plane'], s['round_in_plane'])); catalog = flow.get('triggers_modal_catalog') or {}
    return dict(schema_version=SCHEMA_VERSION, season=flow.get('season') or SEASON, mode=flow.get('mode'), stages=stages, planes=[dict(plane=int(p.get('plane') or 0), name=_s(p.get('name')),
        stage_count=int(p.get('stage_count') or 0), boss_stage=_s(p.get('boss_stage')), bonus_note=_s(p.get('plane_bonus_note'))) for p in flow.get('planes') or []],
        modal_catalog={k: dict(desc=_s(v.get('desc')), source=_s(v.get('source'))) for k, v in catalog.items()}, stage_index={s['stage_id']: i for i, s in enumerate(stages)})
def build_combat_benchmark():
    cb = jload('sim', 'combat_benchmark.json')
    tiers = [{k: t.get(k) for k in ('id', 'name', 'enemy_hp_mult', 'enemy_atk_mult', 'enemy_speed_pct', 'affix_count', 'source', 'note') if k in t} for t in cb.get('difficulty_tiers') or []]
    curve = [{k: s.get(k) for k in ('stage_id', 'node_type', 'node_kind', 'enemy_power_index', 'boss_weight', 'recommended_team_power')} for s in cb.get('stage_power_curve') or []]
    if len(curve) != 23: issue('combat_curve_expected_23_got_%d' % len(curve))
    affixes = [dict(name=_s(a.get('name')), category=_s(a.get('category')), params=a.get('params') or {}, description=_s(a.get('description'))) for a in cb.get('affix_modifiers') or []]
    if len(affixes) != 53: issue('affix_count_expected_53_got_%d' % len(affixes))
    hp = cb.get('hp_loss_rules') or {}
    hp_trim = dict(trigger=_s(hp.get('trigger')), formula=_s(hp.get('formula')), death_rule=_s(hp.get('death_rule')), boss_extra_mult=float(hp.get('boss_extra_mult') or 1.6),
        base_loss_by_plane={k: v for k, v in (hp.get('base_loss_by_plane') or {}).items() if k != 'source'}, rank_from_hp={k: v for k, v in (hp.get('rank_from_hp') or {}).items() if k != 'source'},
        recovery_sources=hp.get('recovery_sources') or [])
    return dict(schema_version=SCHEMA_VERSION, season=cb.get('season') or SEASON, difficulty_tiers=tiers, initial_team_hp=int((cb.get('initial_team_hp') or {}).get('value') or 100),
        max_team_hp=int(cb.get('max_team_hp') or 100), stage_power_curve=curve, hp_loss_rules=hp_trim, affix_modifiers=affixes, adventures=[dict(id=_s(a.get('id')), name=_s(a.get('name')),
        trigger=_s(a.get('trigger')), wiki_status=_s(a.get('wiki_status')), effect=a.get('effect'), estimated_effect=_s(a.get('estimated_effect'))) for a in cb.get('adventures') or []],
        rival_factions=[dict(corp=_s(r.get('corp')), boss=_s(r.get('boss')), elite=_strs(r.get('elite')), normal=_strs(r.get('normal'))) for r in cb.get('rival_factions') or []],
        halo_effects=[dict(name=_s(h.get('name')), effect=_s(h.get('effect'))) for h in cb.get('protagonist_halo_effects') or []])
def build_affixes():
    cb = jload('sim', 'combat_benchmark.json'); wiki = (jload_optional('bwiki_affixes.json') or {}).get('by_name') or {}
    affixes = [dict(name=_s(a.get('name')), category=_s(a.get('category')), params=a.get('params') or {}, description=_s(a.get('description')) or _s((wiki.get(_s(a.get('name'))) or {}).get('description')),
        source=_s(a.get('source')) or 'wiki') for a in cb.get('affix_modifiers') or []]
    if len(affixes) != 53: issue('affixes_count_expected_53_got_%d' % len(affixes))
    return dict(schema_version=SCHEMA_VERSION, season=SEASON, count=len(affixes), affixes=affixes, by_name={a['name']: a for a in affixes})
def build_bosses():
    raw = jload('bwiki_bosses.json')
    bosses = [dict(name=_s(v.get('name') or name), raw_title=_s(v.get('raw_title')), groups=_strs(v.get('groups'))) for name, v in sorted((raw.get('by_boss_name') or {}).items()) if isinstance(v, dict)]
    by_group = {_s(g): dict(boss_names=_strs(v.get('boss_names')), elite_enemies=_strs(v.get('elite_enemies')), normal_enemies=_strs(v.get('normal_enemies'))) for g,
        v in sorted((raw.get('by_group_name') or {}).items()) if isinstance(v, dict)}
    if len(bosses) != int(raw.get('total_unique_bosses') or len(bosses)): issue('boss_count_mismatch')
    flow, cb = (jload('sim', 'stage_flow.json'), jload('sim', 'combat_benchmark.json')); weights = {_s(s.get('stage_id')): s for s in cb.get('stage_power_curve') or [] if isinstance(s, dict)}
    names_sorted = sorted((b['name'] for b in bosses)); by_stage = {}
    for plane in flow.get('planes') or []:
        pnum, sid = (int(plane.get('plane') or 0), _s(plane.get('boss_stage')))
        if not sid or not names_sorted: continue
        boss_name = names_sorted[(pnum - 1) % len(names_sorted)]; group = next((g for g, gv in sorted(by_group.items()) if boss_name in gv['boss_names']), '')
        w = float((weights.get(sid) or {}).get('boss_weight') or 1.0)
        by_stage[sid] = dict(stage_id=sid, plane=pnum, boss_name=boss_name, group=group, boss_weight=w, elites=list((by_group.get(group) or {}).get('elite_enemies') or []),
            normals=list((by_group.get(group) or {}).get('normal_enemies') or []), hp_mult=round(1.0 + 0.55 * w, 4), dps_mult=round(1.0 + 0.35 * w, 4), mechanic='boss_affix_soft_counter')
    if len(by_stage) != 3: issue('boss_stage_assignment_expected_3_got_%d' % len(by_stage))
    return dict(schema_version=SCHEMA_VERSION, season=SEASON, source='bwiki_bosses.json', count=len(bosses), total_groups=int(raw.get('total_groups') or len(by_group)),
        competitors=[_s(c.get('name') if isinstance(c, dict) else c) for c in raw.get('competitors') or []], bosses=bosses, by_boss_name={b['name']: b for b in bosses}, by_group_name=by_group,
        by_stage=by_stage, manual_overrides=[])
def _halo_rules_by_title():
    out = {}
    try:
        import yaml as _yaml; path = _src('protagonist_halo_rules.yaml')
        if os.path.isfile(path):
            with open(path, 'r', encoding='utf-8') as fh: doc = _yaml.safe_load(fh) or {}
            for r in doc.get('rules') or []:
                if isinstance(r, dict) and r.get('title'): out[_s(r['title'])] = r.get('target_constraints') or {}
    except Exception: return {}
    return out
def build_modals():
    env_raw = jload('investment_environment_weights.json')
    envs = [dict(name=_s(e.get('title')) or _s(e.get('name')), tier=_s(e.get('tier')), rarity=_s(e.get('rarity')), weight=float(e.get('weight') or 0.0), category=_s(e.get('category')),
        description=_s(e.get('desc')) or _s(e.get('description'))) for e in env_raw.get('environments') or []]
    if len(envs) != int(env_raw.get('total_count') or len(envs)): issue('env_count_mismatch')
    strat_raw = jload('investment_strategy_weights.json')
    strats = [dict(name=_s(n), tier=_s(v.get('tier')), weight=float(v.get('weight') or 0.0), rarity=_s(v.get('rarity')), source=_s(v.get('source')), description=_s(v.get('description'))) for n,
        v in (strat_raw.get('by_title') or {}).items()]
    if len(strats) != int(strat_raw.get('total_count') or len(strats)): issue('strategy_count_mismatch')
    halo_raw, halo_rules = (jload('protagonist_halo_weights.json'), _halo_rules_by_title()); halos = []
    for name, v in (halo_raw.get('by_title') or {}).items():
        tc = halo_rules.get(_s(name)) or {}
        halos.append(dict(name=_s(name), halo_id=_s(v.get('halo_id')), tier=_s(v.get('tier')), weight=float(v.get('weight') or 0.0), suitable_roles=_strs(v.get('suitable_roles')),
            suitable_bonds=_strs(v.get('suitable_bonds')), max_hp_to_pick=tc.get('max_hp_to_pick'), avoid_main_carry=bool(tc.get('avoid_main_carry', False)),
            prefer_low_weight_role=bool(tc.get('prefer_low_weight_role', False)), description=_s(v.get('description'))))
    if len(halos) != int(halo_raw.get('total_count') or len(halos)): issue('halo_count_mismatch')
    tea_raw, chi_raw = (jload('tea_break_weights.json'), jload('chimera_garden_weights.json'))
    tea_options = [dict(name=_s(n), weight=float(v.get('weight') or 0.0), aliases=_strs(v.get('aliases')), partner=_s(v.get('partner')), state_rules=v.get('state_rules') or {},
        stage_weights={k: float(x) for k, x in (v.get('stage_weights') or {}).items()}, description=_s(v.get('description'))) for n, v in (tea_raw.get('by_option') or {}).items()]
    chimeras = [dict(name=_s(n), weight=float(v.get('weight') or chi_raw.get('default_weight') or 60.0), prototype_role=_s(v.get('prototype_role')), effect_1star=_s(v.get('effect_1star')),
        prototype_on_field_bonus=float(v.get('prototype_on_field_bonus') or 0.0), stage_weights={k: float(x) for k, x in (v.get('stage_weights') or {}).items()}) for n,
        v in (chi_raw.get('by_name') or {}).items()]
    return dict(schema_version=SCHEMA_VERSION, season=SEASON, env=envs, strategy=strats, halo=halos, tea_break=dict(options=tea_options, description=_s(tea_raw.get('description')),
        default_option_weight=float(tea_raw.get('default_option_weight') or 55.0), return_base_weight=float(tea_raw.get('return_base_weight') or 10.0)), chimera=dict(options=chimeras,
        default_weight=float(chi_raw.get('default_weight') or 60.0), fallback_only_score_cap=float(chi_raw.get('fallback_only_score_cap') or 15.0)), supply={'option_count': 4, 'hero_slots': 1, 'item_slots': 1,
        'note': '补给节点 4 选 1，每个选项由 1 名英雄 + 1 件装备组成'}, encounter={'difficulty_tiers': [{'id': 'normal', 'name': '普通', 'enemy_mult': 1.0, 'drop_mult': 1.0, 'gold_bonus': 0, 'note': '稳定收益，风险低'}, {'id': 'danger',
        'name': '高危', 'enemy_mult': 1.45, 'drop_mult': 1.75, 'gold_bonus': 2, 'note': '战力倍率更高，掉落更丰厚'}]}, halo_refresh_cost=1, env_choices=3, strategy_choices=3, halo_choices=3, tea_break_choices=3,
        counts=dict(env=len(envs), strategy=len(strats), halo=len(halos), tea_break=len(tea_options), chimera=len(chimeras)))
def build_community_samples():
    samples, batches = ([], []); pattern = os.path.join(SRC_DIR, 'community_lineup_samples', '**', 'samples.json')
    for path in sorted(glob.glob(pattern, recursive=True)):
        try:
            with open(path, 'r', encoding='utf-8') as fh: blob = json.load(fh)
        except (OSError, ValueError) as exc: issue('community_sample_unreadable:%s:%s' % (os.path.basename(path), exc)); continue
        batches.append(_s(blob.get('batch')))
        for s in blob.get('samples') or []:
            item = dict(s); item.pop('image', None); item.pop('screenshot', None)
            item['lineup'] = [dict(role_name=_s(u.get('role_name')), star=int(u.get('star') or 1), item_count=int(u.get('item_count') or 0)) for u in item.get('lineup') or []]; samples.append(item)
    return dict(schema_version=SCHEMA_VERSION, season=SEASON, batches=[b for b in batches if b], count=len(samples), samples=samples)
def _dump(name, payload):
    os.makedirs(OUT_DIR, exist_ok=True); path = os.path.join(OUT_DIR, name)
    with open(path, 'w', encoding='utf-8') as fh: json.dump(payload, fh, ensure_ascii=False, indent=2); fh.write('\n')
    return path
BUILDERS = (('characters.json', build_characters), ('bonds.json', build_bonds), ('equipment.json', build_equipment), ('economy_tables.json', build_economy), ('shop_odds.json', build_shop_odds),
    ('stage_flow.json', build_stage_flow), ('combat_benchmark.json', build_combat_benchmark), ('affixes.json', build_affixes), ('bosses.json', build_bosses), ('modals.json', build_modals),
    ('community_samples.json', build_community_samples))
def _load_out(name):
    try:
        with open(os.path.join(OUT_DIR, name), 'r', encoding='utf-8') as fh: return json.load(fh)
    except (OSError, ValueError): return None
def check_hard_rules():
    eco, odds = (_load_out('economy_tables.json'), _load_out('shop_odds.json'))
    if eco is None: return ['unreadable:economy_tables.json']
    if odds is None: return ['unreadable:shop_odds.json']
    problems = []
    if int(eco.get('initial_level', 0) or 0) != 3: problems.append('hard_rule:initial_level_must_be_3')
    if {str(k): int(v) for k, v in (eco.get('win_streak_bonus') or {}).items()} != {'1': 1, '2': 2, '3': 3}: problems.append('hard_rule:win_streak_must_be_1_2_3')
    if eco.get('loss_streak_bonus') is not None: problems.append('hard_rule:loss_streak_must_be_null')
    if _trio(eco.get('interest') or {}) != (10, 1, 5): problems.append('hard_rule:interest_must_be_10_1_5')
    if int(odds.get('default_copies_per_card', 0) or 0) != 9: problems.append('hard_rule:copies_per_card_must_be_9')
    if odds.get('crystal_drop_independent_of_shop') is not True: problems.append('hard_rule:crystal_drop_must_be_independent')
    if {str(k): int(v) for k, v in (odds.get('population_by_level') or {}).items() if str(k).isdigit()} != {str(i): i for i in range(1, 11)}: problems.append('hard_rule:population_must_equal_level')
    return problems
def check_snapshot():
    if not os.path.isdir(OUT_DIR): return ['data directory missing: %s' % OUT_DIR]
    problems = []
    for name, required in REQUIRED.items():
        path = os.path.join(OUT_DIR, name)
        if not os.path.exists(path): problems.append('missing:%s' % name); continue
        try:
            with open(path, 'r', encoding='utf-8') as fh: payload = json.load(fh)
        except (OSError, ValueError) as exc: problems.append('unreadable:%s:%s' % (name, exc)); continue
        for key in required:
            if key not in payload: problems.append('missing_key:%s:%s' % (name, key))
            elif isinstance(payload[key], (list, dict)) and (not payload[key]): problems.append('empty:%s:%s' % (name, key))
    return problems
def export_model_to_autochess(model_dir=None): from cw_sim.run_discovery_benchmark import export_model_to_autochess as _exporter; return _exporter(model_dir=model_dir)
def build_all():
    out = {}
    for name, builder in BUILDERS:
        live = globals().get(getattr(builder, '__name__', ''), builder)
        try:
            out[name] = live()
        except (OSError, ValueError, KeyError) as exc: issue('build_failed:%s:%s' % (name, exc))
    return out
def _first_diff(expected, actual, path=''):
    if type(expected) is not type(actual): return '%s: type %s != %s' % (path or '<root>', type(expected).__name__, type(actual).__name__)
    if isinstance(expected, dict):
        for key in sorted(set(expected) | set(actual)):
            if key not in expected: return '%s.%s: extra in file' % (path, key)
            if key not in actual: return '%s.%s: missing in file' % (path, key)
            sub = _first_diff(expected[key], actual[key], '%s.%s' % (path, key))
            if sub: return sub
        return ''
    if isinstance(expected, list):
        if len(expected) != len(actual): return '%s: len %d != %d' % (path or '<root>', len(expected), len(actual))
        for idx, (a, b) in enumerate(zip(expected, actual)):
            sub = _first_diff(a, b, '%s[%d]' % (path, idx))
            if sub: return sub
        return ''
    if expected != actual: return '%s: %r != %r' % (path or '<root>', expected, actual)
    return ''
def check_snapshot_content():
    problems, fresh = ([], build_all())
    for name, _builder in BUILDERS:
        if name not in fresh: problems.append('rebuild_failed:%s' % name); continue
        path = os.path.join(OUT_DIR, name)
        if not os.path.exists(path): problems.append('missing:%s' % name); continue
        try:
            with open(path, 'r', encoding='utf-8') as fh: on_disk = json.load(fh)
        except (OSError, ValueError) as exc: problems.append('unreadable:%s:%s' % (name, exc)); continue
        diff = _first_diff(fresh[name], on_disk)
        if diff: problems.append('stale:%s:%s' % (name, diff))
    meta_path = os.path.join(OUT_DIR, 'meta.json')
    if not os.path.isfile(meta_path): return problems + ['missing:meta.json']
    try:
        with open(meta_path, 'r', encoding='utf-8') as fh: meta = json.load(fh)
    except (OSError, ValueError) as exc: problems.append('unreadable:meta.json:%s' % exc); meta = {}
    files_meta = meta.get('files') or {}
    for name, _builder in BUILDERS:
        path = os.path.join(OUT_DIR, name)
        if not os.path.isfile(path): continue
        if not files_meta.get(name): problems.append('meta_missing_file:%s' % name); continue
        if files_meta[name].get('generated_sha256') != _sha256_file(path): problems.append('fingerprint_mismatch:%s' % name)
    recorded = meta.get('source_sha256') or {}
    for rel, digest in source_fingerprints().items():
        if recorded.get(rel) != digest: problems.append('source_fingerprint_mismatch:%s' % rel)
    return problems
def _write_meta(written):
    meta = dict(schema_version=SCHEMA_VERSION, season=SEASON, files=written, issues=list(_issues), generated_at=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), source_root='autochess/data',
        independent=True, exporter='cw_sim.sync_data', source_sha256=source_fingerprints(), manual_overrides=overrides_report())
    _dump('meta.json', meta); return meta
def _print_overrides(note=''):
    print('  --- manual overrides (%d%s) ---' % (len(OVERRIDES['entries']), note))
    for row in overrides_report(): print('      - %-42s = %s  (%s)' % (row['id'], row['value'], row['reason']))
def main(argv):
    started = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    if '--export-model' in argv:
        print('== cw_sim export model to autochess (%s) ==' % started); idx = argv.index('--model-dir') if '--model-dir' in argv else -1
        print('  (single versioned exporter: cw_sim.run_discovery_benchmark)'); return export_model_to_autochess(model_dir=argv[idx + 1] if 0 <= idx < len(argv) - 1 else None)
    if '--check' in argv:
        problems = check_snapshot_content() + check_snapshot() + check_hard_rules(); print('== cw_sim data check (%s, schema %s) ==' % (started, SCHEMA_VERSION)); _print_overrides()
        for p in problems: print('  [FAIL]', p)
        if problems: return 1
        print('  OK: %d rebuilt artifacts match on-disk content + fingerprints + hard rules' % len(BUILDERS)); return 0
    print('== cw_sim sync_data (%s, schema %s) ==' % (started, SCHEMA_VERSION)); print('  source:', SRC_DIR); print('  target:', OUT_DIR)
    if not os.path.isdir(SRC_DIR): print('  [FAIL] source directory missing'); return 1
    written = {}
    for name, builder in BUILDERS:
        try:
            payload = builder()
        except (OSError, ValueError, KeyError) as exc: issue('build_failed:%s:%s' % (name, exc)); print('  [FAIL] %-26s %s' % (name, exc)); continue
        path = _dump(name, payload); size = os.path.getsize(path)
        written[name] = dict(bytes=size, generated_sha256=_sha256_file(path), sources=[dict(path=rel, sha256=_sha256_file(os.path.join(SRC_DIR, *rel.split('/')))) for rel in SOURCE_MAP.get(name,
            ()) if '*' not in rel])
        print('  [ OK ] %-26s %8.1f KB  sha=%s' % (name, size / 1024.0, written[name]['generated_sha256'][:12]))
    _print_overrides(', from overrides.yaml'); _write_meta(written); problems = check_snapshot() + check_hard_rules(); print('  --- field completeness ---')
    for name in REQUIRED: print('      %-26s %s' % (name, 'ok' if not any((p.endswith(name) for p in problems)) else 'PROBLEM'))
    if _issues:
        print('  --- issues (%d) ---' % len(_issues))
        for it in _issues: print('      -', it)
    if problems:
        print('  --- snapshot problems (%d) ---' % len(problems))
        for p in problems: print('      -', p)
        return 1
    print('  done: %d data files + meta.json' % len(written)); return 0
if __name__ == '__main__': sys.exit(main(sys.argv[1:]))
