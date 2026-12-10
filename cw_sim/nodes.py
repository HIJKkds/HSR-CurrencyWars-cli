from __future__ import annotations; import random; from typing import Any, Dict, List, Optional, Sequence, Tuple; from cw_sim.effect_parser import parse_modal_effect; from cw_sim.schemas import SimMineralOrb

_TRAIN_SHOP_DEFAULT_WEIGHTS: Dict[str, float] = {"advanced_item": 55.0, "basic_item": 65.0, "gold": 70.0, "hero": 60.0}

def _card_title(card: Dict[str, Any]) -> str: return str(card.get("title") or card.get("name") or "").strip()

def _card_desc(card: Dict[str, Any]) -> str: return str(card.get("description") or card.get("desc") or "")

def _modal_count(env: Any, key: str, default: int) -> int:
    try: return max(1, int((getattr(env.bundle, "modal_meta", {}) or {}).get(key, default)))
    except (TypeError, ValueError): return default

def _modal_section(env: Any, name: str) -> Dict[str, Any]: section = (getattr(env.bundle, "modal_configs", {}) or {}).get(name); return dict(section) if isinstance(section, dict) else {}

def _cfg_int(cfg: Dict[str, Any], key: str, default: int, *, lo: int = 0, hi: int = 99) -> int:
    try: value = int(cfg.get(key, default) or default)
    except (TypeError, ValueError): value = int(default)
    return max(lo, min(hi, value))

def _cfg_float(cfg: Dict[str, Any], key: str, default: float) -> float:
    try: return float(cfg.get(key, default) or default)
    except (TypeError, ValueError): return float(default)

def _stage_weight(entry: Dict[str, Any], plane: int, default: float) -> float:
    try: return float((entry.get("stage_weights") or {}).get(f"{int(plane)}-", default))
    except (TypeError, ValueError): return float(default)

def _sample_range(spec: Any, rng: random.Random) -> int:
    if isinstance(spec, (list, tuple)) and len(spec) >= 2: lo, hi = int(spec[0]), int(spec[1]); return rng.randint(min(lo, hi), max(lo, hi))
    return max(0, int(spec)) if isinstance(spec, (int, float)) else 0

def _weighted_sample(options: Sequence[Dict[str, Any]], k: int, rng: random.Random) -> List[Dict[str, Any]]:
    pool = [o for o in options if float(o.get("weight", 0.0) or 0.0) > 0] or list(options); picked: List[Dict[str, Any]] = []
    while pool and len(picked) < max(1, k): choice = rng.choices(pool, weights=[float(o.get("weight", 1.0) or 1.0) for o in pool], k=1)[0]; picked.append(choice); pool = [o for o in pool if o is not choice]
    return picked

def _draw_modal_options(cards: List[Dict[str, Any]], k: int, rng: random.Random, exclude: Optional[set] = None) -> List[Dict[str, Any]]:
    excl = exclude or set(); pool = [c for c in cards if _card_title(c) not in excl] or sorted(cards, key=_card_title); return rng.sample(pool, k=min(k, len(pool))) if pool else []

def _draw_or_refresh(env: Any, agent: Any, kind: str, cards: List[Dict[str, Any]], k: int, exclude: Optional[set] = None) -> List[Dict[str, Any]]:
    opts = _draw_modal_options(cards, k, env.rng, exclude=exclude)
    if not opts or not hasattr(agent, "should_refresh_modal"): return opts
    if not agent.should_refresh_modal(kind, opts, env): return opts
    seen = (exclude or set()) | {_card_title(o) for o in opts}; return _draw_modal_options(cards, k, env.rng, exclude=seen) or opts

def generate_stage_mineral_orbs(env: Any, stage_spec: Dict[str, Any], *, plane: int, node_type: str) -> List[SimMineralOrb]:
    rng: random.Random = env.rng; drops = stage_spec.get("expected_drops") or {}; orbs: List[SimMineralOrb] = []; n_gold = _sample_range(drops.get("gold", 0), rng)
    if n_gold > 0: orbs.append(SimMineralOrb(kind="gold", value=n_gold, source=f"stage:{stage_spec.get('stage_id')}"))
    for _ in range(_sample_range(drops.get("equip_piece", drops.get("items", 0)), rng)):
        if node_type in ("boss", "encounter") and env.bundle.advanced_items and rng.random() < 0.22: orbs.append(SimMineralOrb(kind="advanced_item", value=rng.choice(sorted(env.bundle.advanced_items)), source="boss_or_encounter"))
        elif env.bundle.basic_items: orbs.append(SimMineralOrb(kind="basic_item", value=rng.choice(env.bundle.basic_items), source="stage_drop"))
    for _ in range(_sample_range(drops.get("crystal", drops.get("crystal_heroes", 0)), rng)):
        spec, from_pool = env.pool.draw_crystal_hero_tracked(env.level, rng, three_star_roles=env.get_three_star_roles())
        if spec is not None: orbs.append(SimMineralOrb(kind="hero", value=spec.name, source="crystal_drop", drawn_from_pool=from_pool))
    if plane >= 2 and node_type in ("boss", "encounter") and rng.random() < 0.25: orbs.append(SimMineralOrb(kind="wrench", value="拆装扳手", source="utility_drop"))
    if plane >= 2 and node_type == "boss" and env.bundle.advanced_items and rng.random() < 0.12:
        orbs.append(SimMineralOrb(kind="advanced_item", value=f"{rng.choice(sorted(env.bundle.advanced_items))}·特权", source="boss_privileged_drop"))
    bonus_orb_prob = float(getattr(env, "effect_flags", {}).get("crystal_bonus_orb_prob", 0.0) or 0.0)
    if bonus_orb_prob > 0.0 and orbs and rng.random() < bonus_orb_prob:
        orbs.append(SimMineralOrb(kind="gold", value=rng.randint(2, 4), source="crystal_miner_bonus"))
        if rng.random() < 0.08 and env.bundle.advanced_items:
            orbs.append(SimMineralOrb(kind="advanced_item", value=rng.choice(sorted(env.bundle.advanced_items)), source="crystal_miner_prismatic"))
    return orbs

def _choose_modal_with_noise(env: Any, agent: Any, modal_kind: str, options: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not options: return {}
    if hasattr(agent, "choose_modal_card"):
        chosen = agent.choose_modal_card(modal_kind, options, env) or options[0]
    elif hasattr(agent, "choose_modal_option"):
        idx = int(agent.choose_modal_option(env, modal_kind, options) or 0)
        chosen = options[max(0, min(len(options) - 1, idx))]
    else:
        chosen = options[0]
    noise = float(getattr(getattr(env, "realism_cfg", None), "modal_ocr_noise_prob", 0.0) or 0.0)
    if noise > 0.0 and len(options) > 1 and env.rng.random() < noise:
        others = [o for o in options if o is not chosen]
        if others:
            chosen = env.rng.choice(others); stats = getattr(env, "penalty_stats", None)
            if isinstance(stats, dict): stats["modal_misreads"] = stats.get("modal_misreads", 0) + 1
    return chosen

def _resolve_env_select(env: Any, agent: Any) -> Optional[Tuple[str, float]]:
    if not env.bundle.env_cards: return None
    opts = _draw_or_refresh(env, agent, "env_select", env.bundle.env_cards, _modal_count(env, "env_choices", 3))
    if not opts: return None
    chosen = _choose_modal_with_noise(env, agent, "env_select", opts); title = _card_title(chosen); env.modifiers.selected_env = title
    if "白银时代" in title: env.modifiers.no_strategy_diff_penalty = True
    env.apply_effect_delta(parse_modal_effect(title, _card_desc(chosen), kind="env"))
    return f"env:{title}", 1.0

_QUALITY_ORDER = ("silver", "gold", "prismatic")
_QUALITY_ALIASES = {"白银": "silver", "silver": "silver", "黄金": "gold", "gold": "gold", "棱彩": "prismatic", "prismatic": "prismatic", "彩": "prismatic"}

def _norm_quality(val: Any) -> str:
    return _QUALITY_ALIASES.get(str(val or "").strip().lower(), "")

def _filter_strategy_pool(env: Any, forced_quality: str = "") -> List[Dict[str, Any]]:
    cards = list(env.bundle.strategy_cards or ())
    if not cards: return []
    q = _norm_quality(forced_quality)
    if not q:
        idx = int(getattr(env.modifiers, "strategy_picks_done", 0) or 0)
        ov = getattr(env.modifiers, "strategy_quality_overrides", {}) or {}
        q = _norm_quality(ov.get(idx) or ov.get(-1) or "")
    up = int(getattr(env.modifiers, "next_strategy_upgrade", 0) or 0)
    if up > 0:
        cur_i = _QUALITY_ORDER.index(q) if q in _QUALITY_ORDER else 0
        q = _QUALITY_ORDER[min(len(_QUALITY_ORDER) - 1, cur_i + up)]
    if q:
        filtered = [c for c in cards if _norm_quality(c.get("rarity") or c.get("tier") or "") == q]
        if filtered: return filtered
    return cards

def _resolve_strategy_select(env: Any, agent: Any, forced_quality: str = "") -> Optional[Tuple[str, float]]:
    if not env.bundle.strategy_cards: return None
    pool = _filter_strategy_pool(env, forced_quality=forced_quality)
    excl = set(env.modifiers.selected_strategies)
    k = _modal_count(env, "strategy_choices", 3)
    opts = _draw_modal_options(pool, k, env.rng, exclude=excl)
    if opts and hasattr(agent, "should_refresh_modal") and agent.should_refresh_modal("strategy_select", opts, env):
        seen = excl | {_card_title(o) for o in opts}
        if (env.modifiers.partner_flags or {}).get("strategy_first_reroll_upgrade"):
            cur_q = _norm_quality(opts[0].get("rarity") or opts[0].get("tier") or "") or "silver"
            nxt_q = _QUALITY_ORDER[min(len(_QUALITY_ORDER) - 1, _QUALITY_ORDER.index(cur_q) + 1)]
            pool = _filter_strategy_pool(env, forced_quality=nxt_q)
        opts = _draw_modal_options(pool, k, env.rng, exclude=seen) or opts
    if not opts: return None
    chosen = _choose_modal_with_noise(env, agent, "strategy_select", opts); title = _card_title(chosen)
    env.modifiers.strategy_picks_done = int(getattr(env.modifiers, "strategy_picks_done", 0) or 0) + 1
    if int(getattr(env.modifiers, "next_strategy_upgrade", 0) or 0) > 0:
        env.modifiers.next_strategy_upgrade = 0
    if title:
        env.modifiers.selected_strategies.append(title)
        if hasattr(env, "_update_enemy_difficulty_from_option"): env._update_enemy_difficulty_from_option(title, chosen)
    eff = parse_modal_effect(title, _card_desc(chosen), kind="strategy")
    env.apply_effect_delta(eff)
    if eff.get("immediate_strategy_quality"):
        _resolve_strategy_select(env, agent, forced_quality=str(eff["immediate_strategy_quality"]))
    return f"strategy:{title}", 1.0

def _resolve_supply(env: Any, agent: Any, plane: int = 1) -> Optional[Tuple[str, float]]:
    rng: random.Random = env.rng
    pflags = getattr(env.modifiers, "partner_flags", {}) or {}
    try: base_opts = max(1, int((getattr(env.bundle, "supply_cfg", {}) or {}).get("option_count", 5) or 5))
    except (TypeError, ValueError): base_opts = 5
    n_opts = max(2, base_opts + int(getattr(env.modifiers, "supply_option_delta", 0) or 0))
    pref_cost: Optional[int] = None
    if pflags.get("supply_4cost_plane1") and plane == 1: pref_cost = 4
    elif pflags.get("supply_5cost_plane2") and plane == 2: pref_cost = 5
    elif pflags.get("supply_3star_1cost_conversion") and plane in (1, 2): pref_cost = 1
    emb_conv = int(pflags.get("supply_emblem_conversion", 0) or 0)
    emb_plane = int(pflags.get("supply_emblem_plane", 0) or 0)
    units_to_chests = bool(pflags.get("supply_units_to_item_chests"))
    extra_items = int(getattr(env.modifiers, "supply_extra_items", 0) or 0)
    opts: List[Dict[str, Any]] = []; drawn_from_pool: Dict[str, int] = {}
    for idx in range(n_opts):
        hero, from_pool = (None, False) if units_to_chests else env.pool.draw_crystal_hero_tracked(env.level, rng, preferred_cost=pref_cost, three_star_roles=env.get_three_star_roles())
        if hero is not None and from_pool: drawn_from_pool[hero.name] = drawn_from_pool.get(hero.name, 0) + 1
        items_list: List[str] = []
        if emb_conv > 0 and (emb_plane == 0 or emb_plane == plane) and env.bundle.emblems:
            for _ in range(emb_conv): items_list.append(rng.choice(sorted(env.bundle.emblems.keys())))
        else:
            item = rng.choice(env.bundle.basic_items) if env.bundle.basic_items else "折叠小刀"
            if idx == n_opts - 1 and env.bundle.emblems and rng.random() < 0.30: item = rng.choice(sorted(env.bundle.emblems.keys()))
            items_list.append(item)
        if units_to_chests and env.bundle.basic_items:
            items_list.append(rng.choice(env.bundle.basic_items))
        for _ in range(extra_items):
            if env.bundle.basic_items: items_list.append(rng.choice(env.bundle.basic_items))
        title = f"{hero.name if hero else '武装箱'}+{'+'.join(items_list)}"
        opts.append({"title": title, "name": title, "hero": hero.name if hero else None, "drawn_from_pool": from_pool, "item": items_list[0], "items": items_list, "weight": 50.0})
    chosen = _choose_modal_with_noise(env, agent, "supply", opts)
    all_in = int(getattr(env.modifiers, "supply_all_in_remaining", 0) or 0) > 0
    if all_in:
        env.modifiers.supply_all_in_remaining -= 1
        to_grant = list(opts)
    else:
        to_grant = [chosen] if chosen else []
        salvage_n = int(getattr(env.modifiers, "supply_salvage_count", 0) or 0)
        if salvage_n > 0 and chosen is not None:
            others = [o for o in opts if o is not chosen]
            if others: to_grant.extend(rng.sample(others, k=min(salvage_n, len(others))))
    kept_from_pool: Dict[str, int] = {}
    for pick in to_grant:
        granted = str(pick.get("hero") or "")
        granted_from_pool = bool(pick.get("drawn_from_pool", True))
        if granted and granted in env.bundle.characters:
            spec = env.bundle.characters[granted]
            if granted_from_pool: kept_from_pool[granted] = kept_from_pool.get(granted, 0) + 1
            else: env.generated_hero_copies += 1
            env.add_hero_to_roster(spec)
            if pflags.get("supply_2star_unit_conversion"):
                for _ in range(2): env._acquire_hero_copy(spec)
            elif pflags.get("supply_3star_1cost_conversion") and plane in (1, 2) and spec.cost == 1:
                for _ in range(8): env._acquire_hero_copy(spec)
        for it in (pick.get("items") or ([pick.get("item")] if pick.get("item") else [])):
            if it: env.add_item_to_bag(str(it))
    for hero_name in sorted(drawn_from_pool):
        refund = drawn_from_pool[hero_name] - kept_from_pool.get(hero_name, 0)
        if refund > 0: env.pool.return_sold_unit(hero_name, refund)
    if not chosen: return None
    return f"supply:{chosen.get('title')}", 1.0

def _resolve_encounter(env: Any, agent: Any) -> Optional[Tuple[str, float]]:
    tiers = (getattr(env.bundle, "encounter_cfg", {}) or {}).get("difficulty_tiers") or [ {"id": "normal", "name": "普通", "enemy_mult": 1.0, "drop_mult": 1.0, "gold_bonus": 0}, {"id": "danger", "name": "高危", "enemy_mult": 1.45, "drop_mult": 1.75, "gold_bonus": 2}]
    opts: List[Dict[str, Any]] = []
    for tier in tiers:
        risk = "high" if str(tier.get("id")) in ("danger", "high", "elite") else "low"; _raw_drop = tier.get("drop_mult"); drop_mult = 1.0 if _raw_drop is None else float(_raw_drop); _raw_enemy = tier.get("enemy_mult"); enemy_mult = 1.0 if _raw_enemy is None else float(_raw_enemy); name = str(tier.get("name") or tier.get("id") or "遭遇")
        opts.append({"title": name, "name": name, "risk": risk, "drop_mult": drop_mult, "enemy_mult": enemy_mult, "gold": int(tier.get("gold_bonus", 0) or 0), "items": max(0, int(round(drop_mult))), "weight": 60.0 if risk == "low" else 75.0})
    chosen = _choose_modal_with_noise(env, agent, "encounter", opts) or opts[0]; gold = max(0, int(chosen.get("gold", 0) or 0)); items = max(0, int(chosen.get("items", 1) or 0))
    # Defer encounter loot until combat victory (losing an encounter must not pay out victory rewards)
    tier_bonus = int(getattr(env.modifiers, "encounter_reward_tier_bonus", 0) or 0)
    env._pending_encounter_reward = (gold + 2 * tier_bonus, items + tier_bonus)
    _chosen_enemy = chosen.get("enemy_mult")
    return f"encounter:{_card_title(chosen)}", (1.0 if _chosen_enemy is None else float(_chosen_enemy))

def _resolve_tea_break(env: Any, agent: Any, plane: int) -> Optional[Tuple[str, float]]:
    opts: List[Dict[str, Any]] = []
    adv_partner = str(getattr(env.modifiers, "selected_adventure", "") or "").strip()
    for entry in (getattr(env.bundle, "tea_break_cfg", {}) or {}).get("options") or []:
        name = _card_title(entry)
        if not name or "开启" in name or "聊一聊" in name: continue
        weight = _stage_weight(entry, plane, float(entry.get("weight", 55.0) or 55.0)); rules = entry.get("state_rules") or {}; threshold = rules.get("low_hp_threshold")
        if threshold is not None and env.hp <= int(threshold): weight += float(rules.get("low_hp_bonus", 0.0) or 0.0)
        partner = str(entry.get("partner") or "").strip()
        if adv_partner and partner == adv_partner: weight += 25.0
        opts.append({"title": name, "name": name, "weight": weight, "description": _card_desc(entry), "partner": partner})
    if opts:
        k_tb = _modal_count(env, "tea_break_choices", 3)
        sampled = _weighted_sample(opts, min(k_tb, len(opts)), env.rng) if len(opts) > k_tb else opts
        chosen = _choose_modal_with_noise(env, agent, "tea_break", sampled) or sampled[0]; title = _card_title(chosen); env.apply_effect_delta(parse_modal_effect(title, _card_desc(chosen), kind="tea_break")); return f"tea_break:{title}", 1.0
    fallback = [{"title": "休整茶歇·金币", "name": "休整茶歇·金币", "reward": "gold", "value": 4, "weight": 72.0}, {"title": "休整茶歇·经验", "name": "休整茶歇·经验", "reward": "exp", "value": 4, "weight": 68.0}, {"title": "休整茶歇·散件", "name": "休整茶歇·散件", "reward": "item", "value": 1, "weight": 75.0}]
    chosen = _choose_modal_with_noise(env, agent, "tea_break", fallback) or fallback[0]; rew = chosen.get("reward")
    if rew == "gold": value = int(chosen.get("value", 4)); env.gold += value; env.total_gold_earned += value
    elif rew == "exp": env.add_exp(int(chosen.get("value", 4)))
    else: env.add_random_basic_item()
    return f"tea_break:{_card_title(chosen)}", 1.0

def _resolve_chimera_garden(env: Any, agent: Any, plane: int) -> Optional[Tuple[str, float]]:
    cfg = getattr(env.bundle, "chimera_cfg", {}) or {}; raw = cfg.get("options") or []
    if not raw: return None
    default_weight = float(cfg.get("default_weight", 60.0) or 60.0); field_names = {u.role_name for u in env.field_units}; entries: List[Dict[str, Any]] = []
    for entry in raw:
        name = _card_title(entry)
        if not name: continue
        weight = _stage_weight(entry, plane, float(entry.get("weight", default_weight) or default_weight)); proto = str(entry.get("prototype_role") or "")
        if proto and proto in field_names: weight += float(entry.get("prototype_on_field_bonus", 0.0) or 0.0)
        entries.append({"title": name, "name": name, "weight": weight, "description": str(entry.get("effect_1star") or "")})
    opts = _weighted_sample(entries, _modal_count(env, "chimera_garden", 3), env.rng); chosen = _choose_modal_with_noise(env, agent, "chimera_garden", opts) or opts[0]; title = _card_title(chosen)
    env.apply_effect_delta(parse_modal_effect(title, _card_desc(chosen), kind="chimera")); return f"chimera:{title}", 1.0

def _resolve_protagonist_halo(env: Any, agent: Any) -> Optional[Tuple[str, float]]:
    if not env.bundle.halo_cards or not env.field_units: return None
    rng, k = env.rng, _modal_count(env, "halo_choices", 3); refresh_cost = int((getattr(env.bundle, "modal_meta", {}) or {}).get("halo_refresh_cost", 1) or 1)
    halo_pool = list(env.bundle.halo_cards)
    if (getattr(env.modifiers, "partner_flags", {}) or {}).get("boosted_protagonist_halo_pool") and getattr(env.bundle, "halo_rules", None):
        strong = [c for c in halo_pool if str((env.bundle.halo_rules.get(_card_title(c)) or {}).get("impact_level") or "") in ("critical", "high")]
        if len(strong) >= k: halo_pool = strong
    opts = _draw_modal_options(halo_pool, k, rng)
    if not opts: return None
    for _ in range(2):
        if env.gold < refresh_cost or not hasattr(agent, "should_refresh_modal"): break
        if not agent.should_refresh_modal("protagonist_halo", opts, env): break
        env.gold -= refresh_cost; new_opts = _draw_modal_options(halo_pool, k, rng, exclude={_card_title(o) for o in opts})
        if not new_opts: break
        opts = new_opts
    chosen = _choose_modal_with_noise(env, agent, "protagonist_halo", opts) or opts[0]
    target_role = agent.choose_halo_target(env, chosen) if hasattr(agent, "choose_halo_target") else ""
    if not target_role and env.field_units:
        target_role = max(env.field_units, key=lambda u: (int(u.star or 1), int(u.cost or 1), len(u.equipped_items or ()))).role_name
    title = _card_title(chosen); desc = _card_desc(chosen)
    if hasattr(env, "apply_protagonist_halo"):
        actual_role = env.apply_protagonist_halo(title, desc, target_role)
        return f"halo:{title}->{actual_role}", 1.0
    env.modifiers.selected_halos.append((title, target_role)); env.apply_effect_delta(parse_modal_effect(title, desc, kind="halo")); return f"halo:{title}->{target_role}", 1.0

def _resolve_train_shop(env: Any, agent: Any) -> Tuple[str, float]:
    rng: random.Random = env.rng; cfg = _modal_section(env, "train_shop"); k = _cfg_int(cfg, "option_count", 3, lo=1, hi=6); gold_value = _cfg_int(cfg, "gold_value", 3, lo=1, hi=30)
    basic_count = _cfg_int(cfg, "basic_item_count", 2, lo=1, hi=4); wcfg = cfg.get("weights") if isinstance(cfg.get("weights"), dict) else {}; candidates: List[Dict[str, Any]] = []; explicit = cfg.get("options")
    if isinstance(explicit, list) and explicit:
        for entry in explicit:
            title = _card_title(entry) if isinstance(entry, dict) else ""
            if not title: continue
            candidates.append({"title": title, "name": title, "kind": str(entry.get("kind") or "gold"), "value": _cfg_int(entry, "value", gold_value, lo=0, hi=99), "count": _cfg_int(entry, "count", basic_count, lo=1, hi=4), "weight": _cfg_float(entry, "weight", 60.0)})
    else:
        if env.bundle.advanced_items:
            adv = rng.choice(sorted(env.bundle.advanced_items))
            candidates.append({"title": f"进阶装备·{adv}", "name": f"进阶装备·{adv}", "kind": "advanced_item", "value": adv, "count": 1, "weight": _cfg_float(wcfg, "advanced_item", _TRAIN_SHOP_DEFAULT_WEIGHTS["advanced_item"])})
        if env.bundle.basic_items:
            picked = [rng.choice(sorted(env.bundle.basic_items)) for _ in range(max(1, basic_count))]; joined = "、".join(picked)
            candidates.append({"title": f"简易装备包·{joined}", "name": f"简易装备包·{joined}", "kind": "basic_item", "value": picked, "count": len(picked), "weight": _cfg_float(wcfg, "basic_item", _TRAIN_SHOP_DEFAULT_WEIGHTS["basic_item"])})
        candidates.append({"title": f"金币·{gold_value}", "name": f"金币·{gold_value}", "kind": "gold", "value": gold_value, "count": 1, "weight": _cfg_float(wcfg, "gold", _TRAIN_SHOP_DEFAULT_WEIGHTS["gold"])})
        candidates.append({"title": "英雄晶矿球·随机英雄", "name": "英雄晶矿球·随机英雄", "kind": "hero", "value": None, "count": 1, "weight": _cfg_float(wcfg, "hero", _TRAIN_SHOP_DEFAULT_WEIGHTS["hero"])})
    if not candidates: return "train_shop:empty", 1.0
    opts = _weighted_sample(candidates, k, rng); chosen = _choose_modal_with_noise(env, agent, "train_shop", opts) or opts[0]; kind = str(chosen.get("kind") or "gold")
    if kind == "advanced_item":
        adv = str(chosen.get("value") or "")
        if adv and adv in env.bundle.advanced_items: env.add_item_to_bag(adv)
        elif env.bundle.advanced_items: env.add_item_to_bag(rng.choice(sorted(env.bundle.advanced_items)))
    elif kind == "basic_item":
        raw_items = chosen.get("value"); items = [str(x) for x in raw_items] if isinstance(raw_items, (list, tuple)) else []
        if not items and env.bundle.basic_items: items = [rng.choice(sorted(env.bundle.basic_items))]
        for item in items: env.add_item_to_bag(item)
    elif kind == "hero":
        spec = env.pool.draw_crystal_hero(env.level, rng, three_star_roles=env.get_three_star_roles(), respect_pool=True)
        if spec is not None: env.add_hero_to_roster(spec)
        elif env.bundle.basic_items: env.add_item_to_bag(rng.choice(sorted(env.bundle.basic_items)))
    else: gained = max(0, int(chosen.get("value") or 0) or gold_value); env.gold += gained; env.total_gold_earned += gained
    return f"train_shop:{_card_title(chosen)}", 1.0

def _resolve_equipment_reforge(env: Any, agent: Any) -> Tuple[str, float]:
    rng: random.Random = env.rng; k = _cfg_int(_modal_section(env, "equipment_reforge"), "option_count", 3, lo=1, hi=6); advanced = getattr(env.bundle, "advanced_items", {}) or {}; bag = getattr(env, "bag_items", None)
    if bag is None: return "equipment_reforge:no_bag", 1.0
    bag_advanced = [item for item in bag if item in advanced]
    if not bag_advanced:
        basics = sorted(getattr(env.bundle, "basic_items", []) or [])
        if not basics: return "equipment_reforge:no_target", 1.0
        material = rng.choice(basics); env.add_item_to_bag(material); return f"equipment_reforge:余料+{material}", 1.0
    target_opts = [{"title": n, "name": n, "item": n, "weight": 50.0} for n in sorted(set(bag_advanced))]; target_choice = _choose_modal_with_noise(env, agent, "equipment_reforge", target_opts)
    target_item = str((target_choice or target_opts[0]).get("item") or target_opts[0]["title"]); info = advanced.get(target_item); category = str(info.get("category") or "").strip() if isinstance(info, dict) else ""
    pool = [n for n in sorted(advanced) if n != target_item and (not category or str((advanced.get(n) or {}).get("category") or "").strip() == category)]; pool = pool or [n for n in sorted(advanced) if n != target_item]
    if not pool: return f"equipment_reforge:{target_item}->no_candidate", 1.0
    result_opts = _weighted_sample([{"title": n, "name": n, "item": n, "weight": 50.0} for n in pool], k, rng); result_choice = _choose_modal_with_noise(env, agent, "equipment_reforge", result_opts)
    new_item = _card_title(result_choice or result_opts[0])
    if new_item not in advanced: new_item = result_opts[0]["title"]
    idx = bag.index(target_item) if target_item in bag else -1
    if idx >= 0: bag[idx] = new_item
    else: env.add_item_to_bag(new_item)
    return f"equipment_reforge:{target_item}->{new_item}", 1.0

def _resolve_boss_preview(env: Any, stage_id: str, plane: int) -> Tuple[str, float]:
    preview = {"stage_id": stage_id, "plane": plane, "boss_enemy_mult": round(float(env.modifiers.boss_enemy_mult), 4), "plane_enemy_mult": round(float(env.modifiers.plane_enemy_mults.get(plane, 1.0)), 4), "affixes": list(env.modifiers.active_affixes)[:6]}
    env.boss_preview = preview; return f"boss_preview:{stage_id}(x{preview['boss_enemy_mult']})", 1.0

_MODAL_HANDLERS = {"env_select": _resolve_env_select, "strategy_select": _resolve_strategy_select, "encounter": _resolve_encounter, "protagonist_halo": _resolve_protagonist_halo, "train_shop": _resolve_train_shop, "equipment_reforge": _resolve_equipment_reforge}
_PLANE_HANDLERS = {"tea_break": _resolve_tea_break, "chimera_garden": _resolve_chimera_garden, "supply": _resolve_supply}

def resolve_modal_node(env: Any, agent: Any, modal_kind: str, *, stage_id: str, plane: int) -> Tuple[Optional[str], float]:
    kind = str(modal_kind or "").strip()
    if kind == "boss_preview": return _resolve_boss_preview(env, stage_id, plane)
    fn = _PLANE_HANDLERS.get(kind)
    if fn is not None: return fn(env, agent, plane) or (None, 1.0)
    fn = _MODAL_HANDLERS.get(kind); return (fn(env, agent) or (None, 1.0)) if fn else (None, 1.0)
