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

def _resolve_strategy_select(env: Any, agent: Any) -> Optional[Tuple[str, float]]:
    if not env.bundle.strategy_cards: return None
    opts = _draw_or_refresh(env, agent, "strategy_select", env.bundle.strategy_cards, _modal_count(env, "strategy_choices", 3), exclude=set(env.modifiers.selected_strategies))
    if not opts: return None
    chosen = _choose_modal_with_noise(env, agent, "strategy_select", opts); title = _card_title(chosen)
    if title:
        env.modifiers.selected_strategies.append(title)
        if hasattr(env, "_update_enemy_difficulty_from_option"): env._update_enemy_difficulty_from_option(title, chosen)
    env.apply_effect_delta(parse_modal_effect(title, _card_desc(chosen), kind="strategy")); return f"strategy:{title}", 1.0

def _resolve_supply(env: Any, agent: Any) -> Optional[Tuple[str, float]]:
    rng: random.Random = env.rng
    try: n_opts = max(1, int((getattr(env.bundle, "supply_cfg", {}) or {}).get("option_count", 5) or 5))
    except (TypeError, ValueError): n_opts = 5
    opts: List[Dict[str, Any]] = []; drawn_from_pool: Dict[str, int] = {}
    for idx in range(n_opts):
        hero, from_pool = env.pool.draw_crystal_hero_tracked(env.level, rng, three_star_roles=env.get_three_star_roles())
        if hero is not None and from_pool: drawn_from_pool[hero.name] = drawn_from_pool.get(hero.name, 0) + 1
        item = rng.choice(env.bundle.basic_items) if env.bundle.basic_items else "折叠小刀"
        if idx == n_opts - 1 and env.bundle.emblems and rng.random() < 0.30: item = rng.choice(sorted(env.bundle.emblems.keys()))
        title = f"{hero.name if hero else '随机英雄'}+{item}"; opts.append({"title": title, "name": title, "hero": hero.name if hero else None, "drawn_from_pool": from_pool, "item": item, "weight": 50.0})
    chosen = _choose_modal_with_noise(env, agent, "supply", opts); granted = str(chosen.get("hero") or "") if chosen else ""
    granted_from_pool = bool(chosen.get("drawn_from_pool", True)) if chosen else False
    if granted:
        spec = env.bundle.characters.get(granted)
        if spec is None: granted = ""; granted_from_pool = False
        else:
            if not granted_from_pool: env.generated_hero_copies += 1
            env.add_hero_to_roster(spec)
    for hero_name in sorted(drawn_from_pool):
        refund = drawn_from_pool[hero_name] - (1 if (hero_name == granted and granted_from_pool) else 0)
        if refund > 0: env.pool.return_sold_unit(hero_name, refund)
    if not chosen: return None
    if chosen.get("item"): env.add_item_to_bag(str(chosen["item"]))
    return f"supply:{chosen.get('title')}", 1.0

def _resolve_encounter(env: Any, agent: Any) -> Optional[Tuple[str, float]]:
    tiers = (getattr(env.bundle, "encounter_cfg", {}) or {}).get("difficulty_tiers") or [ {"id": "normal", "name": "普通", "enemy_mult": 1.0, "drop_mult": 1.0, "gold_bonus": 0}, {"id": "danger", "name": "高危", "enemy_mult": 1.45, "drop_mult": 1.75, "gold_bonus": 2}]
    opts: List[Dict[str, Any]] = []
    for tier in tiers:
        risk = "high" if str(tier.get("id")) in ("danger", "high", "elite") else "low"; _raw_drop = tier.get("drop_mult"); drop_mult = 1.0 if _raw_drop is None else float(_raw_drop); _raw_enemy = tier.get("enemy_mult"); enemy_mult = 1.0 if _raw_enemy is None else float(_raw_enemy); name = str(tier.get("name") or tier.get("id") or "遭遇")
        opts.append({"title": name, "name": name, "risk": risk, "drop_mult": drop_mult, "enemy_mult": enemy_mult, "gold": int(tier.get("gold_bonus", 0) or 0), "items": max(0, int(round(drop_mult))), "weight": 60.0 if risk == "low" else 75.0})
    chosen = _choose_modal_with_noise(env, agent, "encounter", opts) or opts[0]; gold = max(0, int(chosen.get("gold", 0) or 0)); items = max(0, int(chosen.get("items", 1) or 0))
    # Defer encounter loot until combat victory (losing an encounter must not pay out victory rewards)
    env._pending_encounter_reward = (gold, items)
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
    rng, k = env.rng, _modal_count(env, "halo_choices", 3); refresh_cost = int((getattr(env.bundle, "modal_meta", {}) or {}).get("halo_refresh_cost", 1) or 1); opts = _draw_modal_options(env.bundle.halo_cards, k, rng)
    if not opts: return None
    for _ in range(2):
        if env.gold < refresh_cost or not hasattr(agent, "should_refresh_modal"): break
        if not agent.should_refresh_modal("protagonist_halo", opts, env): break
        env.gold -= refresh_cost; new_opts = _draw_modal_options(env.bundle.halo_cards, k, rng, exclude={_card_title(o) for o in opts})
        if not new_opts: break
        opts = new_opts
    chosen = _choose_modal_with_noise(env, agent, "protagonist_halo", opts) or opts[0]; target_role = agent.choose_halo_target(env, chosen) if hasattr(agent, "choose_halo_target") else ""
    title = _card_title(chosen); env.modifiers.selected_halos.append((title, target_role)); env.apply_effect_delta(parse_modal_effect(title, _card_desc(chosen), kind="halo")); return f"halo:{title}->{target_role}", 1.0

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

_MODAL_HANDLERS = {"env_select": _resolve_env_select, "strategy_select": _resolve_strategy_select, "supply": _resolve_supply, "encounter": _resolve_encounter, "protagonist_halo": _resolve_protagonist_halo, "train_shop": _resolve_train_shop, "equipment_reforge": _resolve_equipment_reforge}
_PLANE_HANDLERS = {"tea_break": _resolve_tea_break, "chimera_garden": _resolve_chimera_garden}

def resolve_modal_node(env: Any, agent: Any, modal_kind: str, *, stage_id: str, plane: int) -> Tuple[Optional[str], float]:
    kind = str(modal_kind or "").strip()
    if kind == "boss_preview": return _resolve_boss_preview(env, stage_id, plane)
    fn = _PLANE_HANDLERS.get(kind)
    if fn is not None: return fn(env, agent, plane) or (None, 1.0)
    fn = _MODAL_HANDLERS.get(kind); return (fn(env, agent) or (None, 1.0)) if fn else (None, 1.0)
