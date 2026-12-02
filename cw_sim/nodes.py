# -*- coding: utf-8 -*-
"""cw_sim/nodes.py - 基础晶矿掉落球与全 9 类货币战争节点处理器

覆盖的 9 类节点：combat / supply / encounter / boss + 5 类弹窗节点
（env_select / strategy_select / tea_break / chimera_garden / protagonist_halo），
以及 boss 前的 boss_preview 情报节点。

基础晶矿球 5 类：金币球 / 散件球 / 成装球 / 角色球 / 拆装扳手球。
所有弹窗选项与权重均来自 `cw_sim/data/modals.json`（title/name 双键兼容）。
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cw_sim.effect_parser import parse_modal_effect
from cw_sim.schemas import SimMineralOrb


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------
def _card_title(card: Dict[str, Any]) -> str:
    """弹窗卡片名：数据快照用 name，部分入口用 title，二者兼容。"""
    return str(card.get("title") or card.get("name") or "").strip()


def _card_desc(card: Dict[str, Any]) -> str:
    return str(card.get("description") or card.get("desc") or "")


def _modal_count(env: Any, key: str, default: int) -> int:
    meta = getattr(env.bundle, "modal_meta", {}) or {}
    try:
        return max(1, int(meta.get(key, default)))
    except (TypeError, ValueError):
        return default


def _stage_weight(entry: Dict[str, Any], plane: int, default: float) -> float:
    """按位面覆盖权重（数据中 stage_weights 的键形如 "1-" / "2-" / "3-"）。"""
    table = entry.get("stage_weights") or {}
    try:
        return float(table.get(f"{int(plane)}-", default))
    except (TypeError, ValueError):
        return float(default)


def _sample_range(spec: Any, rng: random.Random) -> int:
    if isinstance(spec, (list, tuple)) and len(spec) >= 2:
        lo, hi = int(spec[0]), int(spec[1])
        return rng.randint(min(lo, hi), max(lo, hi))
    if isinstance(spec, (int, float)):
        return max(0, int(spec))
    return 0


def _weighted_sample(options: Sequence[Dict[str, Any]], k: int, rng: random.Random) -> List[Dict[str, Any]]:
    """按 weight 不放回加权抽样（用于奇美拉/茶歇等 16 选 3 的真实节点体验）。"""
    pool = [o for o in options if float(o.get("weight", 0.0) or 0.0) > 0]
    if not pool:
        pool = list(options)
    picked: List[Dict[str, Any]] = []
    while pool and len(picked) < max(1, k):
        weights = [float(o.get("weight", 1.0) or 1.0) for o in pool]
        choice = rng.choices(pool, weights=weights, k=1)[0]
        picked.append(choice)
        pool = [o for o in pool if o is not choice]
    return picked


def _draw_modal_options(
    cards: List[Dict[str, Any]],
    k: int,
    rng: random.Random,
    exclude: Optional[set] = None,
) -> List[Dict[str, Any]]:
    excl = exclude or set()
    pool = [c for c in cards if _card_title(c) not in excl]
    if not pool:
        pool = sorted(cards, key=_card_title)
    if not pool:
        return []
    return rng.sample(pool, k=min(k, len(pool)))


# ---------------------------------------------------------------------------
# 基础晶矿球掉落（每节点）
# ---------------------------------------------------------------------------
def generate_stage_mineral_orbs(
    env: Any,
    stage_spec: Dict[str, Any],
    *,
    plane: int,
    node_type: str,
) -> List[SimMineralOrb]:
    """按位面与节点配置生成本回合掉落的基础晶矿球。"""
    rng: random.Random = env.rng
    drops = stage_spec.get("expected_drops") or {}
    orbs: List[SimMineralOrb] = []

    # 1. 金币晶矿球
    n_gold = _sample_range(drops.get("gold", 0), rng)
    if n_gold > 0:
        orbs.append(SimMineralOrb(kind="gold", value=n_gold, source=f"stage:{stage_spec.get('stage_id')}"))

    # 2. 装备散件晶矿球（首领/遭遇小概率直接出成装）
    n_equip = _sample_range(drops.get("equip_piece", drops.get("items", 0)), rng)
    for _ in range(n_equip):
        if node_type in ("boss", "encounter") and env.bundle.advanced_items and rng.random() < 0.22:
            adv_name = rng.choice(sorted(env.bundle.advanced_items.keys()))
            orbs.append(SimMineralOrb(kind="advanced_item", value=adv_name, source="boss_or_encounter"))
        elif env.bundle.basic_items:
            orbs.append(SimMineralOrb(kind="basic_item", value=rng.choice(env.bundle.basic_items), source="stage_drop"))

    # 3. 角色晶矿球（与未刷新商店严格异步独立！）
    n_crystal = _sample_range(drops.get("crystal", drops.get("crystal_heroes", 0)), rng)
    for _ in range(n_crystal):
        spec = env.pool.draw_crystal_hero(
            env.level,
            rng,
            three_star_roles=env.get_three_star_roles(),
        )
        if spec is not None:
            orbs.append(SimMineralOrb(kind="hero", value=spec.name, source="crystal_drop"))

    # 4. 位面 2/3 偶发掉落拆装扳手（模拟实局重铸/转移装备体验）
    if plane >= 2 and node_type in ("boss", "encounter") and rng.random() < 0.25:
        orbs.append(SimMineralOrb(kind="wrench", value="拆装扳手", source="utility_drop"))

    return orbs


def _choose_modal_with_noise(
    env: Any,
    agent: Any,
    modal_kind: str,
    options: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """调用智能体选择弹窗卡片，并按 realism_cfg.modal_ocr_noise_prob 模拟实局 OCR 误选。"""
    if not options:
        return {}
    chosen = agent.choose_modal_card(modal_kind, options, env) or options[0]
    rcfg = getattr(env, "realism_cfg", None)
    noise = float(getattr(rcfg, "modal_ocr_noise_prob", 0.0) or 0.0)
    if noise > 0.0 and len(options) > 1 and env.rng.random() < noise:
        others = [o for o in options if o is not chosen]
        if others:
            chosen = env.rng.choice(others)
            stats = getattr(env, "penalty_stats", None)
            if isinstance(stats, dict):
                stats["modal_misreads"] = stats.get("modal_misreads", 0) + 1
    return chosen


# ---------------------------------------------------------------------------
# 各弹窗节点
# ---------------------------------------------------------------------------
def _resolve_env_select(env: Any, agent: Any) -> Optional[Tuple[str, float]]:
    if not env.bundle.env_cards:
        return None
    rng: random.Random = env.rng
    k = _modal_count(env, "env_choices", 3)
    opts = _draw_modal_options(env.bundle.env_cards, k, rng)
    if not opts:
        return None
    if hasattr(agent, "should_refresh_modal") and agent.should_refresh_modal("env_select", opts, env):
        seen = {_card_title(o) for o in opts}
        new_opts = _draw_modal_options(env.bundle.env_cards, k, rng, exclude=seen)
        if new_opts:
            opts = new_opts
    chosen = _choose_modal_with_noise(env, agent, "env_select", opts)
    title = _card_title(chosen)
    env.modifiers.selected_env = title
    env.apply_effect_delta(parse_modal_effect(title, _card_desc(chosen), kind="env"))
    return f"env:{title}", 1.0


def _resolve_strategy_select(env: Any, agent: Any) -> Optional[Tuple[str, float]]:
    if not env.bundle.strategy_cards:
        return None
    rng: random.Random = env.rng
    k = _modal_count(env, "strategy_choices", 3)
    excl = set(env.modifiers.selected_strategies)
    opts = _draw_modal_options(env.bundle.strategy_cards, k, rng, exclude=excl)
    if not opts:
        return None
    if hasattr(agent, "should_refresh_modal") and agent.should_refresh_modal("strategy_select", opts, env):
        seen = excl | {_card_title(o) for o in opts}
        new_opts = _draw_modal_options(env.bundle.strategy_cards, k, rng, exclude=seen)
        if new_opts:
            opts = new_opts
    chosen = _choose_modal_with_noise(env, agent, "strategy_select", opts)
    title = _card_title(chosen)
    if title:
        env.modifiers.selected_strategies.append(title)
    env.apply_effect_delta(parse_modal_effect(title, _card_desc(chosen), kind="strategy"))
    return f"strategy:{title}", 1.0


def _resolve_supply(env: Any, agent: Any) -> Optional[Tuple[str, float]]:
    """补给节点：N 选 1，每个选项 = 1 名英雄 + 1 件散件（尾位有概率为星徽）。"""
    rng: random.Random = env.rng
    n_opts = 4  # 数据 modals.supply.option_count 的默认值，下面用数据覆盖
    cfg = getattr(env.bundle, "supply_cfg", {}) or {}
    try:
        n_opts = max(1, int(cfg.get("option_count", n_opts) or n_opts))
    except (TypeError, ValueError):
        pass
    supply_opts: List[Dict[str, Any]] = []
    for idx in range(n_opts):
        hero_spec = env.pool.draw_crystal_hero(env.level, rng, three_star_roles=env.get_three_star_roles())
        item_name = rng.choice(env.bundle.basic_items) if env.bundle.basic_items else "折叠小刀"
        if idx == n_opts - 1 and env.bundle.emblems and rng.random() < 0.30:
            item_name = rng.choice(sorted(env.bundle.emblems.keys()))
        supply_opts.append({
            "title": f"{hero_spec.name if hero_spec else '随机英雄'}+{item_name}",
            "name": f"{hero_spec.name if hero_spec else '随机英雄'}+{item_name}",
            "hero": hero_spec.name if hero_spec else None,
            "item": item_name,
            "weight": 50.0,
        })
    chosen = _choose_modal_with_noise(env, agent, "supply", supply_opts)
    if not chosen:
        return None
    if chosen.get("hero"):
        spec = env.bundle.characters.get(str(chosen["hero"]))
        if spec is not None:
            env.add_hero_to_roster(spec)
    if chosen.get("item"):
        env.add_item_to_bag(str(chosen["item"]))
    return f"supply:{chosen.get('title')}", 1.0


def _resolve_encounter(env: Any, agent: Any) -> Optional[Tuple[str, float]]:
    """遭遇节点：普通 vs 高危（enemy_mult / drop_mult / gold_bonus 来自数据）。"""
    tiers = (getattr(env.bundle, "encounter_cfg", {}) or {}).get("difficulty_tiers") or []
    if not tiers:
        tiers = [
            {"id": "normal", "name": "普通", "enemy_mult": 1.0, "drop_mult": 1.0, "gold_bonus": 0},
            {"id": "danger", "name": "高危", "enemy_mult": 1.45, "drop_mult": 1.75, "gold_bonus": 2},
        ]
    opts: List[Dict[str, Any]] = []
    for tier in tiers:
        risk = "high" if str(tier.get("id")) in ("danger", "high", "elite") else "low"
        drop_mult = float(tier.get("drop_mult", 1.0) or 1.0)
        opts.append({
            "title": str(tier.get("name") or tier.get("id") or "遭遇"),
            "name": str(tier.get("name") or tier.get("id") or "遭遇"),
            "risk": risk,
            "enemy_mult": float(tier.get("enemy_mult", 1.0) or 1.0),
            "gold": int(tier.get("gold_bonus", 0) or 0),
            "items": max(0, int(round(drop_mult))),
            "drop_mult": drop_mult,
            "weight": 60.0 if risk == "low" else 75.0,
        })
    chosen = _choose_modal_with_noise(env, agent, "encounter", opts) or opts[0]
    gold = max(0, int(chosen.get("gold", 0) or 0))
    if gold:
        env.gold += gold
        env.total_gold_earned += gold
    for _ in range(max(0, int(chosen.get("items", 1) or 0))):
        env.add_random_basic_item()
    return f"encounter:{_card_title(chosen)}", float(chosen.get("enemy_mult", 1.0) or 1.0)


def _resolve_tea_break(env: Any, agent: Any, plane: int) -> Optional[Tuple[str, float]]:
    """幕间茶歇：选项与权重来自 modals.tea_break（低血时「摇一摇」加权重）。"""
    rng: random.Random = env.rng
    raw = (getattr(env.bundle, "tea_break_cfg", {}) or {}).get("options") or []
    opts: List[Dict[str, Any]] = []
    for entry in raw:
        name = _card_title(entry)
        if not name or "开启" in name:
            continue
        base = float(entry.get("weight", 55.0) or 55.0)
        weight = _stage_weight(entry, plane, base)
        rules = entry.get("state_rules") or {}
        threshold = rules.get("low_hp_threshold")
        if threshold is not None and env.hp <= int(threshold):
            weight += float(rules.get("low_hp_bonus", 0.0) or 0.0)
        opts.append({"title": name, "name": name, "weight": weight,
                     "description": _card_desc(entry), "partner": entry.get("partner") or ""})
    if not opts:
        opts = [
            {"title": "休整茶歇·金币", "name": "休整茶歇·金币", "reward": "gold", "value": 4, "weight": 72.0},
            {"title": "休整茶歇·经验", "name": "休整茶歇·经验", "reward": "exp", "value": 4, "weight": 68.0},
            {"title": "休整茶歇·散件", "name": "休整茶歇·散件", "reward": "item", "value": 1, "weight": 75.0},
        ]
        chosen = _choose_modal_with_noise(env, agent, "tea_break", opts) or opts[0]
        rew = chosen.get("reward")
        if rew == "gold":
            env.gold += int(chosen.get("value", 4))
            env.total_gold_earned += int(chosen.get("value", 4))
        elif rew == "exp":
            env.add_exp(int(chosen.get("value", 4)))
        else:
            env.add_random_basic_item()
        return f"tea_break:{_card_title(chosen)}", 1.0

    chosen = _choose_modal_with_noise(env, agent, "tea_break", opts) or opts[0]
    title = _card_title(chosen)
    env.apply_effect_delta(parse_modal_effect(title, _card_desc(chosen), kind="tea_break"))
    return f"tea_break:{title}", 1.0


def _resolve_chimera_garden(env: Any, agent: Any, plane: int) -> Optional[Tuple[str, float]]:
    """奇兽花园：从数据化奇美拉池按权重抽 3 个候选，选 1 并应用 1★ 效果。"""
    rng: random.Random = env.rng
    cfg = getattr(env.bundle, "chimera_cfg", {}) or {}
    raw = cfg.get("options") or []
    if not raw:
        return None
    default_weight = float(cfg.get("default_weight", 60.0) or 60.0)
    entries: List[Dict[str, Any]] = []
    field_names = {u.role_name for u in env.field_units}
    for entry in raw:
        name = _card_title(entry)
        if not name:
            continue
        weight = _stage_weight(entry, plane, float(entry.get("weight", default_weight) or default_weight))
        proto = str(entry.get("prototype_role") or "")
        if proto and proto in field_names:
            weight += float(entry.get("prototype_on_field_bonus", 0.0) or 0.0)
        entries.append({"title": name, "name": name, "weight": weight,
                        "description": str(entry.get("effect_1star") or "")})
    k = _modal_count(env, "chimera_garden", 3)
    opts = _weighted_sample(entries, k, rng)
    chosen = _choose_modal_with_noise(env, agent, "chimera_garden", opts) or opts[0]
    title = _card_title(chosen)
    env.apply_effect_delta(parse_modal_effect(title, _card_desc(chosen), kind="chimera"))
    return f"chimera:{title}", 1.0


def _resolve_protagonist_halo(env: Any, agent: Any) -> Optional[Tuple[str, float]]:
    if not env.bundle.halo_cards or not env.field_units:
        return None
    rng: random.Random = env.rng
    k = _modal_count(env, "halo_choices", 3)
    refresh_cost = int((getattr(env.bundle, "modal_meta", {}) or {}).get("halo_refresh_cost", 1) or 1)
    opts = _draw_modal_options(env.bundle.halo_cards, k, rng)
    if not opts:
        return None
    # 最多 2 次花金币刷新弱光环（数据 halo_refresh_cost = 1G）
    for _ in range(2):
        if env.gold < refresh_cost:
            break
        if not hasattr(agent, "should_refresh_modal"):
            break
        if not agent.should_refresh_modal("protagonist_halo", opts, env):
            break
        env.gold -= refresh_cost
        seen = {_card_title(o) for o in opts}
        new_opts = _draw_modal_options(env.bundle.halo_cards, k, rng, exclude=seen)
        if not new_opts:
            break
        opts = new_opts
    chosen = _choose_modal_with_noise(env, agent, "protagonist_halo", opts) or opts[0]
    target_role = agent.choose_halo_target(env, chosen) if hasattr(agent, "choose_halo_target") else ""
    title = _card_title(chosen)
    env.modifiers.selected_halos.append((title, target_role))
    env.apply_effect_delta(parse_modal_effect(title, _card_desc(chosen), kind="halo"))
    return f"halo:{title}->{target_role}", 1.0


def _resolve_boss_preview(env: Any, stage_id: str, plane: int) -> Tuple[str, float]:
    """首领战前情报节点：公开当前敌情（词缀/首领乘区），供智能体决策。"""
    preview = {
        "stage_id": stage_id,
        "plane": plane,
        "boss_enemy_mult": round(float(env.modifiers.boss_enemy_mult), 4),
        "plane_enemy_mult": round(float(env.modifiers.plane_enemy_mults.get(plane, 1.0)), 4),
        "affixes": list(env.modifiers.active_affixes)[:6],
    }
    env.boss_preview = preview
    return f"boss_preview:{stage_id}(x{preview['boss_enemy_mult']})", 1.0


def resolve_modal_node(
    env: Any,
    agent: Any,
    modal_kind: str,
    *,
    stage_id: str,
    plane: int,
) -> Tuple[Optional[str], float]:
    """执行单个弹窗节点并直接把结构化效果写入 env。

    返回 (event_label, extra_enemy_mult)：遭遇高危选项会同时抬高本关敌方战力。
    """
    kind = str(modal_kind or "").strip()
    if kind == "env_select":
        return _resolve_env_select(env, agent) or (None, 1.0)
    if kind == "strategy_select":
        return _resolve_strategy_select(env, agent) or (None, 1.0)
    if kind == "supply":
        return _resolve_supply(env, agent) or (None, 1.0)
    if kind == "encounter":
        return _resolve_encounter(env, agent) or (None, 1.0)
    if kind == "tea_break":
        return _resolve_tea_break(env, agent, plane) or (None, 1.0)
    if kind == "chimera_garden":
        return _resolve_chimera_garden(env, agent, plane) or (None, 1.0)
    if kind == "protagonist_halo":
        return _resolve_protagonist_halo(env, agent) or (None, 1.0)
    if kind == "boss_preview":
        return _resolve_boss_preview(env, stage_id, plane)
    return None, 1.0

