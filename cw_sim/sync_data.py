# -*- coding: utf-8 -*-
"""cw_sim/sync_data.py - 离线数据同步打包工具（纯标准库，零 autochess 运行时依赖）。

从项目数据目录 autochess/data/ 读取原始 JSON，精简、去图、校验字段完整度后，
写入 cw_sim/data/ 下自包含快照。cw_sim 运行时只读取本目录，完全不依赖 autochess。

用法:
    python cw_sim/sync_data.py            # 生成全部数据文件
    python cw_sim/sync_data.py --check    # 只校验已有快照的字段完整度
"""
from __future__ import annotations

import datetime
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC_DIR = os.path.join(ROOT, "autochess", "data")
OUT_DIR = os.path.join(HERE, "data")
SCHEMA_VERSION = "1.0"
SEASON = "season_2"

ROW_MAP = {"前排": "front", "后排": "back", "前后排": "both"}
VALID_ROWS = ("front", "back", "both")

# 角色根名 / 别名回退表（运行期 data_loader 也有一份；这里负责打包进快照）
# 只有 targets 在 characters 中真实存在时才会写入，避免生成悬空别名。
ALIAS_OVERRIDES = {
    "开拓者": "开拓者·欢愉",
    "三月七": "三月七·巡猎",
    "知更鸟": "知更鸟·晴歌",
    "砂金": "砂金·戏浪",
    "刃": "千冶·刃",
    "千冶": "千冶·刃",
    "阮•梅": "阮·梅",
    "阮·梅": "阮·梅",
    "阮梅": "阮·梅",
}

REQUIRED = {
    "characters.json": ("characters", "by_cost", "by_name", "aliases"),
    "bonds.json": ("bonds", "by_name"),
    "equipment.json": ("base_items", "advanced_items", "emblems", "diamonds", "recipes", "tree_by_base_item"),
    "economy_tables.json": ("initial_level", "exp_to_next_level", "base_round_income",
                            "win_streak_bonus", "interest", "sell_refund_table", "hard_rules"),
    "shop_odds.json": ("level_cost_odds", "default_copies_per_card",
                       "crystal_drop_independent_of_shop", "shop_slots", "population_by_level"),
    "stage_flow.json": ("stages", "planes", "modal_catalog"),
    "combat_benchmark.json": ("difficulty_tiers", "stage_power_curve", "hp_loss_rules",
                              "affix_modifiers", "adventures", "rival_factions"),
    "modals.json": ("env", "strategy", "halo", "tea_break", "chimera", "supply"),
    "affixes.json": ("affixes", "by_name"),
    "community_samples.json": ("samples",),
}

_issues = []


def issue(msg):
    if msg not in _issues:
        _issues.append(msg)


def _src(*parts):
    return os.path.join(SRC_DIR, *parts)


def jload(*parts):
    path = _src(*parts)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def jload_optional(*parts):
    path = _src(*parts)
    if not os.path.exists(path):
        issue("missing_optional_source:%s" % "/".join(parts))
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError) as exc:
        issue("unreadable_source:%s:%s" % ("/".join(parts), exc))
        return None


def _s(value):
    return str(value).strip() if value is not None else ""


def _row_of(position):
    return ROW_MAP.get(_s(position), "both")


# --------------------------------------------------------------------------
# characters.json
# --------------------------------------------------------------------------
def build_characters():
    raw = jload("bwiki_characters_s2.json")
    roles = (jload("role_classifications.json") or {}).get("roles", {})
    ceq = jload("character_equipment.json")
    chars = []
    seen = set()
    for entry in raw:
        name = _s(entry.get("name"))
        if not name:
            issue("character_without_name")
            continue
        if name in seen:
            issue("duplicate_character:%s" % name)
            continue
        seen.add(name)
        raw_costs = entry.get("costs")
        if not isinstance(raw_costs, list):
            raw_costs = [entry.get("cost")] if entry.get("cost") is not None else []
        raw_costs = sorted({int(c) for c in raw_costs if isinstance(c, (int, float)) and c >= 1})
        costs = [c for c in raw_costs if 1 <= c <= 5]
        if not raw_costs:
            issue("character_without_cost:%s" % name)
            raw_costs = [1]
            costs = [1]
        elif not costs:
            # 例如「星神★阿哈」的 7 费为特殊星级，不属于商店 1~5 费池
            issue("special_tier_character:%s:%s" % (name, raw_costs))
            costs = [min(max(raw_costs[0], 1), 5)]
        eq = ceq.get(name, {}) or {}
        bonds = [ _s(b) for b in (entry.get("bonds") or []) if _s(b) ]
        if not bonds:
            issue("character_without_bonds:%s" % name)
        rtypes = [ _s(t) for t in (roles.get(name) or []) ]
        chars.append({
            "name": name,
            "cost": int(costs[0]),
            "costs": [int(c) for c in costs],
            "raw_costs": [int(c) for c in raw_costs],
            "bonds": bonds,
            "position": _s(entry.get("position")),
            "row": _row_of(entry.get("position")),
            "role_types": rtypes,
            "tags": [ _s(t) for t in (entry.get("tags") or []) if _s(t) ],
            "recommended_items": [ _s(i) for i in (eq.get("optimal_advanced_equipments") or []) if _s(i) ],
            "codex_advanced": [ _s(i) for i in (eq.get("official_codex_advanced") or []) if _s(i) ],
            "codex_emblems": [ _s(i) for i in (eq.get("official_codex_emblems") or []) if _s(i) ],
            "is_advisor": bool(entry.get("is_advisor")),
        })
    # 别名打包：显式覆盖表（目标必须真实存在）+ 由带中点全名派生根名
    names = {c["name"] for c in chars}
    aliases = {
        alias: target for alias, target in ALIAS_OVERRIDES.items()
        if target in names
    }
    alias_roots = {}
    for c in chars:
        nm = c["name"]
        if "·" in nm:
            stem = nm.split("·", 1)[0].strip()
            if stem and stem not in names:
                alias_roots.setdefault(stem, nm)
    for c in chars:
        for alias in sorted(aliases):
            if aliases[alias] == c["name"]:
                alias_roots.setdefault(alias, c["name"])

    by_cost = {}
    by_name = {}
    for idx, c in enumerate(chars):
        by_cost.setdefault(str(c["cost"]), []).append(c["name"])
        by_name[c["name"]] = idx
    for cost in range(1, 6):
        if not by_cost.get(str(cost)):
            issue("empty_cost_tier:%d" % cost)
    return {
        "schema_version": SCHEMA_VERSION,
        "season": SEASON,
        "count": len(chars),
        "characters": chars,
        "by_cost": by_cost,
        "by_name": by_name,
        "aliases": dict(sorted(aliases.items())),
        "alias_roots": dict(sorted(alias_roots.items())),
    }


# --------------------------------------------------------------------------
# bonds.json
# --------------------------------------------------------------------------
def build_bonds():
    raw = jload("bonds.json")
    tiers = (jload("bond_tiers.json") or {}).get("tiers", {})
    cls = (jload("bond_classifications.json") or {}).get("bonds", {})
    char_costs = {}
    try:
        for c in jload("bwiki_characters_s2.json"):
            costs = c.get("costs") if isinstance(c.get("costs"), list) else [c.get("cost")]
            costs = [int(x) for x in costs if isinstance(x, (int, float))]
            char_costs[_s(c.get("name"))] = min(costs) if costs else 1
    except (OSError, ValueError):
        pass
    bonds = []
    for b in raw:
        name = _s(b.get("name"))
        if not name:
            issue("bond_without_name")
            continue
        bid = _s(b.get("id"))
        breakpoints = tiers.get(bid) or b.get("breakpoints") or []
        breakpoints = sorted({int(x) for x in breakpoints if isinstance(x, (int, float))})
        if not breakpoints:
            issue("bond_without_breakpoints:%s" % name)
        members = []
        for m in b.get("characters") or []:
            mn = _s(m.get("name"))
            if not mn:
                continue
            members.append({"name": mn, "cost": int(m.get("cost") or char_costs.get(mn, 1))})
        bonds.append({
            "id": bid,
            "name": name,
            "type": _s(b.get("type")),
            "classifications": list(cls.get(name) or []),
            "breakpoints": breakpoints,
            "max_breakpoint": breakpoints[-1] if breakpoints else 1,
            "characters": members,
            "character_count": len(members),
            "description": _s(b.get("description")),
            "tier_effects": [
                {"count": int(e.get("count") or 0), "desc": _s(e.get("desc"))}
                for e in (b.get("tier_effects") or [])
                if e.get("count") is not None
            ],
        })
    by_name = {b["name"]: b for b in bonds}
    if len(by_name) != len(bonds):
        issue("duplicate_bond_name")
    return {
        "schema_version": SCHEMA_VERSION,
        "season": SEASON,
        "count": len(bonds),
        "bonds": bonds,
        "by_name": by_name,
    }


# --------------------------------------------------------------------------
# equipment.json
# --------------------------------------------------------------------------
def build_equipment():
    tree = jload("equipment_synthesis_tree.json")
    codex = jload("equipment.json")
    meta = tree.get("meta", {}) or {}
    base = tree.get("base_items", {}) or {}
    adv = tree.get("advanced_items", {}) or {}
    emblems = tree.get("emblems", {}) or {}
    diamonds = tree.get("diamonds", {}) or {}
    special = tree.get("special_recipes", {}) or {}
    by_base = tree.get("synthesis_tree_by_base_item", {}) or {}

    base_items = {
        name: {"category": _s(v.get("category")) or "简易装备",
               "description": _s(v.get("description"))}
        for name, v in base.items()
    }
    advanced = {}
    recipes = []
    for name, v in adv.items():
        comps = [ _s(c) for c in (v.get("components") or []) if _s(c) ]
        advanced[name] = {
            "components": comps,
            "description": _s(v.get("description")),
            "category": _s(v.get("category")) or "进阶装备",
        }
        if len(comps) == 2:
            recipes.append({"pair": sorted(comps), "result": name})
        else:
            issue("advanced_item_without_two_components:%s" % name)
    emblem_map = {
        name: {"category": _s(v.get("category")) or "流派星徽",
               "description": _s(v.get("description")),
               "source": _s(v.get("source"))}
        for name, v in emblems.items()
    }
    codex_trim = []
    for e in codex:
        nm = _s(e.get("name"))
        if not nm:
            continue
        codex_trim.append({
            "name": nm,
            "category": _s(e.get("category")),
            "description": _s(e.get("description")),
            "recommended_characters": [ _s(c) for c in (e.get("official_recommended_characters") or []) if _s(c) ],
        })
    if int(meta.get("total_basic_items") or 0) != len(base_items):
        issue("basic_item_count_mismatch:%s!=%s" % (meta.get("total_basic_items"), len(base_items)))
    if int(meta.get("total_advanced_recipes") or 0) != len(recipes):
        issue("advanced_recipe_count_mismatch:%s!=%s" % (meta.get("total_advanced_recipes"), len(recipes)))
    if int(meta.get("total_emblems") or 0) != len(emblem_map):
        issue("emblem_count_mismatch:%s!=%s" % (meta.get("total_emblems"), len(emblem_map)))
    return {
        "schema_version": SCHEMA_VERSION,
        "season": SEASON,
        "meta": {"version": _s(meta.get("version")),
                 "description": _s(meta.get("description"))},
        "base_items": base_items,
        "advanced_items": advanced,
        "emblems": emblem_map,
        "diamonds": {k: {"description": _s(v.get("description"))} for k, v in diamonds.items()},
        "special_recipes": {k: {"name": _s(v.get("name")),
                                "category": _s(v.get("category")),
                                "description": _s(v.get("description"))}
                            for k, v in special.items()},
        "tree_by_base_item": by_base,
        "recipes": recipes,
        "codex": codex_trim,
        "counts": {"base_items": len(base_items), "advanced_items": len(advanced),
                   "emblems": len(emblem_map), "recipes": len(recipes),
                   "codex": len(codex_trim)},
    }


# --------------------------------------------------------------------------
# economy_tables.json / shop_odds.json （硬性规则强制校验）
# --------------------------------------------------------------------------
HARD_RULES = {
    "initial_level": 3,
    "win_streak_bonus": {"1": 1, "2": 2, "3": 3},
    "loss_streak_bonus": None,
    "interest": {"step": 10, "bonus_per_step": 1, "max_bonus": 5},
    "default_copies_per_card": 9,
    "crystal_drop_independent_of_shop": True,
    "shop_slots": 5,
    "population_equals_level": True,
}


def build_economy():
    eco = jload("sim", "economy_tables.json")
    if int(eco.get("initial_level", 0)) != 3:
        issue("economy_initial_level_violates_hard_rule:%s" % eco.get("initial_level"))
    streak = {str(k): int(v) for k, v in (eco.get("win_streak_bonus") or {}).items()}
    if streak != {"1": 1, "2": 2, "3": 3}:
        issue("economy_win_streak_violates_hard_rule:%s" % streak)
    interest = eco.get("interest") or {}
    if (int(interest.get("step", 0)), int(interest.get("bonus_per_step", 0)),
            int(interest.get("max_bonus", 0))) != (10, 1, 5):
        issue("economy_interest_violates_hard_rule:%s" % interest)
    if eco.get("loss_streak_bonus") is not None:
        issue("economy_loss_streak_must_be_null")
    eco["schema_version"] = SCHEMA_VERSION
    eco["season"] = SEASON
    eco["hard_rules"] = HARD_RULES
    eco["win_streak_bonus"] = {"1": 1, "2": 2, "3": 3}
    eco["interest"] = {"step": 10, "bonus_per_step": 1, "max_bonus": 5}
    eco["initial_level"] = 3
    # 关键字段齐全性
    for key in ("exp_to_next_level", "base_round_income", "sell_refund_table", "buy_exp_cost", "refresh_cost"):
        if key not in eco:
            issue("economy_missing:%s" % key)
    lv = eco.get("exp_to_next_level") or {}
    for lvl in range(1, 11):
        if str(lvl) not in lv:
            issue("economy_exp_missing_level:%d" % lvl)
    return eco


def build_shop_odds():
    odds = jload("sim", "shop_odds.json")
    table = odds.get("level_cost_odds") or {}
    for lvl in range(1, 11):
        row = table.get(str(lvl))
        if not row:
            issue("shop_odds_missing_level:%d" % lvl)
            continue
        total = sum(int(row.get(str(c), 0)) for c in range(1, 6))
        if total != 100:
            issue("shop_odds_level_%d_sum:%d" % (lvl, total))
    if int(odds.get("default_copies_per_card", 0)) != 9:
        issue("shop_odds_copies_violates_hard_rule:%s" % odds.get("default_copies_per_card"))
    if odds.get("crystal_drop_independent_of_shop") is not True:
        issue("shop_odds_crystal_independence_violates_hard_rule")
    if int(odds.get("shop_slots", 0)) != 5:
        issue("shop_odds_slots_violates_hard_rule:%s" % odds.get("shop_slots"))
    odds["schema_version"] = SCHEMA_VERSION
    odds["season"] = SEASON
    odds["hard_rules"] = HARD_RULES
    odds["default_copies_per_card"] = 9
    odds["crystal_drop_independent_of_shop"] = True
    # 硬性不变量：人口 = 等级（源数据 population_by_level 为 estimated 且与
    # hard_rules.population_equals_level 冲突，此处按用户确认规则强制覆盖）
    if odds.get("population_by_level") != {str(i): i for i in range(1, 11)}:
        issue("shop_odds_population_estimated_overridden")
    odds["population_by_level"] = {str(i): i for i in range(1, 11)}
    odds["population_by_level_source"] = "user_confirmed_level_equals_pop"
    return odds


# --------------------------------------------------------------------------
# stage_flow.json
# --------------------------------------------------------------------------
def build_stage_flow():
    flow = jload("sim", "stage_flow.json")
    stages = []
    for plane in flow.get("planes") or []:
        pnum = int(plane.get("plane") or 0)
        for st in plane.get("stages") or []:
            sid = _s(st.get("stage_id"))
            try:
                p, r = sid.split("-")
                if int(p) != pnum:
                    issue("stage_plane_mismatch:%s" % sid)
            except ValueError:
                issue("bad_stage_id:%s" % sid)
                r = "0"
            drops = st.get("expected_drops") or {}
            stages.append({
                "stage_id": sid,
                "plane": pnum,
                "round_in_plane": int(r),
                "node_type": _s(st.get("node_type")),
                "node_kind": _s(st.get("node_kind")),
                "triggers_modal": [ _s(m) for m in (st.get("triggers_modal") or []) if _s(m) ],
                "expected_drops": {
                    "equip_piece": _pair(drops.get("equip_piece")),
                    "crystal": _pair(drops.get("crystal")),
                    "gold": _pair(drops.get("gold")),
                },
                "is_boss": _s(st.get("node_type")) == "boss",
                "boss_stage": _s(plane.get("boss_stage")),
            })
    if len(stages) != 23:
        issue("stage_count_expected_23_got_%d" % len(stages))
    stages.sort(key=lambda s: (s["plane"], s["round_in_plane"]))
    catalog = flow.get("triggers_modal_catalog") or {}
    return {
        "schema_version": SCHEMA_VERSION,
        "season": flow.get("season") or SEASON,
        "mode": flow.get("mode"),
        "stages": stages,
        "planes": [
            {"plane": int(p.get("plane") or 0), "name": _s(p.get("name")),
             "stage_count": int(p.get("stage_count") or 0),
             "boss_stage": _s(p.get("boss_stage")),
             "bonus_note": _s(p.get("plane_bonus_note"))}
            for p in (flow.get("planes") or [])
        ],
        "modal_catalog": {k: {"desc": _s(v.get("desc")), "source": _s(v.get("source"))}
                          for k, v in catalog.items()},
        "stage_index": {s["stage_id"]: i for i, s in enumerate(stages)},
    }


def _pair(value):
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return [int(value[0]), int(value[1])]
        except (TypeError, ValueError):
            return [0, 0]
    return [0, 0]


# --------------------------------------------------------------------------
# combat_benchmark.json （精简：去图标、保留数值与机制）
# --------------------------------------------------------------------------
def build_combat_benchmark():
    cb = jload("sim", "combat_benchmark.json")
    tiers = []
    for t in cb.get("difficulty_tiers") or []:
        tiers.append({k: t.get(k) for k in
                      ("id", "name", "enemy_hp_mult", "enemy_atk_mult", "enemy_speed_pct",
                       "affix_count", "source", "note") if k in t})
    curve = [{k: s.get(k) for k in ("stage_id", "node_type", "node_kind", "enemy_power_index",
                                    "boss_weight", "recommended_team_power")}
             for s in (cb.get("stage_power_curve") or [])]
    if len(curve) != 23:
        issue("combat_curve_expected_23_got_%d" % len(curve))
    affixes = []
    for a in cb.get("affix_modifiers") or []:
        desc = _s(a.get("description"))
        affixes.append({"name": _s(a.get("name")), "category": _s(a.get("category")),
                        "params": a.get("params") or {}, "description": desc})
    if len(affixes) != 53:
        issue("affix_count_expected_53_got_%d" % len(affixes))
    hp = cb.get("hp_loss_rules") or {}
    hp_trim = {
        "trigger": _s(hp.get("trigger")),
        "base_loss_by_plane": {k: v for k, v in (hp.get("base_loss_by_plane") or {}).items() if k != "source"},
        "formula": _s(hp.get("formula")),
        "boss_extra_mult": float(hp.get("boss_extra_mult") or 1.6),
        "death_rule": _s(hp.get("death_rule")),
        "rank_from_hp": {k: v for k, v in (hp.get("rank_from_hp") or {}).items() if k != "source"},
        "recovery_sources": hp.get("recovery_sources") or [],
    }
    halos = [{"name": _s(h.get("name")), "effect": _s(h.get("effect"))}
             for h in (cb.get("protagonist_halo_effects") or [])]
    adventures = []
    for a in cb.get("adventures") or []:
        adventures.append({
            "id": _s(a.get("id")), "name": _s(a.get("name")),
            "trigger": _s(a.get("trigger")),
            "wiki_status": _s(a.get("wiki_status")),
            "effect": a.get("effect"),
            "estimated_effect": _s(a.get("estimated_effect")),
        })
    rivals = [{"corp": _s(r.get("corp")), "boss": _s(r.get("boss")),
               "elite": [ _s(x) for x in (r.get("elite") or []) ],
               "normal": [ _s(x) for x in (r.get("normal") or []) ]}
              for r in (cb.get("rival_factions") or [])]
    return {
        "schema_version": SCHEMA_VERSION,
        "season": cb.get("season") or SEASON,
        "initial_team_hp": int((cb.get("initial_team_hp") or {}).get("value") or 100),
        "max_team_hp": int(cb.get("max_team_hp") or 100),
        "difficulty_tiers": tiers,
        "stage_power_curve": curve,
        "hp_loss_rules": hp_trim,
        "affix_modifiers": affixes,
        "adventures": adventures,
        "rival_factions": rivals,
        "halo_effects": halos,
    }


# --------------------------------------------------------------------------
# affixes.json
# --------------------------------------------------------------------------
def build_affixes():
    cb = jload("sim", "combat_benchmark.json")
    wiki = jload_optional("bwiki_affixes.json") or {}
    wiki_by_name = wiki.get("by_name") or {}
    affixes = []
    for a in cb.get("affix_modifiers") or []:
        name = _s(a.get("name"))
        desc = _s(a.get("description")) or _s((wiki_by_name.get(name) or {}).get("description"))
        affixes.append({
            "name": name,
            "category": _s(a.get("category")),
            "params": a.get("params") or {},
            "description": desc,
            "source": _s(a.get("source")) or "wiki",
        })
    if len(affixes) != 53:
        issue("affixes_count_expected_53_got_%d" % len(affixes))
    return {
        "schema_version": SCHEMA_VERSION,
        "season": SEASON,
        "count": len(affixes),
        "affixes": affixes,
        "by_name": {a["name"]: a for a in affixes},
    }


# --------------------------------------------------------------------------
# modals.json （投资环境 / 投资策略 / 主角光环 / 茶歇 / 奇美拉 / 补给 / 遭遇）
# --------------------------------------------------------------------------
def build_modals():
    env_raw = jload("investment_environment_weights.json")
    envs = []
    for e in env_raw.get("environments") or []:
        desc = _s(e.get("desc")) or _s(e.get("description"))
        name = _s(e.get("title")) or _s(e.get("name"))
        envs.append({"name": name, "tier": _s(e.get("tier")),
                     "weight": float(e.get("weight") or 0.0),
                     "rarity": _s(e.get("rarity")),
                     "category": _s(e.get("category")),
                     "description": desc})
    if len(envs) != int(env_raw.get("total_count") or len(envs)):
        issue("env_count_mismatch")

    strat_raw = jload("investment_strategy_weights.json")
    strats = []
    for name, v in (strat_raw.get("by_title") or {}).items():
        strats.append({"name": _s(name), "tier": _s(v.get("tier")),
                       "weight": float(v.get("weight") or 0.0),
                       "rarity": _s(v.get("rarity")),
                       "source": _s(v.get("source")),
                       "description": _s(v.get("description"))})
    if len(strats) != int(strat_raw.get("total_count") or len(strats)):
        issue("strategy_count_mismatch")

    halo_raw = jload("protagonist_halo_weights.json")
    halos = []
    for name, v in (halo_raw.get("by_title") or {}).items():
        halos.append({"name": _s(name), "halo_id": _s(v.get("halo_id")),
                      "tier": _s(v.get("tier")),
                      "weight": float(v.get("weight") or 0.0),
                      "suitable_roles": [ _s(r) for r in (v.get("suitable_roles") or []) if _s(r) ],
                      "suitable_bonds": [ _s(b) for b in (v.get("suitable_bonds") or []) if _s(b) ],
                      "description": _s(v.get("description"))})
    if len(halos) != int(halo_raw.get("total_count") or len(halos)):
        issue("halo_count_mismatch")

    tea_raw = jload("tea_break_weights.json")
    tea_options = []
    for name, v in (tea_raw.get("by_option") or {}).items():
        tea_options.append({
            "name": _s(name),
            "weight": float(v.get("weight") or 0.0),
            "aliases": [ _s(a) for a in (v.get("aliases") or []) if _s(a) ],
            "partner": _s(v.get("partner")),
            "stage_weights": {k: float(x) for k, x in (v.get("stage_weights") or {}).items()},
            "state_rules": v.get("state_rules") or {},
            "description": _s(v.get("description")),
        })

    chi_raw = jload("chimera_garden_weights.json")
    chimeras = []
    for name, v in (chi_raw.get("by_name") or {}).items():
        chimeras.append({
            "name": _s(name),
            "weight": float(v.get("weight") or chi_raw.get("default_weight") or 60.0),
            "prototype_role": _s(v.get("prototype_role")),
            "prototype_on_field_bonus": float(v.get("prototype_on_field_bonus") or 0.0),
            "effect_1star": _s(v.get("effect_1star")),
            "stage_weights": {k: float(x) for k, x in (v.get("stage_weights") or {}).items()},
        })

    return {
        "schema_version": SCHEMA_VERSION,
        "season": SEASON,
        "env": envs,
        "strategy": strats,
        "halo": halos,
        "tea_break": {
            "options": tea_options,
            "default_option_weight": float(tea_raw.get("default_option_weight") or 55.0),
            "return_base_weight": float(tea_raw.get("return_base_weight") or 10.0),
            "description": _s(tea_raw.get("description")),
        },
        "chimera": {
            "options": chimeras,
            "default_weight": float(chi_raw.get("default_weight") or 60.0),
            "fallback_only_score_cap": float(chi_raw.get("fallback_only_score_cap") or 15.0),
        },
        "supply": {
            "option_count": 4,
            "hero_slots": 1,
            "item_slots": 1,
            "note": "补给节点 4 选 1，每个选项由 1 名英雄 + 1 件装备组成",
        },
        "encounter": {
            "difficulty_tiers": [
                {"id": "normal", "name": "普通", "enemy_mult": 1.0,
                 "drop_mult": 1.0, "gold_bonus": 0, "note": "稳定收益，风险低"},
                {"id": "danger", "name": "高危", "enemy_mult": 1.45,
                 "drop_mult": 1.75, "gold_bonus": 2, "note": "战力倍率更高，掉落更丰厚"},
            ],
        },
        "halo_refresh_cost": 1,
        "env_choices": 3,
        "strategy_choices": 3,
        "halo_choices": 3,
        "tea_break_choices": 3,
        "counts": {"env": len(envs), "strategy": len(strats), "halo": len(halos),
                   "tea_break": len(tea_options), "chimera": len(chimeras)},
    }


# --------------------------------------------------------------------------
# community_samples.json
# --------------------------------------------------------------------------
def build_community_samples():
    samples = []
    batches = []
    pattern = os.path.join(SRC_DIR, "community_lineup_samples", "**", "samples.json")
    for path in sorted(glob.glob(pattern, recursive=True)):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                blob = json.load(fh)
        except (OSError, ValueError) as exc:
            issue("community_sample_unreadable:%s:%s" % (os.path.basename(path), exc))
            continue
        batches.append(_s(blob.get("batch")))
        for s in blob.get("samples") or []:
            item = dict(s)
            item.pop("image", None)
            item.pop("screenshot", None)
            lineup = []
            for u in item.get("lineup") or []:
                lineup.append({"role_name": _s(u.get("role_name")),
                               "star": int(u.get("star") or 1),
                               "item_count": int(u.get("item_count") or 0)})
            item["lineup"] = lineup
            samples.append(item)
    return {
        "schema_version": SCHEMA_VERSION,
        "season": SEASON,
        "batches": [b for b in batches if b],
        "count": len(samples),
        "samples": samples,
    }


# --------------------------------------------------------------------------
# 写入与校验
# --------------------------------------------------------------------------
def _dump(name, payload):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return path


BUILDERS = (
    ("characters.json", build_characters),
    ("bonds.json", build_bonds),
    ("equipment.json", build_equipment),
    ("economy_tables.json", build_economy),
    ("shop_odds.json", build_shop_odds),
    ("stage_flow.json", build_stage_flow),
    ("combat_benchmark.json", build_combat_benchmark),
    ("affixes.json", build_affixes),
    ("modals.json", build_modals),
    ("community_samples.json", build_community_samples),
)


def check_hard_rules():
    """校验已有快照中的硬性规则不变量（--check 也会执行）。"""
    problems = []
    try:
        with open(os.path.join(OUT_DIR, "economy_tables.json"), "r", encoding="utf-8") as fh:
            eco = json.load(fh)
    except (OSError, ValueError):
        return ["unreadable:economy_tables.json"]
    try:
        with open(os.path.join(OUT_DIR, "shop_odds.json"), "r", encoding="utf-8") as fh:
            odds = json.load(fh)
    except (OSError, ValueError):
        return ["unreadable:shop_odds.json"]
    if int(eco.get("initial_level", 0) or 0) != 3:
        problems.append("hard_rule:initial_level_must_be_3")
    if {str(k): int(v) for k, v in (eco.get("win_streak_bonus") or {}).items()} != {"1": 1, "2": 2, "3": 3}:
        problems.append("hard_rule:win_streak_must_be_1_2_3")
    if eco.get("loss_streak_bonus") is not None:
        problems.append("hard_rule:loss_streak_must_be_null")
    interest = eco.get("interest") or {}
    if (int(interest.get("step", 0) or 0), int(interest.get("bonus_per_step", 0) or 0),
            int(interest.get("max_bonus", 0) or 0)) != (10, 1, 5):
        problems.append("hard_rule:interest_must_be_10_1_5")
    if int(odds.get("default_copies_per_card", 0) or 0) != 9:
        problems.append("hard_rule:copies_per_card_must_be_9")
    if odds.get("crystal_drop_independent_of_shop") is not True:
        problems.append("hard_rule:crystal_drop_must_be_independent")
    pop = odds.get("population_by_level") or {}
    expected_pop = {str(i): i for i in range(1, 11)}
    got_pop = {str(k): int(v) for k, v in pop.items() if str(k).isdigit()}
    if got_pop != expected_pop:
        problems.append("hard_rule:population_must_equal_level")
    return problems


def check_snapshot():
    problems = []
    if not os.path.isdir(OUT_DIR):
        return ["data directory missing: %s" % OUT_DIR]
    for name, required in REQUIRED.items():
        path = os.path.join(OUT_DIR, name)
        if not os.path.exists(path):
            problems.append("missing:%s" % name)
            continue
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, ValueError) as exc:
            problems.append("unreadable:%s:%s" % (name, exc))
            continue
        for key in required:
            if key not in payload:
                problems.append("missing_key:%s:%s" % (name, key))
        for key in required:
            value = payload.get(key)
            if isinstance(value, (list, dict)) and not value:
                problems.append("empty:%s:%s" % (name, key))
    return problems


def export_model_to_autochess(model_dir=None):
    """将 cw_sim 自博弈迭代产物同步导出到主项目 autochess/data/ml/。"""
    from cw_sim.agents import DEFAULT_CARRY_PARTNERS, DEFAULT_CONDITIONAL_SUPPORTS

    src_dir = model_dir or os.path.join(HERE, "outputs", "discovery_guide_gated_v4")
    best_path = os.path.join(src_dir, "best_model.json")
    report_path = os.path.join(src_dir, "report.json")
    pairs_src = os.path.join(src_dir, "ranking_pairs_final.jsonl")

    if not os.path.isfile(best_path):
        print("  [FAIL] best_model.json not found:", best_path)
        return 1

    with open(best_path, "r", encoding="utf-8") as fh:
        best_data = json.load(fh)
    report_data = {}
    if os.path.isfile(report_path):
        with open(report_path, "r", encoding="utf-8") as fh:
            report_data = json.load(fh)

    lm = best_data.get("learned_model") or {}
    heldout = report_data.get("heldout_test_comparison") or {}
    cfg = report_data.get("config") or {}
    payload = {
        "schema_version": "1.0",
        "source": "cw_sim.self_iterate",
        "synced_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_dir": os.path.relpath(src_dir, ROOT).replace("\\", "/"),
        "metadata": {
            "difficulty": best_data.get("difficulty", cfg.get("difficulty", "A8_20")),
            "iterations": cfg.get("iterations", 10),
            "episodes_per_iter": cfg.get("episodes_per_iter", 200),
            "target_clear_rate": cfg.get("target_clear_rate", 0.5),
            "final_intensity": best_data.get("final_intensity", cfg.get("final_intensity")),
            "final_realism_params": best_data.get("final_realism_params") or {},
            "heldout_realistic_clear_rate": (heldout.get("evolved_on_realistic") or {}).get("clear_rate"),
            "heldout_realistic_sss_rate": (heldout.get("evolved_on_realistic") or {}).get("sss_rate"),
            "heldout_realistic_gain": (heldout.get("delta_on_realistic") or {}).get("clear_rate_diff"),
            "heldout_curriculum_clear_rate": ((heldout.get("evolved_on_final_curriculum") or {}).get("metrics") or {}).get("clear_rate"),
        },
        "dna": dict(best_data.get("dna") or {}),
        "role_bias": dict(sorted((lm.get("role_bias") or {}).items())),
        "bond_bias": dict(sorted((lm.get("bond_bias") or {}).items())),
        "synergy_bias": dict(sorted((lm.get("synergy_bias") or {}).items())),
        "carry_partners": {k: list(v) for k, v in sorted(DEFAULT_CARRY_PARTNERS.items())},
        "conditional_supports": {k: list(v) for k, v in sorted(DEFAULT_CONDITIONAL_SUPPORTS.items())},
        "fusion_config": {
            "role_bias_scale": 1.0,
            "bond_bias_scale": 0.45,
            "synergy_bias_scale": 0.75,
            "partner_binding_bonus": 9.0,
            "reverse_carry_bonus": 5.5,
            "unmatched_conditional_penalty": -10.0,
            "max_prior_delta": 14.0,
        },
    }

    ml_dir = os.path.join(SRC_DIR, "ml")
    models_dir = os.path.join(ml_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    prior_out = os.path.join(models_dir, "self_play_prior.json")
    with open(prior_out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("  [OK] exported self_play_prior ->", prior_out)

    if os.path.isfile(pairs_src):
        pairs_out = os.path.join(ml_dir, "self_play_ranking_pairs.jsonl")
        with open(pairs_src, "r", encoding="utf-8") as rf, open(pairs_out, "w", encoding="utf-8") as wf:
            content = rf.read()
            wf.write(content)
        n_rows = sum(1 for ln in content.splitlines() if ln.strip())
        print("  [OK] exported ranking pairs (%d rows) -> %s" % (n_rows, pairs_out))
    return 0


def main(argv):
    if "--export-model" in argv:
        started = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print("== cw_sim export model to autochess (%s) ==" % started)
        model_dir = None
        if "--model-dir" in argv:
            idx = argv.index("--model-dir")
            if idx + 1 < len(argv):
                model_dir = argv[idx + 1]
        return export_model_to_autochess(model_dir=model_dir)

    check_only = "--check" in argv
    started = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if check_only:
        problems = check_snapshot() + check_hard_rules()
        print("== cw_sim data check (%s) ==" % started)
        for p in problems:
            print("  [FAIL]", p)
        if problems:
            return 1
        print("  OK: %d files + hard rules" % len(REQUIRED))
        return 0

    print("== cw_sim sync_data (%s) ==" % started)
    print("  source:", SRC_DIR)
    print("  target:", OUT_DIR)
    if not os.path.isdir(SRC_DIR):
        print("  [FAIL] source directory missing")
        return 1
    written = {}
    for name, builder in BUILDERS:
        try:
            payload = builder()
        except (OSError, ValueError, KeyError) as exc:
            issue("build_failed:%s:%s" % (name, exc))
            print("  [FAIL] %-26s %s" % (name, exc))
            continue
        path = _dump(name, payload)
        size = os.path.getsize(path)
        written[name] = size
        print("  [ OK ] %-26s %8.1f KB" % (name, size / 1024.0))

    meta = {
        "schema_version": SCHEMA_VERSION,
        "season": SEASON,
        "generated_at": started,
        "source_root": "autochess/data",
        "independent": True,
        "files": {},
        "issues": list(_issues),
    }
    for name, size in written.items():
        meta["files"][name] = {"bytes": size}
    _dump("meta.json", meta)

    problems = check_snapshot() + check_hard_rules()
    print("  --- field completeness ---")
    for name in REQUIRED:
        print("      %-26s %s" % (name, "ok" if not any(p.endswith(name) for p in problems) else "PROBLEM"))
    if _issues:
        print("  --- issues (%d) ---" % len(_issues))
        for it in _issues:
            print("      -", it)
    if problems:
        print("  --- snapshot problems (%d) ---" % len(problems))
        for p in problems:
            print("      -", p)
        return 1
    print("  done: %d data files + meta.json" % len(written))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
