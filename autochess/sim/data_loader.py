# -*- coding: utf-8 -*-
"""
autochess/sim/data_loader.py - 仿真器统一数据加载层

优先读取 autochess/data/sim/*.json（BWIKI 实采数据）与 autochess/data/*.json（项目主库），
自动兼容列表型与字典型 JSON 结构，并始终强制保护用户已确认的实机硬性规则：
  - 初始等级：Lv3
  - 连胜奖励：1->+1, 2->+2, >=3->+3，失败清零
  - 利息：每 10 金币 +1，上限 +5（50G 满息）
  - 卡池：默认每张卡 9 张，晶矿掉落与未刷新商店相互异步独立
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _load_json_safe(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


DEFAULT_ECONOMY_TABLES: Dict[str, Any] = {
    "schema_version": "1.0",
    "initial_level": 3,
    "max_level": 10,
    "exp_to_next_level": {
        "1": 2, "2": 2, "3": 6, "4": 10, "5": 20, "6": 36, "7": 48, "8": 76, "9": 84,
    },
    "natural_exp_per_round": 2,
    "buy_exp_cost": 4,
    "buy_exp_gain": 4,
    "refresh_cost": 2,
    "base_round_income": {"1": 4, "2": 5, "3": 6, "boss": 7},
    "win_streak_bonus": {"1": 1, "2": 2, "3": 3},
    "loss_streak_bonus": {},
    "interest": {"step": 10, "bonus_per_step": 1, "max_bonus": 5},
    "sell_refund_table": {
        "1": {"1": 1, "2": 3, "3": 9},
        "2": {"1": 2, "2": 6, "3": 18},
        "3": {"1": 3, "2": 9, "3": 27},
        "4": {"1": 4, "2": 12, "3": 36},
        "5": {"1": 5, "2": 15, "3": 45},
    },
}

DEFAULT_SHOP_ODDS: Dict[str, Any] = {
    "schema_version": "1.0",
    "default_copies_per_card": 9,
    "crystal_drop_independent_of_shop": True,
    "shop_slots": 5,
    "population_by_level": {str(i): i for i in range(1, 11)},
    "level_cost_odds": {
        "1": {"1": 100, "2": 0, "3": 0, "4": 0, "5": 0},
        "2": {"1": 100, "2": 0, "3": 0, "4": 0, "5": 0},
        "3": {"1": 100, "2": 0, "3": 0, "4": 0, "5": 0},
        "4": {"1": 65, "2": 25, "3": 10, "4": 0, "5": 0},
        "5": {"1": 45, "2": 33, "3": 20, "4": 2, "5": 0},
        "6": {"1": 30, "2": 40, "3": 25, "4": 5, "5": 0},
        "7": {"1": 19, "2": 30, "3": 40, "4": 10, "5": 1},
        "8": {"1": 18, "2": 25, "3": 32, "4": 22, "5": 3},
        "9": {"1": 15, "2": 20, "3": 25, "4": 30, "5": 10},
        "10": {"1": 5, "2": 10, "3": 20, "4": 40, "5": 25},
    },
}

DEFAULT_STAGE_FLOW: Dict[str, Any] = {
    "schema_version": "1.0",
    "planes": [
        {
            "plane": 1,
            "stages": [
                {"stage_id": "1-1", "node_type": "combat", "triggers_modal": ["env_select"], "expected_drops": {"equip_piece": [1, 1], "crystal": [1, 1], "gold": [2, 3]}},
                {"stage_id": "1-2", "node_type": "combat", "triggers_modal": [], "expected_drops": {"equip_piece": [0, 1], "crystal": [1, 1], "gold": [1, 2]}},
                {"stage_id": "1-3", "node_type": "combat", "triggers_modal": ["strategy_select"], "expected_drops": {"equip_piece": [1, 1], "crystal": [0, 1], "gold": [2, 3]}},
                {"stage_id": "1-4", "node_type": "combat", "triggers_modal": [], "expected_drops": {"equip_piece": [0, 1], "crystal": [1, 1], "gold": [2, 3]}},
                {"stage_id": "1-5", "node_type": "supply", "triggers_modal": ["supply"], "expected_drops": {"equip_piece": [1, 1], "crystal": [1, 1], "gold": [0, 0]}},
                {"stage_id": "1-6", "node_type": "combat", "triggers_modal": ["tea_break"], "expected_drops": {"equip_piece": [0, 1], "crystal": [1, 1], "gold": [2, 3]}},
                {"stage_id": "1-7", "node_type": "encounter", "triggers_modal": ["encounter"], "expected_drops": {"equip_piece": [1, 1], "crystal": [1, 1], "gold": [3, 4]}},
                {"stage_id": "1-8", "node_type": "combat", "triggers_modal": ["protagonist_halo"], "expected_drops": {"equip_piece": [0, 1], "crystal": [1, 1], "gold": [2, 3]}},
                {"stage_id": "1-9", "node_type": "boss", "triggers_modal": [], "expected_drops": {"equip_piece": [2, 2], "crystal": [1, 2], "gold": [5, 6]}},
            ],
        },
        {
            "plane": 2,
            "stages": [
                {"stage_id": "2-1", "node_type": "combat", "triggers_modal": ["strategy_select"], "expected_drops": {"equip_piece": [1, 1], "crystal": [1, 1], "gold": [2, 3]}},
                {"stage_id": "2-2", "node_type": "combat", "triggers_modal": [], "expected_drops": {"equip_piece": [0, 1], "crystal": [1, 1], "gold": [2, 3]}},
                {"stage_id": "2-3", "node_type": "supply", "triggers_modal": ["supply"], "expected_drops": {"equip_piece": [1, 1], "crystal": [1, 1], "gold": [0, 0]}},
                {"stage_id": "2-4", "node_type": "combat", "triggers_modal": ["chimera_garden"], "expected_drops": {"equip_piece": [1, 1], "crystal": [1, 1], "gold": [2, 3]}},
                {"stage_id": "2-5", "node_type": "encounter", "triggers_modal": ["encounter"], "expected_drops": {"equip_piece": [1, 1], "crystal": [1, 1], "gold": [3, 5]}},
                {"stage_id": "2-6", "node_type": "combat", "triggers_modal": ["protagonist_halo"], "expected_drops": {"equip_piece": [1, 1], "crystal": [1, 1], "gold": [3, 4]}},
                {"stage_id": "2-7", "node_type": "boss", "triggers_modal": [], "expected_drops": {"equip_piece": [2, 2], "crystal": [1, 2], "gold": [6, 7]}},
            ],
        },
        {
            "plane": 3,
            "stages": [
                {"stage_id": "3-1", "node_type": "combat", "triggers_modal": ["strategy_select"], "expected_drops": {"equip_piece": [1, 1], "crystal": [1, 1], "gold": [3, 4]}},
                {"stage_id": "3-2", "node_type": "combat", "triggers_modal": [], "expected_drops": {"equip_piece": [1, 1], "crystal": [1, 1], "gold": [3, 4]}},
                {"stage_id": "3-3", "node_type": "supply", "triggers_modal": ["supply"], "expected_drops": {"equip_piece": [1, 1], "crystal": [1, 1], "gold": [0, 0]}},
                {"stage_id": "3-4", "node_type": "combat", "triggers_modal": ["tea_break"], "expected_drops": {"equip_piece": [1, 1], "crystal": [1, 1], "gold": [3, 4]}},
                {"stage_id": "3-5", "node_type": "encounter", "triggers_modal": ["encounter"], "expected_drops": {"equip_piece": [2, 2], "crystal": [1, 2], "gold": [4, 6]}},
                {"stage_id": "3-6", "node_type": "combat", "triggers_modal": [], "expected_drops": {"equip_piece": [1, 1], "crystal": [1, 1], "gold": [4, 5]}},
                {"stage_id": "3-7", "node_type": "boss", "triggers_modal": [], "expected_drops": {"equip_piece": [0, 0], "crystal": [0, 0], "gold": [0, 0]}},
            ],
        },
    ],
}

DEFAULT_COMBAT_BENCHMARK: Dict[str, Any] = {
    "schema_version": "1.0",
    "initial_team_hp": 100,
    "difficulty_tiers": {
        "standard": {"enemy_power_mult": 0.85, "hp_loss_mult": 0.85},
        "A8": {"enemy_power_mult": 1.10, "hp_loss_mult": 1.08},
        "A8_18": {"enemy_power_mult": 1.06, "hp_loss_mult": 1.05},
        "A8_20": {"enemy_power_mult": 1.12, "hp_loss_mult": 1.10},
    },
    "stage_power_curve": {
        "1-1": 24, "1-2": 32, "1-3": 42, "1-4": 54, "1-6": 68, "1-7": 82, "1-8": 96, "1-9": 122,
        "2-1": 145, "2-2": 170, "2-4": 205, "2-5": 240, "2-6": 280, "2-7": 345,
        "3-1": 395, "3-2": 445, "3-4": 510, "3-5": 580, "3-6": 655, "3-7": 775,
    },
    "hp_loss_rules": {
        "base_by_plane": {"1": 8, "2": 14, "3": 20},
        "boss_extra": 6,
        "deficit_scale": 12.0,
        "max_loss_per_round": 35,
    },
    "adventures": {
        "绯绯狐": {"round_gold_bonus": 1, "team_power_mult": 1.03},
        "泡泡狼": {"free_refreshes_banked": 2, "team_power_mult": 1.03},
        "周天鸽": {"interest_cap_delta": 1, "team_power_mult": 1.03},
    },
    "affix_modifiers": {
        "第一位面强化": {"plane_enemy_mults": {"1": 1.12}},
        "第二位面强化": {"plane_enemy_mults": {"2": 1.15}},
        "第三位面强化": {"plane_enemy_mults": {"3": 1.18}},
        "首领强化": {"boss_enemy_mult": 1.18},
        "小队生命刺客": {"hp_loss_mult": 1.25},
        "融资危机": {"refresh_cost_delta": 1},
        "开局不利": {"initial_hp_delta": -10},
        "侵蚀·随从强化": {"enemy_power_mult": 1.10},
    },
}


@dataclass
class CharacterSpec:
    name: str
    cost: int
    bonds: Tuple[str, ...]
    preferred_row: str  # "front" | "back" | "both"
    tags: Tuple[str, ...] = ()


@dataclass
class SimDataBundle:
    """仿真器运行所需的全部静态与规则数据集合。"""

    data_dir: Path
    characters: Dict[str, CharacterSpec] = field(default_factory=dict)
    bond_tiers: Dict[str, List[int]] = field(default_factory=dict)
    basic_items: List[str] = field(default_factory=list)
    advanced_items: List[str] = field(default_factory=list)
    synthesis_recipes: Dict[Tuple[str, str], str] = field(default_factory=dict)
    economy: Dict[str, Any] = field(default_factory=dict)
    shop_odds: Dict[str, Any] = field(default_factory=dict)
    stage_flow: List[Dict[str, Any]] = field(default_factory=list)
    combat_benchmark: Dict[str, Any] = field(default_factory=dict)
    env_weights: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    strategy_weights: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    halo_weights: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    chimera_weights: Dict[str, Any] = field(default_factory=dict)
    tea_break_weights: Dict[str, Any] = field(default_factory=dict)


def _normalize_row(raw_pos: str) -> str:
    txt = str(raw_pos or "").strip()
    if "前后" in txt or "both" in txt.lower():
        return "both"
    if "后" in txt or "back" in txt.lower():
        return "back"
    return "front"


def _normalize_sell_table(raw_table: Any) -> Dict[str, Dict[str, int]]:
    out = json.loads(json.dumps(DEFAULT_ECONOMY_TABLES["sell_refund_table"]))
    if not isinstance(raw_table, dict):
        return out
    for cost_k, star_map in raw_table.items():
        if not isinstance(star_map, dict):
            continue
        ck = str(cost_k)
        parsed: Dict[str, int] = {}
        for sk, val in star_map.items():
            sk_clean = str(sk).replace("star", "").strip()
            if sk_clean in ("1", "2", "3"):
                try:
                    parsed[sk_clean] = int(val)
                except (TypeError, ValueError):
                    pass
        if parsed:
            out[ck] = parsed
    return out


def _normalize_combat_benchmark(raw_cb: Any) -> Dict[str, Any]:
    out = json.loads(json.dumps(DEFAULT_COMBAT_BENCHMARK))
    if not isinstance(raw_cb, dict):
        return out

    # 1. initial_team_hp (int or {"value": 100})
    raw_hp = raw_cb.get("initial_team_hp")
    if isinstance(raw_hp, dict) and raw_hp.get("value") is not None:
        out["initial_team_hp"] = int(raw_hp["value"])
    elif isinstance(raw_hp, (int, float)):
        out["initial_team_hp"] = int(raw_hp)

    # 2. difficulty_tiers (list of BWIKI objects OR dict)
    raw_tiers = raw_cb.get("difficulty_tiers")
    if isinstance(raw_tiers, list):
        for entry in raw_tiers:
            if not isinstance(entry, dict) or not entry.get("id"):
                continue
            tid = str(entry["id"])
            hp_m = float(entry.get("enemy_hp_mult", 1.0) or 1.0)
            atk_m = float(entry.get("enemy_atk_mult", 1.0) or 1.0)
            spd_pct = float(entry.get("enemy_speed_pct", 0.0) or 0.0)
            # 将 BWIKI 敌方三维系数压缩为与标准博弈对齐的温和倍率
            combined = math.sqrt(max(0.5, hp_m * atk_m)) * (1.0 + spd_pct / 400.0)
            # 缩放到合理宏观战力区间（standard ≈ 0.85, A8 ≈ 1.12）
            scaled = 0.85 * (combined ** 0.45)
            out["difficulty_tiers"][tid] = {
                "enemy_power_mult": round(scaled, 3),
                "hp_loss_mult": round(0.85 + 0.25 * max(0.0, combined - 1.0), 3),
                "raw_wiki": entry,
            }
        # 确保 A8_18 / A8_20 别名可平滑继承 A8
        if "A8" in out["difficulty_tiers"]:
            a8_mult = out["difficulty_tiers"]["A8"]["enemy_power_mult"]
            out["difficulty_tiers"].setdefault("A8_18", {"enemy_power_mult": round(a8_mult * 0.97, 3), "hp_loss_mult": 1.05})
            out["difficulty_tiers"].setdefault("A8_20", {"enemy_power_mult": round(a8_mult * 1.02, 3), "hp_loss_mult": 1.10})
    elif isinstance(raw_tiers, dict):
        out["difficulty_tiers"].update(raw_tiers)

    # 3. stage_power_curve (keep calibrated curve; also preserve wiki metadata if list)
    raw_curve = raw_cb.get("stage_power_curve")
    if isinstance(raw_curve, dict):
        for sid, val in raw_curve.items():
            try:
                out["stage_power_curve"][str(sid)] = float(val)
            except (TypeError, ValueError):
                pass
    elif isinstance(raw_curve, list):
        out["stage_power_curve_wiki_meta"] = raw_curve

    # 4. hp_loss_rules
    raw_hp_rules = raw_cb.get("hp_loss_rules")
    if isinstance(raw_hp_rules, dict):
        base_map = raw_hp_rules.get("base_by_plane") or raw_hp_rules.get("base_loss_by_plane")
        if isinstance(base_map, dict):
            norm_base = {}
            for k, v in base_map.items():
                pk = str(k).replace("plane", "").strip()
                if pk in ("1", "2", "3"):
                    try:
                        norm_base[pk] = int(v)
                    except (TypeError, ValueError):
                        pass
            if norm_base:
                out["hp_loss_rules"]["base_by_plane"].update(norm_base)
        for k in ("boss_extra", "deficit_scale", "max_loss_per_round"):
            if k in raw_hp_rules and raw_hp_rules[k] is not None:
                out["hp_loss_rules"][k] = raw_hp_rules[k]

    # 5. affix_modifiers (parse BWIKI 53-entry list into executable numeric effects!)
    raw_affixes = raw_cb.get("affix_modifiers")
    if isinstance(raw_affixes, list):
        for af in raw_affixes:
            if not isinstance(af, dict) or not af.get("name"):
                continue
            name = str(af["name"]).strip()
            params = af.get("params") if isinstance(af.get("params"), dict) else {}
            desc = str(af.get("description") or "")
            eff: Dict[str, Any] = dict(out["affix_modifiers"].get(name, {}))
            if "refresh_cost" in params:
                eff["refresh_cost_delta"] = max(0, int(params["refresh_cost"]) - 2)
            elif "刷新" in desc and "3" in desc:
                eff["refresh_cost_delta"] = 1
            if "hp_pct" in params or "speed_pct" in params:
                hp_p = float(params.get("hp_pct", 0) or 0) / 100.0
                spd_p = float(params.get("speed_pct", 0) or 0) / 100.0
                mult = round(1.0 + hp_p * 0.35 + spd_p * 0.15, 3)
                if "第一位面" in name:
                    eff.setdefault("plane_enemy_mults", {})["1"] = mult
                elif "第二位面" in name:
                    eff.setdefault("plane_enemy_mults", {})["2"] = mult
                elif "第三位面" in name:
                    eff.setdefault("plane_enemy_mults", {})["3"] = mult
                elif "首领" in name:
                    eff["boss_enemy_mult"] = mult
                else:
                    eff["enemy_power_mult"] = mult
            if "开局不利" in name or ("初始" in desc and "-10" in desc):
                eff["initial_hp_delta"] = -10
            if "生命刺客" in name:
                eff["hp_loss_mult"] = 1.25
            out["affix_modifiers"][name] = eff
    elif isinstance(raw_affixes, dict):
        out["affix_modifiers"].update(raw_affixes)

    # 6. Preserve rival_factions & protagonist_halo_effects for inspection/scoring
    for extra_k in ("rival_factions", "protagonist_halo_effects", "adventures"):
        if extra_k in raw_cb and extra_k != "adventures":
            out[extra_k] = raw_cb[extra_k]
    if isinstance(raw_cb.get("adventures"), dict):
        out["adventures"].update(raw_cb["adventures"])
    elif isinstance(raw_cb.get("adventures"), list):
        out["adventures_wiki_meta"] = raw_cb["adventures"]

    return out


def load_sim_data(data_dir: Optional[Path] = None) -> SimDataBundle:
    """加载主数据目录与 data/sim/ 仿真配置，并确保用户硬性规则不变量生效。"""
    root = Path(data_dir) if data_dir is not None else _DEFAULT_DATA_DIR
    sim_dir = root / "sim"

    # 1. Characters (prefer bwiki_characters_s2.json, fallback characters.json)
    chars: Dict[str, CharacterSpec] = {}
    bwiki_chars = _load_json_safe(root / "bwiki_characters_s2.json", [])
    if isinstance(bwiki_chars, list):
        for entry in bwiki_chars:
            if not isinstance(entry, dict) or entry.get("is_advisor"):
                continue
            name = str(entry.get("name") or "").strip()
            if not name:
                continue
            raw_cost = entry.get("cost", 1)
            if isinstance(raw_cost, list):
                cost = int(raw_cost[0]) if raw_cost else 1
            else:
                try:
                    cost = int(raw_cost)
                except (TypeError, ValueError):
                    cost = 1
            cost = max(1, min(5, cost))
            bonds = tuple(str(b).strip() for b in (entry.get("bonds") or []) if str(b).strip())
            tags = tuple(str(t).strip() for t in (entry.get("tags") or []) if str(t).strip())
            chars[name] = CharacterSpec(
                name=name,
                cost=cost,
                bonds=bonds,
                preferred_row=_normalize_row(entry.get("position", "前排")),
                tags=tags,
            )

    if not chars:
        legacy = _load_json_safe(root / "characters.json", {})
        if isinstance(legacy, dict):
            for name, info in legacy.items():
                if not isinstance(info, dict):
                    continue
                cost = max(1, min(5, int(info.get("cost", 1) or 1)))
                bonds = tuple(str(b).strip() for b in (info.get("bonds") or []) if str(b).strip())
                chars[str(name)] = CharacterSpec(
                    name=str(name),
                    cost=cost,
                    bonds=bonds,
                    preferred_row=_normalize_row(info.get("position", "前排")),
                )

    # 2. Bond tiers
    raw_tiers = _load_json_safe(root / "bond_tiers.json", {})
    bond_tiers: Dict[str, List[int]] = {}
    if isinstance(raw_tiers, dict):
        for bname, tlist in raw_tiers.items():
            if isinstance(tlist, list):
                parsed = sorted({int(x) for x in tlist if str(x).isdigit()})
                if parsed:
                    bond_tiers[str(bname)] = parsed

    # 3. Equipment synthesis tree
    basic_items: List[str] = []
    advanced_items: List[str] = []
    recipes: Dict[Tuple[str, str], str] = {}
    synth = _load_json_safe(root / "equipment_synthesis_tree.json", {})
    if isinstance(synth, dict):
        by_adv = synth.get("advanced_to_components") or synth.get("recipes") or synth
        if isinstance(by_adv, dict):
            bset = set()
            for adv_name, comps in by_adv.items():
                if isinstance(comps, list) and len(comps) == 2 and all(isinstance(c, str) for c in comps):
                    c1, c2 = comps[0].strip(), comps[1].strip()
                    if c1 and c2:
                        advanced_items.append(str(adv_name).strip())
                        bset.add(c1)
                        bset.add(c2)
                        key = tuple(sorted((c1, c2)))
                        recipes[key] = str(adv_name).strip()
            basic_items = sorted(bset)
    if not basic_items:
        basic_items = ["折叠小刀", "生命之花", "以太钻头", "幸运星", "能量电池", "铁甲护腕", "疾风靴", "魔法书"]

    # 4. Economy tables
    raw_econ = _load_json_safe(sim_dir / "economy_tables.json", {})
    economy = json.loads(json.dumps(DEFAULT_ECONOMY_TABLES))
    if isinstance(raw_econ, dict):
        for k in ("max_level", "natural_exp_per_round", "buy_exp_cost", "buy_exp_gain", "refresh_cost"):
            if raw_econ.get(k) is not None:
                economy[k] = int(raw_econ[k])
        if isinstance(raw_econ.get("exp_to_next_level"), dict):
            for lk, val in raw_econ["exp_to_next_level"].items():
                if val is not None:
                    economy["exp_to_next_level"][str(lk)] = int(val)
        if isinstance(raw_econ.get("base_round_income"), dict):
            economy["base_round_income"] = raw_econ["base_round_income"]
        if isinstance(raw_econ.get("sell_refund_table"), dict):
            economy["sell_refund_table"] = _normalize_sell_table(raw_econ["sell_refund_table"])
    # 强制保护用户已核实的底层硬性规则
    economy["initial_level"] = 3
    economy["win_streak_bonus"] = {"1": 1, "2": 2, "3": 3}
    economy["interest"] = {"step": 10, "bonus_per_step": 1, "max_bonus": 5}

    # 5. Shop odds
    raw_odds = _load_json_safe(sim_dir / "shop_odds.json", {})
    shop_odds = json.loads(json.dumps(DEFAULT_SHOP_ODDS))
    if isinstance(raw_odds, dict):
        if isinstance(raw_odds.get("level_cost_odds"), dict) and raw_odds["level_cost_odds"]:
            shop_odds["level_cost_odds"] = raw_odds["level_cost_odds"]
        if raw_odds.get("shop_slots") is not None:
            shop_odds["shop_slots"] = int(raw_odds["shop_slots"])
    shop_odds["default_copies_per_card"] = 9
    shop_odds["crystal_drop_independent_of_shop"] = True
    # BWIKI 原文："等级对应可上阵角色数量" -> Lv3=3, Lv4=4, ..., Lv10=10
    shop_odds["population_by_level"] = {str(i): i for i in range(1, 11)}

    # 6. Stage flow
    raw_flow = _load_json_safe(sim_dir / "stage_flow.json", None)
    planes = (raw_flow or DEFAULT_STAGE_FLOW).get("planes") if isinstance(raw_flow, dict) else DEFAULT_STAGE_FLOW["planes"]
    if not planes:
        planes = DEFAULT_STAGE_FLOW["planes"]
    stage_flow: List[Dict[str, Any]] = []
    for p_entry in planes:
        plane_num = int(p_entry.get("plane", 1))
        for st in p_entry.get("stages") or []:
            item = dict(st)
            item["plane"] = plane_num
            stage_flow.append(item)

    # 7. Combat benchmark
    combat_benchmark = _normalize_combat_benchmark(
        _load_json_safe(sim_dir / "combat_benchmark.json", {})
    )

    # 8. Modal weight tables
    env_raw = _load_json_safe(root / "investment_environment_weights.json", {})
    strat_raw = _load_json_safe(root / "investment_strategy_weights.json", {})
    halo_raw = _load_json_safe(root / "protagonist_halo_weights.json", {})
    chimera_raw = _load_json_safe(root / "chimera_garden_weights.json", {})
    tea_raw = _load_json_safe(root / "tea_break_weights.json", {})

    return SimDataBundle(
        data_dir=root,
        characters=chars,
        bond_tiers=bond_tiers,
        basic_items=basic_items,
        advanced_items=sorted(set(advanced_items)),
        synthesis_recipes=recipes,
        economy=economy,
        shop_odds=shop_odds,
        stage_flow=stage_flow,
        combat_benchmark=combat_benchmark,
        env_weights=dict(env_raw.get("by_title", {})) if isinstance(env_raw, dict) else {},
        strategy_weights=dict(strat_raw.get("by_title", {})) if isinstance(strat_raw, dict) else {},
        halo_weights=dict(halo_raw.get("by_title", {})) if isinstance(halo_raw, dict) else {},
        chimera_weights=chimera_raw if isinstance(chimera_raw, dict) else {},
        tea_break_weights=tea_raw if isinstance(tea_raw, dict) else {},
    )
