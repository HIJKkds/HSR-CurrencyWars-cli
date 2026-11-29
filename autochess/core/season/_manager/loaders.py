# -*- coding: utf-8 -*-
"""
core/season/_manager/loaders.py - 赛季 JSON/YAML 数据段纯解析与加载器（统一经由 DataRepository 读取）
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.season.schema import (
    BondConfig,
    BondInteractionMode,
    CharacterConfig,
    EmpowermentConfig,
    EquipmentCategory,
    EquipmentConfig,
    PositioningMode,
    SeasonManifest,
    StrategyCardConfig,
)

_COST_BASE_SCORES: Dict[int, float] = {1: 100.0, 2: 100.0, 3: 100.0, 4: 100.0, 5: 100.0}
_FUNCTIONAL_ITEM_NAMES: frozenset[str] = frozenset({
    "冶金炉", "拆装扳手", "精密拆装扳手", "特权赋予卡",
    "重铸器", "重组器", "员工投影仪", "完美投影仪",
    "简易武装箱", "武装箱", "星徽盲袋",
})
_FUNCTIONAL_CATEGORIES: frozenset[str] = frozenset({"消耗品", "武装箱"})
_RARITY_MAP: Dict[str, str] = {"白银": "SILVER", "黄金": "GOLD", "棱彩": "PRISMATIC"}
_ENV_SCORE_MAP: Dict[str, float] = {"T0": 95.0, "T1": 85.0, "T2": 70.0, "T3": 50.0}

_EQUIPMENT_VARIANT_PREFIX_RE = re.compile(r"^改件[·•.\s-]*")
_EQUIPMENT_VARIANT_SUFFIX_RE = re.compile(
    r"(?:[·•.\s-]*(?:特权|ProMax|Pro|Max|LV\.?\d+|\+))+$",
    re.IGNORECASE,
)


def normalize_equipment_variant_name(
    name: str,
    known_equipment: Optional[Dict[str, Any]] = None,
) -> str:
    """将特权装备（如 反重力皮靴·特权）、改件前缀（如 改件·反重力皮靴）与 Max/Pro/+/LV.1~3 增强改件统一映射到本体装备名。"""
    s = str(name or "").strip()
    if not s:
        return s
    # 特殊映射：管理员手套ProMax -> 管理员手套？！ / 管理员手⬛？！
    if s.lower().startswith("管理员手套") and ("promax" in s.lower() or "max" in s.lower()):
        if known_equipment:
            for cand in ("管理员手套？！", "管理员手⬛？！", "管理员手套"):
                if cand in known_equipment:
                    return cand
    base = _EQUIPMENT_VARIANT_PREFIX_RE.sub("", s)
    base = _EQUIPMENT_VARIANT_SUFFIX_RE.sub("", base).strip()
    if base and base != s:
        if known_equipment is None or base in known_equipment:
            return base
        # 若本体在装备表中以 LV.1 命名（如 炫酷墨镜LV.1），则将 LV.2/LV.3 归并至 LV.1
        lv1_cand = f"{base}LV.1"
        if lv1_cand in known_equipment:
            return lv1_cand
    return s


def load_aliases(
    raw_aliases: Any,
    *,
    char_alias: Dict[str, str],
) -> None:
    if isinstance(raw_aliases, dict):
        for alias_k, canonical_v in raw_aliases.items():
            k_clean = str(alias_k).strip().lower()
            v_clean = str(canonical_v).strip()
            char_alias[k_clean] = v_clean


def load_characters(
    raw_data: Any,
    char_eq_data: Any,
    *,
    characters: Dict[str, CharacterConfig],
    char_alias: Dict[str, str],
) -> None:
    if not raw_data:
        return
    if isinstance(raw_data, dict):
        raw_list = raw_data.get("characters") or list(raw_data.values())
    else:
        raw_list = raw_data

    ce_map = char_eq_data if isinstance(char_eq_data, dict) else {}

    for item in raw_list:
        if not isinstance(item, dict):
            continue
        name = item.get("name", "").strip()
        if not name:
            continue
        char_id = item.get("id") or name
        cost = int(item.get("cost", 1))
        pos_mode = PositioningMode.from_cn_label(item.get("position", "前后排"))

        rec_items = item.get("recommended_items", [])
        if not rec_items and name in ce_map:
            cinfo = ce_map[name]
            if isinstance(cinfo, dict):
                rec_items = cinfo.get("optimal_advanced_equipments", [])
            elif isinstance(cinfo, list):
                rec_items = cinfo
        clean_rec_items = [str(x).strip() for x in rec_items if x] if isinstance(rec_items, list) else []

        multi_bonds = [
            (mb.get("name", "").strip() if isinstance(mb, dict) else str(mb).strip())
            for mb in item.get("multi_bonds", [])
        ]
        multi_bonds = [b for b in multi_bonds if b]

        sb = item.get("single_bond")
        indep_bond = (sb.get("name", "").strip() if isinstance(sb, dict) else str(sb).strip()) if sb else None

        cfg = CharacterConfig(
            char_id=str(char_id),
            name=name,
            aliases=item.get("aliases", []),
            cost=cost,
            position_mode=pos_mode,
            empowerment=EmpowermentConfig(),
            multi_bonds=multi_bonds,
            independent_bond=indep_bond,
            is_core_carry=bool(item.get("is_core_carry", cost >= 4)),
            max_star_limit=item.get("max_star_limit", 3),
            recommended_items=clean_rec_items,
            base_score=float(item.get("base_score", _COST_BASE_SCORES.get(cost, 100.0))),
        )
        characters[name] = cfg
        char_alias[name.lower()] = name
        char_alias[str(char_id).lower()] = name
        for alias in cfg.aliases:
            char_alias[alias.lower()] = name


def load_bonds(
    raw_bonds: Any,
    raw_tiers_payload: Any,
    *,
    bonds: Dict[str, BondConfig],
) -> None:
    tier_map: Dict[str, List[int]] = {}
    raw_tiers = (raw_tiers_payload or {}).get("tiers", {}) if isinstance(raw_tiers_payload, dict) else {}
    for bid, vals in raw_tiers.items():
        if isinstance(vals, list):
            clean_v = sorted({int(v) for v in vals if isinstance(v, (int, float)) and int(v) > 0})
            if clean_v:
                tier_map[str(bid)] = clean_v

    raw_list = raw_bonds if raw_bonds is not None else []
    if isinstance(raw_list, dict) and "bonds" in raw_list:
        raw_list = raw_list["bonds"]
    elif isinstance(raw_list, dict):
        raw_list = list(raw_list.values())

    for b in raw_list:
        if not isinstance(b, dict):
            continue
        b_name = b.get("name", "").strip()
        if not b_name:
            continue
        b_id = str(b.get("id", b_name))
        b_type = b.get("type", "")
        is_indep = "单人" in b_type or b_type == "单人专属羁绊"
        inter_mode = BondInteractionMode.PASSIVE_INDEPENDENT if is_indep else BondInteractionMode.NONE

        breakpoints = tier_map.get(b_id) or b.get("breakpoints", [2, 4, 6] if not is_indep else [1])
        cfg = BondConfig(
            bond_id=b_id,
            name=b_name,
            category="INDEPENDENT" if is_indep else "MULTI",
            breakpoints=breakpoints,
            tier_weight=float(b.get("tier_weight", 1.0)),
            base_weight=float(b.get("base_weight", 1.0)),
            interaction_mode=inter_mode,
        )
        bonds[b_name] = cfg


def load_equipment(
    raw_list: Any,
    *,
    equipment: Dict[str, EquipmentConfig],
    equip_alias: Dict[str, str],
    recipe_lookup: Dict[Tuple[str, str], str],
) -> None:
    items = raw_list if isinstance(raw_list, list) else []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        name = item.get("name", "").strip()
        if not name:
            continue
        cat_str = item.get("category", "").strip()
        if cat_str in _FUNCTIONAL_CATEGORIES or name in _FUNCTIONAL_ITEM_NAMES:
            cat = EquipmentCategory.FUNCTIONAL
        elif cat_str == "简易装备":
            cat = EquipmentCategory.BASIC
        elif cat_str == "钻石" or name in {"红钻", "蓝钻"}:
            cat = EquipmentCategory.DIAMOND
        elif "星徽" in cat_str or "星徽" in name:
            cat = EquipmentCategory.EMBLEM
        else:
            cat = EquipmentCategory.ADVANCED

        src = item.get("source") or ""
        recipes: List[Tuple[str, str]] = []
        if "+" in src:
            left_s, right_s = [p.strip() for p in src.split("+", 1)]
            left_opts = [x.strip() for x in left_s.split("/") if x.strip()]
            right_opts = [x.strip() for x in right_s.split("/") if x.strip()]
            for a in left_opts:
                for b in right_opts:
                    pair = (a, b) if a <= b else (b, a)
                    recipes.append(pair)
                    recipe_lookup[pair] = name

        granted_bond = name.replace("星徽", "").strip() if cat == EquipmentCategory.EMBLEM else None
        eq_id = str(item.get("id") or f"EQ_{idx:03d}")
        aliases = item.get("aliases", [])
        cfg = EquipmentConfig(
            equip_id=eq_id,
            name=name,
            aliases=aliases,
            category=cat,
            raw_source=src,
            recipes=recipes,
            granted_bond=granted_bond,
            weight=float(item["weight"]) if ("weight" in item and item["weight"] is not None) else None,
        )
        equipment[name] = cfg
        equip_alias[name.lower()] = name
        equip_alias[eq_id.lower()] = name
        for al in aliases:
            equip_alias[str(al).strip().lower()] = name

    d_pair = ("红钻", "蓝钻") if "红钻" <= "蓝钻" else ("蓝钻", "红钻")
    recipe_lookup.setdefault(d_pair, "财富宝钻")


def load_strategies(
    raw_strat: Any,
    raw_env: Any,
    *,
    strategy_cards: Dict[str, StrategyCardConfig],
) -> None:
    strat_list = raw_strat if isinstance(raw_strat, list) else []
    for s in strat_list:
        if not isinstance(s, dict):
            continue
        title = s.get("title", "").strip()
        if not title:
            continue
        binfo = s.get("basic_info", {})
        rarity = _RARITY_MAP.get(binfo.get("稀有度", "普通"), "NORMAL")
        desc = binfo.get("介绍", "")
        cfg = StrategyCardConfig(
            card_id=str(s.get("content_id", title)),
            name=title,
            card_type="STRATEGY",
            rarity=rarity,  # type: ignore
            base_score=70.0 if rarity == "PRISMATIC" else (60.0 if rarity == "GOLD" else 50.0),
            is_economy_boost=("金币" in desc or "利息" in desc or "充沛" in desc),
            grants_4star_cost1=("4星" in desc or "四星" in desc),
            ocr_keywords=[title],
        )
        strategy_cards[title] = cfg

    by_title = raw_env.get("by_title", {}) if isinstance(raw_env, dict) else {}
    for title, info in by_title.items():
        if not isinstance(info, dict):
            continue
        title = str(title).strip()
        tier = info.get("tier", "T2")
        rarity = _RARITY_MAP.get(info.get("rarity", "普通"), "NORMAL")
        cfg = StrategyCardConfig(
            card_id=str(info.get("content_id", title)),
            name=title,
            card_type="ENVIRONMENT",
            rarity=rarity,  # type: ignore
            base_score=_ENV_SCORE_MAP.get(tier, 60.0),
            ocr_keywords=[title],
        )
        strategy_cards[title] = cfg


def build_ocr_lexicon(
    manifest: SeasonManifest,
    lexicon: Dict[str, str],
) -> None:
    for char_name in manifest.characters:
        lexicon[char_name] = char_name
    for equip_name in manifest.equipment:
        lexicon[equip_name] = equip_name
    for bond_name in manifest.bonds:
        lexicon[bond_name] = bond_name
    for card_name in manifest.strategy_cards:
        lexicon[card_name] = card_name
