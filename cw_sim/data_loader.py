# -*- coding: utf-8 -*-
"""
cw_sim/data_loader.py - 独立仿真数据包加载器（100% 脱离 autochess 运行）

严格只从 `cw_sim/data/*.json` 读取数据，并强制守护用户已确认的硬性规则不变量：
  1. 初始等级 Lv3（人口 = 等级）；
  2. 连胜奖励 1->+1, 2->+2, >=3->+3，战败归零；
  3. 利息每 10 金币 +1，上限 +5（50G 满息，可被词缀/策略修正）；
  4. 卡池默认每张卡 9 张，且晶矿掉落与未刷新商店异步独立；
  5. BWIKI 实采 Lv1~Lv10 刷卡概率表 + 53 条真实词缀 + 82 条主角光环 + 61 名 S2 角色。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from cw_sim.effect_parser import parse_affix_effect
from cw_sim.schemas import CharacterSpec

_DEFAULT_SIM_DATA_DIR = Path(__file__).resolve().parent / "data"

# 中点字符在不同来源（BWIKI / OCR / 社区样本）写法不一致，统一归一化为 "·"
_MIDDLE_DOTS = ("•", "・", "‧", "∙", "⋅", "·", "\u2027", "\u2219")

# 内置根名/别名回退表（数据快照未携带 aliases 时生效；带 . 的目标必须真实存在）
_FALLBACK_ALIASES: Dict[str, str] = {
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


def _normalize_name(name: str) -> str:
    """角色名归一化：统一中点字符、去空白，用于跨来源别名匹配。"""
    text = str(name or "").strip()
    for dot in _MIDDLE_DOTS:
        text = text.replace(dot, "·")
    return text.replace(" ", "").replace("\u3000", "")


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


@dataclass
class SimDataBundle:
    data_dir: Path
    characters: Dict[str, CharacterSpec] = field(default_factory=dict)
    # 角色别名（alias -> 规范名）与根名索引（"三月七" -> "三月七·巡猎"），供 resolve_character 使用
    aliases: Dict[str, str] = field(default_factory=dict)
    alias_roots: Dict[str, str] = field(default_factory=dict)
    normalized_names: Dict[str, str] = field(default_factory=dict)
    bond_tiers: Dict[str, List[int]] = field(default_factory=dict)
    bond_types: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    basic_items: List[str] = field(default_factory=list)
    advanced_items: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    emblems: Dict[str, str] = field(default_factory=dict)  # emblem_name -> bond_name
    synthesis_recipes: Dict[Tuple[str, str], str] = field(default_factory=dict)
    economy: Dict[str, Any] = field(default_factory=dict)
    shop_odds: Dict[str, Any] = field(default_factory=dict)
    stage_flow: List[Dict[str, Any]] = field(default_factory=list)
    combat_benchmark: Dict[str, Any] = field(default_factory=dict)
    affix_effects: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    env_cards: List[Dict[str, Any]] = field(default_factory=list)
    strategy_cards: List[Dict[str, Any]] = field(default_factory=list)
    halo_cards: List[Dict[str, Any]] = field(default_factory=list)
    tea_break_cfg: Dict[str, Any] = field(default_factory=dict)
    chimera_cfg: Dict[str, Any] = field(default_factory=dict)
    supply_cfg: Dict[str, Any] = field(default_factory=dict)
    encounter_cfg: Dict[str, Any] = field(default_factory=dict)
    modal_meta: Dict[str, Any] = field(default_factory=dict)
    hard_rules: Dict[str, Any] = field(default_factory=dict)
    community_samples: List[Dict[str, Any]] = field(default_factory=list)
    guide_prior: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # 角色名解析（跨来源：BWIKI / OCR / 社区样本 / 交易记录）
    # ------------------------------------------------------------------
    def resolve_character(self, name: str, *, prefer_alias: bool = False) -> Optional[CharacterSpec]:
        """把任意写法的角色名解析为 CharacterSpec。

        解析顺序（优先精确命中，再走别名 / 根名回退）：
          1. prefer_alias=True 时先查别名表（如「刃」→「千冶·刃」）；
          2. 原样精确命中 characters（「知更鸟」「砂金」「刃」本身存在则直接返回）；
          3. 中点 / 空白归一化后命中（「阮•梅」↔「阮·梅」、全角空格等）；
          4. 别名表命中（数据快照 aliases + 内置根名回退表）；
          5. 根名索引（「三月七」→「三月七·巡猎」、「开拓者」→「开拓者·欢愉」）。
        数据中确实不存在的角色返回 None，由调用方自行回退。
        """
        key = str(name or "").strip()
        if not key:
            return None
        if prefer_alias:
            canonical = self.aliases.get(key) or self.aliases.get(_normalize_name(key))
            if canonical and canonical in self.characters:
                return self.characters[canonical]
        if key in self.characters:
            return self.characters[key]
        norm = _normalize_name(key)
        exact_norm = self.normalized_names.get(norm)
        if exact_norm is not None:
            return self.characters[exact_norm]
        canonical = self.aliases.get(key) or self.aliases.get(norm)
        if canonical and canonical in self.characters:
            return self.characters[canonical]
        root = self.alias_roots.get(norm) or self.alias_roots.get(norm.split("·", 1)[0])
        if root and root in self.characters:
            return self.characters[root]
        return None

    def resolve_character_name(self, name: str, *, prefer_alias: bool = False) -> Optional[str]:
        """同 resolve_character，但只返回规范名（便于写回日志 / 样本）。"""
        spec = self.resolve_character(name, prefer_alias=prefer_alias)
        return spec.name if spec is not None else None


def _norm_sell_table(raw: Any) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {
        "1": {"1": 1, "2": 3, "3": 9},
        "2": {"1": 2, "2": 5, "3": 17},
        "3": {"1": 3, "2": 8, "3": 26},
        "4": {"1": 4, "2": 11, "3": 35},
        "5": {"1": 5, "2": 14, "3": 44},
    }
    if not isinstance(raw, dict):
        return out
    for ck, smap in raw.items():
        if not isinstance(smap, dict):
            continue
        parsed: Dict[str, int] = {}
        for sk, val in smap.items():
            clean_sk = str(sk).replace("star", "").strip()
            if clean_sk in ("1", "2", "3"):
                try:
                    parsed[clean_sk] = int(val)
                except (TypeError, ValueError):
                    pass
        if parsed:
            out[str(ck)] = parsed
    return out


def _extract_emblem_bond(emblem_name: str, info: Dict[str, Any]) -> str:
    if emblem_name.endswith("星徽"):
        return emblem_name[:-2].strip()
    desc = str(info.get("description") or "")
    if "加入【" in desc:
        part = desc.split("加入【", 1)[1]
        if "】" in part:
            return part.split("】", 1)[0].strip()
    return ""


def load_sim_data(data_dir: Optional[Path] = None) -> SimDataBundle:
    """加载 `cw_sim/data/` 自包含数据包。"""
    root = Path(data_dir) if data_dir is not None else _DEFAULT_SIM_DATA_DIR

    # 1. Characters
    chars: Dict[str, CharacterSpec] = {}
    raw_chars = _read_json(root / "characters.json", {})
    c_list = raw_chars.get("characters", []) if isinstance(raw_chars, dict) else raw_chars
    if isinstance(c_list, list):
        for entry in c_list:
            if not isinstance(entry, dict) or entry.get("is_advisor"):
                continue
            name = str(entry.get("name") or "").strip()
            if not name:
                continue
            cost = max(1, min(5, int(entry.get("cost", 1) or 1)))
            row = str(entry.get("row") or "").strip().lower()
            if row not in ("front", "back", "both"):
                pos = str(entry.get("position") or "")
                row = "both" if "前后" in pos else ("back" if "后" in pos else "front")
            bonds = tuple(str(b).strip() for b in (entry.get("bonds") or []) if str(b).strip())
            role_types = tuple(str(rt).strip() for rt in (entry.get("role_types") or []) if str(rt).strip())
            tags = tuple(str(t).strip() for t in (entry.get("tags") or []) if str(t).strip())
            rec_items = tuple(str(it).strip() for it in (entry.get("recommended_items") or []) if str(it).strip())
            chars[name] = CharacterSpec(
                name=name,
                cost=cost,
                bonds=bonds,
                preferred_row=row,
                role_types=role_types,
                tags=tags,
                recommended_items=rec_items,
            )

    # 1.1 角色名确定性排序（跨进程稳定：字典遍历序不再依赖 json 书写顺序）
    chars = dict(sorted(chars.items()))

    # 1.2 别名索引：数据内 aliases（若快照携带） < 内置回退表 < 根名（"三月七" -> "三月七·巡猎"）
    aliases: Dict[str, str] = {}
    raw_alias_map = raw_chars.get("aliases") if isinstance(raw_chars, dict) else None
    if isinstance(raw_alias_map, dict):
        for alias, canonical in raw_alias_map.items():
            if str(alias).strip() and str(canonical).strip():
                aliases[str(alias).strip()] = str(canonical).strip()
    for entry in c_list if isinstance(c_list, list) else []:
        if not isinstance(entry, dict):
            continue
        target = str(entry.get("name") or "").strip()
        for alias in entry.get("aliases") or []:
            if str(alias).strip() and target:
                aliases.setdefault(str(alias).strip(), target)
    for alias, canonical in _FALLBACK_ALIASES.items():
        aliases.setdefault(alias, canonical)

    normalized_names: Dict[str, str] = {}
    for name in chars:
        normalized_names.setdefault(_normalize_name(name), name)
    alias_roots: Dict[str, str] = {}
    # 1) 数据快照自带 alias_roots 为权威（显式且跨进程确定）
    raw_roots = raw_chars.get("alias_roots") if isinstance(raw_chars, dict) else None
    if isinstance(raw_roots, dict):
        for stem, canonical in raw_roots.items():
            key_stem = _normalize_name(stem)
            target = str(canonical or "").strip()
            if key_stem and target in chars:
                alias_roots[key_stem] = target
    # 2) 派生根名：仅当该根名唯一对应一个带中点全名时生效（避免「丹恒」这类歧义被随意绑定）
    stem_votes: Dict[str, List[str]] = {}
    for name in chars:
        if "·" in name:
            stem = _normalize_name(name).split("·", 1)[0]
            if stem and stem not in chars:
                stem_votes.setdefault(stem, []).append(name)
    for stem in sorted(stem_votes):
        names = stem_votes[stem]
        if len(names) == 1:
            alias_roots.setdefault(stem, names[0])
    # 3) 显式别名表兜底（目标必须存在）
    for alias in sorted(aliases):
        canonical = aliases[alias]
        if canonical in chars:
            alias_roots.setdefault(_normalize_name(alias), canonical)

    # 2. Bonds
    bond_tiers: Dict[str, List[int]] = {}
    bond_types: Dict[str, Tuple[str, ...]] = {}
    raw_bonds = _read_json(root / "bonds.json", {})
    b_list = raw_bonds.get("bonds", []) if isinstance(raw_bonds, dict) else []
    for entry in b_list:
        if not isinstance(entry, dict):
            continue
        bname = str(entry.get("name") or "").strip()
        if not bname:
            continue
        tiers = sorted({int(x) for x in (entry.get("breakpoints") or entry.get("tiers") or []) if str(x).isdigit()})
        if tiers:
            bond_tiers[bname] = tiers
        btypes = entry.get("classifications") or entry.get("types") or entry.get("bond_types") or entry.get("classification") or []
        if isinstance(btypes, str):
            btypes = [btypes]
        bond_types[bname] = tuple(str(x).strip() for x in btypes if str(x).strip())

    # 3. Equipment
    raw_eq = _read_json(root / "equipment.json", {})
    basic_items = sorted(str(k) for k in (raw_eq.get("base_items") or {}).keys()) if isinstance(raw_eq, dict) else []
    advanced_items = dict(sorted((raw_eq.get("advanced_items") or {}).items())) if isinstance(raw_eq, dict) else {}
    recipes: Dict[Tuple[str, str], str] = {}
    for adv_name, info in advanced_items.items():
        if isinstance(info, dict):
            comps = info.get("components")
            if isinstance(comps, list) and len(comps) == 2:
                key = tuple(sorted((str(comps[0]).strip(), str(comps[1]).strip())))
                recipes[key] = str(adv_name).strip()
    emblems: Dict[str, str] = {}
    for emb_name, info in (raw_eq.get("emblems") or {}).items() if isinstance(raw_eq, dict) else []:
        b = _extract_emblem_bond(str(emb_name), info if isinstance(info, dict) else {})
        if b:
            emblems[str(emb_name)] = b

    # 4. Economy (enforce user-confirmed hard invariants)
    raw_econ = _read_json(root / "economy_tables.json", {})
    economy: Dict[str, Any] = {
        "initial_level": 3,
        "max_level": int(raw_econ.get("max_level", 10) or 10) if isinstance(raw_econ, dict) else 10,
        "exp_to_next_level": {
            "1": 2, "2": 2, "3": 6, "4": 10, "5": 20, "6": 36, "7": 48, "8": 76, "9": 84,
        },
        "natural_exp_per_round": int(raw_econ.get("natural_exp_per_round", 2) or 2) if isinstance(raw_econ, dict) else 2,
        "buy_exp_cost": int(raw_econ.get("buy_exp_cost", 4) or 4) if isinstance(raw_econ, dict) else 4,
        "buy_exp_gain": int(raw_econ.get("buy_exp_gain", 4) or 4) if isinstance(raw_econ, dict) else 4,
        "refresh_cost": int(raw_econ.get("refresh_cost", 2) or 2) if isinstance(raw_econ, dict) else 2,
        "base_round_income": raw_econ.get("base_round_income") if isinstance(raw_econ, dict) and raw_econ.get("base_round_income") else {"1": 4, "2": 5, "3": 6, "boss": 7},
        # 硬性事实：连胜 1->+1, 2->+2, >=3->+3；利息 10G/+1 上限 +5
        "win_streak_bonus": {"1": 1, "2": 2, "3": 3},
        "loss_streak_bonus": None,
        "interest": {"step": 10, "bonus_per_step": 1, "max_bonus": 5},
        "sell_refund_table": _norm_sell_table(raw_econ.get("sell_refund_table") if isinstance(raw_econ, dict) else None),
    }
    if isinstance(raw_econ, dict) and isinstance(raw_econ.get("exp_to_next_level"), dict):
        for lk, val in raw_econ["exp_to_next_level"].items():
            if val is not None:
                economy["exp_to_next_level"][str(lk)] = int(val)

    # 5. Shop odds (enforce 9 copies + async crystal drop + BWIKI Lv1~10 odds)
    raw_odds = _read_json(root / "shop_odds.json", {})
    # 硬性不变量（用户确认，覆盖数据快照中的 estimated 字段）：
    #   - 每张卡池 9 张，晶矿掉落与未刷新商店异步独立；
    #   - 人口 = 等级（数据快照 history 中 population_by_level 曾为 estimated，
    #     与 hard_rules.population_equals_level 冲突，此处强制按等级生成）。
    shop_odds: Dict[str, Any] = {
        "default_copies_per_card": 9,
        "crystal_drop_independent_of_shop": True,
        "shop_slots": int(raw_odds.get("shop_slots", 5) or 5) if isinstance(raw_odds, dict) else 5,
        "population_by_level": {str(i): i for i in range(1, 11)},
        "population_source": "user_confirmed_level_equals_pop",
        "level_cost_odds": (
            raw_odds["level_cost_odds"]
            if isinstance(raw_odds, dict) and isinstance(raw_odds.get("level_cost_odds"), dict)
            else {
                "1": {"1": 100}, "2": {"1": 100}, "3": {"1": 100},
                "4": {"1": 65, "2": 25, "3": 10}, "5": {"1": 45, "2": 33, "3": 20, "4": 2},
                "6": {"1": 30, "2": 40, "3": 25, "4": 5}, "7": {"1": 19, "2": 30, "3": 40, "4": 10, "5": 1},
                "8": {"1": 18, "2": 25, "3": 32, "4": 22, "5": 3}, "9": {"1": 15, "2": 20, "3": 25, "4": 30, "5": 10},
                "10": {"1": 5, "2": 10, "3": 20, "4": 40, "5": 25},
            }
        ),
    }

    # 6. Stage flow (23 stages across 3 planes)
    raw_flow = _read_json(root / "stage_flow.json", {})
    stage_flow: List[Dict[str, Any]] = []
    if isinstance(raw_flow, dict) and isinstance(raw_flow.get("stages"), list) and raw_flow["stages"]:
        for st in raw_flow["stages"]:
            rec = dict(st)
            if "plane" not in rec:
                try:
                    rec["plane"] = int(str(rec.get("stage_id", "1-1")).split("-")[0])
                except Exception:
                    rec["plane"] = 1
            stage_flow.append(rec)
    elif isinstance(raw_flow, dict) and isinstance(raw_flow.get("planes"), list):
        for p_obj in raw_flow["planes"]:
            p_num = int(p_obj.get("plane", 1))
            for st in p_obj.get("stages") or []:
                rec = dict(st)
                rec["plane"] = p_num
                stage_flow.append(rec)

    if not stage_flow:
        # 数据缺失兜底：23 节点（1-1..3-7）最小可用流程，保证仿真不会静默空转
        for plane, count, boss in ((1, 9, "1-9"), (2, 7, "2-7"), (3, 7, "3-7")):
            for round_no in range(1, count + 1):
                stage_flow.append({
                    "stage_id": f"{plane}-{round_no}",
                    "plane": plane,
                    "round_in_plane": round_no,
                    "node_type": "boss" if round_no == count else "combat",
                    "node_kind": "boss" if round_no == count else "normal",
                    "triggers_modal": [],
                    "expected_drops": {"equip_piece": [0, 1], "crystal": [1, 2], "gold": [3, 5]},
                    "is_boss": round_no == count,
                    "boss_stage": boss,
                })

    # 7. Combat benchmark & Affixes
    raw_cb = _read_json(root / "combat_benchmark.json", {})
    combat_benchmark = dict(raw_cb) if isinstance(raw_cb, dict) else {}
    # 整理 difficulty_tiers 为 dict 方便快速查表
    tiers_map: Dict[str, Dict[str, Any]] = {
        "standard": {"enemy_hp_mult": 1.0, "enemy_atk_mult": 1.0, "enemy_speed_pct": 0.0, "hp_loss_mult": 0.90},
        "A8_18": {"enemy_hp_mult": 1.68, "enemy_atk_mult": 1.46, "enemy_speed_pct": 35.0, "hp_loss_mult": 1.05},
        "A8_20": {"enemy_hp_mult": 1.75, "enemy_atk_mult": 1.50, "enemy_speed_pct": 40.0, "hp_loss_mult": 1.10},
    }
    if isinstance(combat_benchmark.get("difficulty_tiers"), list):
        for entry in combat_benchmark["difficulty_tiers"]:
            if isinstance(entry, dict) and entry.get("id"):
                tid = str(entry["id"])
                tiers_map[tid] = {
                    "enemy_hp_mult": float(entry.get("enemy_hp_mult", 1.0) or 1.0),
                    "enemy_atk_mult": float(entry.get("enemy_atk_mult", 1.0) or 1.0),
                    "enemy_speed_pct": float(entry.get("enemy_speed_pct", 0.0) or 0.0),
                    "hp_loss_mult": round(0.90 + 0.20 * max(0.0, float(entry.get("enemy_hp_mult", 1.0) or 1.0) - 1.0), 3),
                }
        if "A8" in tiers_map:
            a8 = tiers_map["A8"]
            tiers_map["A8_18"] = {**a8, "enemy_hp_mult": round(a8["enemy_hp_mult"] * 0.96, 3), "hp_loss_mult": 1.05}
            tiers_map["A8_20"] = {**a8, "hp_loss_mult": 1.10}
    combat_benchmark["difficulty_map"] = tiers_map

    emblems = dict(sorted(emblems.items()))
    affix_effects: Dict[str, Dict[str, Any]] = {}
    raw_affixes = _read_json(root / "affixes.json", {})
    aff_list = raw_affixes.get("affixes", []) if isinstance(raw_affixes, dict) else []
    if not aff_list and isinstance(combat_benchmark.get("affix_modifiers"), list):
        aff_list = combat_benchmark["affix_modifiers"]
    for af in aff_list:
        if isinstance(af, dict) and af.get("name"):
            affix_effects[str(af["name"]).strip()] = parse_affix_effect(af)

    # 8. Modals & Community A8 SSS samples
    raw_modals = _read_json(root / "modals.json", {})
    env_cards = list(raw_modals.get("env") or []) if isinstance(raw_modals, dict) else []
    strategy_cards = list(raw_modals.get("strategy") or []) if isinstance(raw_modals, dict) else []
    halo_cards = list(raw_modals.get("halo") or []) if isinstance(raw_modals, dict) else []
    tea_break_cfg = dict(raw_modals.get("tea_break") or {}) if isinstance(raw_modals, dict) else {}
    chimera_cfg = dict(raw_modals.get("chimera") or {}) if isinstance(raw_modals, dict) else {}
    supply_cfg = dict(raw_modals.get("supply") or {}) if isinstance(raw_modals, dict) else {}
    encounter_cfg = dict(raw_modals.get("encounter") or {}) if isinstance(raw_modals, dict) else {}
    modal_meta = {
        str(k): v for k, v in (raw_modals or {}).items()
        if isinstance(v, (int, float, str)) and not isinstance(v, bool)
    } if isinstance(raw_modals, dict) else {}
    hard_rules = dict(raw_odds.get("hard_rules") or {}) if isinstance(raw_odds, dict) else {}

    raw_samples = _read_json(root / "community_samples.json", {})
    community_samples = list(raw_samples.get("samples") or []) if isinstance(raw_samples, dict) else []
    guide_prior = _read_json(root / "guide_structure_prior.json", {})
    if not isinstance(guide_prior, dict):
        guide_prior = {}

    return SimDataBundle(
        data_dir=root,
        characters=chars,
        aliases=aliases,
        alias_roots=alias_roots,
        normalized_names=normalized_names,
        bond_tiers=bond_tiers,
        bond_types=bond_types,
        basic_items=basic_items,
        advanced_items=advanced_items,
        emblems=emblems,
        synthesis_recipes=recipes,
        economy=economy,
        shop_odds=shop_odds,
        stage_flow=stage_flow,
        combat_benchmark=combat_benchmark,
        affix_effects=affix_effects,
        env_cards=env_cards,
        strategy_cards=strategy_cards,
        halo_cards=halo_cards,
        tea_break_cfg=tea_break_cfg,
        chimera_cfg=chimera_cfg,
        supply_cfg=supply_cfg,
        encounter_cfg=encounter_cfg,
        modal_meta=modal_meta,
        hard_rules=hard_rules,
        community_samples=community_samples,
        guide_prior=guide_prior,
    )
