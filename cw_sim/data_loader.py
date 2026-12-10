from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from cw_sim.effect_parser import parse_affix_effect
from cw_sim.schemas import ( AHA_BOND_BASE_SCORE, AHA_BOND_MIN_COUNT, AHA_BOND_NAME, AHA_COST_TIERS, DEFAULT_EQUIP_SLOTS,
  DUAL_FORM_EXCLUSIVE_STEMS, ZERO_EQUIP_SLOT_ROLES, ZERO_EQUIP_SLOT_TRAIT, CharacterSpec, aha_cost_tier, default_base_score, equip_slot_capacity, is_aha, is_zero_equip_slot_role,
  normalize_source_key, resolve_base_score, )
__all__ = [ "SimDataBundle", "load_sim_data", "is_zero_equip_slot_role", "equip_slot_capacity", "is_aha", "aha_cost_tier", "resolve_base_score", "default_base_score", "normalize_source_key", ]
_DEFAULT_SIM_DATA_DIR = Path(__file__).resolve().parent / "data"
_MIDDLE_DOTS = ("•", "・", "‧", "∙", "⋅", "·", "\u2027", "\u2219")
_FALLBACK_ALIASES: Dict[str, str] = { "开拓者": "开拓者·欢愉", "三月七": "三月七·巡猎", "知更鸟": "知更鸟·晴歌", "砂金": "砂金·戏浪", "刃": "千冶·刃", "千冶": "千冶·刃", "阮•梅": "阮·梅", "阮·梅": "阮·梅", "阮梅": "阮·梅", }
_SELL_REFUND_HARD_RULE: Dict[int, Dict[int, int]] = { 1: {1: 1, 2: 3, 3: 9, 4: 27}, 2: {1: 2, 2: 5, 3: 17, 4: 53}, 3: {1: 3, 2: 8, 3: 26}, 4: {1: 4, 2: 11, 3: 35}, 5: {1: 5, 2: 14, 3: 44}, }
_SELL_REFUND_TABLE = {str(c): {str(s): int(v) for s, v in stars.items()} for c, stars in _SELL_REFUND_HARD_RULE.items()}

def _normalize_name(name: str) -> str:
    text = str(name or "").strip()
    for dot in _MIDDLE_DOTS: text = text.replace(dot, "·")
    return text.replace(" ", "").replace("\u3000", "")

def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file(): return default
    try: return json.loads(path.read_text(encoding="utf-8"))
    except Exception: return default

def _read_yaml(path: Path, default: Any) -> Any:
    if not path.is_file(): return default
    try:
        import yaml  # type: ignore
        out = yaml.safe_load(path.read_text(encoding="utf-8"))
        return out if out is not None else default
    except Exception:
        return default

def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None: return None
    try: return int(value)
    except (TypeError, ValueError):
        try: return int(float(value))
        except (TypeError, ValueError): return None

def _as_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None: return default
    try: return float(value)
    except (TypeError, ValueError): return default

def _seq(value: Any) -> List[Any]: return list(value) if isinstance(value, (list, tuple)) else []

def _enforce_sell_refund_rule(table: Dict[str, Dict[str, int]], source: Any) -> Dict[str, Dict[str, int]]:
    src = str(source or "").strip().lower(); return table if src not in ("", "estimated", "unknown", "assumed") else {k: dict(v) for k, v in _SELL_REFUND_TABLE.items()}

def _norm_sell_table(raw: Any) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {k: dict(v) for k, v in _SELL_REFUND_TABLE.items()}
    if not isinstance(raw, dict): return out
    for ck, smap in raw.items():
        if not isinstance(smap, dict): continue
        parsed = {}
        for sk, val in smap.items():
            clean = str(sk).replace("star", "").strip()
            if clean in ("1", "2", "3") or (clean == "4" and str(ck) in ("1", "2")):
                try: parsed[clean] = int(val)
                except (TypeError, ValueError): pass
        if parsed: out[str(ck)] = parsed
    return out

def _extract_emblem_bond(emblem_name: str, info: Dict[str, Any]) -> str:
    if emblem_name.endswith("星徽"): return emblem_name[:-2].strip()
    desc = str(info.get("description") or "")
    if "加入【" in desc:
        part = desc.split("加入【", 1)[1]
        if "】" in part: return part.split("】", 1)[0].strip()
    return ""

@dataclass
class SimDataBundle:
    data_dir: Path; characters: Dict[str, CharacterSpec] = field(default_factory=dict); aliases: Dict[str, str] = field(default_factory=dict); alias_roots: Dict[str, str] = field(default_factory=dict)
    normalized_names: Dict[str, str] = field(default_factory=dict); bond_tiers: Dict[str, List[int]] = field(default_factory=dict); bond_types: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    basic_items: List[str] = field(default_factory=list); advanced_items: Dict[str, Dict[str, Any]] = field(default_factory=dict); emblems: Dict[str, str] = field(default_factory=dict)
    synthesis_recipes: Dict[Tuple[str, str], str] = field(default_factory=dict); economy: Dict[str, Any] = field(default_factory=dict); shop_odds: Dict[str, Any] = field(default_factory=dict)
    stage_flow: List[Dict[str, Any]] = field(default_factory=list); combat_benchmark: Dict[str, Any] = field(default_factory=dict)
    affix_effects: Dict[str, Dict[str, Any]] = field(default_factory=dict); env_cards: List[Dict[str, Any]] = field(default_factory=list)
    strategy_cards: List[Dict[str, Any]] = field(default_factory=list); halo_cards: List[Dict[str, Any]] = field(default_factory=list); tea_break_cfg: Dict[str, Any] = field(default_factory=dict)
    chimera_cfg: Dict[str, Any] = field(default_factory=dict); supply_cfg: Dict[str, Any] = field(default_factory=dict); encounter_cfg: Dict[str, Any] = field(default_factory=dict)
    modal_meta: Dict[str, Any] = field(default_factory=dict); hard_rules: Dict[str, Any] = field(default_factory=dict); community_samples: List[Dict[str, Any]] = field(default_factory=list)
    guide_prior: Dict[str, Any] = field(default_factory=dict); bond_tier_effects: Dict[str, Dict[int, str]] = field(default_factory=dict); bosses: Dict[str, Any] = field(default_factory=dict)
    mechanics: Dict[str, Any] = field(default_factory=dict); modal_configs: Dict[str, Any] = field(default_factory=dict); equipment: Dict[str, Any] = field(default_factory=dict); boss_counters: Dict[str, Any] = field(default_factory=dict); affix_priors: Dict[str, Any] = field(default_factory=dict); account_power_spikes: Dict[str, Any] = field(default_factory=dict); equipment_scaling_curves: Dict[str, Any] = field(default_factory=dict); special_entities_and_modals: Dict[str, Any] = field(default_factory=dict); bond_viability_priors: Dict[str, Any] = field(default_factory=dict); emblem_synergy_priors: Dict[str, Any] = field(default_factory=dict); investment_synergy_conflicts: Dict[str, Any] = field(default_factory=dict); partner_rules: Dict[str, Dict[str, Any]] = field(default_factory=dict); partner_variants: Dict[str, Dict[str, Any]] = field(default_factory=dict); halo_rules: Dict[str, Dict[str, Any]] = field(default_factory=dict); investment_rules: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    @property
    def zero_equip_slot_roles(self) -> Tuple[str, ...]:
        raw = self.mechanics.get("zero_equip_slot_roles"); return tuple(str(r) for r in raw if str(r).strip()) if isinstance(raw, (list, tuple)) and raw else tuple(ZERO_EQUIP_SLOT_ROLES)
    @property
    def dual_form_exclusive_stems(self) -> Tuple[str, ...]:
        raw = self.mechanics.get("dual_form_exclusive_stems"); return tuple(str(s) for s in raw if str(s).strip()) if isinstance(raw, (list, tuple)) and raw else tuple(DUAL_FORM_EXCLUSIVE_STEMS)
    @property
    def aha_cost_tiers(self) -> Tuple[int, ...]:
        raw = self.mechanics.get("aha_cost_tiers"); tiers = tuple(_as_int(c) for c in raw) if isinstance(raw, (list, tuple)) else ()
        return tuple(int(c) for c in tiers if c is not None and int(c) >= 1) or tuple(AHA_COST_TIERS)
    @property
    def aha_bond_base_score(self) -> Dict[str, Any]:
        raw = self.mechanics.get("aha_bond_base_score"); cfg = dict(raw) if isinstance(raw, dict) else {}; cfg.setdefault("bond", AHA_BOND_NAME); cfg.setdefault("min_count", AHA_BOND_MIN_COUNT)
        cfg.setdefault("base_score", AHA_BOND_BASE_SCORE); return cfg
    def equip_slots_for(self, role_name: str, traits: Any = ()) -> int: return equip_slot_capacity(role_name, traits, self.zero_equip_slot_roles)
    def is_zero_equip_slot(self, role_name: str) -> bool: return is_zero_equip_slot_role(role_name, self.zero_equip_slot_roles)
    def source_key(self, role_name: str) -> str: return normalize_source_key(role_name, self.dual_form_exclusive_stems)
    def aha_cost_tier(self, spec: Any) -> Tuple[int, ...]: return aha_cost_tier(spec, self.aha_cost_tiers)
    def base_score_for(self, spec: Any, bond_counts: Optional[Dict[str, int]] = None) -> float: return resolve_base_score(spec, bond_counts)
    def bond_tier_effects_flat(self) -> Dict[str, str]:
        return {f"{bond}@{int(count)}": str(self.bond_tier_effects[bond][count]) for bond in sorted(self.bond_tier_effects) for count in sorted(self.bond_tier_effects[bond])}
    def bond_tier_effect_entry_count(self) -> int: return int(sum(len(t) for t in self.bond_tier_effects.values()))
    def bond_tier_effect(self, bond_name: str, count: int) -> str:
        tiers = self.bond_tier_effects.get(str(bond_name)) or {}
        try: want = int(count)
        except (TypeError, ValueError): return ""
        eligible = sorted((int(c) for c in tiers if int(c) <= want), reverse=True); return str(tiers.get(eligible[0], "")) if eligible else ""
    def difficulty_tier(self, difficulty: str) -> Dict[str, Any]:
        tiers = (self.combat_benchmark or {}).get("difficulty_map") or {}; key = str(difficulty or ""); tier = tiers.get(key)
        if isinstance(tier, dict): return dict(tier)
        if key.startswith("A8_") and key[3:].isdigit():
            lvl = max(1, min(50, int(key[3:])))
            ref = dict(tiers.get("A8_20") or {"enemy_hp_mult": 1.75, "enemy_atk_mult": 1.5, "enemy_speed_pct": 40.0, "hp_loss_mult": 1.1, "affix_count": 4})
            # Real WC1 (+2103%) -> WC20 (+6119%) -> WC50 (+35705%) exponential ratio anchored to A8_20
            wc_hp_ratio = (1.058 ** (lvl - 20))
            ref["enemy_hp_mult"] = round(float(ref.get("enemy_hp_mult", 1.75)) * wc_hp_ratio, 4)
            delta = float(lvl - 20)
            ref["enemy_atk_mult"] = round(max(0.75, float(ref.get("enemy_atk_mult", 1.5)) * (1.0 + 0.016 * delta + (0.00022 * (delta ** 2) if delta > 0 else 0.0))), 4)
            ref["enemy_speed_pct"] = round(max(15.0, float(ref.get("enemy_speed_pct", 40.0)) + 0.8 * delta), 2)
            ref["hp_loss_mult"] = round(max(0.95, float(ref.get("hp_loss_mult", 1.1)) + 0.005 * delta), 4)
            ref["affix_count"] = int(ref.get("affix_count", 4)) + (1 if lvl >= 35 else 0) + (1 if lvl >= 50 else 0)
            return ref
        base = dict(tiers.get("standard") or {}); base.setdefault("affix_count", 0); return base
    def affix_count_for_difficulty(self, difficulty: str) -> int: count = _as_int(self.difficulty_tier(difficulty).get("affix_count")); return int(count) if count is not None else 0
    @property
    def a8_affix_count(self) -> int: direct = _as_int(self.combat_benchmark.get("a8_affix_count")); return int(direct) if direct is not None else self.affix_count_for_difficulty("A8")
    def boss_entry(self, boss_name: str) -> Optional[Dict[str, Any]]:
        by_name = self.bosses.get("by_boss_name") if isinstance(self.bosses, dict) else None; hit = by_name.get(str(boss_name)) if isinstance(by_name, dict) else None
        return hit if isinstance(hit, dict) else None
    def boss_group_entry(self, group_name: str) -> Optional[Dict[str, Any]]:
        by_group = self.bosses.get("by_group_name") if isinstance(self.bosses, dict) else None; hit = by_group.get(str(group_name)) if isinstance(by_group, dict) else None
        return hit if isinstance(hit, dict) else None
    def resolve_character(self, name: str, *, prefer_alias: bool = False) -> Optional[CharacterSpec]:
        key = str(name or "").strip()
        if not key: return None
        if prefer_alias:
            canonical = self.aliases.get(key) or self.aliases.get(_normalize_name(key))
            if canonical and canonical in self.characters: return self.characters[canonical]
        if key in self.characters: return self.characters[key]
        norm = _normalize_name(key); exact = self.normalized_names.get(norm)
        if exact is not None: return self.characters[exact]
        canonical = self.aliases.get(key) or self.aliases.get(norm)
        if canonical and canonical in self.characters: return self.characters[canonical]
        root = self.alias_roots.get(norm) or self.alias_roots.get(norm.split("·", 1)[0]); return self.characters[root] if root and root in self.characters else None
    def resolve_character_name(self, name: str, *, prefer_alias: bool = False) -> Optional[str]:
        spec = self.resolve_character(name, prefer_alias=prefer_alias); return spec.name if spec is not None else None

def _parse_character(entry: Dict[str, Any], zero_equip_roles: Tuple[str, ...]) -> Optional[CharacterSpec]:
    if entry.get("is_advisor"): return None
    name = str(entry.get("name") or "").strip()
    if not name: return None
    seq = entry.get("raw_costs")
    if not isinstance(seq, (list, tuple)) or not seq: seq = entry.get("costs")
    if not isinstance(seq, (list, tuple)) or not seq: seq = [entry.get("cost", 1)]
    raw_costs = tuple(sorted({c for c in (_as_int(x) for x in seq) if c is not None and c >= 1})) or (1,); cost_seq = entry.get("costs")
    if isinstance(cost_seq, (list, tuple)) and cost_seq: cost_set = {max(1, min(5, ci)) for ci in (_as_int(x) for x in cost_seq) if ci is not None and ci >= 1}
    else: cost_set = {c for c in raw_costs if 1 <= c <= 5}
    costs = tuple(sorted(cost_set)) or (max(1, min(5, raw_costs[0])),); entry_cost = _as_int(entry.get("cost")); cost = max(1, min(5, entry_cost if entry_cost is not None else costs[0]))
    row = str(entry.get("row") or "").strip().lower()
    if row not in ("front", "back", "both"): pos = str(entry.get("position") or ""); row = "both" if "前后" in pos else ("back" if "后" in pos else "front")
    bonds = tuple(str(b).strip() for b in (entry.get("bonds") or []) if str(b).strip()); role_types = tuple(str(rt).strip() for rt in (entry.get("role_types") or []) if str(rt).strip())
    tags = tuple(str(t).strip() for t in (entry.get("tags") or []) if str(t).strip()); rec_items = tuple(str(it).strip() for it in (entry.get("recommended_items") or []) if str(it).strip())
    traits = tuple(dict.fromkeys(str(t).strip() for t in (entry.get("traits") or []) if str(t).strip()))
    if is_zero_equip_slot_role(name, zero_equip_roles) and ZERO_EQUIP_SLOT_TRAIT not in traits: traits = traits + (ZERO_EQUIP_SLOT_TRAIT,)
    raw_profile = entry.get("damage_profile"); damage_profile = dict(raw_profile) if isinstance(raw_profile, dict) else {}; derived_carry = any(str(rt) in ("主c", "输出") for rt in (*role_types, *tags))
    damage_profile.setdefault("archetype", "carry" if derived_carry else "support"); damage_profile.setdefault("is_carry", bool(derived_carry)); damage_profile.setdefault("dps_factor", 1.0)
    damage_profile.setdefault("ehp_factor", 1.0)
    if not role_types:
        tag_set = set(tags); derived: List[str] = []
        if "输出" in tag_set: derived.append("主c")
        if "辅助" in tag_set: derived.append("辅助")
        if tag_set & {"治疗", "护盾", "生存"}: derived.append("生存")
        if not derived: derived = {"carry": ["主c"], "support": ["辅助"], "sustain": ["生存"]}.get(str(damage_profile.get("archetype") or ""), ["辅助"])
        role_types = tuple(derived)
    base_score = _as_float(entry.get("base_score"), 0.0)
    if base_score <= 0.0: base_score = default_base_score(cost)
    return CharacterSpec(name=name, cost=cost, bonds=bonds, preferred_row=row, role_types=role_types, tags=tags, recommended_items=rec_items, base_score=base_score,
      damage_profile=damage_profile, traits=traits, costs=costs, raw_costs=raw_costs)

def load_sim_data(data_dir: Optional[Path] = None) -> SimDataBundle:
    root = Path(data_dir) if data_dir is not None else _DEFAULT_SIM_DATA_DIR; raw_meta = _read_json(root / "meta.json", {}); mechanics: Dict[str, Any] = {}
    if isinstance(raw_meta, dict):
        if isinstance(raw_meta.get("mechanics"), dict): mechanics.update(raw_meta["mechanics"])
        for item in raw_meta.get("manual_overrides") or []:
            if isinstance(item, dict) and str(item.get("target")) == "mechanics":
                key = str(item.get("key") or "").strip()
                if key: mechanics.setdefault(key, item.get("value"))
    zero_equip_roles = tuple(str(x) for x in (mechanics.get("zero_equip_slot_roles") or ZERO_EQUIP_SLOT_ROLES) if str(x).strip()); raw_chars = _read_json(root / "characters.json", {})
    c_list = _seq(raw_chars.get("characters", []) if isinstance(raw_chars, dict) else raw_chars); chars: Dict[str, CharacterSpec] = {}
    for entry in c_list:
        if isinstance(entry, dict):
            spec = _parse_character(entry, zero_equip_roles)
            if spec is not None: chars[spec.name] = spec
    chars = dict(sorted(chars.items())); aliases: Dict[str, str] = {}; raw_alias_map = raw_chars.get("aliases") if isinstance(raw_chars, dict) else None
    if isinstance(raw_alias_map, dict):
        for alias, canonical in raw_alias_map.items():
            if str(alias).strip() and str(canonical).strip(): aliases[str(alias).strip()] = str(canonical).strip()
    for entry in c_list:
        if not isinstance(entry, dict): continue
        target = str(entry.get("name") or "").strip()
        for alias in entry.get("aliases") or []:
            if str(alias).strip() and target: aliases.setdefault(str(alias).strip(), target)
    for alias, canonical in _FALLBACK_ALIASES.items(): aliases.setdefault(alias, canonical)
    normalized_names: Dict[str, str] = {}
    for name in chars: normalized_names.setdefault(_normalize_name(name), name)
    alias_roots: Dict[str, str] = {}; raw_roots = raw_chars.get("alias_roots") if isinstance(raw_chars, dict) else None
    if isinstance(raw_roots, dict):
        for stem, canonical in raw_roots.items():
            key_stem = _normalize_name(stem); target = str(canonical or "").strip()
            if key_stem and target in chars: alias_roots[key_stem] = target
    stem_votes: Dict[str, List[str]] = {}
    for name in chars:
        if "·" in name:
            stem = _normalize_name(name).split("·", 1)[0]
            if stem and stem not in chars: stem_votes.setdefault(stem, []).append(name)
    for stem in sorted(stem_votes):
        if len(stem_votes[stem]) == 1: alias_roots.setdefault(stem, stem_votes[stem][0])
    for alias in sorted(aliases):
        canonical = aliases[alias]
        if canonical in chars: alias_roots.setdefault(_normalize_name(alias), canonical)
    bond_tiers: Dict[str, List[int]] = {}; bond_types: Dict[str, Tuple[str, ...]] = {}; bond_tier_effects: Dict[str, Dict[int, str]] = {}; raw_bonds = _read_json(root / "bonds.json", {})
    for entry in _seq(raw_bonds.get("bonds", []) if isinstance(raw_bonds, dict) else []):
        if not isinstance(entry, dict): continue
        bname = str(entry.get("name") or "").strip()
        if not bname: continue
        tiers = sorted({int(x) for x in (entry.get("breakpoints") or entry.get("tiers") or []) if str(x).isdigit()})
        if tiers: bond_tiers[bname] = tiers
        btypes = entry.get("classifications") or entry.get("types") or entry.get("bond_types") or entry.get("classification") or []
        if isinstance(btypes, str): btypes = [btypes]
        bond_types[bname] = tuple(str(x).strip() for x in btypes if str(x).strip()); eff_map: Dict[int, str] = {}
        for te in entry.get("tier_effects") or []:
            if isinstance(te, dict):
                cnt = _as_int(te.get("count")); desc = str(te.get("desc") or te.get("description") or "").strip()
                if cnt is not None and int(cnt) >= 1 and desc: eff_map[int(cnt)] = desc
        if eff_map: bond_tier_effects[bname] = dict(sorted(eff_map.items()))
    raw_eq = _read_json(root / "equipment.json", {}); equipment: Dict[str, Any] = dict(raw_eq) if isinstance(raw_eq, dict) else {}
    basic_items = sorted(str(k) for k in (raw_eq.get("base_items") or {}).keys()) if isinstance(raw_eq, dict) else []
    advanced_items = dict(sorted((raw_eq.get("advanced_items") or {}).items())) if isinstance(raw_eq, dict) else {}; recipes: Dict[Tuple[str, str], str] = {}
    for adv_name, info in advanced_items.items():
        comps = info.get("components") if isinstance(info, dict) else None
        if isinstance(comps, list) and len(comps) == 2: recipes[tuple(sorted((str(comps[0]).strip(), str(comps[1]).strip())))] = str(adv_name).strip()
    emblems: Dict[str, str] = {}
    for emb_name, info in ((raw_eq.get("emblems") or {}) if isinstance(raw_eq, dict) else {}).items():
        bond = _extract_emblem_bond(str(emb_name), info if isinstance(info, dict) else {})
        if bond: emblems[str(emb_name)] = bond
    raw_econ = _read_json(root / "economy_tables.json", {}); econ = raw_econ if isinstance(raw_econ, dict) else {}
    def _eint(key: str, default: int) -> int: return int(econ.get(key, default) or default)
    economy: Dict[str, Any] = { "initial_level": 3, "max_level": _eint("max_level", 10), "exp_to_next_level": {"1": 2, "2": 2, "3": 4, "4": 6, "5": 20, "6": 40, "7": 60, "8": 72, "9": 84},
      "natural_exp_per_round": _eint("natural_exp_per_round", 2), "boss_clear_exp_bonus": _eint("boss_clear_exp_bonus", 10), "buy_exp_cost": _eint("buy_exp_cost", 4), "buy_exp_gain": _eint("buy_exp_gain", 4), "refresh_cost": _eint("refresh_cost", 2),
      "base_round_income": econ.get("base_round_income") or {"1": 4, "2": 5, "3": 6, "boss": 7}, "win_streak_bonus": {"1": 1, "2": 2, "3": 3}, "loss_streak_bonus": None,
      "interest": {"step": 10, "bonus_per_step": 1, "max_bonus": 5},
      "max_star_by_cost": econ.get("max_star_by_cost") or {"1": 4, "2": 4, "3": 3, "4": 3, "5": 3},
      "sell_refund_table": _enforce_sell_refund_rule(_norm_sell_table(econ.get("sell_refund_table")), econ.get("sell_refund_table_source")), }
    if isinstance(econ.get("exp_to_next_level"), dict):
        for lk, val in econ["exp_to_next_level"].items():
            if val is not None: economy["exp_to_next_level"][str(lk)] = int(val)
    raw_odds = _read_json(root / "shop_odds.json", {}); odds = raw_odds if isinstance(raw_odds, dict) else {}
    shop_odds: Dict[str, Any] = { "default_copies_per_card": 9, "copies_by_cost": odds.get("copies_by_cost") or {"1": 30, "2": 25, "3": 18, "4": 10, "5": 9}, "non_shop_roles": list(odds.get("non_shop_roles") or ["帕姆王", "丹恒·腾荒"]), "crystal_drop_independent_of_shop": True, "shop_slots": int(odds.get("shop_slots", 5) or 5),
      "population_by_level": {str(i): i for i in range(1, 11)}, "population_source": "user_confirmed_level_equals_pop",
      "level_cost_odds": odds.get("level_cost_odds") if isinstance(odds.get("level_cost_odds"), dict) else { "1": {"1": 100}, "2": {"1": 100}, "3": {"1": 100},
      "4": {"1": 65, "2": 25, "3": 10}, "5": {"1": 45, "2": 33, "3": 20, "4": 2}, "6": {"1": 30, "2": 40, "3": 25, "4": 5}, "7": {"1": 19, "2": 30, "3": 40, "4": 10, "5": 1},
      "8": {"1": 18, "2": 25, "3": 32, "4": 22, "5": 3}, "9": {"1": 15, "2": 20, "3": 25, "4": 30, "5": 10}, "10": {"1": 5, "2": 10, "3": 20, "4": 40, "5": 25}, }, }
    raw_flow = _read_json(root / "stage_flow.json", {}); stage_flow: List[Dict[str, Any]] = []
    if isinstance(raw_flow, dict) and isinstance(raw_flow.get("stages"), list) and raw_flow["stages"]:
        for st in raw_flow["stages"]:
            rec = dict(st)
            if "plane" not in rec:
                try: rec["plane"] = int(str(rec.get("stage_id", "1-1")).split("-")[0])
                except Exception: rec["plane"] = 1
            stage_flow.append(rec)
    elif isinstance(raw_flow, dict) and isinstance(raw_flow.get("planes"), list):
        for p_obj in raw_flow["planes"]:
            p_num = int(p_obj.get("plane", 1))
            for st in p_obj.get("stages") or []: stage_flow.append({**dict(st), "plane": p_num})
    if not stage_flow:
        for plane, count in ((1, 9), (2, 7), (3, 7)):
            for round_no in range(1, count + 1):
                stage_flow.append({ "stage_id": f"{plane}-{round_no}", "plane": plane, "round_in_plane": round_no, "node_type": "boss" if round_no == count else "combat",
                  "node_kind": "boss" if round_no == count else "normal", "triggers_modal": [], "expected_drops": {"equip_piece": [0, 1], "crystal": [1, 2], "gold": [3, 5]},
                  "is_boss": round_no == count, "boss_stage": f"{plane}-{count}", })
    raw_cb = _read_json(root / "combat_benchmark.json", {}); combat_benchmark: Dict[str, Any] = dict(raw_cb) if isinstance(raw_cb, dict) else {}
    tiers_map: Dict[str, Dict[str, Any]] = { "standard": {"enemy_hp_mult": 1.0, "enemy_atk_mult": 1.0, "enemy_speed_pct": 0.0, "hp_loss_mult": 0.90, "affix_count": 0},
      "A8_18": {"enemy_hp_mult": 1.68, "enemy_atk_mult": 1.46, "enemy_speed_pct": 35.0, "hp_loss_mult": 1.05, "affix_count": 4},
      "A8_20": {"enemy_hp_mult": 1.75, "enemy_atk_mult": 1.50, "enemy_speed_pct": 40.0, "hp_loss_mult": 1.10, "affix_count": 4}, }
    if isinstance(combat_benchmark.get("difficulty_tiers"), list):
        for entry in combat_benchmark["difficulty_tiers"]:
            if not (isinstance(entry, dict) and entry.get("id")): continue
            hp_mult = float(entry.get("enemy_hp_mult", 1.0) or 1.0); affix_count = _as_int(entry.get("affix_count"))
            tiers_map[str(entry["id"])] = { "enemy_hp_mult": hp_mult, "enemy_atk_mult": float(entry.get("enemy_atk_mult", 1.0) or 1.0),
              "enemy_speed_pct": float(entry.get("enemy_speed_pct", 0.0) or 0.0), "hp_loss_mult": round(0.90 + 0.20 * max(0.0, hp_mult - 1.0), 3),
              "affix_count": int(affix_count) if affix_count is not None else 0, }
        if "A8" in tiers_map:
            a8 = tiers_map["A8"]; tiers_map["A8_18"] = {**a8, "enemy_hp_mult": round(a8["enemy_hp_mult"] * 0.96, 3), "hp_loss_mult": 1.05}; tiers_map["A8_20"] = {**a8, "hp_loss_mult": 1.10}
    data_difficulty_map: Dict[str, Any] = {}
    for source in (odds.get("difficulty_map"), econ.get("difficulty_map")):
        if isinstance(source, dict):
            for tid, info in source.items():
                if isinstance(info, dict): data_difficulty_map[str(tid)] = info
    for tid, info in data_difficulty_map.items():
        merged = dict(tiers_map.get(tid) or {"enemy_hp_mult": 1.0, "enemy_atk_mult": 1.0, "enemy_speed_pct": 0.0, "hp_loss_mult": 0.90, "affix_count": 0})
        for key, caster, default in (("enemy_hp_mult", _as_float, 1.0), ("enemy_atk_mult", _as_float, 1.0), ("enemy_speed_pct", _as_float, 0.0), ("hp_loss_mult", _as_float, 0.90)):
            if key in info: merged[key] = caster(info[key], float(merged.get(key, default)))
        affix_count = _as_int(info.get("affix_count"))
        if affix_count is not None: merged["affix_count"] = max(0, int(affix_count))
        tiers_map[tid] = merged
    a8_affix_count = _as_int(mechanics.get("affix_count_a8"))
    if a8_affix_count is None: a8_affix_count = _as_int((tiers_map.get("A8") or {}).get("affix_count"))
    a8_affix_count = max(0, int(a8_affix_count)) if a8_affix_count is not None else 4
    for tid in ("A8", "A8_18", "A8_20"):
        base_tier = tiers_map.get(tid)
        if base_tier is None:
            if "A8" not in tiers_map: continue
            base_tier = dict(tiers_map["A8"]); tiers_map[tid] = base_tier
        base_tier["affix_count"] = a8_affix_count
    for tid, info in tiers_map.items(): info.setdefault("affix_count", a8_affix_count if tid.startswith("A8") else 0)
    combat_benchmark["difficulty_map"] = tiers_map; combat_benchmark["a8_affix_count"] = a8_affix_count; shop_odds["difficulty_map"] = {tid: dict(info) for tid, info in tiers_map.items()}
    economy["difficulty_map"] = {tid: dict(info) for tid, info in tiers_map.items()}; emblems = dict(sorted(emblems.items())); affix_effects: Dict[str, Dict[str, Any]] = {}
    raw_affixes = _read_json(root / "affixes.json", {}); aff_list = _seq(raw_affixes.get("affixes", []) if isinstance(raw_affixes, dict) else [])
    if not aff_list and isinstance(combat_benchmark.get("affix_modifiers"), list): aff_list = combat_benchmark["affix_modifiers"]
    for af in aff_list:
        if isinstance(af, dict) and af.get("name"): affix_effects[str(af["name"]).strip()] = parse_affix_effect(af)
    raw_modals = _read_json(root / "modals.json", {}); modals = raw_modals if isinstance(raw_modals, dict) else {}
    modal_meta = {str(k): v for k, v in modals.items() if isinstance(v, (int, float, str)) and not isinstance(v, bool)}
    modal_configs: Dict[str, Any] = {str(k): dict(v) for k, v in modals.items() if isinstance(v, dict)}
    for section in ("train_shop", "equipment_reforge"): modal_configs.setdefault(section, {})
    raw_bosses = _read_json(root / "bosses.json", {}); bosses: Dict[str, Any] = dict(raw_bosses) if isinstance(raw_bosses, dict) else {}
    for key, default in (("bosses", []), ("by_boss_name", {}), ("by_group_name", {}), ("by_stage", {}), ("competitors", [])):
        if not isinstance(bosses.get(key), type(default)): bosses[key] = default
    raw_samples = _read_json(root / "community_samples.json", {}); community_samples = _seq(raw_samples.get("samples") if isinstance(raw_samples, dict) else [])
    guide_prior = {}
    ssot_root = Path(__file__).resolve().parents[1] / "autochess" / "data"
    boss_counters_raw = _read_json(ssot_root / "boss_counters.json", {})
    boss_counters = dict(boss_counters_raw.get("bosses") or {}) if isinstance(boss_counters_raw, dict) else {}
    affix_priors_raw = _read_json(ssot_root / "ml" / "priors" / "affix_priors.json", {})
    affix_priors = dict(affix_priors_raw.get("affixes") or affix_priors_raw) if isinstance(affix_priors_raw, dict) else {}
    account_power_spikes = _read_json(ssot_root / "ml" / "priors" / "account_power_spikes.json", {})
    equipment_scaling_curves = _read_json(ssot_root / "ml" / "priors" / "equipment_scaling_curves.json", {})
    special_entities_and_modals = _read_json(ssot_root / "ml" / "priors" / "special_entities_and_modals.json", {})
    bond_viability_priors = _read_json(ssot_root / "ml" / "priors" / "bond_viability_priors.json", {})
    emblem_synergy_priors = _read_json(ssot_root / "ml" / "priors" / "emblem_synergy_priors.json", {})
    investment_synergy_conflicts = _read_json(ssot_root / "ml" / "priors" / "investment_synergy_conflicts.json", {})
    raw_partner_rules = _read_yaml(ssot_root / "partner_rules.yaml", {})
    partner_rules: Dict[str, Dict[str, Any]] = {}
    for _pr in (raw_partner_rules.get("rules") or []) if isinstance(raw_partner_rules, dict) else []:
        if isinstance(_pr, dict) and _pr.get("display_label"):
            partner_rules[str(_pr["display_label"]).strip()] = dict(_pr)
    raw_partner_variants = _read_json(ssot_root / "partner_variants.json", {})
    partner_variants: Dict[str, Dict[str, Any]] = dict(raw_partner_variants.get("by_variant_id") or {}) if isinstance(raw_partner_variants, dict) else {}
    raw_halo_rules = _read_yaml(ssot_root / "protagonist_halo_rules.yaml", {})
    halo_rules: Dict[str, Dict[str, Any]] = {}
    for _hr in (raw_halo_rules.get("rules") or []) if isinstance(raw_halo_rules, dict) else []:
        if isinstance(_hr, dict) and _hr.get("title"):
            halo_rules[str(_hr["title"]).strip()] = dict(_hr)
    raw_inv_rules = _read_yaml(ssot_root / "high_impact_investment_rules.yaml", {})
    investment_rules: Dict[str, Dict[str, Any]] = {}
    for _ir in (raw_inv_rules.get("rules") or []) if isinstance(raw_inv_rules, dict) else []:
        if isinstance(_ir, dict) and _ir.get("title"):
            investment_rules[str(_ir["title"]).strip()] = dict(_ir)
    return SimDataBundle( data_dir=root, characters=chars, aliases=aliases, alias_roots=alias_roots, normalized_names=normalized_names,
      bond_tiers=bond_tiers, bond_types=bond_types, basic_items=basic_items, advanced_items=advanced_items,
      emblems=emblems, synthesis_recipes=recipes, economy=economy, shop_odds=shop_odds, stage_flow=stage_flow, combat_benchmark=combat_benchmark, affix_effects=affix_effects,
      env_cards=_seq(modals.get("env")), strategy_cards=_seq(modals.get("strategy")), halo_cards=_seq(modals.get("halo")),
      tea_break_cfg=dict(modals.get("tea_break") or {}), chimera_cfg=dict(modals.get("chimera") or {}), supply_cfg=dict(modals.get("supply") or {}), encounter_cfg=dict(modals.get("encounter") or {}),
      modal_meta=modal_meta, hard_rules=dict(odds.get("hard_rules") or {}), community_samples=community_samples, guide_prior=guide_prior if isinstance(guide_prior, dict) else {},
      bond_tier_effects=bond_tier_effects, bosses=bosses, mechanics=mechanics, modal_configs=modal_configs, equipment=equipment, boss_counters=boss_counters, affix_priors=affix_priors, account_power_spikes=account_power_spikes, equipment_scaling_curves=equipment_scaling_curves, special_entities_and_modals=special_entities_and_modals, bond_viability_priors=bond_viability_priors, emblem_synergy_priors=emblem_synergy_priors, investment_synergy_conflicts=investment_synergy_conflicts, partner_rules=partner_rules, partner_variants=partner_variants, halo_rules=halo_rules, investment_rules=investment_rules, )
