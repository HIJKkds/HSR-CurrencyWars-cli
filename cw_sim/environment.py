from __future__ import annotations; from functools import lru_cache; from pathlib import Path; import random; from typing import Any, Dict, List, Optional, Set, Tuple; from cw_sim.card_pool import SharedCardPool; from cw_sim.combat_model import DualAxisCombatModel, is_pure_carry_roles
from cw_sim.data_loader import (SimDataBundle, aha_cost_tier, equip_slot_capacity, is_aha, is_zero_equip_slot_role, load_sim_data); from cw_sim.effect_parser import parse_adventure_effect
from cw_sim.nodes import generate_stage_mineral_orbs, resolve_modal_node
from cw_sim.schemas import (CharacterSpec, CombatReport, SimActiveModifiers, SimConfig, SimMatchSummary, SimMineralOrb, SimRealismConfig, SimRoundTrace, SimShopSlot, SimUnit, resolve_realism_config)

_MULT_KEYS = ("team_dps_mult", "team_ehp_mult", "team_power_mult", "enemy_hp_mult", "enemy_atk_mult", "boss_enemy_mult", "non_boss_enemy_mult", "hp_loss_mult")
_PCT_KEYS = ("enemy_speed_pct", "countdown_delta_pct", "combat_countdown_delta_pct", "boss_countdown_delta_pct")
_INT_KEYS = (("interest_cap_delta", "interest_cap_delta"), ("round_gold_bonus", "round_gold_bonus"), ("refresh_cost_delta", "refresh_cost_delta"), ("free_refreshes", "free_refreshes_banked"))
_FLAG_KEYS = ("exp_cost_delta", "exp_cost_delta_lv8", "exp_cost_hp", "sold_out_chance", "craft_fail_chance", "refresh_cost_restore_refreshes", "supply_role_gold")

def _canonical_role_name(name: str) -> str: return str(name or "").replace("•", "·").strip()


def _norm_item_key(name: str) -> str:
    return str(name or "").replace("•", "·").replace("・", "·").replace(" ", "").strip().lower()


@lru_cache(maxsize=2)
def _load_season_equipment_constraints() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, str]]:
    """Sync equipment_role_constraints & equipment_category_role_constraints directly from season_rules.yaml."""
    by_item: Dict[str, Dict[str, Any]] = {}
    by_cat: Dict[str, Dict[str, Any]] = {}
    item_categories: Dict[str, str] = {}
    repo_root = Path(__file__).resolve().parents[1]
    rules_p = repo_root / "autochess" / "data" / "season_rules.yaml"
    if rules_p.is_file():
        try:
            import yaml
            raw = yaml.safe_load(rules_p.read_text(encoding="utf-8")) or {}
            eq_sec = (raw.get("item_classification") or raw.get("equipment")) if isinstance(raw, dict) else None
            if isinstance(eq_sec, dict):
                raw_rc = eq_sec.get("equipment_role_constraints") or {}
                if isinstance(raw_rc, dict):
                    for canonical, cfg in raw_rc.items():
                        if not isinstance(cfg, dict):
                            continue
                        entry = dict(cfg)
                        entry["_canonical"] = str(canonical).strip()
                        by_item[_norm_item_key(canonical)] = entry
                        for alias in cfg.get("aliases") or ():
                            ak = _norm_item_key(alias)
                            if ak:
                                by_item.setdefault(ak, entry)
                raw_cc = eq_sec.get("equipment_category_role_constraints") or {}
                if isinstance(raw_cc, dict):
                    for cat_name, cfg in raw_cc.items():
                        if isinstance(cfg, dict):
                            by_cat[str(cat_name).strip()] = dict(cfg)
        except Exception:
            pass
    equip_json = repo_root / "autochess" / "data" / "equipment.json"
    if equip_json.is_file():
        try:
            import json
            rows = json.loads(equip_json.read_text(encoding="utf-8"))
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict) and row.get("name") and row.get("category"):
                        item_categories[_norm_item_key(str(row["name"]))] = str(row["category"]).strip()
        except Exception:
            pass
    return by_item, by_cat, item_categories


def _resolve_sim_equip_constraints(item_name: str, bundle: SimDataBundle) -> Dict[str, Any]:
    by_item, by_cat, item_cats = _load_season_equipment_constraints()
    raw = str(item_name or "").strip()
    base = raw[:-3].strip() if raw.endswith("·特权") else raw
    merged: Dict[str, Any] = {}
    cat_name = item_cats.get(_norm_item_key(raw)) or item_cats.get(_norm_item_key(base))
    if not cat_name:
        meta = bundle.advanced_items.get(raw) or bundle.advanced_items.get(base)
        if isinstance(meta, dict):
            cat_name = str(meta.get("category") or "").strip()
    if cat_name and cat_name in by_cat:
        merged.update(by_cat[cat_name])
    direct = by_item.get(_norm_item_key(raw)) or by_item.get(_norm_item_key(base))
    if direct:
        merged.update(direct)
    return merged

def _empty_penalty_stats() -> Dict[str, int]: return {"auto_affixes": 0, "shop_ocr_misses": 0, "drag_failures": 0, "modal_misreads": 0, "minerals_missed": 0, "budget_cutoffs": 0, "equip_misplaces": 0}

class StandaloneCurrencyWarEnv:

    def __init__(self, config: Optional[SimConfig] = None, *, bundle: Optional[SimDataBundle] = None, combat_model: Optional[DualAxisCombatModel] = None) -> None:
        self.config = config or SimConfig(); self.bundle = bundle or load_sim_data(); self.combat_model = combat_model or DualAxisCombatModel(self.bundle); self.pool = SharedCardPool(self.bundle)
        self.rng = random.Random(int(self.config.seed)); self.reset(seed=self.config.seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None: self.config.seed = int(seed)
        self.rng = random.Random(int(self.config.seed)); self.pool.reset(); self._next_uid = 1; self.round_index = 0; self.exp = 0; self.level = int(self.bundle.economy.get("initial_level", self.config.initial_level))
        self.gold = int(self.config.initial_gold); self.hp = int(self.config.initial_hp); self.win_streak = self.wins = self.losses = 0; self.total_gold_earned = self.gold
        self.total_refreshes = self.total_exp_buys = self.total_crystal_drops = 0; self.shop_locked = False; self.effect_flags = {}; self.bag_overflow = 0; self.craft_fail_used = False; self._craft_fail_plane = 0
        self._delayed_gold_queue: List[Tuple[int, int]] = []; self._fatal_guard_used = False; self._scapegoat_used = False; self._last_node_was_combat = False; self._prev_node: Optional[Tuple[int, str, str]] = None
        self.generated_hero_copies = self.converted_hero_copies = 0; self._pool_initial_total = int(self.pool.remaining_total()); self._chimera_triggered_planes: Set[int] = set(); self.boss_preview = None
        self.realism_cfg: SimRealismConfig = resolve_realism_config(self.config.realism, self.config.realism_overrides); self.penalty_stats: Dict[str, int] = _empty_penalty_stats(); self.round_actions_used = 0
        self._round_action_limit = int(self.realism_cfg.action_budget_per_round); self._budget_cutoff_this_round = False; self.field_units: List[SimUnit] = []; self.bench_units: List[SimUnit] = []
        self.bag_items: List[str] = []; self.wrench_count = 0; self.shop_slots: List[SimShopSlot] = []; self.traces: List[SimRoundTrace] = []; self.done = False; self.cleared = False; active_affixes = list(self.config.affixes)
        if not active_affixes and int(self.realism_cfg.auto_affix_count) > 0:
            affix_pool = sorted(self.bundle.affix_effects.keys()); k = min(int(self.realism_cfg.auto_affix_count), len(affix_pool))
            if k > 0: active_affixes = list(self.rng.sample(affix_pool, k=k)); self.penalty_stats["auto_affixes"] = len(active_affixes)
        self.modifiers = SimActiveModifiers(selected_adventure=self.config.adventure, active_affixes=active_affixes)
        if self.config.adventure: self.apply_effect_delta(parse_adventure_effect(self.config.adventure))
        for af in active_affixes:
            eff = self.bundle.affix_effects.get(af)
            if eff: self.apply_effect_delta(eff)
        _raw_soft_ehp = getattr(self.realism_cfg, "enemy_ehp_soft_mult", None); soft_ehp = 1.0 if _raw_soft_ehp is None else float(_raw_soft_ehp); auto_eff = float(self.realism_cfg.auto_battle_efficiency)
        if soft_ehp <= 1.0 and 0.0 < auto_eff < 1.0: soft_ehp = round(1.0 / max(0.45, auto_eff), 4)
        self.modifiers.enemy_ehp_soft_mult = max(1.0, soft_ehp)

    def apply_effect_delta(self, eff: Dict[str, Any]) -> None:
        if not isinstance(eff, dict): return
        m = self.modifiers; m.extra_pop = max(-1, min(3, m.extra_pop + int(eff.get("extra_pop", 0) or 0)))
        for eff_key, attr in _INT_KEYS: setattr(m, attr, getattr(m, attr) + int(eff.get(eff_key, 0) or 0))
        for key in _MULT_KEYS:
            if eff.get(key): setattr(m, key, getattr(m, key) * float(eff[key]))
        for key in _PCT_KEYS:
            if eff.get(key): setattr(m, key, getattr(m, key) + float(eff[key]))
        if eff.get("initial_hp_delta"): self.hp = max(1, self.hp + int(eff["initial_hp_delta"]))
        if isinstance(eff.get("plane_enemy_mults"), dict):
            for pk, mv in eff["plane_enemy_mults"].items(): pi = int(pk); m.plane_enemy_mults[pi] = m.plane_enemy_mults.get(pi, 1.0) * float(mv)
        for flag in _FLAG_KEYS:
            if eff.get(flag): self.effect_flags[flag] = self.effect_flags.get(flag, 0.0) + float(eff[flag])
        if eff.get("delayed_gold_nodes") and eff.get("delayed_gold_amount"): self._delayed_gold_queue.append((self.round_index + int(eff["delayed_gold_nodes"]), int(eff["delayed_gold_amount"])))
        if eff.get("unit_star_bonus"): m.team_dps_mult *= 1.0 + 0.04 * float(eff["unit_star_bonus"]); m.team_ehp_mult *= 1.0 + 0.04 * float(eff["unit_star_bonus"])
        if eff.get("bond_count_bonus"): m.team_power_mult *= 1.0 + 0.02 * float(eff["bond_count_bonus"])
        if eff.get("generic_buff"): m.team_power_mult *= float(eff["generic_buff"])
        if eff.get("instant_gold"): g = int(eff["instant_gold"]); self.gold += g; self.total_gold_earned += g
        if eff.get("instant_exp"): self.add_exp(int(eff["instant_exp"]))
        if eff.get("hp_recover"): self.heal_hp(int(eff["hp_recover"]))
        if eff.get("wrench_drop"): self.wrench_count += int(eff["wrench_drop"])
        for _ in range(int(eff.get("basic_item_drops", 0) or 0)): self.add_random_basic_item()
        for _ in range(int(eff.get("advanced_item_drops", 0) or 0)):
            if self.bundle.advanced_items: self.add_item_to_bag(self.rng.choice(sorted(self.bundle.advanced_items.keys())))
        if eff.get("emblem_bond"):
            emb = f"{eff['emblem_bond']}星徽"
            if emb in self.bundle.emblems: self.add_item_to_bag(emb)
        for _ in range(int(eff.get("random_emblem", 0) or 0)):
            if self.bundle.emblems: self.add_item_to_bag(self.rng.choice(sorted(self.bundle.emblems.keys())))
        for _ in range(int(eff.get("hero_copies", 0) or 0)): self.grant_halo_target_copy()
        valid_bonds = set(getattr(self.bundle, "bond_types", {}).keys()) | { b for sp in self.bundle.characters.values() for b in sp.bonds}; bfocus = [b for b in (eff.get("bond_focus") or ()) if b in valid_bonds]
        if bfocus:
            _raw_bmult = eff.get("bond_power_bonus"); bmult = 1.05 if _raw_bmult is None else float(_raw_bmult)
            for b in bfocus:
                if b not in m.env_focus_bonds and self.round_index <= 1: m.env_focus_bonds.append(b)
                m.bond_power_mults[b] = round(m.bond_power_mults.get(b, 1.0) * bmult, 4)
        grant_b = str(eff.get("grant_bond_hero") or "").strip()
        if grant_b and grant_b in valid_bonds:
            cands = [sp for sp in self.bundle.characters.values() if grant_b in sp.bonds and sp.cost <= 2]
            if cands: self._acquire_hero_copy(self.rng.choice(sorted(cands, key=lambda s: s.name)))

    @property
    def max_pop(self) -> int: base = int(self.bundle.shop_odds.get("population_by_level", {}).get(str(self.level), self.level)); return max(1, base + int(self.modifiers.extra_pop))

    @property
    def current_pop(self) -> int: return len(self.field_units)

    @property
    def refresh_cost(self) -> int:
        base = int(self.bundle.economy.get("refresh_cost", 2)); delta = int(self.modifiers.refresh_cost_delta); restore_thr = int(self.effect_flags.get("refresh_cost_restore_refreshes", 0) or 0)
        if delta > 0 and restore_thr > 0 and (self.total_refreshes >= restore_thr or self.level >= 9): delta = 0
        return max(0, base + delta)

    @property
    def max_level(self) -> int: return int(self.bundle.economy.get("max_level", 10))

    @property
    def prep_budget_exhausted(self) -> bool: return self._budget_cutoff_this_round

    def _sample_round_action_limit(self) -> int:
        raw = float(self.realism_cfg.action_budget_per_round or 0.0)
        if raw <= 0.0: return 0
        base = int(raw); frac = raw - base
        if frac > 1e-6 and self.rng.random() < frac: return base + 1
        return max(1, base)

    def _consume_action_budget(self) -> bool:
        limit = int(self._round_action_limit)
        if limit <= 0: return True
        if self.round_actions_used >= limit:
            if not self._budget_cutoff_this_round: self.penalty_stats["budget_cutoffs"] += 1; self._budget_cutoff_this_round = True
            return False
        self.round_actions_used += 1; return True

    def _has_duplicate_on_field(self, role_name: str, *, exclude_uid: Optional[int] = None) -> bool:
        if self.config.allow_duplicate_deploy: return False
        canon = _canonical_role_name(role_name); source_key = self.pool.source_key(role_name)
        for unit in self.field_units:
            if unit.uid == exclude_uid: continue
            if _canonical_role_name(unit.role_name) == canon: return True
            if self.pool.source_key(unit.role_name) == source_key: return True
        return False

    def is_same_source(self, name_a: str, name_b: str) -> bool: return self.pool.shares_source(name_a, name_b)

    def equip_slots_for(self, unit_or_name: Any) -> int: return equip_slot_capacity(getattr(unit_or_name, "role_name", unit_or_name), getattr(unit_or_name, "traits", ()) or (), self.bundle.zero_equip_slot_roles)

    def pool_accounting(self) -> Dict[str, Any]:
        shop_held = int(sum(self.pool.shop_occupancy(self.shop_slots).values())); roster_copies = int(sum(int(u.copies_consumed) for u in (self.field_units + self.bench_units)))
        remaining = int(self.pool.remaining_total()); initial = int(self._pool_initial_total); accounted = remaining + shop_held + roster_copies + int(self.converted_hero_copies) - int(self.generated_hero_copies)
        return {"initial_total": initial, "remaining_total": remaining, "shop_held": shop_held, "roster_copies": roster_copies, "converted_copies": int(self.converted_hero_copies), "generated_copies": int(self.generated_hero_copies), "delta": initial - accounted}

    def aha_cost_tier(self, spec: Any) -> Tuple[int, ...]: return aha_cost_tier(spec, self.bundle.aha_cost_tiers)

    def is_aha(self, role_name: str) -> bool: return is_aha(role_name)

    def get_three_star_roles(self) -> Set[str]: return {u.role_name for u in (self.field_units + self.bench_units) if u.star >= 3}

    def get_current_stage_spec(self) -> Optional[Dict[str, Any]]:
        if 0 <= self.round_index < len(self.bundle.stage_flow): return self.bundle.stage_flow[self.round_index]
        return None

    def compute_interest(self, gold: Optional[int] = None) -> int:
        g = self.gold if gold is None else int(gold); icfg = self.bundle.economy.get("interest", {}); step = max(1, int(icfg.get("step", 10))); per_step = int(icfg.get("bonus_per_step", 1))
        max_bonus = max(0, int(icfg.get("max_bonus", 5)) + int(self.modifiers.interest_cap_delta)); return min(max_bonus, max(0, (g // step) * per_step))

    def compute_win_streak_bonus(self, streak: Optional[int] = None) -> int: s = self.win_streak if streak is None else int(streak); return 0 if s <= 0 else min(3, s)

    def _compute_base_income(self, plane: int, stage_id: str, node_type: str) -> int:
        cfg = self.bundle.economy.get("base_round_income", {})
        if not isinstance(cfg, dict): return 4
        if node_type == "boss" and "boss" in cfg: return int(cfg["boss"])
        pk = f"plane{plane}"
        if pk in cfg and isinstance(cfg[pk], dict):
            try: sub = int(str(stage_id).split("-")[1])
            except (IndexError, ValueError): sub = 1
            rk = f"round{min(5, max(1, sub))}"
            if rk in cfg[pk]: return int(cfg[pk][rk])
            vals = [int(cfg[pk][k]) for k in sorted(cfg[pk]) if isinstance(cfg[pk][k], (int, float))]; return vals[-1] if vals else 4
        return int(cfg.get(str(plane), 4))

    def get_sell_refund(self, unit: SimUnit) -> int: val = (self.bundle.economy.get("sell_refund_table", {}).get(str(unit.cost)) or {}).get(str(unit.star)); return int(val) if val is not None else max(1, unit.cost * unit.copies_consumed)

    def exp_to_next_level(self, level: Optional[int] = None) -> Optional[int]:
        lv = self.level if level is None else int(level)
        if lv >= self.max_level: return None
        val = (self.bundle.economy.get("exp_to_next_level") or {}).get(str(lv)); return int(val) if val is not None else None

    def add_exp(self, amount: int) -> int:
        if amount <= 0 or self.level >= self.max_level: return 0
        self.exp += int(amount); ups = 0
        while self.level < self.max_level:
            need = self.exp_to_next_level(self.level)
            if need is None or self.exp < need: break
            self.exp -= need; self.level += 1; ups += 1
        return ups

    def buy_exp(self) -> bool:
        if self.level >= self.max_level: return False
        lv8_tax = int(self.effect_flags.get("exp_cost_delta_lv8", 0) or 0) if self.level >= 8 else 0; cost = max(0, int(self.bundle.economy.get("buy_exp_cost", 4)) + int(self.effect_flags.get("exp_cost_delta", 0)) + lv8_tax)
        gain = int(self.bundle.economy.get("buy_exp_gain", 4)); hp_cost = int(self.effect_flags.get("exp_cost_hp", 0) or 0)
        if hp_cost > 0:
            if self.hp <= hp_cost or not self._consume_action_budget(): return False
            self.hp -= hp_cost
        else:
            if self.gold < cost or not self._consume_action_budget(): return False
            self.gold -= cost
        self.total_exp_buys += 1; self.add_exp(gain); return True

    def _make_unit(self, spec: CharacterSpec, zone: str = "bench", slot_idx: int = 0) -> SimUnit:
        u = SimUnit(uid=self._next_uid, role_name=spec.name, cost=spec.cost, star=1, bonds=spec.bonds, role_types=spec.role_types, preferred_row=spec.preferred_row, zone=zone, slot_idx=slot_idx, traits=tuple(getattr(spec, "traits", ()) or ()))
        self._next_uid += 1; return u

    def _free_bench_slot(self) -> Optional[int]:
        used = {u.slot_idx for u in self.bench_units}
        for i in range(self.config.bench_size):
            if i not in used: return i
        return None

    def can_immediate_merge(self, role_name: str) -> bool: return sum(1 for u in (self.field_units + self.bench_units) if u.role_name == role_name and u.star == 1) >= 2

    def _drop_unit(self, unit: SimUnit) -> bool:
        for zone in (self.field_units, self.bench_units):
            for i, u in enumerate(zone):
                if u is unit: zone.pop(i); return True
        return False

    def _try_merge_stars(self, role_name: str) -> bool:
        merged_any = False
        for target_star in (1, 2):
            while True:
                matches = [u for u in (self.field_units + self.bench_units) if u.role_name == role_name and u.star == target_star]
                if len(matches) < 3: break
                matches.sort(key=lambda u: (1 if u.zone != "bench" else 0, len(u.equipped_items), -u.uid), reverse=True); host = matches[0]; host_slots = int(self.equip_slots_for(host))
                for cons in matches[1:3]:
                    for item in list(cons.equipped_items):
                        if host_slots > 0 and len(host.equipped_items) < host_slots:
                            host.equipped_items.append(item); bond = self.bundle.emblems.get(item)
                            if bond and bond not in host.emblem_bonds: host.emblem_bonds.append(bond)
                        else: self._overflow_items([item])
                    cons.equipped_items.clear(); cons.emblem_bonds.clear(); self._drop_unit(cons)
                host.star = target_star + 1; merged_any = True
        for idx, unit in enumerate(self.bench_units):
            if not (0 <= unit.slot_idx < self.config.bench_size): free = self._free_bench_slot(); unit.slot_idx = free if free is not None else min(idx, self.config.bench_size - 1)
        return merged_any

    def add_hero_to_roster(self, spec: CharacterSpec) -> Tuple[bool, bool]:
        free_slot = self._free_bench_slot()
        if free_slot is not None: self.bench_units.append(self._make_unit(spec, zone="bench", slot_idx=free_slot)); self._try_merge_stars(spec.name); return True, False
        if self.can_immediate_merge(spec.name):
            self.bench_units.append(self._make_unit(spec, zone="bench", slot_idx=self.config.bench_size)); self._try_merge_stars(spec.name)
            for idx, u in enumerate(self.bench_units):
                if u.slot_idx >= self.config.bench_size: s = self._free_bench_slot(); u.slot_idx = s if s is not None else idx
            return True, False
        self.converted_hero_copies += 1; self.gold += spec.cost; self.total_gold_earned += spec.cost; return False, True

    def _acquire_hero_copy(self, spec: CharacterSpec) -> Tuple[bool, bool]:
        if self.pool.consume_copy(spec.name, 1) <= 0: self.generated_hero_copies += 1
        return self.add_hero_to_roster(spec)

    def add_item_to_bag(self, item_name: str) -> bool:
        if not item_name or len(self.bag_items) >= self.config.max_bag_items: return False
        self.bag_items.append(item_name); return True

    def add_random_basic_item(self) -> Optional[str]:
        if not self.bundle.basic_items or len(self.bag_items) >= self.config.max_bag_items: return None
        it = self.rng.choice(self.bundle.basic_items); self.bag_items.append(it); return it

    @property
    def max_hp(self) -> int: return int(self.bundle.combat_benchmark.get("max_team_hp", 100) or 100)

    def heal_hp(self, amount: int) -> int:
        if amount <= 0: return 0
        before = self.hp; self.hp = min(self.max_hp, self.hp + int(amount)); return self.hp - before

    def _overflow_items(self, items: List[str]) -> List[str]:
        moved: List[str] = []
        for item in items:
            if not item: continue
            if len(self.bag_items) >= self.config.max_bag_items: self.bag_overflow += 1
            self.bag_items.append(item); moved.append(item)
        return moved

    def grant_halo_target_copy(self) -> Optional[str]:
        target = str(self.modifiers.selected_halos[-1][1] or "") if self.modifiers.selected_halos else ""; spec = self.bundle.characters.get(target) if target else None
        if spec is None:
            pool = [s for s in sorted(self.bundle.characters.values(), key=lambda sp: sp.name) if s.name not in self.get_three_star_roles()]
            if not pool: return None
            spec = self.rng.choice(pool)
        self._acquire_hero_copy(spec); return spec.name

    def lock_shop(self) -> None: self.shop_locked = True

    def unlock_shop(self) -> None: self.shop_locked = False

    def toggle_shop_lock(self) -> bool: self.shop_locked = not self.shop_locked; return self.shop_locked

    def open_mineral_orbs(self, orbs: List[SimMineralOrb]) -> List[str]:
        opened: List[str] = []; miss_p = float(self.realism_cfg.mineral_miss_prob)
        for orb in orbs:
            if miss_p > 0.0 and self.rng.random() < miss_p:
                self.penalty_stats["minerals_missed"] += 1
                if orb.kind == "hero" and orb.drawn_from_pool and str(orb.value) in self.bundle.characters: self.pool.return_sold_unit(str(orb.value), 1)
                continue
            if orb.kind == "gold": amt = int(orb.value); self.gold += amt; self.total_gold_earned += amt; opened.append(f"gold:+{amt}")
            elif orb.kind in ("basic_item", "advanced_item"):
                if self.add_item_to_bag(str(orb.value)): opened.append(f"item:{orb.value}")
            elif orb.kind == "wrench": self.wrench_count += 1; opened.append("wrench:+1")
            elif orb.kind == "hero":
                spec = self.bundle.characters.get(str(orb.value))
                if spec is not None:
                    self.total_crystal_drops += 1
                    if not orb.drawn_from_pool: self.generated_hero_copies += 1
                    self.add_hero_to_roster(spec); opened.append(f"hero:{spec.name}")
        return opened

    def refresh_shop(self, *, free: bool = False) -> bool:
        if not free:
            if self.modifiers.free_refreshes_banked <= 0 and self.gold < self.refresh_cost: return False
            if not self._consume_action_budget(): return False
            if self.modifiers.free_refreshes_banked > 0: self.modifiers.free_refreshes_banked -= 1
            else: self.gold -= self.refresh_cost
            self.total_refreshes += 1
        self.shop_locked = False; self.shop_slots = self.pool.roll_shop(self.level, self.rng, current_shop=self.shop_slots, three_star_roles=self.get_three_star_roles(), slot_count=self.config.shop_slots)
        sold_out = float(self.effect_flags.get("sold_out_chance", 0.0) or 0.0)
        if sold_out > 0 and self.shop_slots and self.rng.random() < sold_out: dead = self.shop_slots.pop(); self.pool.return_sold_unit(dead.role_name, 1)
        ocr_miss = float(self.realism_cfg.shop_ocr_miss_prob)
        if ocr_miss > 0.0:
            for slot in self.shop_slots:
                if self.rng.random() < ocr_miss: slot.ocr_missed = True; self.penalty_stats["shop_ocr_misses"] += 1
        return True

    def buy_shop_slot(self, slot_idx: int) -> bool:
        target = next((s for s in self.shop_slots if s.slot_idx == slot_idx and not s.purchased), None)
        if target is None or self.gold < target.cost: return False
        spec = self.bundle.characters.get(target.role_name)
        if spec is None: return False
        if self._free_bench_slot() is None and not self.can_immediate_merge(spec.name): return False
        if not self._consume_action_budget(): return False
        self.gold -= target.cost; target.purchased = True; self.add_hero_to_roster(spec); return True

    def sell_unit(self, uid: int) -> int:
        unit = next((u for u in self.bench_units if u.uid == uid), None); from_bench = unit is not None
        if unit is None:
            unit = next((u for u in self.field_units if u.uid == uid), None)
            if unit is None: return 0
        if not self._consume_action_budget(): return 0
        if from_bench: self.bench_units.remove(unit)
        else: self.field_units.remove(unit)
        refund = self.get_sell_refund(unit); self.gold += refund; self.total_gold_earned += refund; self.pool.return_sold_unit(unit.role_name, copies=unit.copies_consumed); self._overflow_items(list(unit.equipped_items))
        unit.equipped_items.clear(); unit.emblem_bonds.clear(); return refund

    def _default_deploy_row(self, unit: SimUnit, *, exclude_uid: Optional[int] = None) -> str:
        if unit.preferred_row == "back": return "back"
        if unit.preferred_row == "front": return "front"
        if unit.preferred_row == "both" and is_pure_carry_roles(unit.role_types, unit.effective_bonds):
            for other in self.field_units:
                if exclude_uid is not None and other.uid == exclude_uid: continue
                if ("主c" in other.role_types or "输出" in other.role_types) and (other.preferred_row == "front" or other.star > unit.star or (other.star == unit.star and is_pure_carry_roles(other.role_types, other.effective_bonds))):
                    return "back"
        return "front"

    def deploy_unit(self, uid: int, row: Optional[str] = None) -> bool:
        if self.current_pop >= self.max_pop: return False
        unit = next((u for u in self.bench_units if u.uid == uid), None)
        if unit is None: return False
        if self._has_duplicate_on_field(unit.role_name): return False
        if not self._consume_action_budget(): return False
        if float(self.realism_cfg.drag_fail_prob) > 0.0 and self.rng.random() < float(self.realism_cfg.drag_fail_prob): self.penalty_stats["drag_failures"] += 1; return False
        target_row = row if row in ("front", "back") else self._default_deploy_row(unit); self.bench_units.remove(unit); unit.zone = target_row; unit.slot_idx = len(self.field_units); self.field_units.append(unit)
        return True

    def replace_field_unit(self, bench_uid: int, field_uid: int) -> bool:
        b = next((u for u in self.bench_units if u.uid == bench_uid), None); f = next((u for u in self.field_units if u.uid == field_uid), None)
        if b is None or f is None: return False
        if self._has_duplicate_on_field(b.role_name, exclude_uid=f.uid): return False
        if not self._consume_action_budget(): return False
        if float(self.realism_cfg.drag_fail_prob) > 0.0 and self.rng.random() < float(self.realism_cfg.drag_fail_prob): self.penalty_stats["drag_failures"] += 1; return False
        b_slot, f_slot = b.slot_idx, f.slot_idx; self.bench_units.remove(b); self.field_units.remove(f); b.zone = self._default_deploy_row(b); b.slot_idx = f_slot; f.zone = "bench"; f.slot_idx = b_slot
        self.field_units.append(b); self.bench_units.append(f); return True

    def equip_bag_item(self, bag_idx: int, target_uid: int) -> bool:
        if not (0 <= bag_idx < len(self.bag_items)): return False
        unit = next((u for u in self.field_units if u.uid == target_uid), None)
        if unit is None: unit = next((u for u in self.bench_units if u.uid == target_uid), None)
        if unit is None or self.equip_slots_for(unit) <= 0: return False
        item_name = self.bag_items[bag_idx]; basic_set = set(self.bundle.basic_items)
        # 同步 season_rules.yaml 的完整装备约束（零装备/占满槽位、专属角色、限定羁绊、唯一装备、分类限制、星徽去重）
        c_new = _resolve_sim_equip_constraints(item_name, self.bundle)
        if c_new.get("require_empty_equipment_slots", False) and len(unit.equipped_items) > 0:
            return False
        for eq in unit.equipped_items:
            if _resolve_sim_equip_constraints(eq, self.bundle).get("occupies_all_slots", False):
                return False
        if c_new.get("unique_per_unit", False):
            def _strip_priv(n: str) -> str:
                s = str(n or "").strip()
                for sfx in ("·特权", "•特权", "・特权"):
                    if s.endswith(sfx) and len(s) > len(sfx):
                        return s[:-len(sfx)].strip()
                return s
            base_new = _strip_priv(str(c_new.get("_canonical") or item_name))
            for eq in unit.equipped_items:
                eq_c = _resolve_sim_equip_constraints(eq, self.bundle)
                base_eq = _strip_priv(str(eq_c.get("_canonical") or eq))
                if base_new and base_eq == base_new:
                    return False
        allowed_roles = [str(r).strip() for r in (c_new.get("allowed_roles") or ()) if str(r).strip()]
        if allowed_roles:
            unit_norm = _norm_item_key(unit.role_name)
            if not any(_norm_item_key(ar) == unit_norm for ar in allowed_roles):
                return False
        allowed_bonds = [str(b).strip() for b in (c_new.get("allowed_bonds") or ()) if str(b).strip()]
        if allowed_bonds:
            eff_bonds = set(unit.effective_bonds)
            if not any(ab in eff_bonds for ab in allowed_bonds):
                return False
        if item_name.endswith("星徽") and len(item_name) > 2:
            emb_bond = item_name[:-2].strip()
            if item_name in unit.equipped_items or emb_bond in unit.effective_bonds: return False
        can_synth = item_name in basic_set and any( existing in basic_set and tuple(sorted((item_name, existing))) in self.bundle.synthesis_recipes for existing in unit.equipped_items)
        if not can_synth and len(unit.equipped_items) >= self.equip_slots_for(unit): return False
        if not self._consume_action_budget(): return False
        if float(self.realism_cfg.drag_fail_prob) > 0.0 and self.rng.random() < float(self.realism_cfg.drag_fail_prob): self.penalty_stats["drag_failures"] += 1; return False
        misplace_p = float(self.realism_cfg.equip_misplace_prob)
        if misplace_p > 0.0 and len(self.field_units) >= 2 and self.rng.random() < misplace_p:
            alts = sorted((u for u in self.field_units if u.uid != unit.uid and self.equip_slots_for(u) > 0 and len(u.equipped_items) < self.equip_slots_for(u)), key=lambda u: u.uid)
            if alts: unit = self.rng.choice(alts); self.penalty_stats["equip_misplaces"] += 1
        if item_name in basic_set:
            for idx, existing in enumerate(unit.equipped_items):
                if existing in basic_set:
                    adv = self.bundle.synthesis_recipes.get(tuple(sorted((item_name, existing))))
                    if adv:
                        self.bag_items.pop(bag_idx); fail_chance = float(self.effect_flags.get("craft_fail_chance", 0.0) or 0.0)
                        if fail_chance > 0 and not self.craft_fail_used and self.rng.random() < fail_chance: self.craft_fail_used = True; unit.equipped_items[idx] = "垃圾袋"
                        else: unit.equipped_items[idx] = adv
                        return True
        if len(unit.equipped_items) >= self.equip_slots_for(unit): return False
        self.bag_items.pop(bag_idx); unit.equipped_items.append(item_name); bond = self.bundle.emblems.get(item_name)
        if bond and bond not in unit.emblem_bonds: unit.emblem_bonds.append(bond)
        return True

    def _random_basic_item_name(self) -> str: return self.rng.choice(self.bundle.basic_items) if self.bundle.basic_items else "折叠小刀"

    def use_wrench_detach(self, target_uid: int) -> List[str]:
        if self.wrench_count <= 0: return []
        unit = next((u for u in self.field_units if u.uid == target_uid), None)
        if unit is None: unit = next((u for u in self.bench_units if u.uid == target_uid), None)
        if unit is None or not unit.equipped_items: return []
        if not self._consume_action_budget(): return []
        if float(self.realism_cfg.drag_fail_prob) > 0.0 and self.rng.random() < float(self.realism_cfg.drag_fail_prob): self.penalty_stats["drag_failures"] += 1; return []
        self.wrench_count -= 1; detached = list(unit.equipped_items); unit.equipped_items.clear(); unit.emblem_bonds.clear(); self._overflow_items(detached); return detached

    def step_round(self, agent: Any) -> Optional[SimRoundTrace]:
        if self.done: return None
        stage_spec = self.get_current_stage_spec()
        if stage_spec is None: self.done = self.cleared = True; return None
        stage_id = str(stage_spec.get("stage_id", f"1-{self.round_index + 1}")); plane = int(stage_spec.get("plane", 1)); node_type = str(stage_spec.get("node_type", "combat"))
        if plane != self._craft_fail_plane: self._craft_fail_plane = plane; self.craft_fail_used = False
        self.round_actions_used = 0; self._round_action_limit = self._sample_round_action_limit(); self._budget_cutoff_this_round = False; gold_start = self.gold; hp_before = self.hp
        income_breakdown = {"base": 0, "interest": 0, "streak": 0, "bonus": 0}; modal_events: List[str] = []; actions_taken: List[str] = []; extra_enemy_mult = 1.0
        if self._delayed_gold_queue:
            still_pending: List[Tuple[int, int]] = []
            for trig_r, g_amt in self._delayed_gold_queue:
                if self.round_index >= trig_r: self.gold += g_amt; self.total_gold_earned += g_amt; income_breakdown["bonus"] += g_amt
                else: still_pending.append((trig_r, g_amt))
            self._delayed_gold_queue = still_pending
        if self.round_index > 0 and self._last_node_was_combat:
            prev_plane, prev_stage_id, prev_node_type = self._prev_node if self._prev_node is not None else (plane, stage_id, node_type); base_inc = self._compute_base_income(prev_plane, prev_stage_id, prev_node_type)
            interest_inc = self.compute_interest(); streak_inc = self.compute_win_streak_bonus(); bonus_inc = int(self.modifiers.round_gold_bonus); total_inc = base_inc + interest_inc + streak_inc + bonus_inc
            self.gold += total_inc; self.total_gold_earned += total_inc; income_breakdown.update({"base": base_inc, "interest": interest_inc, "streak": streak_inc, "bonus": income_breakdown["bonus"] + bonus_inc})
            self.add_exp(int(self.bundle.economy.get("natural_exp_per_round", 2)))
        if self.shop_locked and self.shop_slots: self.shop_locked = False
        else: self.refresh_shop(free=True)
        orbs_opened = self.open_mineral_orbs(generate_stage_mineral_orbs(self, stage_spec, plane=plane, node_type=node_type)); modal_queue = list(stage_spec.get("triggers_modal") or [])
        if (plane not in self._chimera_triggered_planes and "chimera_garden" not in modal_queue and self.combat_model.compute_active_bonds(self.field_units).get("奇兽花园", 0) >= 3):
            modal_queue.append("chimera_garden"); self._chimera_triggered_planes.add(plane)
        for modal_kind in modal_queue:
            evt, enc_mult = resolve_modal_node(self, agent, str(modal_kind), stage_id=stage_id, plane=plane)
            if evt: modal_events.append(evt)
            extra_enemy_mult *= enc_mult
        actions_taken.extend(agent.act_prep(self, stage_id=stage_id, plane=plane, node_type=node_type)); combat_rep: Optional[CombatReport] = None
        if node_type != "supply":
            self._last_node_was_combat = True
            combat_rep = self.combat_model.resolve_battle(stage_id=stage_id, plane=plane, node_type=node_type, difficulty=self.config.difficulty, field_units=self.field_units, modifiers=self.modifiers, rng=self.rng, extra_enemy_mult=extra_enemy_mult, bag_item_count=len(self.bag_items), round_index=self.round_index)
            if combat_rep.won:
                self.wins += 1; self.win_streak += 1
                if node_type == "boss" and plane in (1, 2): self.add_random_basic_item()
            else:
                scapegoat_idx, scapegoat_role = None, ""
                if not self._scapegoat_used:
                    for h_idx, (h_name, h_role) in enumerate(self.modifiers.selected_halos):
                        if h_name == "替罪羊" and h_role: scapegoat_idx, scapegoat_role = h_idx, h_role; break
                # A scapegoat halo is only usable when its bound role is actually deployed: sacrificing
                # an absent unit must never convert a loss into a free win (zero-cost immunity bug).
                victim = next((u for u in self.field_units if u.role_name == scapegoat_role), None) if scapegoat_idx is not None else None
                if victim is not None:
                    self._scapegoat_used = True
                    self.field_units.remove(victim)
                    self.pool.return_sold_unit(victim.role_name, copies=victim.copies_consumed)
                    self._overflow_items(list(victim.equipped_items))
                    victim.equipped_items.clear(); victim.emblem_bonds.clear()
                    refund = max(1, int(victim.cost)); self.gold += refund; self.total_gold_earned += refund
                    self.modifiers.selected_halos.pop(scapegoat_idx); self.wins += 1; self.win_streak += 1; combat_rep.won = True; combat_rep.hp_loss = 0
                else:
                    self.losses += 1; self.win_streak = 0; next_hp = self.hp - combat_rep.hp_loss
                    if next_hp <= 0 and self.hp > 1 and not self._fatal_guard_used: self._fatal_guard_used = True; self.hp = 1
                    else: self.hp = max(0, next_hp)
            active_bonds = combat_rep.active_bonds
        else: self._last_node_was_combat = False; active_bonds = self.combat_model.compute_active_bonds(self.field_units)
        trace = SimRoundTrace(
            round_index=self.round_index, stage_id=stage_id, plane=plane, node_type=node_type,
            level=self.level, exp=self.exp, gold_start=gold_start, gold_end=self.gold,
            income_breakdown=income_breakdown, hp_before=hp_before, hp_after=self.hp,
            win_streak_after=self.win_streak, combat=combat_rep,
            field_units=[{"role": u.role_name, "cost": u.cost, "star": u.star, "zone": u.zone, "items": list(u.equipped_items)} for u in self.field_units],
            bench_units=[{"role": u.role_name, "cost": u.cost, "star": u.star} for u in self.bench_units],
            bag_items=list(self.bag_items), active_bonds=active_bonds, orbs_opened=orbs_opened,
            modal_events=modal_events, actions_taken=actions_taken)
        if self.config.record_traces: self.traces.append(trace)
        self._prev_node = (plane, stage_id, node_type); self.round_index += 1
        if self.hp <= 0: self.done, self.cleared = True, False
        elif self.round_index >= len(self.bundle.stage_flow): self.done, self.cleared = True, True
        return trace

    def _compute_grade(self) -> str:
        if not self.cleared: return "FAIL"
        return "SSS" if self.hp >= 100 else "SS" if self.hp >= 90 else "S" if self.hp >= 70 else "A" if self.hp >= 40 else "B"

    def run_episode(self, agent: Any) -> SimMatchSummary:
        if hasattr(agent, "on_match_start"): agent.on_match_start(self)
        last_stage = "1-1"
        while not self.done:
            tr = self.step_round(agent)
            if tr is not None: last_stage = tr.stage_id
        final_bonds = self.combat_model.compute_active_bonds(self.field_units); sorted_bonds = sorted(final_bonds.items(), key=lambda kv: kv[1], reverse=True)
        main_bond = getattr(agent, "main_bond", "") or (sorted_bonds[0][0] if sorted_bonds else "")
        return SimMatchSummary(
            seed=self.config.seed, difficulty=self.config.difficulty, cleared=self.cleared,
            final_stage=last_stage, rounds_played=self.round_index, final_hp=self.hp,
            final_level=self.level, rank_grade=self._compute_grade(), wins=self.wins, losses=self.losses,
            main_bond=main_bond, support_bonds=[b for b, c in sorted_bonds if b != main_bond and c >= 2][:3],
            final_board=[{"role_name": u.role_name, "cost": u.cost, "star": u.star, "zone": u.zone,
                          "items": list(u.equipped_items)} for u in self.field_units],
            final_bonds=final_bonds, three_star_units=sorted(self.get_three_star_roles()),
            total_gold_earned=self.total_gold_earned, total_refreshes=self.total_refreshes,
            total_exp_buys=self.total_exp_buys, total_crystal_drops=self.total_crystal_drops,
            selected_env=self.modifiers.selected_env, selected_strategies=list(self.modifiers.selected_strategies),
            selected_halos=list(self.modifiers.selected_halos), selected_adventure=self.modifiers.selected_adventure,
            affixes=list(self.modifiers.active_affixes), realism=self.realism_cfg.name,
            penalty_stats=dict(self.penalty_stats), traces=list(self.traces))

class SimEnvironment(StandaloneCurrencyWarEnv):

    def __init__(self, bundle: Optional[SimDataBundle] = None, config: Optional[SimConfig] = None, *, combat_model: Optional[DualAxisCombatModel] = None) -> None:
        super().__init__(config or SimConfig(), bundle=bundle, combat_model=combat_model)
