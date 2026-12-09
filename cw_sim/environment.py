from __future__ import annotations; from functools import lru_cache; from pathlib import Path; import random; from typing import Any, Dict, List, Optional, Set, Tuple; from cw_sim.card_pool import SharedCardPool; from cw_sim.combat_model import DualAxisCombatModel
from cw_sim.data_loader import (SimDataBundle, aha_cost_tier, equip_slot_capacity, is_aha, is_zero_equip_slot_role, load_sim_data); from cw_sim.effect_parser import parse_adventure_effect
from cw_sim.auto_battle import initial_enemy_difficulty_for_rank
from cw_sim.nodes import generate_stage_mineral_orbs, resolve_modal_node
from cw_sim.schemas import (CharacterSpec, CombatReport, SimActiveModifiers, SimConfig, SimMatchSummary, SimMineralOrb, SimRealismConfig, SimRoundTrace, SimShopSlot, SimUnit, resolve_realism_config)

_MULT_KEYS = ("team_dps_mult", "team_ehp_mult", "team_power_mult", "enemy_hp_mult", "enemy_atk_mult", "boss_enemy_mult", "non_boss_enemy_mult", "hp_loss_mult")
_PCT_KEYS = ("enemy_speed_pct", "countdown_delta_pct", "combat_countdown_delta_pct", "boss_countdown_delta_pct")
_INT_KEYS = (("interest_cap_delta", "interest_cap_delta"), ("round_gold_bonus", "round_gold_bonus"), ("refresh_cost_delta", "refresh_cost_delta"), ("free_refreshes", "free_refreshes_banked"))
_FLAG_KEYS = ("exp_cost_delta", "exp_cost_delta_lv8", "exp_cost_hp", "sold_out_chance", "craft_fail_chance", "refresh_cost_restore_refreshes", "supply_role_gold")


@lru_cache(maxsize=1)
def _load_special_entity_rules() -> Dict[str, Dict[str, bool]]:
    """Load special entity physical lock flags dynamically from SSOT prior JSON."""
    p_json = Path(__file__).resolve().parents[1] / "autochess" / "data" / "ml" / "priors" / "special_entities_and_modals.json"
    if not p_json.is_file():
        return {}
    try:
        import json
        raw = json.loads(p_json.read_text(encoding="utf-8"))
        ents = raw.get("special_entities") or {}
        if isinstance(ents, dict):
            return {
                str(name).strip(): {
                    "unmovable": bool(cfg.get("unmovable", False)),
                    "equipment_locked": bool(cfg.get("equipment_locked", False)),
                    "unsellable": bool(cfg.get("unsellable", False)),
                }
                for name, cfg in ents.items()
                if isinstance(cfg, dict) and str(name).strip()
            }
    except Exception:
        pass
    return {}


_SPECIAL_ENTITY_RULES = _load_special_entity_rules()
_IN_COMBAT_GROWTH_EQUIP_NAMES = ("火力风暴潮", "反重力皮靴", "冷笑话引擎", "杀红眼", "幻造巨铠", "反螺旋舞步", "动能激发剑")
_CROSS_ROUND_GROWTH_EQUIP_NAMES = ("红烧狮子头",)
_CROSS_ROUND_GROWTH_ROLES = ("三月七·巡猎", "波提欧", "那刻夏", "绯英", "海瑟音", "飞霄", "白厄")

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
        self._delayed_gold_queue: List[Tuple[int, int]] = []; self._fatal_guard_used = False; self._final_boss_won = True; self._scapegoat_used = False; self._partner_loss_guard_used = False; self._partner_loss_guard_plane = 0; self._first_craft_refund_used = False; self._bounty_wins = 0; self._last_node_was_combat = False; self._prev_node: Optional[Tuple[int, str, str]] = None
        self.generated_hero_copies = self.converted_hero_copies = 0; self._pool_initial_total = int(self.pool.remaining_total()); self._chimera_triggered_planes: Set[int] = set(); self.boss_preview = None
        self.realism_cfg: SimRealismConfig = resolve_realism_config(self.config.realism, self.config.realism_overrides); self.penalty_stats: Dict[str, int] = _empty_penalty_stats(); self.round_actions_used = 0
        self._round_action_limit = int(self.realism_cfg.action_budget_per_round); self._budget_cutoff_this_round = False; self.field_units: List[SimUnit] = []; self.bench_units: List[SimUnit] = []
        self.bag_items: List[str] = []; self.wrench_count = 0; self.shop_slots: List[SimShopSlot] = []; self.traces: List[SimRoundTrace] = []; self.done = False; self.cleared = False; active_affixes = list(self.config.affixes)
        if not active_affixes and int(self.realism_cfg.auto_affix_count) > 0:
            affix_pool = sorted(self.bundle.affix_effects.keys()); k = min(int(self.realism_cfg.auto_affix_count), len(affix_pool))
            if k > 0: active_affixes = list(self.rng.sample(affix_pool, k=k)); self.penalty_stats["auto_affixes"] = len(active_affixes)
        # 吸星魔王 meta-rule: disables all affixes to its left and boosts Boss HP/ATK/SPD by +30% each
        siphon_idx = next((i for i, af in enumerate(active_affixes) if "吸星魔王" in str(af)), -1)
        siphon_disabled = 0
        if siphon_idx > 0:
            siphon_disabled = siphon_idx
            active_affixes = active_affixes[siphon_idx:]
        adv_name = self.config.adventure
        if not adv_name and int(self.realism_cfg.auto_affix_count) > 0:
            adv_name = self.rng.choice([
                "三月兔·买经验+1", "汪汪丹·单次败北保底", "杨叔·坍缩奇点", "周天鸽·策略提前",
                "菇菇兔·商店故障每4秒刷", "泡泡狼·强力主角光环", "绯绯狐·一位面补给变星徽",
                "绷带猫·首次合装返散件", "珠珠鱼·3个实习生投影仪", "不死狼·常规委托", "姬奇猫·品尝咖啡",
            ])
        self.modifiers = SimActiveModifiers(selected_adventure=adv_name, active_affixes=active_affixes)
        self.modifiers.enemy_difficulty = initial_enemy_difficulty_for_rank(self.config.difficulty)
        if adv_name: self.apply_effect_delta(parse_adventure_effect(adv_name))
        for af in active_affixes:
            eff = self.bundle.affix_effects.get(af)
            if eff: self.apply_effect_delta(eff)
        if siphon_disabled > 0:
            self.modifiers.boss_enemy_mult *= (1.0 + 0.30 * siphon_disabled)
        _raw_soft_ehp = getattr(self.realism_cfg, "enemy_ehp_soft_mult", None); soft_ehp = 1.0 if _raw_soft_ehp is None else float(_raw_soft_ehp); auto_eff = float(self.realism_cfg.auto_battle_efficiency)
        if soft_ehp <= 1.0 and 0.0 < auto_eff < 1.0: soft_ehp = round(1.0 / max(0.45, auto_eff), 4)
        self.modifiers.enemy_ehp_soft_mult = max(1.0, soft_ehp)
        self._seq_phase = "board_prep"
        self._pending_modal_kind: Optional[str] = None
        self._pending_modal_queue: List[str] = []
        self._pending_modal_options: List[Dict[str, Any]] = []
        self._pending_modal_refreshes: int = 0
        self._action_history: List[Dict[str, Any]] = []
        self._hotel_dishes_granted: int = 0
        self._sh_scripts_granted: int = 0
        self._trailblaze_power: int = 0
        self._phantom_rule: str = self.rng.choice(["愿力", "经验", "唱名"])
        self._mod_combat_ticks: Dict[str, int] = {}
        self._cipher_coin_charges: int = 0
        self._pending_encounter_reward: Optional[Tuple[int, int]] = None
        self._pending_encounter_enemy_mult: float = 1.0
        self._refresh_milestones: List[Dict[str, Any]] = []
        self._per_node_dps_bonus: float = 0.0
        self._per_node_ehp_bonus: float = 0.0
        self._per_node_dps_acc: float = 0.0
        self._per_node_ehp_acc: float = 0.0
        self._black_market_ticks: int = 0
        # Deterministically sample 3 plane bosses without disturbing self.rng sequence
        boss_rng = random.Random(int(self.config.seed) ^ 0x5A3C9)
        bc_raw = self.bundle.boss_counters if isinstance(self.bundle.boss_counters, dict) else {}
        bc_map = bc_raw.get("bosses") if isinstance(bc_raw.get("bosses"), dict) else bc_raw
        boss_pool = sorted(str(k) for k, v in bc_map.items() if isinstance(v, dict))
        if len(boss_pool) >= 3:
            self.match_bosses: List[str] = list(boss_rng.sample(boss_pool, k=3))
        else:
            self.match_bosses = list(boss_pool) + [""] * max(0, 3 - len(boss_pool))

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
        if eff.get("grant_special_item"): self.add_item_to_bag(str(eff["grant_special_item"]))
        if eff.get("max_level_cap"):
            cap = int(eff["max_level_cap"])
            cur_cap = int(self.effect_flags.get("max_level_cap", 10) or 10)
            self.effect_flags["max_level_cap"] = min(cur_cap, cap)
        if eff.get("disable_interest"): self.effect_flags["disable_interest"] = 1.0
        if eff.get("per_node_exp_bonus"): self.effect_flags["per_node_exp_bonus"] = self.effect_flags.get("per_node_exp_bonus", 0.0) + float(eff["per_node_exp_bonus"])
        if eff.get("fatal_guard_strategy"): self.effect_flags["fatal_guard_strategy"] = 1.0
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
        if eff.get("per_node_dps_bonus"):
            self._per_node_dps_bonus += float(eff["per_node_dps_bonus"])
        if eff.get("per_node_ehp_bonus"):
            self._per_node_ehp_bonus += float(eff["per_node_ehp_bonus"])
        if eff.get("refresh_milestone_count"):
            self._refresh_milestones.append({
                "target": self.total_refreshes + int(eff["refresh_milestone_count"]),
                "gold": int(eff.get("refresh_milestone_gold", 0) or 0),
                "cost_delta": int(eff.get("refresh_milestone_cost_delta", 0) or 0),
                "item": str(eff.get("refresh_milestone_item") or ""),
            })
        for _ in range(int(eff.get("grant_privilege_upgrade", 0) or 0)):
            upgraded = False
            for u in (self.field_units + self.bench_units):
                for idx_eq, eq in enumerate(u.equipped_items):
                    if eq in self.bundle.advanced_items and not eq.endswith("·特权"):
                        u.equipped_items[idx_eq] = f"{eq}·特权"
                        upgraded = True
                        break
                if upgraded: break
            if not upgraded:
                for idx_b, bi in enumerate(self.bag_items):
                    if bi in self.bundle.advanced_items and not bi.endswith("·特权"):
                        self.bag_items[idx_b] = f"{bi}·特权"
                        upgraded = True
                        break
            if not upgraded and self.bundle.advanced_items:
                self.add_item_to_bag(f"{self.rng.choice(sorted(self.bundle.advanced_items.keys()))}·特权")

    @property
    def max_pop(self) -> int:
        base = int(self.bundle.shop_odds.get("population_by_level", {}).get(str(self.level), self.level))
        has_gem = ("财富宝钻" in self.bag_items) or any("财富宝钻" in u.equipped_items for u in (self.field_units + self.bench_units))
        return max(1, base + int(self.modifiers.extra_pop) + (1 if has_gem else 0))

    @property
    def current_pop(self) -> int:
        names = {u.role_name for u in self.field_units}
        twin_discount = 1 if ("丹恒·饮月" in names and "丹恒·腾荒" in names) else 0
        return max(0, len(self.field_units) - twin_discount)

    @property
    def refresh_cost(self) -> int:
        base = int(self.bundle.economy.get("refresh_cost", 2)); delta = int(self.modifiers.refresh_cost_delta); restore_thr = int(self.effect_flags.get("refresh_cost_restore_refreshes", 0) or 0)
        if delta > 0 and restore_thr > 0 and (self.total_refreshes >= restore_thr or self.level >= 9): delta = 0
        return max(0, base + delta)

    @property
    def max_level(self) -> int:
        base_cap = int(self.bundle.economy.get("max_level", 10))
        flag_cap = int(self.effect_flags.get("max_level_cap", 0) or 0)
        return min(base_cap, flag_cap) if flag_cap > 0 else base_cap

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
        if self.effect_flags.get("disable_interest", 0.0) > 0: return 0
        g = self.gold if gold is None else int(gold); icfg = self.bundle.economy.get("interest", {}); step = max(1, int(icfg.get("step", 10))); per_step = int(icfg.get("bonus_per_step", 1))
        max_bonus = max(0, int(icfg.get("max_bonus", 5)) + int(self.modifiers.interest_cap_delta)); return min(max_bonus, max(0, (g // step) * per_step))

    def compute_win_streak_bonus(self, streak: Optional[int] = None) -> int:
        s = self.win_streak if streak is None else int(streak)
        return 0 if s <= 0 else (1 if s == 1 else (2 if s <= 4 else 3))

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

    def get_sell_refund(self, unit: SimUnit) -> int: tbl = self.bundle.economy.get("sell_refund_table", {}).get(str(unit.cost)) or {}; val = tbl.get(f"{unit.star}star", tbl.get(str(unit.star))); return int(val) if val is not None else max(1, unit.cost * unit.copies_consumed)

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
        cur_spec = self.get_current_stage_spec() or {}
        if "三月兔·买经验+1" in str(self.modifiers.selected_adventure) and int(cur_spec.get("plane", 1) or 1) >= 2:
            gain += 1
        if hp_cost > 0:
            if self.hp <= hp_cost or not self._consume_action_budget(): return False
            self.hp -= hp_cost
        else:
            if self.gold < cost or not self._consume_action_budget(): return False
            self.gold -= cost
        self.total_exp_buys += 1; self.add_exp(gain); return True

    def _make_unit(self, spec: CharacterSpec, zone: str = "bench", slot_idx: int = 0) -> SimUnit:
        sp_rule = _SPECIAL_ENTITY_RULES.get(spec.name) or {}
        u = SimUnit(
            uid=self._next_uid, role_name=spec.name, cost=spec.cost, star=1, bonds=spec.bonds,
            role_types=spec.role_types, preferred_row=spec.preferred_row, zone=zone, slot_idx=slot_idx,
            traits=tuple(getattr(spec, "traits", ()) or ()),
            unmovable=bool(sp_rule.get("unmovable", False)),
            equipment_locked=bool(sp_rule.get("equipment_locked", False)),
            unsellable=bool(sp_rule.get("unsellable", False)),
            is_special_entity=bool(sp_rule),
        )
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
        spec = self.bundle.characters.get(role_name)
        allow_4star = (spec is not None and spec.cost <= 2) or (role_name == "白厄")
        for target_star in ((1, 2, 3) if allow_4star else (1, 2)):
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
        if not free and self._refresh_milestones:
            remaining_ms = []
            for ms in self._refresh_milestones:
                if self.total_refreshes >= int(ms.get("target", 9999)):
                    mg = int(ms.get("gold", 0) or 0)
                    if mg > 0: self.gold += mg; self.total_gold_earned += mg
                    cd = int(ms.get("cost_delta", 0) or 0)
                    if cd != 0: self.modifiers.refresh_cost_delta += cd
                    if ms.get("item"): self.add_random_basic_item()
                else:
                    remaining_ms.append(ms)
            self._refresh_milestones = remaining_ms
        self.shop_locked = False; self.shop_slots = self.pool.roll_shop(self.level, self.rng, current_shop=self.shop_slots, three_star_roles=self.get_three_star_roles(), slot_count=self.config.shop_slots)
        # 幻乐之主 (星神★阿哈) 商店升阶：将 1 个（7费档位为 2 个）商店格升级为高 1 费档位（严格维持卡池守恒）
        aha_units = [u for u in self.field_units if self.is_aha(u.role_name) or "幻乐之主" in u.effective_bonds]
        if aha_units and self.shop_slots:
            up_slots = 2 if any(max(self.aha_cost_tier(u) or (5,)) >= 7 for u in aha_units) else 1
            three_stars = self.get_three_star_roles()
            upgraded_cnt = 0
            for slot in self.shop_slots:
                if upgraded_cnt >= up_slots: break
                target_cost = min(5, int(slot.cost) + 1)
                if target_cost <= int(slot.cost): continue
                cands = [
                    sp for sp in self.bundle.characters.values()
                    if int(sp.cost) == target_cost and sp.name not in three_stars and self.pool.copies_left(sp.name) > 0
                ]
                if not cands: continue
                new_sp = self.rng.choice(sorted(cands, key=lambda s: s.name))
                if self.pool.consume_copy(new_sp.name, 1) > 0:
                    self.pool.return_sold_unit(slot.role_name, 1)
                    slot.role_name = new_sp.name
                    slot.cost = int(new_sp.cost)
                    upgraded_cnt += 1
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
            if unit is None or getattr(unit, "unsellable", False): return 0
        if not self._consume_action_budget(): return 0
        if from_bench: self.bench_units.remove(unit)
        else: self.field_units.remove(unit)
        refund = self.get_sell_refund(unit); self.gold += refund; self.total_gold_earned += refund; self.pool.return_sold_unit(unit.role_name, copies=unit.copies_consumed); self._overflow_items(list(unit.equipped_items))
        unit.equipped_items.clear(); unit.emblem_bonds.clear(); return refund

    def _default_deploy_row(self, unit: SimUnit, *, exclude_uid: Optional[int] = None) -> str:
        if unit.preferred_row == "back": return "back"
        if unit.preferred_row == "front": return "front"
        if unit.preferred_row == "both" and ("输出" in unit.role_types):
            for other in self.field_units:
                if exclude_uid is not None and other.uid == exclude_uid: continue
                if ("主c" in other.role_types or "输出" in other.role_types) and (other.preferred_row == "front" or other.star > unit.star or (other.star == unit.star and ("输出" in other.role_types))):
                    return "back"
        return "front"

    def deploy_unit(self, uid: int, row: Optional[str] = None) -> bool:
        if self.current_pop >= self.max_pop: return False
        unit = next((u for u in self.bench_units if u.uid == uid), None)
        if unit is None: return False
        if self._has_duplicate_on_field(unit.role_name): return False
        if not self._consume_action_budget(): return False
        if float(self.realism_cfg.drag_fail_prob) > 0.0 and self.rng.random() < float(self.realism_cfg.drag_fail_prob): self.penalty_stats["drag_failures"] += 1; return False
        target_row = row if row in ("front", "back") else self._default_deploy_row(unit)
        front_cnt = sum(1 for u in self.field_units if u.zone == "front")
        back_cnt = sum(1 for u in self.field_units if u.zone == "back")
        if target_row == "front" and front_cnt >= 4:
            if back_cnt < 6: target_row = "back"
            else: return False
        elif target_row == "back" and back_cnt >= 6:
            if front_cnt < 4: target_row = "front"
            else: return False
        self.bench_units.remove(unit); unit.zone = target_row; unit.slot_idx = len(self.field_units); self.field_units.append(unit)
        return True

    def replace_field_unit(self, bench_uid: int, field_uid: int) -> bool:
        b = next((u for u in self.bench_units if u.uid == bench_uid), None); f = next((u for u in self.field_units if u.uid == field_uid), None)
        if b is None or f is None or getattr(b, "unmovable", False) or getattr(f, "unmovable", False): return False
        if self._has_duplicate_on_field(b.role_name, exclude_uid=f.uid): return False
        if not self._consume_action_budget(): return False
        if float(self.realism_cfg.drag_fail_prob) > 0.0 and self.rng.random() < float(self.realism_cfg.drag_fail_prob): self.penalty_stats["drag_failures"] += 1; return False
        b_slot, f_slot = b.slot_idx, f.slot_idx; self.bench_units.remove(b); self.field_units.remove(f); b.zone = self._default_deploy_row(b); b.slot_idx = f_slot; f.zone = "bench"; f.slot_idx = b_slot
        self.field_units.append(b); self.bench_units.append(f); return True

    def equip_bag_item(self, bag_idx: int, target_uid: int) -> bool:
        if not (0 <= bag_idx < len(self.bag_items)): return False
        unit = next((u for u in self.field_units if u.uid == target_uid), None)
        if unit is None: unit = next((u for u in self.bench_units if u.uid == target_uid), None)
        if unit is None or getattr(unit, "equipment_locked", False) or self.equip_slots_for(unit) <= 0: return False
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
                        else:
                            unit.equipped_items[idx] = adv
                            if "绷带猫·首次合装返散件" in str(self.modifiers.selected_adventure) and not self._first_craft_refund_used:
                                self._first_craft_refund_used = True
                                self.add_random_basic_item()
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
        if unit is None or getattr(unit, "equipment_locked", False) or not unit.equipped_items: return []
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
        if self.round_index > 0:
            self._apply_per_node_scaling()
        if self.round_index > 0 and self._last_node_was_combat:
            prev_plane, prev_stage_id, prev_node_type = self._prev_node if self._prev_node is not None else (plane, stage_id, node_type); base_inc = self._compute_base_income(prev_plane, prev_stage_id, prev_node_type)
            interest_inc = self.compute_interest(); streak_inc = self.compute_win_streak_bonus(); bonus_inc = int(self.modifiers.round_gold_bonus); total_inc = base_inc + interest_inc + streak_inc + bonus_inc
            self.gold += total_inc; self.total_gold_earned += total_inc; income_breakdown.update({"base": base_inc, "interest": interest_inc, "streak": streak_inc, "bonus": income_breakdown["bonus"] + bonus_inc})
            self.add_exp(int(self.bundle.economy.get("natural_exp_per_round", 2)) + int(self.effect_flags.get("per_node_exp_bonus", 0.0) or 0))
        if self.shop_locked and self.shop_slots: self.shop_locked = False
        else: self.refresh_shop(free=True)
        orbs_opened = self.open_mineral_orbs(generate_stage_mineral_orbs(self, stage_spec, plane=plane, node_type=node_type)); modal_queue = list(stage_spec.get("triggers_modal") or [])
        if (plane not in self._chimera_triggered_planes and "chimera_garden" not in modal_queue and self.combat_model.compute_active_bonds(self.field_units).get("奇兽花园", 0) >= 3):
            modal_queue.append("chimera_garden"); self._chimera_triggered_planes.add(plane)
        for modal_kind in modal_queue:
            evt, enc_mult = resolve_modal_node(self, agent, str(modal_kind), stage_id=stage_id, plane=plane)
            if evt: modal_events.append(evt)
            extra_enemy_mult *= enc_mult
        actions_taken.extend(agent.act_prep(self, stage_id=stage_id, plane=plane, node_type=node_type) if hasattr(agent, 'act_prep') else (agent.act_prep_phase(self) or [])); combat_rep: Optional[CombatReport] = None
        if node_type != "supply":
            self._last_node_was_combat = True
            combat_rep = self.combat_model.resolve_battle(stage_id=stage_id, plane=plane, node_type=node_type, difficulty=self.config.difficulty, field_units=self.field_units, modifiers=self.modifiers, rng=self.rng, extra_enemy_mult=extra_enemy_mult, bag_item_count=len(self.bag_items), round_index=self.round_index, account_profile=getattr(self.config, "account_profile", None))
            self._advance_growth_stacks(won=combat_rep.won, node_type=node_type)
            if stage_id == '3-7': self._final_boss_won = bool(combat_rep.won)
            if combat_rep.won:
                self.wins += 1; self.heal_hp(2)
                if node_type != "reward": self.win_streak += 1
                self._settle_pending_encounter_reward(won=True)
                if node_type == "boss" and plane in (1, 2): self.add_random_basic_item()
                if "不死狼" in str(self.modifiers.selected_adventure) and self._bounty_wins < 3:
                    self._bounty_wins += 1; self.gold += 3; self.total_gold_earned += 3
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
                    self._settle_pending_encounter_reward(won=True)
                elif ("汪汪丹·单次败北保底" in str(self.modifiers.selected_adventure) and not self._partner_loss_guard_used) or ("汪汪丹·每位面败北保底" in str(self.modifiers.selected_adventure) and self._partner_loss_guard_plane != plane):
                    self._partner_loss_guard_used = True; self._partner_loss_guard_plane = plane
                    self.wins += 1; self.win_streak += 1; combat_rep.won = True; combat_rep.hp_loss = 0
                    if stage_id == "3-7": self._final_boss_won = True
                    self._settle_pending_encounter_reward(won=True)
                else:
                    self._settle_pending_encounter_reward(won=False)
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
        elif self.round_index >= len(self.bundle.stage_flow): self.done, self.cleared = True, bool(self._final_boss_won)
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


    def _advance_growth_stacks(self, *, won: bool, node_type: str = "combat") -> None:
        active_bonds = self.combat_model.compute_active_bonds(self.field_units)
        hotel_cnt = int(active_bonds.get("黄金大饭店", 0) or 0)
        hotel4 = hotel_cnt >= 4
        front_units = [fu for fu in self.field_units if fu.zone == "front"]
        best_front_star = max((int(fu.star) for fu in front_units), default=1)
        for u in self.field_units:
            for item_name in list(u.equipped_items):
                base = item_name[:-3] if item_name.endswith("·特权") else item_name
                if base in _CROSS_ROUND_GROWTH_EQUIP_NAMES:
                    inc = (2.0 if won else 1.5) * (2.0 if hotel4 else 1.0)
                    u.item_stacks[item_name] = round(float(u.item_stacks.get(item_name, 0.0) or 0.0) + inc, 2)
                elif base == "明星苏乐达" and int(u.cost) <= 2 and self.rng.random() < 0.5:
                    spec_u = self.bundle.characters.get(u.role_name)
                    if spec_u is not None: self._acquire_hero_copy(spec_u)
                elif base == "迷境烤红薯":
                    self.add_exp(4 if hotel4 else 2); self.heal_hp(4 if hotel4 else 2)
                elif base in ("数据拷贝仪LV.1", "数据拷贝仪LV.2", "数据拷贝仪LV.3"):
                    period = 1 if base.endswith("LV.3") else 3
                    tk = f"{base}:{u.uid}"; self._mod_combat_ticks[tk] = self._mod_combat_ticks.get(tk, 0) + 1
                    if self._mod_combat_ticks[tk] % period == 0:
                        tgt = self.rng.choice(self.field_units) if base.endswith("LV.3") else u
                        spec_t = self.bundle.characters.get(tgt.role_name)
                        if spec_t is not None: self._acquire_hero_copy(spec_t)
                elif base in ("幻月游戏卡带", "幻月游戏卡带+"):
                    tk = f"{base}:{u.uid}"; self._mod_combat_ticks[tk] = self._mod_combat_ticks.get(tk, 0) + 1
                    if self._mod_combat_ticks[tk] % 2 == 0:
                        cands = [sp for sp in self.bundle.characters.values() if "幻月游戏" in sp.bonds]
                        if cands: self._acquire_hero_copy(self.rng.choice(sorted(cands, key=lambda s: s.name)))
                elif base == "财富宝钻":
                    tk = f"{base}:{u.uid}"; self._mod_combat_ticks[tk] = self._mod_combat_ticks.get(tk, 0) + 1
                    if self._mod_combat_ticks[tk] % 3 == 0:
                        self.gold += 1; self.total_gold_earned += 1
                elif base == "翻飞之币":
                    self._cipher_coin_charges += (6 if won else 3)
            if u.role_name in _CROSS_ROUND_GROWTH_ROLES:
                rkey = f"__role_growth__:{u.role_name}"
                if u.role_name == "三月七·巡猎" and front_units:
                    inc = 1.0 + 0.5 * best_front_star
                else:
                    inc = 1.5 if won else 1.0
                if u.role_name == "飞霄":
                    u.item_stacks[rkey] = min(20.0, round(float(u.item_stacks.get(rkey, 0.0) or 0.0) + inc, 2))
                else:
                    u.item_stacks[rkey] = round(float(u.item_stacks.get(rkey, 0.0) or 0.0) + inc, 2)
        if node_type == "boss" and self._cipher_coin_charges >= 15:
            payout = self._cipher_coin_charges // 15
            self._cipher_coin_charges %= 15
            self.gold += payout; self.total_gold_earned += payout
        # 黄金大饭店 2/3 档发放招牌菜改件
        want_dishes = 2 if hotel_cnt >= 3 else (1 if hotel_cnt >= 2 else 0)
        dish_pool = ("红烧狮子头", "迷境烤红薯", "明星苏乐达")
        while self._hotel_dishes_granted < want_dishes:
            dish = dish_pool[self._hotel_dishes_granted % len(dish_pool)]
            self.add_item_to_bag(dish); self._hotel_dishes_granted += 1
        # 星核猎手 2/3/4/5 档发放剧本装备（5档特权化）
        sh_cnt = int(active_bonds.get("星核猎手", 0) or 0)
        want_sh = 3 if sh_cnt >= 4 else (2 if sh_cnt >= 3 else (1 if sh_cnt >= 2 else 0))
        while self._sh_scripts_granted < want_sh and self.bundle.advanced_items:
            it = self.rng.choice(sorted(self.bundle.advanced_items.keys()))
            if sh_cnt >= 5 and not it.endswith("·特权"): it = f"{it}·特权"
            self.add_item_to_bag(it); self._sh_scripts_granted += 1
        # 幻月游戏 规则产出（经验/愿力）
        ph_cnt = int(active_bonds.get("幻月游戏", 0) or 0)
        if ph_cnt >= 3:
            if self._phantom_rule == "经验":
                self.add_exp(4 if ph_cnt >= 7 else (2 if ph_cnt >= 5 else 1))
            elif self._phantom_rule == "愿力" and won:
                g_wish = 3 if ph_cnt >= 7 else (2 if ph_cnt >= 5 else 1)
                self.gold += g_wish; self.total_gold_earned += g_wish
        # 开拓银轨 战后积攒开拓力 -> 满 60 点折算开拓补给
        tb_cnt = int(active_bonds.get("开拓银轨", 0) or 0)
        if tb_cnt >= 2:
            self._trailblaze_power += (20 if tb_cnt < 4 else (45 if tb_cnt < 6 else 75))
            if self._trailblaze_power >= 60:
                self._trailblaze_power -= 60
                self.gold += 3; self.total_gold_earned += 3
        # 黑市主理人 (翡翠)：上阵时每战斗节点提供轮换黑市补给（随星级升档）
        bm_units = [u for u in self.field_units if u.role_name == "翡翠" or "黑市主理人" in u.effective_bonds]
        if bm_units:
            bm_star = max(int(u.star) for u in bm_units)
            self._black_market_ticks += 1
            if bm_star >= 3:
                self.gold += 5; self.total_gold_earned += 5
                if self.bundle.advanced_items:
                    self.add_item_to_bag(self.rng.choice(sorted(self.bundle.advanced_items.keys())))
            elif bm_star == 2:
                if self._black_market_ticks % 2 == 1:
                    self.gold += 4; self.total_gold_earned += 4
                elif self.bundle.advanced_items:
                    self.add_item_to_bag(self.rng.choice(sorted(self.bundle.advanced_items.keys())))
            else:
                if self._black_market_ticks % 2 == 1:
                    self.gold += 2; self.total_gold_earned += 2
                else:
                    self.add_random_basic_item()
        # 欢愉 >= 5 档胜利时触发阿哈时刻额外晶矿掉落
        elation_cnt = int(active_bonds.get("欢愉", 0) or 0)
        if elation_cnt >= 5 and won:
            p_drop = 0.70 if elation_cnt >= 7 else 0.40
            if self.rng.random() < p_drop:
                if self.rng.random() < 0.5:
                    self.gold += 2; self.total_gold_earned += 2
                else:
                    self.add_random_basic_item()

    def _apply_per_node_scaling(self) -> None:
        if self._per_node_dps_bonus > 0.0 and self._per_node_dps_acc < 0.25:
            inc = min(self._per_node_dps_bonus, 0.25 - self._per_node_dps_acc)
            self._per_node_dps_acc += inc
            self.modifiers.team_dps_mult = round(float(self.modifiers.team_dps_mult) * (1.0 + inc), 4)
        if self._per_node_ehp_bonus > 0.0 and self._per_node_ehp_acc < 0.20:
            inc = min(self._per_node_ehp_bonus, 0.20 - self._per_node_ehp_acc)
            self._per_node_ehp_acc += inc
            self.modifiers.team_ehp_mult = round(float(self.modifiers.team_ehp_mult) * (1.0 + inc), 4)

    def _settle_pending_encounter_reward(self, *, won: bool) -> None:
        if self._pending_encounter_reward is not None:
            e_gold, e_items = self._pending_encounter_reward
            self._pending_encounter_reward = None
            if won:
                if e_gold > 0:
                    self.gold += e_gold; self.total_gold_earned += e_gold
                for _ in range(max(0, int(e_items))):
                    self.add_random_basic_item()
        self._pending_encounter_enemy_mult = 1.0

    def retract_unit(self, field_uid: int) -> bool:
        unit = next((u for u in self.field_units if u.uid == field_uid), None)
        if unit is None or getattr(unit, "unmovable", False):
            return False
        slot = self._free_bench_slot()
        if slot is None:
            return False
        if not self._consume_action_budget():
            return False
        self.field_units.remove(unit)
        unit.zone = "bench"
        unit.slot_idx = slot
        self.bench_units.append(unit)
        return True

    def swap_unit_zone(self, field_uid: int) -> bool:
        unit = next((u for u in self.field_units if u.uid == field_uid), None)
        if unit is None or getattr(unit, "unmovable", False):
            return False
        if not self._consume_action_budget():
            return False
        new_row = "back" if unit.zone == "front" else "front"
        if new_row == "front" and sum(1 for u in self.field_units if u.zone == "front") >= 4:
            return False
        if new_row == "back" and sum(1 for u in self.field_units if u.zone == "back") >= 6:
            return False
        unit.zone = new_row
        return True

    def get_affordance(self) -> str:
        if self.done:
            return "confirm_advance"
        if self._seq_phase == "card_modal_pick" and self._pending_modal_options:
            return "card_modal_pick"
        if self._seq_phase in ("board_prep", "confirm_advance", "combat_wait"):
            return self._seq_phase
        return "board_prep"

    def get_affordance_mask(self) -> Dict[str, Any]:
        aff = self.get_affordance()
        is_prep = (aff == "board_prep") and (not self.done)
        is_prep_act = is_prep and (self._round_action_limit <= 0 or self.round_actions_used < self._round_action_limit)
        is_modal = (aff == "card_modal_pick") and (not self.done)
        bench_cap = int(self.bundle.economy.get("bench_slots", 9))
        free_bench = len(self.bench_units) < bench_cap
        buy_slot = []
        for idx in range(5):
            ok = False
            if is_prep_act and idx < len(self.shop_slots):
                sl = self.shop_slots[idx]
                if (not getattr(sl, 'purchased', False)) and self.gold >= sl.cost and (free_bench or self.can_immediate_merge(sl.role_name)):
                    ok = True
            buy_slot.append(ok)
        sell_bench = [bool(is_prep_act and (not getattr(u, "unsellable", False))) for u in self.bench_units]
        sell_field = [bool(is_prep_act and (not getattr(u, "unsellable", False))) for u in self.field_units]
        deploy = [
            bool(is_prep_act and self.current_pop < self.max_pop and (not self._has_duplicate_on_field(u.role_name)))
            for u in self.bench_units
        ]
        retract = [bool(is_prep_act and free_bench and (not getattr(u, "unmovable", False))) for u in self.field_units]
        swap_zone = [bool(is_prep_act and (not getattr(u, "unmovable", False))) for u in self.field_units]
        all_units = list(self.field_units) + list(self.bench_units)
        equip_pairs = []
        for bi, _item in enumerate(self.bag_items):
            row_mask = []
            for u in all_units:
                can_fuse_full = (
                    _item in self.bundle.basic_items
                    and any(
                        (eq_it in self.bundle.basic_items)
                        and (tuple(sorted((_item, eq_it))) in self.bundle.synthesis_recipes)
                        for eq_it in u.equipped_items
                    )
                )
                ok_u = (
                    is_prep_act
                    and (not getattr(u, "equipment_locked", False))
                    and self.equip_slots_for(u) > 0
                    and (len(u.equipped_items) < self.equip_slots_for(u) or can_fuse_full)
                )
                row_mask.append(bool(ok_u))
            equip_pairs.append(row_mask)
        wrench_detach = [
            bool(is_prep_act and self.wrench_count > 0 and (not getattr(u, "equipment_locked", False)) and bool(u.equipped_items))
            for u in all_units
        ]
        lv8_tax = int(self.effect_flags.get("exp_cost_delta_lv8", 0) or 0) if self.level >= 8 else 0
        exp_cost = max(0, int(self.bundle.economy.get("buy_exp_cost", 4) or 4) + int(self.effect_flags.get("exp_cost_delta", 0) or 0) + lv8_tax)
        hp_exp_cost = int(self.effect_flags.get("exp_cost_hp", 0) or 0)
        if hp_exp_cost > 0:
            buy_exp = bool(is_prep_act and self.level < self.max_level and self.hp > hp_exp_cost)
        else:
            buy_exp = bool(is_prep_act and self.level < self.max_level and self.gold >= exp_cost)
        refresh_shop = bool(is_prep_act and (int(self.modifiers.free_refreshes_banked) > 0 or self.gold >= self.refresh_cost))
        modal_pick = [bool(is_modal) for _ in self._pending_modal_options]
        modal_refresh = bool(is_modal and self._pending_modal_refreshes > 0)
        return {
            "affordance": aff,
            "buy_slot": buy_slot,
            "sell_bench": sell_bench,
            "sell_field": sell_field,
            "deploy": deploy,
            "retract": retract,
            "swap_zone": swap_zone,
            "equip": equip_pairs,
            "wrench_detach": wrench_detach,
            "buy_exp": buy_exp,
            "refresh_shop": refresh_shop,
            "toggle_shop_lock": bool(is_prep_act),
            "modal_pick": modal_pick,
            "modal_refresh": modal_refresh,
            "end_prep": bool(is_prep),
            "confirm_advance": bool(aff == "confirm_advance" and not self.done),
        }

    def export_perception_parity_features(self) -> List[float]:
        """Export 148-dim normalized feature vector aligned with SCENE_FEATURE_DIM=148."""
        vec = [0.0] * 148
        # Structural summary slice (normalized within [0, 1])
        vec[126] = min(1.0, len(self.field_units) / 10.0)
        vec[127] = min(1.0, len(self.bench_units) / 9.0)
        vec[128] = min(1.0, len(self.shop_slots) / 5.0)
        vec[129] = min(1.0, len(self.bag_items) / 10.0)
        vec[130] = min(1.0, max(0.0, self.hp / float(max(1, self.max_hp))))
        vec[131] = min(1.0, max(0.0, self.gold / 100.0))
        vec[132] = min(1.0, max(0.0, self.level / 10.0))
        vec[133] = min(1.0, max(0.0, self.round_index / 23.0))
        aff = self.get_affordance()
        vec[134] = 1.0 if aff == "board_prep" else 0.0
        vec[135] = 1.0 if aff == "card_modal_pick" else 0.0
        vec[136] = 1.0 if aff == "confirm_advance" else 0.0
        return vec

    def export_objective_rule_features(self) -> List[float]:
        """Export 16-dim normalized objective rule modifier features aligned with ActiveMatchRules.to_objective_feature_vector()."""
        ic_delta = int(self.modifiers.interest_cap_delta or 0)
        rc_delta = int(self.modifiers.refresh_cost_delta or 0)
        ap = self.config.account_profile if isinstance(self.config.account_profile, dict) else {}
        banned = ap.get("banned_roles") or ap.get("forbidden_roles") or ()
        eq_locked_cnt = sum(1 for u in self.field_units if getattr(u, "equipment_locked", False))
        unmov_cnt = sum(1 for u in self.field_units if getattr(u, "unmovable", False))
        return [
            1.0 if ic_delta != 0 else 0.0,
            float(max(0, 5 + ic_delta)) / 10.0,
            1.0 if rc_delta != 0 else 0.0,
            float(max(0, self.refresh_cost)) / 4.0,
            0.0,
            0.0,
            min(1.0, len(banned) / 10.0),
            1.0 if self.max_level != 10 else 0.0,
            float(self.max_level) / 10.0,
            min(1.0, max(0.0, float(self.modifiers.free_refreshes_banked)) / 6.0),
            min(1.0, max(0.0, float(self.modifiers.round_gold_bonus)) / 5.0),
            float(max(-1, min(3, int(self.modifiers.extra_pop)))) / 3.0,
            min(1.0, eq_locked_cnt / 5.0),
            min(1.0, unmov_cnt / 5.0),
            min(1.0, len(self.modifiers.active_affixes) / 4.0),
            min(1.0, len(self.effect_flags) / 10.0),
        ]

    def get_observation(self) -> Dict[str, Any]:
        stage_spec = self.get_current_stage_spec() or {}
        return {
            "round_index": self.round_index,
            "stage_id": str(stage_spec.get("stage_id") or f"1-{self.round_index + 1}"),
            "plane": int(stage_spec.get("plane", 1) or 1),
            "node_type": str(stage_spec.get("node_type", "combat") or "combat"),
            "gold": self.gold,
            "hp": self.hp,
            "level": self.level,
            "exp": self.exp,
            "max_pop": self.max_pop,
            "current_pop": self.current_pop,
            "win_streak": self.win_streak,
            "difficulty": str(self.config.difficulty or "standard"),
            "enemy_difficulty": int(self.modifiers.enemy_difficulty),
            "encounter_boss_diff_delta": int(self.modifiers.encounter_boss_diff_delta),
            "no_strategy_diff_penalty": bool(self.modifiers.no_strategy_diff_penalty),
            "selected_halos": [list(h) for h in (self.modifiers.selected_halos or ())],
            "account_profile": dict(self.config.account_profile or {}) if isinstance(self.config.account_profile, dict) else {},
            "affixes": list(self.modifiers.active_affixes),
            "match_bosses": list(getattr(self, "match_bosses", ()) or ()),
            "wrench_count": int(self.wrench_count),
            "free_refreshes": int(self.modifiers.free_refreshes_banked),
            "reroll_cost": int(self.refresh_cost),
            "interest_cap": int(max(0, 5 + int(self.modifiers.interest_cap_delta or 0))),
            "affordance": self.get_affordance(),
            "affordance_mask": self.get_affordance_mask(),
            "field_units": [
                {"uid": u.uid, "role_name": u.role_name, "cost": u.cost, "star": u.star, "zone": u.zone,
                 "items": list(u.equipped_items), "item_stacks": dict(u.item_stacks),
                 "unmovable": u.unmovable, "equipment_locked": u.equipment_locked, "unsellable": u.unsellable}
                for u in self.field_units
            ],
            "bench_units": [
                {"uid": u.uid, "role_name": u.role_name, "cost": u.cost, "star": u.star, "items": list(u.equipped_items)}
                for u in self.bench_units
            ],
            "shop_slots": [
                {"slot_idx": s.slot_idx, "role_name": s.role_name, "cost": s.cost, "purchased": getattr(s, "purchased", False)}
                for s in self.shop_slots
            ],
            "bag_items": list(self.bag_items),
            "modal_kind": self._pending_modal_kind,
            "modal_options": list(self._pending_modal_options),
            "action_history": list(self._action_history[-12:]),
            "parity_features_148": self.export_perception_parity_features(),
            "objective_rule_features": self.export_objective_rule_features(),
        }

    def _build_step_modal_options(self, modal_kind: str) -> List[Dict[str, Any]]:
        from cw_sim.effect_parser import parse_modal_effect
        pool = []
        if modal_kind == "env_select":
            pool = list(self.bundle.env_cards or ())
        elif modal_kind == "strategy_select":
            pool = list(self.bundle.strategy_cards or ())
        elif modal_kind == "protagonist_halo":
            pool = list(self.bundle.halo_cards or ())
        if pool:
            picks = self.rng.sample(pool, k=min(3, len(pool)))
            return [
                {"index": i, "kind": modal_kind, "label": str(c.get("name") or c.get("title") or f"{modal_kind}_{i}"),
                 "rarity": str(c.get("rarity") or c.get("tier") or ""),
                 "description": str(c.get("description") or c.get("effect") or ""),
                 "effect": parse_modal_effect(str(c.get("name") or c.get("title") or ""), str(c.get("description") or c.get("effect") or ""), kind=modal_kind.replace("_select", "").replace("protagonist_", ""))}
                for i, c in enumerate(picks)
            ]
        if modal_kind == "supply":
            s_opts: List[Dict[str, Any]] = []
            for si in range(5):
                hero, _ = self.pool.draw_crystal_hero_tracked(self.level, self.rng, three_star_roles=self.get_three_star_roles())
                item = self.rng.choice(self.bundle.basic_items) if self.bundle.basic_items else "折叠小刀"
                if si == 4 and self.bundle.emblems and self.rng.random() < 0.30:
                    item = self.rng.choice(sorted(self.bundle.emblems.keys()))
                hname = hero.name if hero else ""
                s_opts.append({"index": si, "kind": "supply", "label": f"{hname or '随机英雄'}+{item}", "supply_hero": hname, "supply_item": item, "effect": {}})
            return s_opts
        if modal_kind == "armament_box":
            adv_pool = sorted(self.bundle.advanced_items.keys()) if isinstance(self.bundle.advanced_items, dict) else []
            picks = self.rng.sample(adv_pool, k=min(3, len(adv_pool))) if adv_pool else ["火力风暴潮", "高周波电锯", "绝对热量"]
            return [
                {"index": i, "kind": "armament_box", "label": nm, "effect": {"advanced_item_drops": 1}}
                for i, nm in enumerate(picks)
            ]
        if modal_kind == "encounter":
            return [
                {"index": 0, "kind": "encounter", "label": "普通遭遇", "encounter_gold": 0, "encounter_items": 1, "enemy_mult": 1.0, "effect": {"basic_item_drops": 1}},
                {"index": 1, "kind": "encounter", "label": "高危遭遇", "encounter_gold": 2, "encounter_items": 2, "enemy_mult": 1.45, "effect": {"instant_gold": 2, "advanced_item_drops": 1}},
            ]
        return [{"index": i, "kind": modal_kind, "label": f"{modal_kind}_{i}", "effect": {"instant_gold": 2}} for i in range(3)]

    def start_episode(self, seed: Optional[int] = None) -> Dict[str, Any]:
        self.reset(seed=seed)
        self.refresh_shop(free=True)
        node = self.bundle.stage_flow[self.round_index] if 0 <= self.round_index < len(self.bundle.stage_flow) else None
        if node is not None:
            modals = [str(m) for m in (node.get("triggers_modal") or ()) if str(m) != "boss_preview"]
            if modals:
                first_m = modals.pop(0)
                self._pending_modal_queue = modals
                self._pending_modal_kind = first_m
                self._pending_modal_options = self._build_step_modal_options(first_m)
                self._pending_modal_refreshes = 1
                self._seq_phase = "card_modal_pick"
                return self.get_observation()
        self._seq_phase = "board_prep"
        return self.get_observation()

    def _update_enemy_difficulty_from_option(self, label: str, opt: Dict[str, Any]) -> None:
        """Apply dynamic in-run enemy_difficulty (敌人难度) changes from strategy quality & effects."""
        if "远见" in label:
            self.modifiers.no_strategy_diff_penalty = True
        rarity = str(opt.get("rarity") or opt.get("tier") or "").strip().lower()
        if not self.modifiers.no_strategy_diff_penalty:
            if rarity in ("prismatic", "棱彩"):
                self.modifiers.enemy_difficulty += 6
            elif rarity in ("gold", "黄金"):
                self.modifiers.enemy_difficulty += 3
        if "难度修改器" in label:
            self.modifiers.encounter_boss_diff_delta -= 4
        elif "简单模式" in label:
            self.modifiers.enemy_difficulty = max(0, self.modifiers.enemy_difficulty - 3)
        desc = str(opt.get("description") or opt.get("desc") or "")
        import re as _re
        for m in _re.finditer(r"敌人难度(?:降低|减少|-)\s*(\d+)", desc):
            if "遭遇" not in desc and "首领" not in desc:
                self.modifiers.enemy_difficulty = max(0, self.modifiers.enemy_difficulty - int(m.group(1)))
        for m in _re.finditer(r"敌人难度(?:提高|提升|增加|\+)\s*(\d+)", desc):
            self.modifiers.enemy_difficulty += int(m.group(1))

    def step(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        if self.done:
            return self.get_observation(), 0.0, True, {"valid": False, "reason": "episode_done"}
        act_type = str(action.get("type") or "").strip().lower()
        mask = self.get_affordance_mask()
        aff = mask["affordance"]
        valid = False
        reward = 0.0
        info: Dict[str, Any] = {"action_type": act_type, "affordance": aff}

        if aff == "card_modal_pick":
            if act_type == "modal_pick":
                idx = int(action.get("index", 0))
                if 0 <= idx < len(mask["modal_pick"]) and mask["modal_pick"][idx]:
                    opt = self._pending_modal_options.pop(idx)
                    if opt.get("kind") == "encounter":
                        self._pending_encounter_reward = (int(opt.get("encounter_gold", 0) or 0), int(opt.get("encounter_items", 1) or 0))
                        self._pending_encounter_enemy_mult = float(opt.get("enemy_mult", 1.0) or 1.0)
                    elif opt.get("kind") == "supply":
                        sh = str(opt.get("supply_hero") or "")
                        if sh and sh in self.bundle.characters:
                            self.add_hero_to_roster(self.bundle.characters[sh])
                        if opt.get("supply_item"):
                            self.add_item_to_bag(str(opt["supply_item"]))
                    elif isinstance(opt.get("effect"), dict):
                        self.apply_effect_delta(opt["effect"])
                    if opt.get("kind") == "env_select" and opt.get("label"):
                        lbl = str(opt["label"])
                        self.modifiers.selected_env = lbl
                        if "白银时代" in lbl:
                            self.modifiers.no_strategy_diff_penalty = True
                    elif opt.get("kind") == "strategy_select" and opt.get("label"):
                        lbl = str(opt["label"])
                        self.modifiers.selected_strategies.append(lbl)
                        self._update_enemy_difficulty_from_option(lbl, opt)
                    elif opt.get("kind") == "protagonist_halo" and opt.get("label"):
                        lbl = str(opt["label"])
                        target_role = ""
                        if self.field_units:
                            best_u = max(self.field_units, key=lambda u: (int(u.star or 1), int(u.cost or 1), len(u.equipped_items or ())))
                            target_role = str(best_u.role_name or "")
                        self.modifiers.selected_halos.append((lbl, target_role))
                        self._update_enemy_difficulty_from_option(lbl, opt)
                    self._pending_modal_options.clear()
                    if self._pending_modal_queue:
                        nxt_kind = self._pending_modal_queue.pop(0)
                        self._pending_modal_kind = nxt_kind
                        self._pending_modal_options = self._build_step_modal_options(nxt_kind)
                        self._pending_modal_refreshes = 1
                        self._seq_phase = "card_modal_pick"
                    else:
                        self._pending_modal_kind = None
                        self._seq_phase = "board_prep"
                    valid = True
            elif act_type == "modal_refresh" and mask["modal_refresh"]:
                self._pending_modal_refreshes -= 1
                if self._pending_modal_kind:
                    self._pending_modal_options = self._build_step_modal_options(self._pending_modal_kind)
                valid = True
        elif aff == "board_prep":
            if act_type == "buy_slot":
                idx = int(action.get("slot_idx", -1))
                if 0 <= idx < len(mask["buy_slot"]) and mask["buy_slot"][idx]:
                    valid = self.buy_shop_slot(idx)
            elif act_type == "sell_bench":
                idx = int(action.get("index", -1))
                if 0 <= idx < len(self.bench_units) and mask["sell_bench"][idx]:
                    valid = self.sell_unit(self.bench_units[idx].uid) > 0
            elif act_type == "sell_field":
                idx = int(action.get("index", -1))
                if 0 <= idx < len(self.field_units) and mask["sell_field"][idx]:
                    valid = self.sell_unit(self.field_units[idx].uid) > 0
            elif act_type == "deploy":
                idx = int(action.get("index", -1))
                if 0 <= idx < len(self.bench_units) and mask["deploy"][idx]:
                    valid = self.deploy_unit(self.bench_units[idx].uid, row=action.get("row"))
            elif act_type == "retract":
                idx = int(action.get("index", -1))
                if 0 <= idx < len(self.field_units) and mask["retract"][idx]:
                    valid = self.retract_unit(self.field_units[idx].uid)
            elif act_type == "swap_zone":
                idx = int(action.get("index", -1))
                if 0 <= idx < len(self.field_units) and mask["swap_zone"][idx]:
                    valid = self.swap_unit_zone(self.field_units[idx].uid)
            elif act_type == "equip":
                bi = int(action.get("bag_idx", -1))
                ui = int(action.get("unit_idx", -1))
                all_units = list(self.field_units) + list(self.bench_units)
                if 0 <= bi < len(mask["equip"]) and 0 <= ui < len(all_units) and mask["equip"][bi][ui]:
                    valid = self.equip_bag_item(bi, all_units[ui].uid)
            elif act_type == "wrench_detach":
                ui = int(action.get("unit_idx", -1))
                all_units = list(self.field_units) + list(self.bench_units)
                if 0 <= ui < len(mask["wrench_detach"]) and mask["wrench_detach"][ui]:
                    valid = bool(self.use_wrench_detach(all_units[ui].uid))
            elif act_type == "buy_exp" and mask["buy_exp"]:
                valid = self.buy_exp()
            elif act_type == "refresh_shop" and mask["refresh_shop"]:
                use_free = int(self.modifiers.free_refreshes_banked) > 0
                valid = self.refresh_shop(free=use_free)
            elif act_type == "toggle_shop_lock" and mask["toggle_shop_lock"]:
                self.toggle_shop_lock()
                valid = True
            elif act_type == "end_prep" and mask["end_prep"]:
                stage_spec = self.get_current_stage_spec()
                if stage_spec is not None:
                    stage_id = str(stage_spec.get("stage_id", f"1-{self.round_index + 1}"))
                    plane = int(stage_spec.get("plane", 1))
                    node_type = str(stage_spec.get("node_type", "combat"))
                    hp_before = self.hp
                    if node_type != "supply":
                        rep = self.combat_model.resolve_battle(
                            stage_id=stage_id, plane=plane, node_type=node_type,
                            difficulty=self.config.difficulty, field_units=self.field_units,
                            modifiers=self.modifiers, rng=self.rng, extra_enemy_mult=self._pending_encounter_enemy_mult,
                            bag_item_count=len(self.bag_items), round_index=self.round_index,
                            account_profile=getattr(self.config, "account_profile", None)
                        )
                        self._advance_growth_stacks(won=rep.won, node_type=node_type)
                        if stage_id == '3-7': self._final_boss_won = bool(rep.won)
                        if rep.won:
                            self.wins += 1; self.heal_hp(2); reward += 1.0
                            if node_type != "reward": self.win_streak += 1
                            self._settle_pending_encounter_reward(won=True)
                            if node_type == "boss" and plane in (1, 2):
                                self.add_random_basic_item()
                        else:
                            self._settle_pending_encounter_reward(won=False)
                            self.losses += 1; self.win_streak = 0
                            next_hp = self.hp - rep.hp_loss
                            if next_hp <= 0 and self.effect_flags.get("fatal_guard_strategy", 0.0) > 0:
                                self.effect_flags["fatal_guard_strategy"] = 0.0
                                self.hp = 40; self.gold += 80; self.total_gold_earned += 80; self.add_exp(30)
                            elif next_hp <= 0 and self.hp > 1 and not self._fatal_guard_used:
                                self._fatal_guard_used = True; self.hp = 1
                            else:
                                self.hp = max(0, next_hp)
                            reward -= float(hp_before - self.hp) * 0.05
                        info["combat_report"] = {"won": rep.won, "hp_loss": rep.hp_loss, "win_prob": rep.win_prob}
                    info["orbs_opened"] = self.open_mineral_orbs(generate_stage_mineral_orbs(self, stage_spec, plane=plane, node_type=node_type))
                    self.round_index += 1
                    if self.hp <= 0:
                        self.done, self.cleared = True, False
                    elif self.round_index >= len(self.bundle.stage_flow):
                        self.done, self.cleared = True, bool(self._final_boss_won)
                    else:
                        self._apply_per_node_scaling()
                        next_spec = self.get_current_stage_spec() or {}
                        if self._delayed_gold_queue:
                            still_pending = []
                            for trig_r, g_amt in self._delayed_gold_queue:
                                if self.round_index >= trig_r:
                                    self.gold += g_amt; self.total_gold_earned += g_amt
                                else:
                                    still_pending.append((trig_r, g_amt))
                            self._delayed_gold_queue = still_pending
                        if node_type != "supply":
                            base_inc = self._compute_base_income(plane, stage_id, node_type)
                            total_inc = base_inc + self.compute_interest() + self.compute_win_streak_bonus() + int(self.modifiers.round_gold_bonus)
                            self.gold += total_inc; self.total_gold_earned += total_inc
                            self.add_exp(int(self.bundle.economy.get("natural_exp_per_round", 2)))
                        if self.shop_locked:
                            self.shop_locked = False
                        else:
                            self.refresh_shop(free=True)
                        next_modals = [str(m) for m in (next_spec.get("triggers_modal") or []) if str(m) != "boss_preview"]
                        if next_modals:
                            first_m = next_modals.pop(0)
                            self._pending_modal_queue = next_modals
                            self._pending_modal_kind = first_m
                            self._pending_modal_options = self._build_step_modal_options(first_m)
                            self._pending_modal_refreshes = 1
                            self._seq_phase = "card_modal_pick"
                valid = True

        self._action_history.append({"type": act_type, "valid": valid, "gold": self.gold, "hp": self.hp, "level": self.level})
        if len(self._action_history) > 32:
            self._action_history = self._action_history[-32:]
        info["valid"] = valid
        return self.get_observation(), reward, self.done, info

class SimEnvironment(StandaloneCurrencyWarEnv):

    def __init__(self, bundle: Optional[SimDataBundle] = None, config: Optional[SimConfig] = None, *, combat_model: Optional[DualAxisCombatModel] = None) -> None:
        super().__init__(config or SimConfig(), bundle=bundle, combat_model=combat_model)
