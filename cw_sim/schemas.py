from __future__ import annotations
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple
DEFAULT_EQUIP_SLOTS = 3
AFFORDANCE_LABELS = ("board_prep", "card_modal_pick", "confirm_advance", "combat_wait", "abstain_unknown")
ZERO_EQUIP_SLOT_MARKER = "随便骰子"
ZERO_EQUIP_SLOT_ROLES = ("随便骰子", "随便骰子·特权")
ZERO_EQUIP_SLOT_TRAIT = "zero_equip_slots"
AHA_NAME_MARKERS = ("阿哈",)
AHA_COST_TIERS = (4, 5, 7)
AHA_BOND_NAME = "欢愉"
AHA_BOND_MIN_COUNT = 2
AHA_BOND_BASE_SCORE = 130.0
DUAL_FORM_EXCLUSIVE_STEMS: Tuple[str, ...] = ()
DEFAULT_BASE_SCORE_BY_COST = {1: 10.0, 2: 15.0, 3: 22.5, 4: 34.0, 5: 50.0}
_MIDDLE_DOT_VARIANTS = ("•", "・", "‧", "∙", "⋅", "\u2027", "\u2219")

def normalize_role_text(name: Any) -> str:
    text = str(name or "").strip()
    for dot in _MIDDLE_DOT_VARIANTS: text = text.replace(dot, "·")
    return text.replace(" ", "").replace("\u3000", "")

def is_zero_equip_slot_role(role_name: Any, extra_roles: Any = ()) -> bool:
    text = normalize_role_text(role_name)
    if not text: return False
    for marker in (ZERO_EQUIP_SLOT_MARKER, *ZERO_EQUIP_SLOT_ROLES, *(extra_roles or ())):
        clean = normalize_role_text(marker)
        if clean and clean in text: return True
    return False

def equip_slot_capacity(role_name: Any, traits: Any = (), extra_roles: Any = (), *, default: int = DEFAULT_EQUIP_SLOTS) -> int:
    if ZERO_EQUIP_SLOT_TRAIT in {str(t).strip() for t in (traits or ()) if str(t).strip()}: return 0
    return 0 if is_zero_equip_slot_role(role_name, extra_roles) else int(default)

def is_aha(role_name: Any) -> bool: text = normalize_role_text(role_name); return any(normalize_role_text(m) in text for m in AHA_NAME_MARKERS)

def aha_cost_tier(spec_or_name: Any, cost_tiers: Any = None) -> Tuple[int, ...]:
    name = getattr(spec_or_name, "name", spec_or_name)
    if is_aha(name):
        raw = tuple(int(c) for c in (getattr(spec_or_name, "raw_costs", ()) or ()) if int(c) >= 1)
        if raw: return raw
        return tuple(int(c) for c in (cost_tiers or AHA_COST_TIERS) if int(c) >= 1) or AHA_COST_TIERS
    costs = tuple(int(c) for c in (getattr(spec_or_name, "costs", ()) or ()) if int(c) >= 1)
    if costs: return costs
    cost = getattr(spec_or_name, "cost", None)
    try: return (int(cost),) if cost is not None else ()
    except (TypeError, ValueError): return ()

def default_base_score(cost: Any) -> float:
    try: tier = max(1, min(5, int(cost)))
    except (TypeError, ValueError): return DEFAULT_BASE_SCORE_BY_COST[1]
    return float(DEFAULT_BASE_SCORE_BY_COST.get(tier, DEFAULT_BASE_SCORE_BY_COST[1]))

def resolve_base_score(spec: Any, bond_counts: Optional[Dict[str, int]] = None) -> float:
    counts = bond_counts or {}; profile = getattr(spec, "damage_profile", {}) or {}
    if isinstance(profile, dict):
        overrides = profile.get("bond_base_score")
        if isinstance(overrides, dict):
            need = int(profile.get("bond_min_count", AHA_BOND_MIN_COUNT) or AHA_BOND_MIN_COUNT)
            for bond, value in overrides.items():
                if value is not None and int(counts.get(str(bond), 0) or 0) >= need:
                    try: return float(value)
                    except (TypeError, ValueError): break
    score = getattr(spec, "base_score", 0.0) or 0.0
    try: score = float(score)
    except (TypeError, ValueError): score = 0.0
    if is_aha(getattr(spec, "name", "")) and int(counts.get(AHA_BOND_NAME, 0) or 0) >= AHA_BOND_MIN_COUNT: return max(score, AHA_BOND_BASE_SCORE)
    return score if score > 0.0 else default_base_score(getattr(spec, "cost", 1))

def normalize_source_key(role_name: Any, stems: Any = None) -> str:
    text = normalize_role_text(role_name)
    if not text: return ""
    for stem in (stems or DUAL_FORM_EXCLUSIVE_STEMS):
        clean = normalize_role_text(stem)
        if clean and (text == clean or text.startswith(clean + "·") or text.startswith(clean + "★")): return clean
    return text

@dataclass
class CharacterSpec:
    name: str; cost: int; bonds: Tuple[str, ...]; preferred_row: str = "front"; role_types: Tuple[str, ...] = (); tags: Tuple[str, ...] = (); recommended_items: Tuple[str, ...] = ()
    base_score: float = 0.0; damage_profile: Dict[str, Any] = field(default_factory=dict); traits: Tuple[str, ...] = (); costs: Tuple[int, ...] = (); raw_costs: Tuple[int, ...] = ()
    @property
    def equip_slots(self) -> int: return equip_slot_capacity(self.name, self.traits)
    @property
    def is_zero_equip_slot(self) -> bool: return self.equip_slots == 0
    @property
    def is_aha(self) -> bool: return is_aha(self.name)
    def cost_tier(self) -> Tuple[int, ...]: return aha_cost_tier(self)

@dataclass
class SimMineralOrb: kind: str; value: Any; source: str = "stage_drop"; drawn_from_pool: bool = True

@dataclass
class SimUnit:
    uid: int; role_name: str; cost: int; star: int = 1; bonds: Tuple[str, ...] = (); role_types: Tuple[str, ...] = (); preferred_row: str = "front"; zone: str = "bench"; slot_idx: int = 0
    equipped_items: List[str] = field(default_factory=list); item_stacks: Dict[str, float] = field(default_factory=dict); unmovable: bool = False; equipment_locked: bool = False; unsellable: bool = False; is_special_entity: bool = False; emblem_bonds: List[str] = field(default_factory=list); traits: Tuple[str, ...] = (); pop_cost: int = 1; is_aeon_aha: bool = False; halo_locked_bench: bool = False; clear_native_synergies: bool = False; emblemable_synergy_mult: int = 1; undroppable_items: List[str] = field(default_factory=list)
    @property
    def equip_slots(self) -> int: return equip_slot_capacity(self.role_name, self.traits)
    @property
    def is_zero_equip_slot(self) -> bool: return self.equip_slots == 0
    @property
    def effective_bonds(self) -> Tuple[str, ...]: return tuple(dict.fromkeys((*self.bonds, *self.emblem_bonds))) if self.emblem_bonds else self.bonds
    @property
    def copies_consumed(self) -> int: return 27 if self.star >= 4 else (9 if self.star == 3 else (3 if self.star == 2 else 1))

@dataclass
class SimShopSlot: slot_idx: int; role_name: str; cost: int; bonds: Tuple[str, ...] = (); purchased: bool = False; drawn_from_pool: bool = True; ocr_missed: bool = False; star: int = 1

@dataclass
class SimRealismConfig:
    name: str = "ideal"; auto_affix_count: int = 0; action_budget_per_round: float = 0.0; shop_ocr_miss_prob: float = 0.0; drag_fail_prob: float = 0.0; modal_ocr_noise_prob: float = 0.0
    mineral_miss_prob: float = 0.0; equip_misplace_prob: float = 0.0; auto_battle_efficiency: float = 1.0; enemy_ehp_soft_mult: float = 1.0
REALISM_PRESETS: Dict[str, SimRealismConfig] = { "ideal": SimRealismConfig(name="ideal"),
  "realistic": SimRealismConfig(name="realistic", auto_affix_count=4, action_budget_per_round=18.0, shop_ocr_miss_prob=0.03, drag_fail_prob=0.03, modal_ocr_noise_prob=0.05, mineral_miss_prob=0.03,
  equip_misplace_prob=0.04, enemy_ehp_soft_mult=1.65),
  "harsh": SimRealismConfig(name="harsh", auto_affix_count=4, action_budget_per_round=15.0, shop_ocr_miss_prob=0.04, drag_fail_prob=0.04, modal_ocr_noise_prob=0.07, mineral_miss_prob=0.04,
  equip_misplace_prob=0.05, enemy_ehp_soft_mult=1.90),
  }

def resolve_realism_config(realism: Optional[Any] = "ideal", overrides: Optional[Dict[str, Any]] = None) -> SimRealismConfig:
    if isinstance(realism, SimRealismConfig): base = replace(realism)
    else:
        key = str(realism or "ideal").strip().lower()
        if key not in REALISM_PRESETS: raise ValueError(f"unsupported realism preset: {realism!r} (expected one of {sorted(REALISM_PRESETS)})")
        base = replace(REALISM_PRESETS[key])
    for k, v in (overrides or {}).items():
        if not hasattr(base, k): raise ValueError(f"unknown realism override field: {k!r}")
        setattr(base, k, v)
    return base

@dataclass
class SimActiveModifiers:
    extra_pop: int = 0; interest_cap_delta: int = 0; round_gold_bonus: int = 0; refresh_cost_delta: int = 0; free_refreshes_banked: int = 0; team_dps_mult: float = 1.0; team_ehp_mult: float = 1.0
    team_power_mult: float = 1.0; enemy_hp_mult: float = 1.0; enemy_ehp_soft_mult: float = 1.0; enemy_atk_mult: float = 1.0; enemy_speed_pct: float = 0.0
    plane_enemy_mults: Dict[int, float] = field(default_factory=dict); boss_enemy_mult: float = 1.0; non_boss_enemy_mult: float = 1.0; countdown_delta_pct: float = 0.0
    combat_countdown_delta_pct: float = 0.0; boss_countdown_delta_pct: float = 0.0; hp_loss_mult: float = 1.0; selected_env: Optional[str] = None
    selected_strategies: List[str] = field(default_factory=list); selected_halos: List[Tuple[str, str]] = field(default_factory=list); bond_power_mults: Dict[str, float] = field(default_factory=dict)
    env_focus_bonds: List[str] = field(default_factory=list); selected_adventure: Optional[str] = None; active_affixes: List[str] = field(default_factory=list)
    enemy_difficulty: int = 0; encounter_boss_diff_delta: int = 0; no_strategy_diff_penalty: bool = False
    strategy_quality_overrides: Dict[int, str] = field(default_factory=dict); next_strategy_upgrade: int = 0; strategy_picks_done: int = 0
    shop_boosted_cost: int = 0; shop_two_star_prob: float = 0.0; shop_two_star_max_cost: int = 5; shop_two_star_role: str = ""
    supply_extra_items: int = 0; supply_all_in_remaining: int = 0; supply_option_delta: int = 0; supply_salvage_count: int = 0
    encounter_reward_tier_bonus: int = 0; front_eidolon_bonus: int = 0; interest_cap_override: Optional[int] = None
    partner_flags: Dict[str, Any] = field(default_factory=dict); halo_runtime_flags: Dict[str, Any] = field(default_factory=dict)
    combat_temp_flags: Dict[str, Any] = field(default_factory=dict); gold_held_for_combat: int = 0

@dataclass
class CombatReport:
    won: bool; hp_loss: int; win_prob: float; team_dps: float; team_ehp: float; team_power: float; enemy_power: float; clear_time_ratio: float; active_bonds: Dict[str, int]
    breakdown: Dict[str, float] = field(default_factory=dict)

@dataclass
class SimConfig:
    difficulty: str = "A8_20"; initial_level: int = 3; initial_hp: int = 100; initial_gold: int = 6; bench_size: int = 9; shop_slots: int = 5; max_bag_items: int = 10; adventure: Optional[str] = None
    affixes: List[str] = field(default_factory=list); seed: int = 42; max_shop_steps_per_round: int = 24; record_traces: bool = True; realism: str = "ideal"
    realism_overrides: Dict[str, Any] = field(default_factory=dict); account_profile: Dict[str, Any] = field(default_factory=lambda: {"preset": "trial_only", "characters": {}}); allow_duplicate_deploy: bool = False; agent_params: Dict[str, Any] = field(default_factory=dict); game_mode: str = "standard"

@dataclass
class SimRoundTrace:
    round_index: int; stage_id: str; plane: int; node_type: str; level: int; exp: int; gold_start: int; gold_end: int; income_breakdown: Dict[str, int]; hp_before: int; hp_after: int
    win_streak_after: int; combat: Optional[CombatReport]; field_units: List[Dict[str, Any]]; bench_units: List[Dict[str, Any]]; bag_items: List[str]; active_bonds: Dict[str, int]
    orbs_opened: List[str] = field(default_factory=list); modal_events: List[str] = field(default_factory=list); actions_taken: List[str] = field(default_factory=list)
_SUMMARY_FIELDS = ("seed", "difficulty", "cleared", "final_stage", "rounds_played", "final_hp", "final_level", "rank_grade", "wins", "losses", "main_bond", "total_gold_earned", "total_refreshes",
  "total_exp_buys", "total_crystal_drops", "selected_env", "selected_adventure", "realism")

@dataclass
class SimMatchSummary:
    seed: int; difficulty: str; cleared: bool; final_stage: str; rounds_played: int; final_hp: int; final_level: int; rank_grade: str; wins: int; losses: int; main_bond: str; support_bonds: List[str]
    final_board: List[Dict[str, Any]]; final_bonds: Dict[str, int]; three_star_units: List[str]; total_gold_earned: int; total_refreshes: int; total_exp_buys: int; total_crystal_drops: int
    selected_env: Optional[str]; selected_strategies: List[str]; selected_adventure: Optional[str]; affixes: List[str]; selected_halos: List[Tuple[str, str]] = field(default_factory=list)
    realism: str = "ideal"; penalty_stats: Dict[str, int] = field(default_factory=dict); traces: List[SimRoundTrace] = field(default_factory=list)
    def to_dict(self, include_traces: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {k: getattr(self, k) for k in _SUMMARY_FIELDS}
        out.update( support_bonds=list(self.support_bonds), final_board=list(self.final_board), final_bonds=dict(self.final_bonds), three_star_units=list(self.three_star_units),
          selected_strategies=list(self.selected_strategies), selected_halos=[list(h) for h in (self.selected_halos or ())], affixes=list(self.affixes), penalty_stats=dict(self.penalty_stats), )
        if include_traces: out["traces"] = [_trace_to_dict(t) for t in self.traces]
        return out

def _trace_to_dict(t: SimRoundTrace) -> Dict[str, Any]:
    c = t.combat
    return { "round_index": t.round_index, "stage_id": t.stage_id, "plane": t.plane, "node_type": t.node_type,
      "level": t.level, "gold_start": t.gold_start, "gold_end": t.gold_end, "hp_before": t.hp_before, "hp_after": t.hp_after, "win_streak_after": t.win_streak_after,
      "won": c.won if c else None, "team_power": round(c.team_power, 1) if c else 0.0, "enemy_power": round(c.enemy_power, 1) if c else 0.0,
      "clear_time_ratio": round(c.clear_time_ratio, 3) if c else 0.0, "field_units": t.field_units, "active_bonds": t.active_bonds, "orbs_opened": t.orbs_opened, "modal_events": t.modal_events, }
