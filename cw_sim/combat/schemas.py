# -*- coding: utf-8 -*-
"""cw_sim/combat/schemas.py - Clean data-driven combat state & modifier structures."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ParsedSkill:
    """Data-driven representation of one HSR character skill (Normal/BPSkill/Ultra/Talent)."""
    name: str
    skill_type: str          # Normal | BPSkill | Ultra | Talent | Servant | ElationDamage
    tag: str                 # SingleAttack | Blast | AoEAttack | Bounce | Support | Restore | Defence | Enhance | Summon | Impair
    scale_stat: str = "atk"  # atk | hp | def
    main_mult: float = 0.0   # primary target multiplier (e.g. 2.0 = 200%)
    adj_mult: float = 0.0    # adjacent target multiplier (Blast)
    hits: int = 1            # bounce/multi-hit count
    stance_main: float = 0.0 # toughness damage main
    stance_adj: float = 0.0  # toughness damage adjacent
    stance_aoe: float = 0.0  # toughness damage aoe
    energy_gain: float = 0.0
    bp_cost: int = 0
    bp_gain: int = 0
    # Support / Sustain / Control / Special mechanics parsed from real skill text
    heal_mult: float = 0.0
    heal_flat: float = 0.0
    heal_aoe: bool = False
    shield_mult: float = 0.0
    shield_flat: float = 0.0
    shield_aoe: bool = False
    dmg_boost: float = 0.0
    atk_boost: float = 0.0
    crit_rate_boost: float = 0.0
    crit_dmg_boost: float = 0.0
    spd_boost_pct: float = 0.0
    spd_boost_flat: float = 0.0
    vuln_debuff: float = 0.0
    def_shred: float = 0.0
    res_pen: float = 0.0
    dmg_reduction: float = 0.0
    action_advance: float = 0.0       # 0..1 (1.0 = immediate action)
    action_advance_aoe: bool = False
    action_delay: float = 0.0         # enemy delay
    energy_restore_pct: float = 0.0   # restore ally energy %
    energy_restore_flat: float = 0.0
    dot_mult: float = 0.0
    break_eff_boost: float = 0.0
    break_dmg_boost: float = 0.0
    super_break_mult: float = 0.0
    elation_mult: float = 0.0
    extra_dmg_mult: float = 0.0       # additional dmg on hit / talent
    followup_mult: float = 0.0        # follow-up attack multiplier
    summon_spd: float = 0.0           # summon / memosprite base speed
    summon_mult: float = 0.0          # summon attack multiplier
    summon_aoe: bool = False
    applies_debuff: bool = False      # feeds Acheron stack / debuff synergies
    self_hp_consume_pct: float = 0.0  # e.g. Firefly / Jingliu / Mydei


@dataclass
class RowKitOverride:
    """Currency Wars S2 specific skill/multiplier overrides parsed from BWIKI row_kits.

    Triples represent (1-star, 2-star, 3-star) values when BWIKI specifies star-scaling
    multipliers like '72%/90%/130%/202%' or '120/180/240/300'.
    """
    skill_tag_override: str = ""                             # e.g. Welt AoE+Bounce
    skill_main_by_star: Optional[Tuple[float, float, float]] = None
    skill_adj_by_star: Optional[Tuple[float, float, float]] = None
    skill_extra_bounce_hits: int = 0                         # e.g. Welt "额外造成4次伤害"
    skill_dmg_boost_by_star: Optional[Tuple[float, float, float]] = None
    ult_tag_override: str = ""                               # e.g. Firefly AoE 超新星过载
    ult_main_by_star: Optional[Tuple[float, float, float]] = None
    ult_super_break_by_star: Optional[Tuple[float, float, float]] = None
    ult_spd_boost_by_star: Optional[Tuple[float, float, float]] = None
    ult_cd_boost_by_star: Optional[Tuple[float, float, float]] = None
    summon_spd_by_star: Optional[Tuple[float, float, float]] = None
    summon_mult_by_star: Optional[Tuple[float, float, float]] = None
    summon_adj_ratio: float = 0.0
    base_combo_rate: float = 0.0                             # e.g. Aglaea 0.25, Sunday 0.15
    always_enhanced: bool = False                            # e.g. Firefly permanent 完全燃烧
    init_debuff_stacks: int = 0                              # e.g. The Herta 42 解读
    debuff_stack_mult_by_star: Optional[Tuple[float, float, float]] = None
    back_fixed_spd: float = 0.0
    back_spd_mult_by_star: Tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass
class CharacterKit:
    """Complete parsed kit for a character combining Nanoka HSR data + BWIKI S2 overrides."""
    name: str
    cost: int
    bonds: Tuple[str, ...]
    role_types: Tuple[str, ...]
    base_type: str           # Warrior/Knight/Rogue/Mage/Shaman/Warlock/Priest/Memory/Elation
    damage_type: str         # Physical/Fire/Ice/Thunder/Wind/Quantum/Imaginary
    base_hp: float
    base_atk: float
    base_def: float
    base_spd: float
    max_energy: float
    taunt: float
    is_special_energy: bool
    is_elation: bool
    has_summon: bool
    has_followup: bool
    has_dot: bool
    has_break: bool
    has_counter: bool
    is_sustain: bool
    is_shielder: bool
    is_healer: bool
    is_support: bool
    is_carry: bool
    # Parsed base HSR skills (Nanoka)
    basic: ParsedSkill
    skill: ParsedSkill
    ult: ParsedSkill
    talent: ParsedSkill
    enhanced_basic: Optional[ParsedSkill] = None
    enhanced_skill: Optional[ParsedSkill] = None
    summon_skill: Optional[ParsedSkill] = None
    elation_skill: Optional[ParsedSkill] = None
    # Currency Wars S2 row-specific overrides (BWIKI)
    front_override: RowKitOverride = field(default_factory=RowKitOverride)
    back_override: RowKitOverride = field(default_factory=RowKitOverride)
    # BWIKI Currency Wars S2 star tables (index 0=1*, 1=2*, 2=3*)
    hp_amp_by_star: Tuple[float, float, float] = (0.0, 0.25, 0.55)
    spd_amp_by_star: Tuple[float, float, float] = (0.0, 0.08, 0.16)
    front_str_by_star: Tuple[float, float, float] = (100.0, 160.0, 240.0)
    back_str_by_star: Tuple[float, float, float] = (100.0, 160.0, 240.0)
    heal_str_by_star: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    shield_str_by_star: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    back_fixed_spd: float = 0.0
    back_spd_mult_by_star: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ignore_weakness_break: bool = False


@dataclass
class EquipModifiers:
    """Aggregated stat modifiers & combat hooks from a unit's equipped items."""
    front_str_pct: float = 0.0
    back_str_pct: float = 0.0
    dmg_boost: float = 0.0
    hp_pct: float = 0.0
    def_pct: float = 0.0
    spd_pct: float = 0.0
    spd_flat: float = 0.0
    lucky_rate: float = 0.0
    lucky_dmg: float = 0.0
    break_eff: float = 0.0
    break_dmg: float = 0.0
    init_energy: float = 0.0
    energy_regen_pct: float = 0.0
    dmg_reduction: float = 0.0
    heal_boost: float = 0.0
    shield_boost: float = 0.0
    # Dynamic hooks
    spd_to_front_str: float = 0.0
    spd_to_back_str: float = 0.0
    ult_lucky_rate_stack: float = 0.0
    on_low_hp_shield_def: float = 0.0
    on_skill_ally_front_str: float = 0.0
    on_skill_ally_dmg_red: float = 0.0
    on_hit_vuln: float = 0.0
    on_hit_def_shred: float = 0.0
    team_dmg_boost: float = 0.0
    team_spd_pct: float = 0.0
    team_front_str: float = 0.0
    on_attack_spd_stack: float = 0.0
    on_attack_str_stack: float = 0.0
    execute_hp_pct: float = 0.0
    thorns_mult: float = 0.0
    revive_once: bool = False
    extra_elation_mult: float = 0.0
    # Emblem-specific hooks from cw_sim/data/equipment.json
    emblem_dot_mult: float = 0.0          # 持续伤害星徽: 300% fire DoT on attack
    emblem_action_heal_hp: float = 0.0    # 治疗星徽: 10% MaxHP team heal on action
    emblem_per_enemy_str: float = 0.0     # 群攻星徽: +8% front/back str per live enemy
    emblem_ult_energy_refund: float = 0.0 # 能量星徽: +10 energy after ult
    emblem_action_advance: float = 0.0    # 追击星徽: +10% action advance after action
    emblem_combo_rate: float = 0.0        # 连击星徽: +20% combo rate
    emblem_combo_dmg: float = 0.0         # 连击星徽: +50% dmg in combo extra turn
    emblem_per_ally_dmg: float = 0.0      # 召唤星徽: +8% dmg per ally
    emblem_counter_adv: float = 0.0       # 反击星徽: +10% advance on hit
    emblem_counter_dmg: float = 0.0       # 反击星徽: +20% dmg stack on hit
    emblem_init_shield_def: float = 0.0   # 守护星徽: 200% DEF opening team shield
    emblem_shield_to_dmg: float = 0.0     # 守护星徽: shield strength * 0.2% dmg boost
    emblem_height_str: float = 0.0        # 小小巨人星徽: +20% str per height
    raw_names: Tuple[str, ...] = ()


@dataclass
class BondCombatEffects:
    """Aggregated combat buffs & mechanic triggers from active bonds."""
    team_front_str: float = 0.0
    team_back_str: float = 0.0
    team_dmg_boost: float = 0.0
    team_spd_pct: float = 0.0
    team_lucky_rate: float = 0.0
    team_lucky_dmg: float = 0.0
    team_hp_pct: float = 0.0
    team_def_pct: float = 0.0
    team_dmg_reduction: float = 0.0
    enemy_vuln: float = 0.0
    enemy_atk_reduction: float = 0.0
    bond_member_dmg_boost: Dict[str, float] = field(default_factory=dict)
    bond_member_front_str: Dict[str, float] = field(default_factory=dict)
    bond_member_back_str: Dict[str, float] = field(default_factory=dict)
    bond_member_spd_pct: Dict[str, float] = field(default_factory=dict)
    bond_member_break_dmg: Dict[str, float] = field(default_factory=dict)
    bond_member_dot_dmg: Dict[str, float] = field(default_factory=dict)
    aoe_soul_transfer_pct: float = 0.0
    fua_ko_accum_pct: float = 0.0
    energy_ult_activate_count: int = 0
    break_multi_toughness_ratio: float = 0.0
    counter_reflect_mult: float = 0.0
    counter_vuln: float = 0.0
    combo_extra_turn_chance: float = 0.0
    combo_true_dmg_pct: float = 0.0
    dot_thorn_spd: float = 0.0
    dot_thorn_extra_proc: bool = False
    elation_aha_tier: int = 0
    summon_power_level: int = 0
    quintet_spd: float = 0.0
    quintet_mult: float = 0.0
    dream_dance_share_str: float = 0.0
    dream_dance_share_spd: float = 0.0
    xianzhou_skiff_active: bool = False
    dual_dragon_active: bool = False
    flame_reaver_active: bool = False
    traveler_team_str: float = 0.0
    traveler_member_str: float = 0.0
    merchant_lucky_per_unit: float = 0.0
    ranger_bonus_per_unit: float = 0.0
    craftsman_bonus: float = 0.0
    trailblaze_tier: int = 0
    gold_hotel_tier: int = 0
    aha_lord_active: bool = False
    black_market_active: bool = False
    active_bond_counts: Dict[str, int] = field(default_factory=dict)


@dataclass
class CombatUnit:
    """Live combat state of an allied character on the AV timeline."""
    uid: int
    name: str
    cost: int
    star: int
    row: str                 # "front" | "back"
    bonds: Tuple[str, ...]
    kit: CharacterKit
    equip: EquipModifiers
    # Resolved row+star specific skills (with Currency Wars BWIKI overrides applied!)
    resolved_skill: ParsedSkill
    resolved_ult: ParsedSkill
    resolved_summon_spd: float
    resolved_summon_mult: float
    resolved_summon_adj_ratio: float
    resolved_extra_bounce_hits: int
    base_combo_rate: float
    # Effective base stats
    max_hp: float
    hp: float
    atk: float
    defense: float
    base_spd: float
    # Currency Wars multiplier pools
    front_strength: float
    back_strength: float
    dmg_boost: float = 0.0
    lucky_rate: float = 0.15
    lucky_dmg: float = 0.50
    crit_rate: float = 0.55
    crit_dmg: float = 1.10
    break_eff: float = 1.0
    break_dmg: float = 0.60
    dot_dmg: float = 0.0
    dmg_reduction: float = 0.0
    heal_power: float = 0.0
    shield_power: float = 0.0
    # Dynamic runtime state
    shield: float = 0.0
    energy: float = 0.0
    max_energy: float = 120.0
    av: float = 100.0
    alive: bool = True
    enhanced_turns: int = 0
    always_enhanced: bool = False
    buff_dmg_boost: float = 0.0
    buff_dmg_turns: int = 0
    buff_front_str: float = 0.0
    buff_front_turns: int = 0
    buff_crit_rate: float = 0.0
    buff_crit_dmg: float = 0.0
    buff_crit_turns: int = 0
    buff_spd_pct: float = 0.0
    buff_spd_flat: float = 0.0
    buff_spd_turns: int = 0
    buff_dmg_red: float = 0.0
    buff_dmg_red_turns: int = 0
    ult_stacks: int = 0
    atk_stacks: int = 0
    blind_bet_stacks: int = 0
    summon_stacks: int = 3
    low_hp_shield_procs: int = 0
    revived: bool = False
    total_damage_dealt: float = 0.0
    actions_taken: int = 0
    item_stacks: int = 0
    # Control / affix / boss debuff runtime state
    frozen_turns: int = 0
    imprisoned: bool = False
    misfire_charges: int = 0
    restrain_owner_uid: int = -1
    burn_dot_stacks: int = 0
    heal_shield_debuff_turns: int = 0
    max_hp_loss_pct: float = 0.0
    counter_stacks: int = 0
    skill_copy_ready: bool = False

    def effective_spd(self) -> float:
        spd_pct = self.equip.spd_pct + self.buff_spd_pct
        spd_flat = self.equip.spd_flat + self.buff_spd_flat
        return max(30.0, self.base_spd * (1.0 + spd_pct) + spd_flat)

    def effective_strength(self, live_enemies: int = 0) -> float:
        base = self.front_strength if self.row == "front" else self.back_strength
        spd_bonus = (self.effective_spd() / 10.0) * (
            self.equip.spd_to_front_str if self.row == "front" else self.equip.spd_to_back_str
        )
        buff = self.buff_front_str if self.row == "front" else 0.0
        stack_b = min(10, self.atk_stacks) * self.equip.on_attack_str_stack
        aoe_emblem = self.equip.emblem_per_enemy_str * live_enemies
        height_emblem = self.equip.emblem_height_str * 2.0
        return max(0.35, base + spd_bonus + buff + stack_b + aoe_emblem + height_emblem)


@dataclass
class CombatEnemy:
    """Live combat state of an enemy on the AV timeline."""
    uid: int
    name: str
    is_boss: bool
    is_elite: bool
    max_hp: float
    hp: float
    atk: float
    defense: float
    base_spd: float
    max_toughness: float
    toughness: float
    weaknesses: Tuple[str, ...] = ()
    weakness_locked: bool = False
    boss_archetypes: Tuple[str, ...] = ()
    dr_layers: int = 0
    dr_per_layer: float = 0.0
    dr_break_mode: str = ""   # "hits" | "elation" | "ally_hp_loss" | "minion_alive"
    shared_hp_group: int = -1
    shield: float = 0.0
    extra_toughness_bars: int = 0
    extra_toughness_ratio: float = 0.0
    av: float = 100.0
    alive: bool = True
    broken_turns: int = 0
    vuln: float = 0.0
    vuln_turns: int = 0
    def_shred: float = 0.0
    def_shred_turns: int = 0
    res_shred: float = 0.0
    slow_pct: float = 0.0
    slow_turns: int = 0
    dot_dmg_pool: float = 0.0
    dot_turns: int = 0
    ko_accum: float = 0.0
    # Affix / mechanic runtime state
    cheat_death_used: bool = False
    purified_used: bool = False
    hit_count: int = 0
    action_count: int = 0
    emergency_heal_left: int = 0
    half_hp_triggered: bool = False
    is_time_assassin: bool = False
    is_hp_assassin: bool = False
    is_summoned_minion: bool = False

    def effective_spd(self) -> float:
        return max(30.0, self.base_spd * (1.0 - min(0.45, self.slow_pct)))


@dataclass
class FieldActor:
    """Independent timeline actor for summons / bond entities."""
    actor_id: str
    kind: str                  # "summon" | "aha" | "dot_thorn" | "quintet" | "xianzhou_skiff" | "flame_reaver"
    owner_uid: int
    spd: float
    av: float
    mult: float = 1.0
    adj_ratio: float = 0.0
    stacks: int = 1
