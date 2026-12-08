//! Compact integer-indexed simulation types for `cw_core::sim`.
//!
//! All static game data (characters, bonds, items, stages, modals, affixes) is pre-compiled by
//! Python's `cw_sim.rust_bridge` into dense integer IDs and `u64` bitmasks so the Rust inner
//! simulation loop performs zero string hashing or regex parsing.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const MAX_CHARS: usize = 64;
pub const MAX_BONDS: usize = 64;
pub const MAX_BASIC_ITEMS: usize = 16;
/// Hard ceiling of learnable levels (`pop_by_level` / `exp_to_next` are `[_; 12]`).
pub const MAX_LEVELS: usize = 12;
/// Hard ceiling of bench slots (slot masks are `u32`, so `slot_idx` must stay below 32).
pub const MAX_BENCH_SIZE: usize = 32;
/// Bench slots used when a job does not ask for a specific size.
pub const DEFAULT_BENCH_SIZE: usize = 9;
/// Item slots per unit (`Unit::items` is `[u16; 3]`).
pub const MAX_UNIT_ITEMS: usize = 3;

// Character role/trait bitflags
pub const CF_CARRY: u16 = 1 << 0;
pub const CF_SUPPORT: u16 = 1 << 1;
pub const CF_SUSTAIN: u16 = 1 << 2;
pub const CF_PURE_CARRY: u16 = 1 << 3;
pub const CF_VIABLE_LATE: u16 = 1 << 4;
pub const CF_UNIVERSAL_SUPPORT: u16 = 1 << 5;
pub const CF_SHIELD: u16 = 1 << 6;
pub const CF_HEALER: u16 = 1 << 7;
pub const CF_AHA: u16 = 1 << 8;
pub const CF_HP_DRAIN: u16 = 1 << 9;
pub const CF_EXCELLENT_SUPPORT: u16 = 1 << 10;
pub const CF_SOFT_EXEMPT: u16 = 1 << 11;
pub const CF_SOFT_BONUS: u16 = 1 << 12;
pub const CF_SPECIAL_ENTITY: u16 = 1 << 13;

// Item bitflags
pub const IF_BASIC: u16 = 1 << 0;
pub const IF_ADVANCED: u16 = 1 << 1;
pub const IF_EMBLEM: u16 = 1 << 2;
pub const IF_DICE: u16 = 1 << 3;
pub const IF_TRASH: u16 = 1 << 4;
pub const IF_DEFENSIVE_SUPPORT: u16 = 1 << 5;
pub const IF_CONDITIONAL_TANK: u16 = 1 << 6;
pub const IF_MASK_ITEM: u16 = 1 << 7;
pub const IF_VULN_AURA: u16 = 1 << 8;
pub const IF_FRONT_ONLY: u16 = 1 << 9;
pub const IF_BACK_ONLY: u16 = 1 << 10;
pub const IF_DEF_BASIC: u16 = 1 << 11;
pub const IF_GROWTH_EQUIP: u16 = 1 << 12;
pub const IF_PRIVILEGE_UNIQUE: u16 = 1 << 13;

// Bond bitflags
pub const BF_TRAP: u8 = 1 << 0;
pub const BF_SOLO: u8 = 1 << 1;
pub const BF_DEFENSIVE: u8 = 1 << 2;
pub const BF_CARRY: u8 = 1 << 3;
pub const BF_SUPPORT: u8 = 1 << 4;
pub const BF_MECHANISM: u8 = 1 << 5;
pub const BF_NON_COMBAT_SHARED: u8 = 1 << 6;
pub const BF_MAIN_SKIP: u8 = 1 << 7;

// Preferred row encoding
pub const ROW_FRONT: u8 = 0;
pub const ROW_BACK: u8 = 1;
pub const ROW_BOTH: u8 = 2;

// Modal card text-hint flags
pub const MF_ECON: u8 = 1 << 0;
pub const MF_SURV: u8 = 1 << 1;
pub const MF_EQUIP: u8 = 1 << 2;
pub const MF_LOSS_RISK: u8 = 1 << 3;
pub const MF_ECON_LATE: u8 = 1 << 4;
pub const MF_OFFENSE: u8 = 1 << 5;
pub const MF_AVOID_CARRY: u8 = 1 << 6;
pub const MF_PREFER_LOW: u8 = 1 << 7;

// Ally compatibility status encoding (matches guide_prior.py)
pub const COMPAT_NEUTRAL: u8 = 0;
pub const COMPAT_UNIVERSAL: u8 = 1;
pub const COMPAT_MATCHED: u8 = 2;
pub const COMPAT_MISMATCH: u8 = 3;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EffectDelta {
    #[serde(default)]
    pub extra_pop: i32,
    #[serde(default)]
    pub interest_cap_delta: i32,
    #[serde(default)]
    pub round_gold_bonus: i32,
    #[serde(default)]
    pub refresh_cost_delta: i32,
    #[serde(default)]
    pub free_refreshes: i32,
    #[serde(default = "one_f64")]
    pub team_dps_mult: f64,
    #[serde(default = "one_f64")]
    pub team_ehp_mult: f64,
    #[serde(default = "one_f64")]
    pub team_power_mult: f64,
    #[serde(default = "one_f64")]
    pub enemy_hp_mult: f64,
    #[serde(default = "one_f64")]
    pub enemy_atk_mult: f64,
    #[serde(default = "one_f64")]
    pub boss_enemy_mult: f64,
    #[serde(default = "one_f64")]
    pub non_boss_enemy_mult: f64,
    #[serde(default = "one_f64")]
    pub hp_loss_mult: f64,
    #[serde(default)]
    pub enemy_speed_pct: f64,
    #[serde(default)]
    pub countdown_delta_pct: f64,
    #[serde(default)]
    pub combat_countdown_delta_pct: f64,
    #[serde(default)]
    pub boss_countdown_delta_pct: f64,
    #[serde(default)]
    pub initial_hp_delta: i32,
    #[serde(default)]
    pub plane_enemy_mults: [f64; 4], // index 1..=3
    #[serde(default)]
    pub exp_cost_delta: f64,
    #[serde(default)]
    pub exp_cost_delta_lv8: f64,
    #[serde(default)]
    pub exp_cost_hp: f64,
    #[serde(default)]
    pub sold_out_chance: f64,
    #[serde(default)]
    pub craft_fail_chance: f64,
    #[serde(default)]
    pub refresh_cost_restore_refreshes: f64,
    #[serde(default)]
    pub delayed_gold_nodes: i32,
    #[serde(default)]
    pub delayed_gold_amount: i32,
    #[serde(default)]
    pub unit_star_bonus: f64,
    #[serde(default)]
    pub bond_count_bonus: f64,
    #[serde(default = "one_f64")]
    pub generic_buff: f64,
    #[serde(default)]
    pub instant_gold: i32,
    #[serde(default)]
    pub instant_exp: i32,
    #[serde(default)]
    pub hp_recover: i32,
    #[serde(default)]
    pub wrench_drop: i32,
    #[serde(default)]
    pub basic_item_drops: i32,
    #[serde(default)]
    pub advanced_item_drops: i32,
    #[serde(default)]
    pub emblem_item_id: i16, // -1 if none
    #[serde(default)]
    pub random_emblem: i32,
    #[serde(default)]
    pub hero_copies: i32,
    #[serde(default)]
    pub bond_focus_mask: u64,
    #[serde(default = "default_bond_bonus")]
    pub bond_power_bonus: f64,
    #[serde(default = "neg_one_i16")]
    pub grant_bond_id: i16, // -1 if none
}

fn one_f64() -> f64 { 1.0 }
fn default_bond_bonus() -> f64 { 1.05 }
fn neg_one_i16() -> i16 { -1 }

#[derive(Clone, Debug, Deserialize)]
pub struct SpecialistRule {
    pub targets_mask: u64,
    pub carry_dps_bonus_by_star: [f64; 4], // index 1..=3
    pub sig_target_id: i16,                // -1 if none
    pub sig_bonus: f64,
    pub unmatched_support_mult: f64,
    pub unmatched_dps_mult: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CharData {
    pub id: u8,
    pub name: String,
    pub cost: u8,
    pub preferred_row: u8,
    pub equip_slots: u8,
    pub base_score: f64,
    pub dps_factor: f64,
    pub ehp_factor: f64,
    pub bond_mask: u64,
    pub combat_bond_mask: u64,
    pub mech_bond_mask: u64,
    pub flags: u16,
    pub source_group_id: u8,
    pub rec_item_ids: Vec<u16>,
    pub soft_extra_penalty: f64,
    pub aha_bond_override_score: f64,
    pub specialist: Option<SpecialistRule>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BondData {
    pub id: u8,
    pub name: String,
    pub flags: u8,
    pub tiers: Vec<u8>,
    /// Precomputed (step_dps, step_ehp) per tier count index (parallel to `tiers`),
    /// before plane scaling for 击破.
    pub tier_dps: Vec<f64>,
    pub tier_ehp: Vec<f64>,
    pub is_break_bond: bool,
    pub is_chimera_bond: bool,
    pub is_aha_bond: bool,
    pub is_mask_path_bond: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ItemData {
    pub id: u16,
    pub name: String,
    pub flags: u16,
    pub basic_idx: i8,      // 0..N_BASIC if basic, else -1
    pub emblem_bond_id: i8, // 0..N_BONDS if emblem, else -1
    pub category_id: u8,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BossData {
    pub hp_mult: f64,
    pub dps_mult: f64,
    pub counter_bonds_mask: u64,
    pub counter_roles_mask: u64,
    pub avoid_bonds_mask: u64,
    pub avoid_roles_mask: u64,
    pub need_healer: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct StageData {
    pub stage_id: String,
    pub plane: u8,
    pub node_type: u8, // 0=combat, 1=supply, 2=encounter, 3=boss
    pub base_income: i32,
    pub enemy_hp_base: f64,
    pub enemy_dps_base: f64,
    pub gold_drop_lo: i32,
    pub gold_drop_hi: i32,
    pub equip_drop_lo: i32,
    pub equip_drop_hi: i32,
    pub crystal_drop_lo: i32,
    pub crystal_drop_hi: i32,
    pub triggers_modal: Vec<u8>, // 0=env, 1=strategy, 2=supply, 3=encounter, 4=tea_break, 5=chimera, 6=halo, 7=train_shop, 8=reforge, 9=boss_preview
    pub boss: Option<BossData>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ModalCard {
    pub id: u16,
    pub title: String,
    pub weight: f64,
    pub flags: u8,
    pub max_hp_to_pick: i32, // -1 if none
    pub mentioned_bonds_mask: u64,
    pub suitable_roles_mask: u64,
    pub suitable_bonds_mask: u64,
    pub is_scapegoat: bool,
    pub effect: EffectDelta,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TeaBreakOption {
    pub title: String,
    pub stage_weights: [f64; 4], // index 1..=3
    pub low_hp_threshold: i32,   // -1 if none
    pub low_hp_bonus: f64,
    pub effect: EffectDelta,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ChimeraOption {
    pub title: String,
    pub stage_weights: [f64; 4],
    pub proto_role_id: i16, // -1 if none
    pub proto_bonus: f64,
    pub effect: EffectDelta,
}

#[derive(Clone, Debug, Deserialize)]
pub struct EncounterTier {
    pub name: String,
    pub is_high: bool,
    pub enemy_mult: f64,
    pub gold_bonus: i32,
    pub items: i32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AffixData {
    pub id: u16,
    pub name: String,
    pub effect: EffectDelta,
    pub is_absorb_left: bool,
    pub is_econ_pressure: bool,
    pub is_surv_pressure: bool,
    pub is_equip_urgency: bool,
    pub is_bad_start: bool, // 开局不利
    pub is_stage_hog: bool, // 霸占舞台
    pub is_bully_weak: bool,
    pub is_discriminate: bool,
    pub avoid_bonds_mask: u64,
    pub avoid_roles_mask: u64,
    pub avoid_carry_row: i8, // -1=none, 0=front, 1=back
    pub dps_delta: f64,
    pub ehp_delta: f64,
    pub enemy_dps_delta: f64,
    pub boss_enemy_dps_delta: f64,
    pub countdown_delta: f64,
    pub other_row_relief: f64,
    pub require_full_carry_items: bool,
    pub punish_empty_slots: bool,
    pub punish_idle_bag: bool,
    pub need_sustain: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct DifficultyConfig {
    pub name: String,
    pub enemy_hp_mult: f64,
    pub enemy_atk_mult: f64,
    pub enemy_speed_pct: f64,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct CompiledBundle {
    pub chars: Vec<CharData>,
    pub bonds: Vec<BondData>,
    pub items: Vec<ItemData>,
    pub basic_item_ids: Vec<u16>,
    pub advanced_item_ids: Vec<u16>,
    pub emblem_item_ids: Vec<u16>,
    pub trash_item_id: u16,
    /// `synth_table[basic_a * n_basic + basic_b]` = advanced item_id, or u16::MAX if none.
    pub n_basic: usize,
    pub synth_table: Vec<u16>,
    pub stages: Vec<StageData>,
    pub affixes: Vec<AffixData>,
    pub env_cards: Vec<ModalCard>,
    pub strategy_cards: Vec<ModalCard>,
    pub halo_cards: Vec<ModalCard>,
    pub tea_break_options: Vec<TeaBreakOption>,
    pub chimera_options: Vec<ChimeraOption>,
    pub encounter_tiers: Vec<EncounterTier>,
    pub difficulties: HashMap<String, DifficultyConfig>,

    // Economy & pool config
    pub initial_level: u8,
    pub max_level: u8,
    pub max_hp: i32,
    pub refresh_cost: i32,
    pub buy_exp_cost: i32,
    pub buy_exp_gain: i32,
    pub natural_exp_per_round: i32,
    pub interest_step: i32,
    pub interest_per_step: i32,
    pub interest_max_bonus: i32,
    pub pop_by_level: [u8; 12],
    pub exp_to_next: [i32; 12], // 0 means max level
    pub sell_refund: [[i32; 4]; 6], // [cost][star]
    pub level_cost_odds: [[f64; 6]; 12], // [level][cost 1..=5]
    pub copies_by_cost: [u16; 6],
    pub group_caps: Vec<u16>, // per source_group_id
    pub chars_by_cost: [Vec<u8>; 6],
    pub shop_slots: usize,
    pub crystal_drop_independent: bool,
    pub supply_option_count: usize,
    pub env_choices: usize,
    pub strategy_choices: usize,
    pub halo_choices: usize,
    pub chimera_choices: usize,
    pub halo_refresh_cost: i32,
    pub cost_stat_dps: [f64; 6],
    pub cost_stat_ehp: [f64; 6],
    pub combat_sigma: f64,
    pub enemy_global_scale: f64,

    // Precomputed agent static partner/conditional masks
    pub default_cp_mask: Vec<u64>,     // [carry_id] -> partner mask
    pub default_cp_rev_mask: Vec<u64>, // [partner_id] -> carry mask
    pub default_cs_mask: Vec<u64>,     // [sup_id] -> target carry mask
    pub default_cs_rev_mask: Vec<u64>, // [carry_id] -> conditional support mask

    // Guide prior precomputed tables:
    // Indexed by ally_id * (n_chars + 1) + carry_slot (where carry_slot == n_chars means no carry)
    pub gp_universality: Vec<f64>,
    pub gp_universal_threshold: f64,
    /// `gp_carry_ally_pmi[carry * n_chars + ally]` (NaN if absent)
    pub gp_carry_ally_pmi: Vec<f64>,
    /// `gp_bond_ally_pmi[bond * n_chars + ally]` (NaN if absent)
    pub gp_bond_ally_pmi: Vec<f64>,
    pub gp_has_prior: bool,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct PolicyDna {
    pub buy_threshold: f64,
    pub main_bond_bonus: f64,
    pub secondary_bond_bonus: f64,
    pub carry_role_bonus: f64,
    pub missing_role_bonus: f64,
    pub pair_upgrade_bonus: f64,
    pub high_cost_late_bonus: f64,
    pub partner_binding_bonus: f64,
    pub partner_prior_weight: f64,
    pub unrelated_carry_penalty: f64,
    pub triad_compat_bonus: f64,
    pub extra_sustain_penalty: f64,
    pub interest_floor_early: f64,
    pub interest_floor_mid: f64,
    pub panic_hp_threshold: f64,
    pub exp_aggressiveness: f64,
    pub roll_aggressiveness: f64,
    pub modal_refresh_threshold: f64,
    pub strategy_refresh_threshold: f64,
    pub halo_refresh_threshold: f64,
    pub env_bond_steer_weight: f64,
    pub env_card_prior_weight: f64,
    pub strategy_lineup_synergy_weight: f64,
    pub halo_lineup_synergy_weight: f64,
    pub affix_avoid_weight: f64,
    pub affix_sustain_boost: f64,
    pub affix_equip_urgency: f64,
    pub encounter_high_risk_hp: f64,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct RealismCfg {
    pub name: String,
    pub auto_affix_count: usize,
    pub action_budget_per_round: f64,
    pub shop_ocr_miss_prob: f64,
    pub drag_fail_prob: f64,
    pub modal_ocr_noise_prob: f64,
    pub mineral_miss_prob: f64,
    pub equip_misplace_prob: f64,
    pub enemy_ehp_soft_mult: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BatchRequest {
    pub bundle: CompiledBundle,
    pub seeds: Vec<u64>,
    pub difficulty: String,
    pub dna: PolicyDna,
    pub realism: RealismCfg,
    #[serde(default)]
    pub use_random_baseline: bool,
    #[serde(default)]
    pub initial_hp: i32,
    #[serde(default)]
    pub initial_gold: i32,
    #[serde(default)]
    pub bench_size: usize,
    #[serde(default)]
    pub max_bag_items: usize,
    #[serde(default)]
    pub max_shop_steps_per_round: usize,
    #[serde(default)]
    pub allow_duplicate_deploy: bool,
    #[serde(default)]
    pub fixed_affix_ids: Vec<u16>,
    #[serde(default)]
    pub adventure_effect: Option<EffectDelta>,
    #[serde(default)]
    pub workers: usize,
}


/// Lightweight per-batch job payload for `--serve` persistent worker mode (reuses pre-loaded `CompiledBundle`).
#[derive(Clone, Debug, Default, Deserialize)]
pub struct BatchJob {
    pub seeds: Vec<u64>,
    pub difficulty: String,
    pub dna: PolicyDna,
    pub realism: RealismCfg,
    #[serde(default)]
    pub use_random_baseline: bool,
    #[serde(default)]
    pub initial_hp: i32,
    #[serde(default)]
    pub initial_gold: i32,
    #[serde(default)]
    pub bench_size: usize,
    #[serde(default)]
    pub max_bag_items: usize,
    #[serde(default)]
    pub max_shop_steps_per_round: usize,
    #[serde(default)]
    pub allow_duplicate_deploy: bool,
    #[serde(default)]
    pub fixed_affix_ids: Vec<u16>,
    #[serde(default)]
    pub adventure_effect: Option<EffectDelta>,
    #[serde(default)]
    pub workers: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct BoardUnitSummary {
    pub role_name: String,
    pub cost: u8,
    pub star: u8,
    pub zone: String,
    pub items: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct EpisodeSummary {
    pub seed: u64,
    pub difficulty: String,
    pub cleared: bool,
    pub final_stage: String,
    pub rounds_played: usize,
    pub final_hp: i32,
    pub final_level: u8,
    pub rank_grade: String,
    pub wins: u32,
    pub losses: u32,
    pub main_bond: String,
    pub support_bonds: Vec<String>,
    pub final_board: Vec<BoardUnitSummary>,
    pub final_bonds: HashMap<String, u8>,
    pub three_star_units: Vec<String>,
    pub total_gold_earned: i32,
    pub total_refreshes: u32,
    pub total_exp_buys: u32,
    pub total_crystal_drops: u32,
    pub selected_env: Option<String>,
    pub selected_strategies: Vec<String>,
    pub selected_halos: Vec<(String, String)>,
    pub affixes: Vec<String>,
    pub realism: String,
    pub penalty_stats: HashMap<String, u32>,
    pub pool_delta: i32,
}

#[derive(Clone, Debug, Serialize)]
pub struct BatchMetrics {
    pub episodes: usize,
    pub realism: String,
    pub clear_rate: f64,
    pub sss_rate: f64,
    pub avg_final_hp: f64,
    pub avg_final_level: f64,
    pub avg_wins: f64,
    pub avg_losses: f64,
    pub avg_three_stars: f64,
    pub avg_refreshes: f64,
    pub avg_exp_buys: f64,
    pub fitness_score: f64,
    pub grade_distribution: HashMap<String, usize>,
    pub top_main_bonds: HashMap<String, usize>,
    pub elapsed_sec: f64,
    pub episodes_per_sec: f64,
    pub workers_used: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct BatchResponse {
    pub metrics: BatchMetrics,
    pub summaries: Vec<EpisodeSummary>,
}
