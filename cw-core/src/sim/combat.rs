//! High-speed bitmask implementation of `DualAxisCombatModel`.

use crate::sim::rng::FastRng;
use crate::sim::types::*;

const STAR_DPS_MULT: [f64; 4] = [1.0, 1.00, 1.88, 3.40];
const STAR_EHP_MULT: [f64; 4] = [1.0, 1.00, 1.80, 3.15];
const THREE_STAR_DPS_BY_COST: [f64; 6] = [4.55, 4.55, 4.05, 3.65, 3.40, 3.40];
const THREE_STAR_EHP_BY_COST: [f64; 6] = [3.90, 3.90, 3.55, 3.30, 3.15, 3.15];
const SUPPORT_STAR_AMP: [f64; 4] = [1.0, 1.00, 1.28, 1.68];
const SUSTAIN_EHP_STRUCTURAL: f64 = 1.45;
const SUPPORT_DPS_STRUCTURAL: f64 = 0.89;
const SUPPORT_AMP_BASE: f64 = 0.088;
const SUPPORT_AMP_PER_COST: f64 = 0.016;
const SUSTAIN_DPS_STRUCTURAL: f64 = 0.72;
const TIER_TOTAL_DPS_CAP: f64 = 6.0;
const TIER_TOTAL_EHP_CAP: f64 = 4.0;
const TIER_BOND_SUPPRESS: f64 = 0.5;
const BOND_BREAK_SCALE: [f64; 4] = [0.85, 0.85, 0.58, 0.44];
const SURVIVAL_GAMMA_BASE: f64 = 1.35;
const SURVIVAL_GAMMA_RAMP: f64 = 0.55;
const SURVIVAL_WIPE_GATE: f64 = 0.55;
const SURVIVAL_WIPE_EXP: f64 = 0.80;
const SURVIVAL_SF_FLOOR: f64 = 0.06;
const SURVIVAL_DOMINANCE_BONUS: f64 = 0.05;
const SURVIVAL_SF_CAP: f64 = 1.06;
const BOSS_COUNTER_BOND_BONUS: f64 = 0.04;
const BOSS_COUNTER_ROLE_BONUS: f64 = 0.02;
const BOSS_COUNTER_DPS_CAP: f64 = 0.12;
const BOSS_COUNTER_DPS_FLOOR: f64 = -0.10;

/// Compact in-game unit stored on field or bench (Copy-friendly small struct, zero heap allocs).
#[derive(Clone, Debug)]
pub struct Unit {
    pub uid: u32,
    pub role_id: u8,
    pub cost: u8,
    pub star: u8,
    pub zone: u8, // 0=front, 1=back, 2=bench
    pub slot_idx: u8,
    pub items: [u16; 3],
    pub item_len: u8,
    pub emblem_bond_mask: u64,
}

impl Unit {
    #[inline(always)]
    pub fn copies_consumed(&self) -> u16 {
        if self.star >= 3 {
            9
        } else if self.star == 2 {
            3
        } else {
            1
        }
    }

    #[inline(always)]
    pub fn effective_bonds(&self, bundle: &CompiledBundle) -> u64 {
        bundle.chars[self.role_id as usize].bond_mask | self.emblem_bond_mask
    }

    #[inline(always)]
    pub fn items_slice(&self) -> &[u16] {
        &self.items[..self.item_len as usize]
    }
}

#[derive(Clone, Debug)]
pub struct ActiveModifiers {
    pub extra_pop: i32,
    pub interest_cap_delta: i32,
    pub round_gold_bonus: i32,
    pub refresh_cost_delta: i32,
    pub free_refreshes_banked: i32,
    pub team_dps_mult: f64,
    pub team_ehp_mult: f64,
    pub team_power_mult: f64,
    pub enemy_hp_mult: f64,
    pub enemy_ehp_soft_mult: f64,
    pub enemy_atk_mult: f64,
    pub enemy_speed_pct: f64,
    pub plane_enemy_mults: [f64; 4],
    pub boss_enemy_mult: f64,
    pub non_boss_enemy_mult: f64,
    pub countdown_delta_pct: f64,
    pub combat_countdown_delta_pct: f64,
    pub boss_countdown_delta_pct: f64,
    pub hp_loss_mult: f64,
    pub selected_env_id: Option<u16>,
    pub selected_strategy_ids: Vec<u16>,
    pub selected_halos: Vec<(u16, u8)>, // (halo_card_id, target_role_id)
    pub bond_power_mults: [f64; MAX_BONDS],
    pub env_focus_mask: u64,
    pub active_affix_ids: Vec<u16>,
}

impl Default for ActiveModifiers {
    fn default() -> Self {
        Self {
            extra_pop: 0,
            interest_cap_delta: 0,
            round_gold_bonus: 0,
            refresh_cost_delta: 0,
            free_refreshes_banked: 0,
            team_dps_mult: 1.0,
            team_ehp_mult: 1.0,
            team_power_mult: 1.0,
            enemy_hp_mult: 1.0,
            enemy_ehp_soft_mult: 1.0,
            enemy_atk_mult: 1.0,
            enemy_speed_pct: 0.0,
            plane_enemy_mults: [1.0; 4],
            boss_enemy_mult: 1.0,
            non_boss_enemy_mult: 1.0,
            countdown_delta_pct: 0.0,
            combat_countdown_delta_pct: 0.0,
            boss_countdown_delta_pct: 0.0,
            hp_loss_mult: 1.0,
            selected_env_id: None,
            selected_strategy_ids: Vec::new(),
            selected_halos: Vec::new(),
            bond_power_mults: [1.0; MAX_BONDS],
            env_focus_mask: 0,
            active_affix_ids: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BattleOutcome {
    pub won: bool,
    pub hp_loss: i32,
}

#[inline]
pub fn compute_active_bonds(bundle: &CompiledBundle, field: &[Unit]) -> [u8; MAX_BONDS] {
    let mut counts = [0u8; MAX_BONDS];
    let mut seen_roles: u64 = 0;
    for u in field {
        let bit = 1u64 << u.role_id;
        if (seen_roles & bit) != 0 {
            continue;
        }
        seen_roles |= bit;
        let mut mask = u.effective_bonds(bundle);
        while mask != 0 {
            let b = mask.trailing_zeros() as usize;
            counts[b] += 1;
            mask &= mask - 1;
        }
    }
    counts
}

#[inline]
pub fn is_defensive_or_support_item(
    bundle: &CompiledBundle,
    item_id: u16,
    role_id: u8,
    eff_bonds: u64,
) -> bool {
    let it = &bundle.items[item_id as usize];
    if (it.flags & (IF_TRASH | IF_DEFENSIVE_SUPPORT)) != 0 {
        return true;
    }
    if (it.flags & IF_CONDITIONAL_TANK) != 0 {
        if (bundle.chars[role_id as usize].flags & CF_HP_DRAIN) == 0 {
            return true;
        }
    }
    if (it.flags & IF_MASK_ITEM) != 0 && eff_bonds != 0 {
        let mut has_mask_path = false;
        let mut m = eff_bonds;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            if bundle.bonds[b].is_mask_path_bond {
                has_mask_path = true;
                break;
            }
            m &= m - 1;
        }
        if !has_mask_path {
            return true;
        }
    }
    false
}

#[inline]
pub fn eval_ally_compat(
    bundle: &CompiledBundle,
    ally_id: u8,
    primary_carry_id: Option<u8>,
    main_bond_id: Option<u8>,
    shares_combat_bond: bool,
    is_sustain: bool,
) -> (u8, f64, f64) {
    // Returns (status, compat_score, bias_gate)
    if !bundle.gp_has_prior {
        return (COMPAT_NEUTRAL, 0.0, 1.0);
    }
    let n = bundle.chars.len();
    let aid = ally_id as usize;
    let u_val = bundle.gp_universality.get(aid).copied().unwrap_or(if is_sustain { 0.55 } else { 0.50 });
    let is_universal = u_val >= bundle.gp_universal_threshold;

    let mut carry_pmi = -999.0f64;
    if let Some(pc) = primary_carry_id {
        let idx = (pc as usize) * n + aid;
        if let Some(&v) = bundle.gp_carry_ally_pmi.get(idx) {
            carry_pmi = v;
        }
    }
    let mut bond_pmi = -999.0f64;
    if let Some(mb) = main_bond_id {
        let idx = (mb as usize) * n + aid;
        if let Some(&v) = bundle.gp_bond_ally_pmi.get(idx) {
            bond_pmi = v;
        }
    }

    let (pmi, has_pmi) = match (carry_pmi > -99.0, bond_pmi > -99.0) {
        (true, true) => (carry_pmi * 0.72 + bond_pmi * 0.28, true),
        (true, false) => (carry_pmi, true),
        (false, true) => (bond_pmi, true),
        (false, false) => (0.0, false),
    };

    if is_universal {
        let compat = (0.35 + 0.65 * u_val).min(1.0);
        return (COMPAT_UNIVERSAL, compat, 1.0);
    }
    if shares_combat_bond {
        let compat = if has_pmi { pmi.clamp(0.10, 1.0) } else { 0.35 };
        return (COMPAT_MATCHED, compat, 1.0);
    }
    if has_pmi {
        if pmi >= 0.30 {
            return (COMPAT_MATCHED, pmi.min(1.0), 1.0);
        }
        if pmi <= -0.15 {
            let gate = (0.20 + 0.55 * u_val).clamp(0.15, 0.75);
            return (COMPAT_MISMATCH, pmi.max(-1.0), gate);
        }
    }
    if primary_carry_id.is_some() || main_bond_id.is_some() {
        if u_val < 0.42 && !is_sustain {
            let gate = (0.25 + 0.70 * u_val).clamp(0.20, 0.80);
            return (COMPAT_MISMATCH, -0.35, gate);
        }
        let gate = (0.45 + 0.65 * u_val).clamp(0.45, 1.0);
        return (COMPAT_NEUTRAL, 0.0, gate);
    }
    (COMPAT_NEUTRAL, 0.0, 1.0)
}

#[inline]
fn count_fit_offensive(bundle: &CompiledBundle, u: &Unit) -> u8 {
    let ch = &bundle.chars[u.role_id as usize];
    let eff_bonds = u.effective_bonds(bundle);
    let mut cnt = 0u8;
    for &it_id in u.items_slice() {
        let it = &bundle.items[it_id as usize];
        if (it.flags & (IF_BASIC | IF_EMBLEM | IF_TRASH)) != 0 {
            continue;
        }
        let in_rec = ch.rec_item_ids.contains(&it_id);
        let row_bad = (u.zone == ROW_FRONT && (it.flags & IF_BACK_ONLY) != 0)
            || (u.zone == ROW_BACK && (it.flags & IF_FRONT_ONLY) != 0);
        if !in_rec && (is_defensive_or_support_item(bundle, it_id, u.role_id, eff_bonds) || row_bad)
        {
            continue;
        }
        cnt += 1;
    }
    cnt
}

pub fn select_primary_carry(
    bundle: &CompiledBundle,
    field: &[Unit],
    halo_mask: u64,
    plane: u8,
) -> Option<usize> {
    let mut best_idx: Option<usize> = None;
    let mut best_key = (0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8);
    for (i, u) in field.iter().enumerate() {
        let ch = &bundle.chars[u.role_id as usize];
        if (ch.flags & CF_CARRY) == 0 {
            continue;
        }
        let in_halo = u8::from((halo_mask & (1u64 << u.role_id)) != 0);
        let is_pure = u8::from((ch.flags & CF_PURE_CARRY) != 0);
        let fit_off = count_fit_offensive(bundle, u);
        let viable_late = u8::from(plane >= 2 && (ch.flags & CF_VIABLE_LATE) != 0);
        let key = (in_halo, is_pure, fit_off, u.star, u.cost, u.item_len, viable_late);
        if best_idx.is_none() || key > best_key {
            best_idx = Some(i);
            best_key = key;
        }
    }
    best_idx
}

#[inline]
fn survival_collapse_factor(t_clear: f64, t_survive: f64) -> f64 {
    let tc = t_clear.max(1e-6);
    let ts = t_survive.max(0.0);
    let s = ts / tc;
    if s >= 1.0 {
        let sf = 1.0 + SURVIVAL_DOMINANCE_BONUS * (0.9 * (s - 1.0)).tanh();
        return sf.min(SURVIVAL_SF_CAP);
    }
    let gamma = SURVIVAL_GAMMA_BASE + SURVIVAL_GAMMA_RAMP * (1.0 - s);
    let mut sf = s.powf(gamma);
    if s < SURVIVAL_WIPE_GATE {
        sf *= (s / SURVIVAL_WIPE_GATE).powf(SURVIVAL_WIPE_EXP);
    }
    sf.max(SURVIVAL_SF_FLOOR)
}

#[inline]
fn compute_bond_tier_bonus(
    bundle: &CompiledBundle,
    active_bonds: &[u8; MAX_BONDS],
    plane: u8,
) -> (f64, f64) {
    let pk = (plane as usize).clamp(1, 3);
    let mut dps_bonus = 0.0;
    let mut ehp_bonus = 0.0;
    for (b_idx, bd) in bundle.bonds.iter().enumerate() {
        let cnt = active_bonds[b_idx];
        if cnt == 0 || bd.tiers.is_empty() {
            continue;
        }
        let mut best_ti: Option<usize> = None;
        for (ti, &req) in bd.tiers.iter().enumerate() {
            if cnt >= req {
                best_ti = Some(ti);
            }
        }
        if let Some(ti) = best_ti {
            let mut sd = bd.tier_dps[ti];
            let se = bd.tier_ehp[ti];
            if bd.is_break_bond {
                sd *= BOND_BREAK_SCALE[pk];
            }
            dps_bonus += sd;
            ehp_bonus += se;
        }
    }
    (
        1.0 + dps_bonus.min(TIER_TOTAL_DPS_CAP),
        1.0 + ehp_bonus.min(TIER_TOTAL_EHP_CAP),
    )
}

pub fn resolve_battle(
    bundle: &CompiledBundle,
    stage: &StageData,
    difficulty: &DifficultyConfig,
    field: &[Unit],
    modifiers: &ActiveModifiers,
    rng: &mut FastRng,
    extra_enemy_mult: f64,
    bag_item_count: usize,
    round_index: usize,
) -> BattleOutcome {
    let plane = stage.plane;
    let active_bonds = compute_active_bonds(bundle, field);

    let mut team_dps = 0.0;
    let mut team_ehp = 0.0;

    if !field.is_empty() {
        let mut halo_mask: u64 = 0;
        for &(_, target_role) in &modifiers.selected_halos {
            halo_mask |= 1u64 << target_role;
        }
        let primary_idx = select_primary_carry(bundle, field, halo_mask, plane);
        let pc_zone: u8 = primary_idx.map(|i| field[i].zone).unwrap_or(ROW_BACK);
        let (pc_uid, pc_role, pc_combat_mask, pc_mech_mask) = match primary_idx {
            Some(idx) => {
                let u = &field[idx];
                let eff = u.effective_bonds(bundle);
                let mut cb = 0u64;
                let mut mb = 0u64;
                let mut m = eff;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    let bf = bundle.bonds[b].flags;
                    if (bf & BF_NON_COMBAT_SHARED) == 0 {
                        cb |= 1u64 << b;
                    }
                    if (bf & BF_MECHANISM) != 0 {
                        mb |= 1u64 << b;
                    }
                    m &= m - 1;
                }
                (Some(u.uid), Some(u.role_id), cb, mb)
            }
            None => (None, None, 0u64, 0u64),
        };

        // Dominant combat bond
        let mut dominant_bond: Option<u8> = None;
        let mut dom_key = (0u8, 0u8);
        for (b_idx, bd) in bundle.bonds.iter().enumerate() {
            let cnt = active_bonds[b_idx];
            if cnt == 0 || (bd.flags & (BF_NON_COMBAT_SHARED | BF_TRAP)) != 0 {
                continue;
            }
            let in_pc_mech = u8::from((pc_mech_mask & (1u64 << b_idx)) != 0);
            let k = (cnt, in_pc_mech);
            if dominant_bond.is_none() || k >= dom_key {
                dominant_bond = Some(b_idx as u8);
                dom_key = k;
            }
        }
        if dominant_bond.is_none() && pc_mech_mask != 0 {
            dominant_bond = Some(pc_mech_mask.trailing_zeros() as u8);
        }

        // Specialist carry bonus & unmatched specialists (indexed by field position, max 16)
        let mut spec_carry_bonus = [0.0f64; 24];
        let mut unmatched_spec = 0u32;
        for (si, sup) in field.iter().enumerate() {
            let Some(rule) = &bundle.chars[sup.role_id as usize].specialist else {
                continue;
            };
            let mut best_ci: Option<usize> = None;
            let mut best_ck = (0u8, 0u8, 0u8, 0u8, 0u32);
            for (ci, cand) in field.iter().enumerate() {
                if cand.uid == sup.uid || (rule.targets_mask & (1u64 << cand.role_id)) == 0 {
                    continue;
                }
                let is_pc = u8::from(pc_uid == Some(cand.uid));
                let k = (is_pc, cand.star, cand.item_len, cand.cost, cand.uid);
                if best_ci.is_none() || k > best_ck {
                    best_ci = Some(ci);
                    best_ck = k;
                }
            }
            if let Some(ci) = best_ci {
                let st = (sup.star as usize).clamp(1, 3);
                let mut bonus = rule.carry_dps_bonus_by_star[st];
                if rule.sig_target_id >= 0 && field[ci].role_id as i16 == rule.sig_target_id {
                    bonus += rule.sig_bonus;
                }
                if ci < 24 {
                    spec_carry_bonus[ci] += bonus;
                }
            } else if si < 32 {
                unmatched_spec |= 1u32 << si;
            }
        }

        let mut raw_dps = 0.0f64;
        let mut raw_ehp = 0.0f64;
        let mut support_amp_sum = 0.0f64;
        let mut has_carry = false;
        let mut has_support = false;
        let mut has_sustain = false;
        let mut front_count = 0u32;
        let mut unrelated_pure_carry_count = 0u32;
        let mut unrelated_heavy_carry_count = 0u32;
        let mut front_subcarry_hijack_count = 0u32;
        let mut extra_hybrid_carry_count = 0u32;
        let mut primary_fit_offensive_adv = 0u32;
        let mut primary_basic_comp = 0u32;
        let mut primary_carry_star = 0u8;
        let mut primary_carry_cost = 0u8;
        let mut compatible_support_hits = 0u32;
        let mut compatible_sustain_hits = 0u32;
        let mut team_vuln_aura_active = false;

        // Sustain entries: (u_ehp, sus_amp, is_compat, is_shield)
        let mut sustain_entries: [(f64, f64, bool, bool); 16] = [(0.0, 0.0, false, false); 16];
        let mut sustain_len = 0usize;

        let aha_bond_cnt = bundle
            .bonds
            .iter()
            .position(|b| b.is_aha_bond)
            .map(|i| active_bonds[i])
            .unwrap_or(0);
        let break_bond_id = bundle.bonds.iter().position(|b| b.is_break_bond);

        for (ui, u) in field.iter().enumerate() {
            let ch = &bundle.chars[u.role_id as usize];
            let c = (u.cost as usize).clamp(1, 5);
            let st = (u.star as usize).clamp(1, 3);
            let is_carry = (ch.flags & CF_CARRY) != 0;
            let is_support = (ch.flags & CF_SUPPORT) != 0;
            let is_sustain = (ch.flags & CF_SUSTAIN) != 0;
            let is_pure_carry = (ch.flags & CF_PURE_CARRY) != 0;
            let is_viable_carry = (ch.flags & CF_VIABLE_LATE) != 0;
            let is_universal_sup = (ch.flags & CF_UNIVERSAL_SUPPORT) != 0;

            has_carry |= is_carry;
            has_support |= is_support;
            has_sustain |= is_sustain;
            if u.zone == ROW_FRONT {
                front_count += 1;
            }

            let star_dps_m = if st >= 3 {
                THREE_STAR_DPS_BY_COST[c]
            } else {
                STAR_DPS_MULT[st]
            };
            let star_ehp_m = if st >= 3 {
                THREE_STAR_EHP_BY_COST[c]
            } else {
                STAR_EHP_MULT[st]
            };

            let mut base_score = ch.base_score;
            if (ch.flags & CF_AHA) != 0 && aha_bond_cnt >= 2 && ch.aha_bond_override_score > base_score
            {
                base_score = ch.aha_bond_override_score;
            }
            let base_dps_u = if base_score > 0.0 {
                base_score
            } else {
                bundle.cost_stat_dps[c] * ch.dps_factor
            };
            let base_ehp_u = bundle.cost_stat_ehp[c] * ch.ehp_factor;
            let mut u_dps = base_dps_u * star_dps_m;
            let mut u_ehp = base_ehp_u * star_ehp_m;

            let eff_bonds = u.effective_bonds(bundle);
            let u_cb = ch.combat_bond_mask | (u.emblem_bond_mask & !bundle.bonds.iter().enumerate().fold(0u64, |acc, (i, b)| if (b.flags & BF_NON_COMBAT_SHARED) != 0 { acc | (1u64 << i) } else { acc }));
            let u_mb = ch.mech_bond_mask | (u.emblem_bond_mask & bundle.bonds.iter().enumerate().fold(0u64, |acc, (i, b)| if (b.flags & BF_MECHANISM) != 0 { acc | (1u64 << i) } else { acc }));
            let shares_carry_bond = pc_combat_mask != 0 && (u_cb & pc_combat_mask) != 0;
            let shares_carry_mech = pc_mech_mask != 0 && (u_mb & pc_mech_mask) != 0;

            let is_primary_carry = pc_uid == Some(u.uid);
            let is_extra_pure_carry = is_pure_carry && pc_uid.is_some() && !is_primary_carry;
            let is_front_subcarry_hijack = is_extra_pure_carry
                && pc_zone == ROW_FRONT
                && ch.preferred_row == ROW_BOTH
                && u.zone == ROW_FRONT;
            if is_front_subcarry_hijack {
                front_subcarry_hijack_count += 1;
            }
            let is_extra_hybrid_carry =
                is_carry && !is_pure_carry && pc_uid.is_some() && !is_primary_carry;
            let is_unmatched_spec = ui < 32 && (unmatched_spec & (1u32 << ui)) != 0;

            if is_primary_carry {
                u_dps *= if is_viable_carry {
                    if is_pure_carry { 1.48 } else { 1.24 }
                } else if is_pure_carry {
                    1.35
                } else {
                    1.20
                };
                primary_carry_star = u.star;
                primary_carry_cost = u.cost;
            } else if is_extra_pure_carry {
                if shares_carry_mech {
                    u_dps *= if plane == 1 {
                        0.95
                    } else if plane == 2 {
                        0.92
                    } else {
                        0.88
                    };
                } else {
                    unrelated_pure_carry_count += 1;
                    let u_adv_cnt = u
                        .items_slice()
                        .iter()
                        .filter(|&&it| (bundle.items[it as usize].flags & (IF_BASIC | IF_TRASH)) == 0)
                        .count();
                    let front_ok = (ch.flags & CF_HP_DRAIN) != 0;
                    if u_adv_cnt > 0 || (u.zone == ROW_FRONT && !front_ok) {
                        unrelated_heavy_carry_count += 1;
                    }
                    u_dps *= if plane == 1 {
                        0.72
                    } else if plane == 2 {
                        0.50
                    } else {
                        0.36
                    };
                    if plane >= 2 {
                        u_ehp *= 0.88;
                    }
                }
            } else if is_extra_hybrid_carry {
                extra_hybrid_carry_count += 1;
                let (status, _, _) = eval_ally_compat(
                    bundle,
                    u.role_id,
                    pc_role,
                    dominant_bond,
                    shares_carry_bond,
                    is_sustain,
                );
                u_dps *= if shares_carry_bond { 0.84 } else { 0.68 };
                let mut sup_amp_h =
                    (SUPPORT_AMP_BASE * 0.62 + SUPPORT_AMP_PER_COST * 0.72 * (c as f64))
                        * SUPPORT_STAR_AMP[st];
                if is_unmatched_spec {
                    let rule = ch.specialist.as_ref().unwrap();
                    sup_amp_h *= rule.unmatched_support_mult;
                    u_dps *= rule.unmatched_dps_mult;
                } else if status == COMPAT_MISMATCH {
                    sup_amp_h *= 0.42;
                    u_dps *= 0.76;
                } else if status == COMPAT_UNIVERSAL {
                    sup_amp_h *= 1.06;
                    compatible_support_hits += 1;
                } else if shares_carry_bond
                    || status == COMPAT_MATCHED
                    || is_universal_sup
                    || ch.specialist.is_some()
                {
                    sup_amp_h *= 1.08;
                    compatible_support_hits += 1;
                } else {
                    sup_amp_h *= 0.58;
                }
                support_amp_sum += sup_amp_h;
            } else if is_carry {
                u_dps *= 1.20;
            } else if is_sustain {
                u_dps *= SUSTAIN_DPS_STRUCTURAL;
                u_ehp *= SUSTAIN_EHP_STRUCTURAL;
            } else if is_support {
                u_dps *= SUPPORT_DPS_STRUCTURAL;
                let mut sup_amp =
                    (SUPPORT_AMP_BASE + SUPPORT_AMP_PER_COST * (c as f64)) * SUPPORT_STAR_AMP[st];
                let (status, _, _) = eval_ally_compat(
                    bundle,
                    u.role_id,
                    pc_role,
                    dominant_bond,
                    shares_carry_bond,
                    false,
                );
                if is_unmatched_spec {
                    let rule = ch.specialist.as_ref().unwrap();
                    sup_amp *= rule.unmatched_support_mult;
                    u_dps *= rule.unmatched_dps_mult;
                } else if pc_uid.is_some() {
                    if status == COMPAT_MISMATCH {
                        sup_amp *= 0.38;
                        u_dps *= 0.72;
                    } else if ch.specialist.is_some() || shares_carry_bond {
                        sup_amp *= 1.14;
                        compatible_support_hits += 1;
                    } else if status == COMPAT_MATCHED {
                        sup_amp *= 1.08;
                        compatible_support_hits += 1;
                    } else if status == COMPAT_UNIVERSAL || is_universal_sup {
                        sup_amp *= 1.06;
                        compatible_support_hits += 1;
                    } else {
                        sup_amp *= 0.65;
                    }
                }
                support_amp_sum += sup_amp;
            }

            if ui < 24 && spec_carry_bonus[ui] > 0.0 {
                u_dps *= 1.0 + spec_carry_bonus[ui];
            }
            if is_carry {
                if let Some(bb) = break_bond_id {
                    if (eff_bonds & (1u64 << bb)) != 0 {
                        if plane == 2 {
                            u_dps *= 0.85;
                        } else if plane >= 3 {
                            u_dps *= 0.70;
                        }
                    }
                }
                if !is_viable_carry {
                    u_dps *= if plane == 1 {
                        0.94
                    } else if plane == 2 {
                        if is_primary_carry { 0.92 } else { 0.94 }
                    } else if is_primary_carry {
                        0.88
                    } else {
                        0.92
                    };
                }
            }
            if ch.preferred_row != ROW_BOTH && u.zone <= ROW_BACK && u.zone != ch.preferred_row {
                u_dps *= 0.86;
                u_ehp *= 0.88;
            } else if u.zone == ROW_FRONT && !is_front_subcarry_hijack {
                u_ehp *= 1.15;
            }

            // Equipment evaluation
            let mut adv_cnt = 0u32;
            let mut fit_adv_cnt = 0u32;
            let mut mismatch_adv_cnt = 0u32;
            let mut emblem_cnt = 0u32;
            let mut sup_fit_cnt = 0u32;
            let mut bis_cnt = 0u32;
            let mut comp_cnt = 0u32;
            for &it_id in u.items_slice() {
                let it = &bundle.items[it_id as usize];
                if (it.flags & IF_TRASH) != 0 {
                    continue;
                }
                if (it.flags & IF_BASIC) != 0 {
                    comp_cnt += 1;
                    continue;
                }
                if (it.flags & IF_EMBLEM) != 0 {
                    emblem_cnt += 1;
                    continue;
                }
                adv_cnt += 1;
                if (it.flags & IF_VULN_AURA) != 0 {
                    if !team_vuln_aura_active {
                        team_vuln_aura_active = true;
                        support_amp_sum += 0.12;
                    }
                    continue;
                }
                let in_rec = ch.rec_item_ids.contains(&it_id);
                if in_rec {
                    bis_cnt += 1;
                }
                let row_mismatch = (u.zone == ROW_FRONT && (it.flags & IF_BACK_ONLY) != 0)
                    || (u.zone == ROW_BACK && (it.flags & IF_FRONT_ONLY) != 0);
                let def_sup = is_defensive_or_support_item(bundle, it_id, u.role_id, eff_bonds);
                if is_carry && !in_rec && (def_sup || row_mismatch) {
                    mismatch_adv_cnt += 1;
                } else {
                    fit_adv_cnt += 1;
                    if def_sup {
                        sup_fit_cnt += 1;
                    }
                }
            }

            let (eq_dps, eq_ehp) = if is_primary_carry {
                primary_fit_offensive_adv = fit_adv_cnt;
                primary_basic_comp = comp_cnt;
                let extra_pair = if fit_adv_cnt > 1 {
                    (fit_adv_cnt * (fit_adv_cnt - 1)) as f64
                } else {
                    0.0
                };
                (
                    1.0 + 0.38 * (fit_adv_cnt as f64)
                        + 0.12 * extra_pair
                        + 0.04 * (mismatch_adv_cnt as f64)
                        + 0.09 * (bis_cnt as f64)
                        + 0.07 * (comp_cnt as f64),
                    1.0 + 0.08 * (adv_cnt as f64)
                        + 0.05 * (emblem_cnt as f64)
                        + 0.03 * (comp_cnt as f64),
                )
            } else if is_carry {
                (
                    1.0 + 0.22 * (fit_adv_cnt as f64)
                        + 0.04 * (mismatch_adv_cnt as f64)
                        + 0.05 * (bis_cnt as f64)
                        + 0.05 * (comp_cnt as f64),
                    1.0 + 0.10 * (adv_cnt as f64)
                        + 0.05 * (emblem_cnt as f64)
                        + 0.04 * (comp_cnt as f64),
                )
            } else if is_sustain {
                (
                    1.0 + 0.08 * (adv_cnt as f64) + 0.03 * (comp_cnt as f64),
                    1.0 + 0.28 * (adv_cnt as f64)
                        + 0.08 * (sup_fit_cnt as f64)
                        + 0.08 * (bis_cnt as f64)
                        + 0.06 * (emblem_cnt as f64)
                        + 0.07 * (comp_cnt as f64),
                )
            } else {
                if adv_cnt > 0 {
                    support_amp_sum += 0.045 * (adv_cnt as f64) + 0.035 * (sup_fit_cnt as f64);
                }
                (
                    1.0 + 0.14 * (adv_cnt as f64) + 0.05 * (comp_cnt as f64),
                    1.0 + 0.14 * (adv_cnt as f64)
                        + 0.06 * (emblem_cnt as f64)
                        + 0.04 * (comp_cnt as f64),
                )
            };
            u_dps *= eq_dps;
            u_ehp *= eq_ehp;

            if (halo_mask & (1u64 << u.role_id)) != 0 {
                u_dps *= if is_carry { 1.24 } else { 1.12 };
                u_ehp *= 1.16;
            }

            if is_sustain {
                let is_sus_compat = match pc_role {
                    Some(pcr) => {
                        shares_carry_bond
                            || ch
                                .specialist
                                .as_ref()
                                .map(|r| (r.targets_mask & (1u64 << pcr)) != 0)
                                .unwrap_or(false)
                    }
                    None => false,
                };
                if is_sus_compat {
                    compatible_sustain_hits += 1;
                }
                let mut sus_amp = 0.0;
                if is_support {
                    sus_amp = (0.042 + 0.009 * (c as f64)) * SUPPORT_STAR_AMP[st];
                    if is_unmatched_spec {
                        sus_amp *= ch.specialist.as_ref().unwrap().unmatched_support_mult;
                    }
                }
                let is_shield = (ch.flags & CF_SHIELD) != 0;
                if sustain_len < 16 {
                    sustain_entries[sustain_len] = (u_ehp, sus_amp, is_sus_compat, is_shield);
                    sustain_len += 1;
                }
                raw_dps += u_dps;
            } else {
                raw_dps += u_dps;
                raw_ehp += u_ehp;
            }
        }

        // Sustain stacking
        let mut sustain_overstack_dps_mult = 1.0;
        if sustain_len > 0 {
            sustain_entries[..sustain_len].sort_by(|a, b| {
                b.2.cmp(&a.2)
                    .then_with(|| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal))
            });
            let first_shield = sustain_entries[0].3;
            for (s_idx, &(s_ehp, s_amp, _, s_shield)) in sustain_entries[..sustain_len].iter().enumerate() {
                if s_idx == 0 {
                    raw_ehp += s_ehp;
                    support_amp_sum += s_amp;
                } else if s_idx == 1 {
                    let hetero = s_shield != first_shield;
                    raw_ehp += s_ehp * if hetero { 0.84 } else { 0.68 };
                    support_amp_sum += s_amp * if hetero { 0.75 } else { 0.55 };
                } else {
                    raw_ehp += s_ehp * 0.36;
                    support_amp_sum += s_amp * 0.15;
                }
            }
            if sustain_len >= 3 && plane >= 2 {
                sustain_overstack_dps_mult = (0.92 - 0.06 * ((sustain_len - 3) as f64)).max(0.78);
            }
        }

        let support_amp_mult = if has_carry {
            1.0 + support_amp_sum.min(0.75)
        } else {
            1.0 + (support_amp_sum * 0.4).min(0.22)
        };
        let mut carry_crowding_mult = 1.0;
        if unrelated_heavy_carry_count > 0 {
            let per_h: f64 = if plane == 1 { 0.95 } else if plane == 2 { 0.89 } else { 0.84 };
            carry_crowding_mult *= per_h.powi(unrelated_heavy_carry_count as i32);
        }
        let light_unrel = unrelated_pure_carry_count.saturating_sub(unrelated_heavy_carry_count);
        if light_unrel > 0 {
            let per_l: f64 = if plane == 1 { 0.99 } else if plane == 2 { 0.96 } else { 0.93 };
            carry_crowding_mult *= per_l.powi(light_unrel as i32);
        }
        if extra_hybrid_carry_count >= 4 && plane >= 2 {
            let base: f64 = if plane == 2 { 0.94 } else { 0.90 };
            carry_crowding_mult *= base.powi((extra_hybrid_carry_count - 3) as i32);
        }
        if front_subcarry_hijack_count > 0 && has_support {
            let per_hijack: f64 = if plane == 1 { 0.96 } else if plane == 2 { 0.92 } else { 0.90 };
            carry_crowding_mult *= per_hijack.powi(front_subcarry_hijack_count as i32);
        }

        let mut carry_gear_readiness_mult = 1.0;
        if pc_uid.is_some() {
            let eff_off = (primary_fit_offensive_adv as f64) + 0.35 * (primary_basic_comp as f64);
            if plane == 2 {
                if eff_off < 1.0 {
                    carry_gear_readiness_mult *= 0.90;
                } else if primary_fit_offensive_adv >= 2 {
                    carry_gear_readiness_mult *= 1.03;
                }
            } else if plane >= 3 {
                if primary_fit_offensive_adv == 0 {
                    carry_gear_readiness_mult *= 0.74;
                } else if primary_fit_offensive_adv == 1 {
                    carry_gear_readiness_mult *= 0.88;
                } else if primary_fit_offensive_adv >= 3 {
                    carry_gear_readiness_mult *= 1.05;
                }
                if primary_carry_star <= 1 {
                    carry_gear_readiness_mult *= 0.84;
                } else if primary_carry_cost <= 2
                    && primary_carry_star < 3
                    && primary_fit_offensive_adv < 2
                {
                    carry_gear_readiness_mult *= 0.88;
                }
            }
        }

        let mut triad_compat_dps_mult = 1.0;
        let mut triad_compat_ehp_mult = 1.0;
        if pc_uid.is_some() {
            if compatible_support_hits > 0 {
                triad_compat_dps_mult *= 1.0 + (0.025 * (compatible_support_hits as f64)).min(0.08);
            }
            if compatible_sustain_hits > 0 {
                triad_compat_ehp_mult *= 1.0 + (0.07 * (compatible_sustain_hits as f64)).min(0.09);
                triad_compat_dps_mult *= 1.0 + (0.03 * (compatible_sustain_hits as f64)).min(0.04);
            }
        }

        let (bond_dps_raw, bond_ehp_raw) = compute_bond_tier_bonus(bundle, &active_bonds, plane);
        let bond_dps_mult = bond_dps_raw.powf(TIER_BOND_SUPPRESS);
        let bond_ehp_mult = bond_ehp_raw.powf(TIER_BOND_SUPPRESS);

        let mut triad_dps_mult = 1.0;
        let mut triad_ehp_mult = 1.0;
        if has_carry && has_support && has_sustain {
            triad_dps_mult = 1.08;
            triad_ehp_mult = 1.12;
        } else {
            if !has_carry {
                triad_dps_mult *= 0.60;
            }
            if !has_sustain {
                if plane >= 3 {
                    triad_ehp_mult *= 0.36;
                    triad_dps_mult *= 0.72;
                } else if plane == 2 {
                    triad_ehp_mult *= 0.55;
                    triad_dps_mult *= 0.85;
                } else {
                    triad_ehp_mult *= 0.85;
                }
            }
            if front_count == 0 && plane >= 2 {
                triad_ehp_mult *= 0.72;
            }
        }

        let mut meta_mult = 1.0;
        if let Some(eid) = modifiers.selected_env_id {
            let ew = bundle.env_cards[eid as usize].weight;
            meta_mult += 0.025 + ((ew - 55.0) / 800.0).clamp(-0.02, 0.055);
        }
        for &sid in &modifiers.selected_strategy_ids {
            let sw = bundle.strategy_cards[sid as usize].weight;
            meta_mult += 0.032 + ((sw - 55.0) / 850.0).clamp(-0.02, 0.055);
        }
        for b_idx in 0..bundle.bonds.len() {
            let bm = modifiers.bond_power_mults[b_idx];
            let cnt = active_bonds[b_idx];
            if cnt >= 2 && bm > 1.0 {
                let sc = (0.55 + 0.15 * ((cnt - 2) as f64)).min(1.0);
                meta_mult *= 1.0 + (bm - 1.0) * sc;
            }
        }
        let field_mask = field.iter().fold(0u64, |acc, u| acc | (1u64 << u.role_id));
        for &(hid, target_role) in &modifiers.selected_halos {
            if (field_mask & (1u64 << target_role)) == 0 {
                continue;
            }
            let hc = &bundle.halo_cards[hid as usize];
            if (hc.flags & (MF_AVOID_CARRY | MF_PREFER_LOW)) != 0 && pc_role == Some(target_role) {
                meta_mult *= 0.86;
                continue;
            }
            let mut fit_bonus = 0.0;
            if (hc.suitable_roles_mask & (1u64 << target_role)) != 0 {
                fit_bonus += 0.045;
            }
            if hc.suitable_bonds_mask != 0 {
                let mut m = hc.suitable_bonds_mask;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    if active_bonds[b] >= 2 {
                        fit_bonus += 0.03;
                        break;
                    }
                    m &= m - 1;
                }
            }
            let qual = ((hc.weight - 55.0) / 850.0).clamp(-0.015, 0.05);
            meta_mult *= 1.0 + qual + fit_bonus;
        }

        team_dps = raw_dps
            * support_amp_mult
            * carry_crowding_mult
            * carry_gear_readiness_mult
            * triad_compat_dps_mult
            * sustain_overstack_dps_mult
            * bond_dps_mult
            * triad_dps_mult
            * meta_mult
            * modifiers.team_dps_mult
            * modifiers.team_power_mult;
        team_ehp = raw_ehp
            * triad_compat_ehp_mult
            * bond_ehp_mult
            * triad_ehp_mult
            * meta_mult
            * modifiers.team_ehp_mult
            * modifiers.team_power_mult;
    }

    // Enemy profile
    let mut base_hp = stage.enemy_hp_base;
    let mut base_dps = stage.enemy_dps_base;
    if stage.node_type == 3 {
        if let Some(boss) = &stage.boss {
            base_hp *= boss.hp_mult.max(1.0).powf(0.5);
            base_dps *= boss.dps_mult.max(1.0).powf(0.5);
        }
    }
    let hp_diff = difficulty.enemy_hp_mult.powf(0.55);
    let atk_diff = difficulty.enemy_atk_mult.powf(0.50);
    let spd_mult = 1.0 + (difficulty.enemy_speed_pct + modifiers.enemy_speed_pct) / 250.0;
    let plane_mult = modifiers.plane_enemy_mults[(plane as usize).clamp(1, 3)];
    let boss_mult = if stage.node_type == 3 {
        modifiers.boss_enemy_mult
    } else {
        modifiers.non_boss_enemy_mult
    };
    let plane_soft_scale = if plane <= 1 { 0.45 } else if plane == 2 { 0.80 } else { 1.0 };
    let soft_ehp_mult = 1.0 + (modifiers.enemy_ehp_soft_mult.max(1.0) - 1.0) * plane_soft_scale;

    let mut enemy_hp = base_hp
        * hp_diff
        * modifiers.enemy_hp_mult
        * soft_ehp_mult
        * plane_mult
        * boss_mult
        * extra_enemy_mult
        * bundle.enemy_global_scale;
    let mut enemy_dps = base_dps
        * atk_diff
        * spd_mult
        * modifiers.enemy_atk_mult
        * plane_mult
        * boss_mult
        * extra_enemy_mult
        * bundle.enemy_global_scale;

    // Affix negative penalties
    let mut affix_cd_delta = 0.0;
    if !modifiers.active_affix_ids.is_empty() && !field.is_empty() {
        let mut start_idx = 0usize;
        for (i, &aid) in modifiers.active_affix_ids.iter().enumerate() {
            if bundle.affixes[aid as usize].is_absorb_left {
                start_idx = i + 1;
                break;
            }
        }
        let disabled_left = if start_idx > 0 { start_idx - 1 } else { 0 };
        let mut dps_m = 1.0;
        let mut ehp_m = 1.0;
        let mut ehp_enemy_m = 1.0;
        let mut edps_enemy_m = 1.0;

        if disabled_left > 0 && stage.node_type == 3 {
            let boss_amp = (0.22 * (disabled_left as f64)).min(0.55);
            ehp_enemy_m *= 1.0 + boss_amp;
            edps_enemy_m *= 1.0 + boss_amp * 0.90;
        }

        let eff_slice = &modifiers.active_affix_ids[start_idx..];
        if !eff_slice.is_empty() {
            let field_mask = field.iter().fold(0u64, |acc, u| acc | (1u64 << u.role_id));
            let mut halo_mask = 0u64;
            for &(_, t) in &modifiers.selected_halos {
                halo_mask |= 1u64 << t;
            }
            let n_units = field.len();
            let mut n_one = 0usize;
            let mut n_three = 0usize;
            let mut has_sus = false;
            let mut total_empty_slots = 0usize;
            for u in field {
                if u.star <= 1 {
                    n_one += 1;
                } else if u.star >= 3 {
                    n_three += 1;
                }
                let ch = &bundle.chars[u.role_id as usize];
                if ch.equip_slots > 0 {
                    total_empty_slots += (ch.equip_slots as usize).saturating_sub(u.item_len as usize);
                }
                if (ch.flags & CF_SUSTAIN) != 0 {
                    has_sus = true;
                }
            }
            let pc_idx = select_primary_carry(bundle, field, halo_mask, plane);
            let pc_row = pc_idx.map(|i| {
                let u = &field[i];
                if u.zone <= ROW_BACK {
                    u.zone
                } else {
                    bundle.chars[u.role_id as usize].preferred_row
                }
            });

            let mut sustain_pressure_hits = 0u32;
            for &aid in eff_slice {
                let af = &bundle.affixes[aid as usize];
                if af.avoid_bonds_mask != 0 || af.avoid_roles_mask != 0 {
                    let mut bond_hit = 0u8;
                    let mut bm = af.avoid_bonds_mask;
                    while bm != 0 {
                        let b = bm.trailing_zeros() as usize;
                        bond_hit = bond_hit.max(active_bonds[b]);
                        bm &= bm - 1;
                    }
                    let role_hit = (af.avoid_roles_mask & field_mask).count_ones();
                    if bond_hit >= 2 || role_hit >= 2 {
                        let sev = 1.0 + 0.12 * (bond_hit.saturating_sub(2) as f64);
                        if af.dps_delta != 0.0 {
                            dps_m *= (1.0 + af.dps_delta * sev).max(0.75);
                        }
                        if af.ehp_delta != 0.0 {
                            ehp_m *= (1.0 + af.ehp_delta * sev).max(0.78);
                        }
                        if af.enemy_dps_delta != 0.0 {
                            edps_enemy_m *= 1.0 + af.enemy_dps_delta * sev;
                        }
                        if af.boss_enemy_dps_delta != 0.0 && (stage.node_type == 3 || stage.node_type == 2) {
                            edps_enemy_m *= 1.0 + af.boss_enemy_dps_delta;
                        }
                        if af.countdown_delta != 0.0 {
                            affix_cd_delta += af.countdown_delta * sev.min(1.35);
                        }
                    } else {
                        dps_m *= 1.02;
                    }
                }
                if af.avoid_carry_row >= 0 {
                    if let Some(pr) = pc_row {
                        if pr as i8 == af.avoid_carry_row {
                            dps_m *= 1.0 + if af.dps_delta != 0.0 { af.dps_delta } else { -0.10 };
                        } else if pr <= ROW_BACK {
                            dps_m *= 1.0 + if af.other_row_relief != 0.0 { af.other_row_relief } else { 0.04 };
                        }
                    }
                }
                if plane >= 2 {
                    let low_ratio = (n_one as f64) / (n_units.max(1) as f64);
                    if af.is_bully_weak {
                        edps_enemy_m *= 1.0 + 0.16 * low_ratio - 0.03 * (1.0 - low_ratio);
                    }
                    if af.is_discriminate {
                        let three_ratio = (n_three as f64) / (n_units.max(1) as f64);
                        dps_m *= 1.0 - 0.12 * low_ratio + 0.06 * three_ratio;
                    }
                    if af.require_full_carry_items {
                        if let Some(pi) = pc_idx {
                            if field[pi].item_len < 3 {
                                dps_m *= 0.89;
                            } else {
                                dps_m *= 1.04;
                            }
                        }
                    }
                    if af.punish_empty_slots {
                        let avg_empty = (total_empty_slots as f64) / (n_units.max(1) as f64);
                        ehp_m *= (1.0 - 0.035 * (avg_empty - 1.2).max(0.0)).max(0.84);
                    }
                }
                if af.punish_idle_bag {
                    let idle = bag_item_count.min(10) as f64;
                    if idle > 0.0 {
                        edps_enemy_m *= 1.0 + 0.025 * idle;
                        ehp_enemy_m *= 1.0 + 0.030 * idle;
                    } else {
                        edps_enemy_m *= 0.97;
                        ehp_enemy_m *= 0.93;
                    }
                }
                if af.is_stage_hog && halo_mask != 0 {
                    if let Some(pi) = pc_idx {
                        if (halo_mask & (1u64 << field[pi].role_id)) != 0 {
                            dps_m *= 1.05;
                        } else {
                            dps_m *= 0.91;
                        }
                    }
                }
                if af.need_sustain {
                    sustain_pressure_hits += 1;
                }
            }
            if sustain_pressure_hits > 0 {
                if !has_sus {
                    ehp_m *= (1.0 - 0.13 * (sustain_pressure_hits.min(2) as f64)).max(0.72);
                } else {
                    ehp_m *= 1.03;
                }
            }
        }
        team_dps = (team_dps * dps_m.clamp(0.68, 1.12)).max(1e-6);
        team_ehp = (team_ehp * ehp_m.clamp(0.68, 1.12)).max(1e-6);
        enemy_hp = (enemy_hp * ehp_enemy_m.clamp(0.90, 1.60)).max(1.0);
        enemy_dps = (enemy_dps * edps_enemy_m.clamp(0.90, 1.60)).max(1.0);
        affix_cd_delta = affix_cd_delta.clamp(-0.18, 0.04);
    }

    // Boss counter multiplier
    if stage.node_type == 3 {
        if let Some(boss) = &stage.boss {
            let field_mask = field.iter().fold(0u64, |acc, u| acc | (1u64 << u.role_id));
            let mut bonus = 0.0;
            let mut m = boss.counter_bonds_mask;
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                if active_bonds[b] >= 2 {
                    bonus += BOSS_COUNTER_BOND_BONUS;
                }
                m &= m - 1;
            }
            bonus += BOSS_COUNTER_ROLE_BONUS * ((boss.counter_roles_mask & field_mask).count_ones() as f64);
            let mut m2 = boss.avoid_bonds_mask;
            while m2 != 0 {
                let b = m2.trailing_zeros() as usize;
                if active_bonds[b] >= 2 {
                    bonus -= BOSS_COUNTER_BOND_BONUS;
                }
                m2 &= m2 - 1;
            }
            bonus -= BOSS_COUNTER_ROLE_BONUS * ((boss.avoid_roles_mask & field_mask).count_ones() as f64);
            if boss.need_healer {
                let has_sus = field.iter().any(|u| (bundle.chars[u.role_id as usize].flags & CF_SUSTAIN) != 0);
                if !has_sus {
                    bonus -= BOSS_COUNTER_BOND_BONUS * 2.0;
                }
            }
            team_dps = (team_dps * (1.0 + bonus.clamp(BOSS_COUNTER_DPS_FLOOR, BOSS_COUNTER_DPS_CAP))).max(1e-6);
        }
    }

    let (clear_time_ratio, win_prob, is_inf) = if team_dps <= 1e-6 || team_ehp <= 1e-6 {
        (3.0, 0.0, true)
    } else {
        let t_clear = enemy_hp / team_dps;
        let t_survive = team_ehp / enemy_dps.max(1.0);
        let sf = survival_collapse_factor(t_clear, t_survive);
        let node_cd_delta = if stage.node_type == 3 {
            modifiers.boss_countdown_delta_pct
        } else {
            modifiers.combat_countdown_delta_pct
        };
        let window = (1.0 + modifiers.countdown_delta_pct + node_cd_delta + affix_cd_delta).max(0.60);
        let ctr = t_clear / (window * sf).max(0.15);
        let z = ((1.0 - ctr) / bundle.combat_sigma).clamp(-12.0, 12.0);
        (ctr, 1.0 / (1.0 + (-z).exp()), false)
    };

    let won = rng.next_f64() < win_prob;
    let hp_loss = if won {
        0
    } else {
        // User-confirmed formula (v2.2):
        // - Base HP loss: 10 (planes 1-2), 15 (plane 3), plus node_num * remaining_enemy_ratio
        // - Boss (node_type == 3) requires >= 33% battle_progress else +20 (x2 on plane 3 => +40)
        // - Encounter (node_type == 2) requires >= 25% battle_progress else +15 (x2 on plane 3 => +30)
        let node_num = (round_index + 1) as f64;
        let remaining_ratio = if is_inf || clear_time_ratio >= 1e6 {
            1.0
        } else {
            (1.0 - 1.0 / clear_time_ratio.max(1.0)).clamp(0.05, 1.0)
        };
        let battle_progress = (1.0 - remaining_ratio).clamp(0.0, 1.0);
        let is_plane3 = plane >= 3;
        let base_loss = if is_plane3 { 15.0 } else { 10.0 };
        let penalty_mult = if is_plane3 { 2.0 } else { 1.0 };
        let low_progress_penalty = if stage.node_type == 3 && battle_progress < 0.33 {
            20.0 * penalty_mult
        } else if stage.node_type == 2 && battle_progress < 0.25 {
            15.0 * penalty_mult
        } else {
            0.0
        };
        let raw = ((base_loss + node_num * remaining_ratio + low_progress_penalty) * modifiers.hp_loss_mult).round() as i32;
        raw.clamp(base_loss as i32, 100)
    };

    BattleOutcome { won, hp_loss }
}
