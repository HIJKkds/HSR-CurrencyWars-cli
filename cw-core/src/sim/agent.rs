//! High-speed bitmask implementation of `HeuristicSelfPlayAgent` and `RandomBaselineAgent`.

use crate::sim::combat::{compute_active_bonds, eval_ally_compat, is_defensive_or_support_item, Unit};
use crate::sim::env::SimEnv;
use crate::sim::types::*;

pub trait SimAgent {
    fn on_match_start(&mut self);
    fn act_prep(&mut self, env: &mut SimEnv<'_>, plane: u8);
    fn should_refresh_modal(&mut self, env: &SimEnv<'_>, kind: u8, opt_ids: &[usize]) -> bool;
    fn choose_modal_idx(&mut self, env: &SimEnv<'_>, kind: u8, opt_ids: &[usize]) -> usize;
    fn choose_supply_idx(&mut self, env: &SimEnv<'_>, opts: &[(Option<u8>, bool, u16)]) -> usize;
    fn want_high_encounter(&self, env: &SimEnv<'_>) -> bool;
    fn choose_halo_target(&self, env: &SimEnv<'_>, card_id: usize) -> u8;
    fn main_bond_id(&self) -> Option<u8>;
}

/// Stack-allocated snapshot of board/roster state within a single prep step.
struct EnvSnap {
    active_bonds: [u8; MAX_BONDS],
    owned_mask: u64,
    three_star_mask: u64,
    copies: [u8; MAX_CHARS],
    missing_mask: u8, // bit 0=carry, bit 1=support, bit 2=sustain
    sustain_count: u8,
    best_sus_role: Option<u8>,
    best_sus_star: u8,
    best_sus_cost: u8,
    owned_has_shield: bool,
    owned_has_healer: bool,
    carry_count: u8,
    halo_mask: u64,
    eff_affix_start: usize,
    pc_role: Option<u8>,
    pc_star: u8,
    pc_cost: u8,
    pc_eff_bonds: u64,
    pc_viable: bool,
}

pub struct HeuristicAgent<'a> {
    pub dna: &'a PolicyDna,
    pub main_bond: Option<u8>,
    pub locked_carry: Option<u8>,
    excluded_equip: [u64; 128], // item_id -> forbidden role_id mask
}

impl<'a> HeuristicAgent<'a> {
    pub fn new(dna: &'a PolicyDna) -> Self {
        Self {
            dna,
            main_bond: None,
            locked_carry: None,
            excluded_equip: [0u64; 128],
        }
    }

    #[inline]
    fn eff_affix_start(env: &SimEnv<'_>) -> usize {
        for (i, &aid) in env.modifiers.active_affix_ids.iter().enumerate() {
            if env.bundle.affixes[aid as usize].is_absorb_left {
                return i + 1;
            }
        }
        0
    }

    fn affix_bond_delta(&self, env: &SimEnv<'_>, bond_id: u8, start: usize) -> f64 {
        let affixes = &env.modifiers.active_affix_ids[start..];
        if affixes.is_empty() {
            return 0.0;
        }
        let bbit = 1u64 << bond_id;
        let avoid_w = self.dna.affix_avoid_weight;
        let mut delta = 0.0;
        for &aid in affixes {
            if (env.bundle.affixes[aid as usize].avoid_bonds_mask & bbit) != 0 {
                delta -= avoid_w * 0.85;
            }
        }
        delta.clamp(-36.0, 20.0)
    }

    fn build_snap(&mut self, env: &SimEnv<'_>, plane: u8) -> EnvSnap {
        let bundle = env.bundle;
        let mut active_bonds = [0u8; MAX_BONDS];
        let mut active_seen = 0u64;
        let mut owned_mask = 0u64;
        let mut three_star_mask = 0u64;
        let mut copies = [0u8; MAX_CHARS];
        let mut present_mask = 0u8;
        let mut sustain_count = 0u8;
        let mut best_sus_role = None;
        let mut best_sus_star = 0u8;
        let mut best_sus_cost = 0u8;
        let mut owned_has_shield = false;
        let mut owned_has_healer = false;
        let mut carry_mask = 0u64;

        let mut halo_mask = 0u64;
        for &(_, t) in &env.modifiers.selected_halos {
            halo_mask |= 1u64 << t;
        }

        // Primary carry selection in the same pass
        let mut best_pc: Option<(u8, u8, u8, u64, bool, bool)> = None; // (role, star, cost, eff_bonds, viable, has_adv)
        let mut best_pc_key = (0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8);

        for (pos, u) in env.field.iter().chain(env.bench.iter()).enumerate() {
            let rid = u.role_id;
            let ch = &bundle.chars[rid as usize];
            let rbit = 1u64 << rid;
            let eb = u.effective_bonds(bundle);
            if pos < env.field.len() && (active_seen & rbit) == 0 {
                active_seen |= rbit;
                let mut m = eb;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    active_bonds[b] += 1;
                    m &= m - 1;
                }
            }
            owned_mask |= rbit;
            copies[rid as usize] = copies[rid as usize].saturating_add(u.copies_consumed() as u8);
            if u.star >= 3 {
                three_star_mask |= rbit;
            }
            if (ch.flags & CF_CARRY) != 0 {
                present_mask |= 1;
                carry_mask |= rbit;
                let adv_eq = u
                    .items_slice()
                    .iter()
                    .filter(|&&it| (bundle.items[it as usize].flags & IF_BASIC) == 0)
                    .count() as u8;
                let in_main = u8::from(self.main_bond.map(|mb| (eb & (1u64 << mb)) != 0).unwrap_or(false));
                let is_locked = self.locked_carry == Some(rid);
                let viable = (ch.flags & CF_VIABLE_LATE) != 0;
                let pure = (ch.flags & CF_PURE_CARRY) != 0;
                let sticky = u8::from(viable && is_locked && (plane >= 2 || u.star >= 2 || adv_eq >= 1));
                let key = (
                    u8::from((halo_mask & rbit) != 0),
                    u8::from(viable),
                    sticky,
                    in_main,
                    u.star,
                    adv_eq,
                    u8::from(pure),
                    u.cost,
                );
                if best_pc.is_none() || key > best_pc_key {
                    best_pc = Some((rid, u.star, u.cost, eb, viable, adv_eq > 0));
                    best_pc_key = key;
                }
            }
            if (ch.flags & CF_SUPPORT) != 0 {
                present_mask |= 2;
            }
            if (ch.flags & CF_SUSTAIN) != 0 {
                present_mask |= 4;
                sustain_count += 1;
                if (u.star, u.cost) >= (best_sus_star, best_sus_cost) {
                    best_sus_role = Some(rid);
                    best_sus_star = u.star;
                    best_sus_cost = u.cost;
                }
                if (ch.flags & CF_SHIELD) != 0 {
                    owned_has_shield = true;
                } else {
                    owned_has_healer = true;
                }
            }
        }

        let (pc_role, pc_star, pc_cost, pc_eff_bonds, pc_viable) = match best_pc {
            Some((rid, st, c, eb, viable, has_adv)) => {
                if viable {
                    if plane >= 2 || st >= 2 || has_adv || (halo_mask & (1u64 << rid)) != 0 || self.locked_carry.is_none() {
                        self.locked_carry = Some(rid);
                    }
                } else {
                    self.locked_carry = None;
                }
                (Some(rid), st, c, eb, viable)
            }
            None => {
                self.locked_carry = None;
                (None, 0, 0, 0, false)
            }
        };

        EnvSnap {
            active_bonds,
            owned_mask,
            three_star_mask,
            copies,
            missing_mask: 0b111 ^ present_mask,
            sustain_count,
            best_sus_role,
            best_sus_star,
            best_sus_cost,
            owned_has_shield,
            owned_has_healer,
            carry_count: carry_mask.count_ones() as u8,
            halo_mask,
            eff_affix_start: Self::eff_affix_start(env),
            pc_role,
            pc_star,
            pc_cost,
            pc_eff_bonds,
            pc_viable,
        }
    }

    #[inline]
    fn is_ally_compat(&self, bundle: &CompiledBundle, role_id: u8, snap: &EnvSnap) -> bool {
        let Some(pc) = snap.pc_role else {
            return false;
        };
        if role_id == pc {
            return false;
        }
        let rbit = 1u64 << role_id;
        if (bundle.default_cp_mask[pc as usize] & rbit) != 0 {
            return true;
        }
        let ch = &bundle.chars[role_id as usize];
        if let Some(rule) = &ch.specialist {
            if (rule.targets_mask & (1u64 << pc)) != 0 {
                return true;
            }
        }
        let pc_cb = bundle.chars[pc as usize].combat_bond_mask
            | (snap.pc_eff_bonds & !bundle.chars[pc as usize].bond_mask);
        (pc_cb & ch.combat_bond_mask) != 0
    }

    #[inline]
    fn is_unrelated_pure_carry(&self, bundle: &CompiledBundle, role_id: u8, snap: &EnvSnap) -> bool {
        let Some(pc) = snap.pc_role else {
            return false;
        };
        if role_id == pc {
            return false;
        }
        let ch = &bundle.chars[role_id as usize];
        if (ch.flags & CF_PURE_CARRY) == 0 {
            return false;
        }
        let rbit = 1u64 << role_id;
        let pcbit = 1u64 << pc;
        if (bundle.default_cp_mask[pc as usize] & rbit) != 0
            || (bundle.default_cp_mask[role_id as usize] & pcbit) != 0
        {
            return false;
        }
        let pc_mb = bundle.chars[pc as usize].mech_bond_mask;
        (pc_mb & ch.mech_bond_mask) == 0
    }

    fn score_role(&self, env: &SimEnv<'_>, role_id: u8, plane: u8, snap: &EnvSnap) -> f64 {
        let bundle = env.bundle;
        let ch = &bundle.chars[role_id as usize];
        let d = self.dna;
        let rbit = 1u64 << role_id;

        let cost_mult = if plane == 1 { 4.0 } else if plane == 2 { 7.0 } else { 10.0 };
        let mut score = 80.0 + (ch.cost as f64) * cost_mult;
        let owned_copies = snap.copies[role_id as usize];
        let is_carry = (ch.flags & CF_CARRY) != 0;
        let is_support = (ch.flags & CF_SUPPORT) != 0;
        let is_sustain = (ch.flags & CF_SUSTAIN) != 0;
        let is_pure_carry = (ch.flags & CF_PURE_CARRY) != 0;
        let is_viable_carry = (ch.flags & CF_VIABLE_LATE) != 0;

        // 1. Main/secondary bond + env focus
        if self.main_bond.map(|mb| (ch.bond_mask & (1u64 << mb)) != 0).unwrap_or(false) {
            score += d.main_bond_bonus;
        } else {
            let mut bm = ch.bond_mask;
            while bm != 0 {
                let b = bm.trailing_zeros() as usize;
                if snap.active_bonds[b] >= 1 {
                    score += d.secondary_bond_bonus;
                    break;
                }
                bm &= bm - 1;
            }
        }
        if (env.modifiers.env_focus_mask & ch.bond_mask) != 0 {
            score += d.env_bond_steer_weight * if plane == 1 { 0.95 } else { 0.60 };
        }

        // 1B. Affix avoidance
        let affixes = &env.modifiers.active_affix_ids[snap.eff_affix_start..];
        if !affixes.is_empty() {
            let mut affix_delta = 0.0;
            let mut has_surv_pressure = false;
            let avoid_w = d.affix_avoid_weight;
            for &aid in affixes {
                let af = &bundle.affixes[aid as usize];
                if (af.avoid_bonds_mask & ch.bond_mask) != 0 {
                    affix_delta -= avoid_w * if is_carry { 0.75 } else { 0.45 };
                }
                if (af.avoid_roles_mask & rbit) != 0 {
                    affix_delta -= avoid_w * 0.55;
                }
                if af.avoid_carry_row >= 0 && is_carry {
                    if ch.preferred_row as i8 == af.avoid_carry_row {
                        affix_delta -= avoid_w * 0.65;
                    } else if ch.preferred_row <= ROW_BACK {
                        affix_delta += avoid_w * 0.25;
                    }
                }
                if af.need_sustain {
                    has_surv_pressure = true;
                }
                if (af.is_bully_weak || af.is_discriminate)
                    && owned_copies >= 1
                    && (snap.three_star_mask & rbit) == 0
                {
                    affix_delta += avoid_w * 0.30;
                }
            }
            if has_surv_pressure && is_sustain && snap.sustain_count == 0 {
                affix_delta += d.affix_sustain_boost;
            }
            score += affix_delta.clamp(-40.0, 28.0);
        }

        // 2. Single primary carry exclusivity + triad completion
        let is_unrel_pure = self.is_unrelated_pure_carry(bundle, role_id, snap);
        if is_carry {
            if !is_viable_carry {
                if snap.pc_viable && is_unrel_pure {
                    let up = d.unrelated_carry_penalty;
                    if plane == 1 {
                        score -= up * if snap.pc_star >= 2 { 0.75 } else { 0.35 } + 6.0;
                    } else if plane == 2 {
                        score -= up + 16.0;
                    } else {
                        score -= up * 1.35 + 24.0;
                    }
                } else if plane == 1 {
                    score += d.carry_role_bonus * 0.45 - 6.0;
                } else if snap.pc_viable && self.is_ally_compat(bundle, role_id, snap) {
                    score -= if plane == 2 { 6.0 } else { 10.0 };
                } else {
                    score -= if plane == 2 { 16.0 } else { 28.0 };
                }
            } else if snap.pc_role.is_none() || snap.pc_role == Some(role_id) {
                score += d.carry_role_bonus;
                if snap.pc_role == Some(role_id) && plane >= 2 {
                    score += 14.0;
                }
            } else if !snap.pc_viable {
                score += d.carry_role_bonus * if is_pure_carry { 1.05 } else { 0.70 };
            } else if is_unrel_pure {
                let is_pivot = snap.pc_cost <= 2
                    && snap.pc_star <= 2
                    && ch.cost >= 3
                    && snap.pc_star == 1
                    && ch.cost >= snap.pc_cost + 2;
                if is_pivot {
                    score += d.carry_role_bonus * 0.85;
                } else if plane == 1 {
                    score -= d.unrelated_carry_penalty * if snap.pc_star >= 2 { 0.75 } else { 0.35 };
                } else if plane == 2 {
                    score -= d.unrelated_carry_penalty;
                } else {
                    score -= d.unrelated_carry_penalty * 1.35;
                }
            } else if is_pure_carry && plane >= 2 {
                if snap.pc_star == 1 && ch.cost >= snap.pc_cost + 2 && plane == 2 {
                    score += d.carry_role_bonus * 0.55;
                } else {
                    score += d.carry_role_bonus * 0.20;
                }
            } else if !is_pure_carry {
                score += d.carry_role_bonus * 0.35;
            }
        }

        if ((snap.missing_mask & 1) != 0 && is_carry)
            || ((snap.missing_mask & 2) != 0 && is_support)
            || ((snap.missing_mask & 4) != 0 && is_sustain)
        {
            score += d.missing_role_bonus;
        }

        // 3. Partner binding & conditional supports
        let prior_w = d.partner_prior_weight.clamp(0.15, 1.2);
        let mut partner_matched = false;
        if let Some(pc) = snap.pc_role {
            if (bundle.default_cp_mask[pc as usize] & rbit) != 0 {
                score += d.partner_binding_bonus * prior_w;
                partner_matched = true;
            }
        } else if (bundle.default_cp_rev_mask[role_id as usize] & snap.owned_mask) != 0 {
            score += d.partner_binding_bonus * 0.65 * prior_w;
            partner_matched = true;
        }
        if (is_support || is_sustain) && !partner_matched && self.is_ally_compat(bundle, role_id, snap) {
            score += d.triad_compat_bonus;
        }
        let cs_targets = bundle.default_cs_mask[role_id as usize];
        if cs_targets != 0 {
            if let Some(pc) = snap.pc_role {
                if (cs_targets & (1u64 << pc)) == 0 {
                    score -= 36.0;
                }
            } else if (cs_targets & snap.owned_mask) == 0 {
                score -= 32.0;
            }
        } else if !partner_matched
            && is_carry
            && (snap.pc_role.is_none() || snap.pc_role == Some(role_id))
            && (bundle.default_cs_rev_mask[role_id as usize] & snap.owned_mask) != 0
        {
            score += d.partner_binding_bonus * 0.60 * prior_w;
        }

        // Sustain complementarity
        if is_sustain && (snap.owned_mask & rbit) == 0 && snap.sustain_count > 0 {
            let cand_shield = (ch.flags & CF_SHIELD) != 0;
            let hetero = snap.sustain_count == 1
                && ((cand_shield && !snap.owned_has_shield) || (!cand_shield && !snap.owned_has_healer));
            let cand_compat = self.is_ally_compat(bundle, role_id, snap);
            if hetero && plane >= 2 {
                score += 12.0;
            } else if !(snap.sustain_count == 1 && cand_compat) {
                let best_compat = snap
                    .best_sus_role
                    .map(|bs| self.is_ally_compat(bundle, bs, snap))
                    .unwrap_or(false);
                let is_upgrade = (ch.cost >= snap.best_sus_cost + 2 && snap.best_sus_star <= 1)
                    || (cand_compat && !best_compat && ch.cost >= snap.best_sus_cost);
                if !is_upgrade {
                    let pm = if snap.sustain_count == 1 { 0.55 } else { 1.5 };
                    score -= d.extra_sustain_penalty * pm;
                }
            }
        }

        // 4. Guide structure prior compatibility
        let shares_pc_bond = match snap.pc_role {
            Some(pc) => (bundle.chars[pc as usize].combat_bond_mask & ch.combat_bond_mask) != 0,
            None => false,
        };
        if (is_support || is_sustain) && !is_pure_carry && snap.pc_role != Some(role_id) {
            let (status, compat_score, _) =
                eval_ally_compat(bundle, role_id, snap.pc_role, self.main_bond, shares_pc_bond, is_sustain);
            if status == COMPAT_UNIVERSAL {
                if plane >= 2 || env.level >= 6 {
                    score += d.high_cost_late_bonus * (0.65 + 0.45 * compat_score);
                }
            } else if status == COMPAT_MATCHED && !partner_matched {
                score += d.triad_compat_bonus * (0.55 + 0.45 * compat_score);
            } else if status == COMPAT_MISMATCH && !partner_matched {
                score += compat_score * if plane >= 2 { 34.0 } else { 14.0 };
            }
        } else if (plane >= 2 || env.level >= 6) && (ch.flags & CF_EXCELLENT_SUPPORT) != 0 {
            score += d.high_cost_late_bonus;
        }

        // 5. Pair / upgrade bonus
        let weak_mult = if is_carry && !is_viable_carry && plane >= 2 && owned_copies >= 3 {
            0.35
        } else {
            1.0
        };
        if !is_unrel_pure && owned_copies >= 2 && (snap.three_star_mask & rbit) == 0 {
            score += d.pair_upgrade_bonus * weak_mult;
        } else if !is_unrel_pure && owned_copies == 1 {
            score += d.pair_upgrade_bonus * 0.45 * weak_mult;
        }

        // 9. Soft role constraints
        if is_carry && ch.cost <= 3 && (ch.flags & CF_SOFT_EXEMPT) == 0 {
            score -= 24.0;
        }
        if is_carry
            && plane >= 2
            && snap.pc_role.is_some()
            && snap.pc_role != Some(role_id)
            && snap.pc_viable
            && snap.pc_star >= 2
            && !partner_matched
            && !is_support
            && (ch.flags & CF_SUSTAIN) == 0
            && owned_copies == 0
        {
            if snap.carry_count >= 2 {
                score -= 14.0 * if plane >= 3 { 1.4 } else { 1.0 };
            }
            if ch.preferred_row == ROW_FRONT {
                score -= 10.0;
            }
        }
        score -= ch.soft_extra_penalty;
        if (ch.flags & CF_SOFT_BONUS) != 0 {
            score += 18.0;
        }
        score
    }

    #[inline]
    fn score_unit(&self, env: &SimEnv<'_>, u: &Unit, plane: u8, snap: &EnvSnap) -> f64 {
        let base = self.score_role(env, u.role_id, plane, snap);
        if self.is_unrelated_pure_carry(env.bundle, u.role_id, snap) {
            if plane >= 2 {
                base + ((u.star - 1) as f64) * 14.0
                    + (u.item_len as f64) * 8.0
                    - if plane == 2 { 48.0 } else { 82.0 }
            } else {
                base + ((u.star - 1) as f64) * 32.0 + (u.item_len as f64) * 12.0 - 15.0
            }
        } else {
            base + ((u.star - 1) as f64) * 52.0 + (u.item_len as f64) * 20.0
        }
    }

    fn update_main_bond(&mut self, env: &SimEnv<'_>) {
        if self.main_bond.is_some() && env.round_index > 4 {
            return;
        }
        let mut counts = [0.0f64; MAX_BONDS];
        let mut any = false;
        for u in env.field.iter().chain(env.bench.iter()) {
            let w = (if u.zone != 2 { 1.2 } else { 0.7 })
                * (1.0 + 0.35 * ((u.star - 1) as f64))
                * (1.0 + 0.12 * (u.cost as f64));
            let mut m = u.effective_bonds(env.bundle);
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                if (env.bundle.bonds[b].flags & (BF_MAIN_SKIP | BF_TRAP)) == 0 {
                    counts[b] += w;
                    any = true;
                }
                m &= m - 1;
            }
        }
        if !any {
            return;
        }
        let start = Self::eff_affix_start(env);
        let mut best_b = 0u8;
        let mut best_v = f64::NEG_INFINITY;
        for b in 0..env.bundle.bonds.len() {
            if counts[b] <= 0.0 {
                continue;
            }
            let focus = if (env.modifiers.env_focus_mask & (1u64 << b)) != 0 {
                self.dna.env_bond_steer_weight * 0.09
            } else {
                0.0
            };
            let v = counts[b] + focus + self.affix_bond_delta(env, b as u8, start) * 0.11;
            if v > best_v {
                best_v = v;
                best_b = b as u8;
            }
        }
        self.main_bond = Some(best_b);
    }

    fn optimize_board(&mut self, env: &mut SimEnv<'_>, plane: u8) {
        if env.bench.is_empty() || env.budget_cutoff_this_round {
            return;
        }
        let max_attempts = (env.bench.len() + 2).max(4);
        let mut attempts = 0usize;
        while env.field.len() < env.max_pop() && !env.bench.is_empty() && attempts < max_attempts {
            if env.budget_cutoff_this_round {
                break;
            }
            attempts += 1;
            let fmask = env.field.iter().fold(0u64, |acc, u| acc | (1u64 << u.role_id));
            let snap = self.build_snap(env, plane);
            let mut best_uid: Option<u32> = None;
            let mut best_sc = f64::NEG_INFINITY;
            for u in &env.bench {
                let dup = (fmask & (1u64 << u.role_id)) != 0;
                if !env.allow_duplicate_deploy && dup {
                    continue;
                }
                let sc = self.score_unit(env, u, plane, &snap) - if dup { 40.0 } else { 0.0 };
                if sc > best_sc {
                    best_sc = sc;
                    best_uid = Some(u.uid);
                }
            }
            match best_uid {
                Some(uid) => {
                    if !env.deploy_unit(uid) && env.budget_cutoff_this_round {
                        break;
                    }
                }
                None => break,
            }
        }

        for _ in 0..4 {
            if env.bench.is_empty() || env.field.is_empty() || env.budget_cutoff_this_round {
                break;
            }
            let fmask = env.field.iter().fold(0u64, |acc, u| acc | (1u64 << u.role_id));
            let snap = self.build_snap(env, plane);
            let mut best_b_uid = None;
            let mut best_b_sc = f64::NEG_INFINITY;
            for u in &env.bench {
                if (fmask & (1u64 << u.role_id)) != 0 {
                    continue;
                }
                let sc = self.score_unit(env, u, plane, &snap);
                if sc > best_b_sc {
                    best_b_sc = sc;
                    best_b_uid = Some(u.uid);
                }
            }
            let Some(b_uid) = best_b_uid else {
                break;
            };
            let mut worst_f_uid = env.field[0].uid;
            let mut worst_f_sc = f64::INFINITY;
            for u in &env.field {
                let sc = self.score_unit(env, u, plane, &snap);
                if sc < worst_f_sc {
                    worst_f_sc = sc;
                    worst_f_uid = u.uid;
                }
            }
            if best_b_sc >= worst_f_sc + 15.0 {
                if env.replace_field_unit(b_uid, worst_f_uid) {
                    continue;
                }
            }
            break;
        }
    }

    #[inline]
    fn is_item_unsuitable(bundle: &CompiledBundle, item_id: u16, u: &Unit) -> bool {
        let ch = &bundle.chars[u.role_id as usize];
        if ch.rec_item_ids.contains(&item_id) {
            return false;
        }
        let it = &bundle.items[item_id as usize];
        if (ch.flags & CF_CARRY) != 0 && is_defensive_or_support_item(bundle, item_id, u.role_id, u.effective_bonds(bundle)) {
            return true;
        }
        if u.zone == ROW_FRONT && (it.flags & IF_BACK_ONLY) != 0 {
            return true;
        }
        if u.zone == ROW_BACK && (it.flags & IF_FRONT_ONLY) != 0 {
            return true;
        }
        false
    }

    fn manage_equipment(&mut self, env: &mut SimEnv<'_>, plane: u8) {
        if env.field.is_empty() || env.budget_cutoff_this_round {
            return;
        }
        let snap = self.build_snap(env, plane);
        let locked_pc = snap.pc_role.or(self.locked_carry);
        let bundle = env.bundle;

        // Order field units by carry priority (store uids)
        let mut ordered: Vec<(u32, f64)> = env
            .field
            .iter()
            .map(|u| (u.uid, self.score_unit(env, u, plane, &snap)))
            .collect();
        ordered.sort_by(|&(ua, sa), &(ub, sb)| {
            let a = env.field.iter().find(|x| x.uid == ua).unwrap();
            let b = env.field.iter().find(|x| x.uid == ub).unwrap();
            let ka = (
                u8::from(locked_pc == Some(a.role_id)),
                u8::from((snap.halo_mask & (1u64 << a.role_id)) != 0),
                u8::from((bundle.chars[a.role_id as usize].flags & CF_PURE_CARRY) != 0),
                u8::from((bundle.chars[a.role_id as usize].flags & CF_CARRY) != 0),
                a.star,
                a.cost,
            );
            let kb = (
                u8::from(locked_pc == Some(b.role_id)),
                u8::from((snap.halo_mask & (1u64 << b.role_id)) != 0),
                u8::from((bundle.chars[b.role_id as usize].flags & CF_PURE_CARRY) != 0),
                u8::from((bundle.chars[b.role_id as usize].flags & CF_CARRY) != 0),
                b.star,
                b.cost,
            );
            kb.cmp(&ka)
                .then_with(|| sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal))
        });

        let pc_uid = ordered[0].0;
        let mut support_uids: Vec<u32> = ordered[1..].iter().map(|&(uid, _)| uid).collect();
        support_uids.sort_by(|&ua, &ub| {
            let a = env.field.iter().find(|x| x.uid == ua).unwrap();
            let b = env.field.iter().find(|x| x.uid == ub).unwrap();
            let fa = bundle.chars[a.role_id as usize].flags;
            let fb = bundle.chars[b.role_id as usize].flags;
            let ka = (u8::from((fa & CF_SUSTAIN) != 0), u8::from((fa & CF_SUPPORT) != 0), a.star, a.cost);
            let kb = (u8::from((fb & CF_SUSTAIN) != 0), u8::from((fb & CF_SUPPORT) != 0), b.star, b.cost);
            kb.cmp(&ka)
        });

        // 1A. Wrench clean primary carry
        if env.wrench_count > 0 {
            if let Some(pc_u) = env.field.iter().find(|u| u.uid == pc_uid) {
                let pc_role = pc_u.role_id;
                let bad: Vec<u16> = pc_u
                    .items_slice()
                    .iter()
                    .copied()
                    .filter(|&it| {
                        let f = bundle.items[it as usize].flags;
                        (f & IF_BASIC) == 0 && (Self::is_item_unsuitable(bundle, it, pc_u) || (f & IF_EMBLEM) != 0)
                    })
                    .collect();
                if !bad.is_empty() {
                    let has_bag_fit = env.bag.iter().any(|&it| {
                        let f = bundle.items[it as usize].flags;
                        (f & (IF_BASIC | IF_EMBLEM)) == 0 && !Self::is_item_unsuitable(bundle, it, pc_u)
                    });
                    let has_open_ally = support_uids.iter().any(|&uid| {
                        env.field.iter().find(|u| u.uid == uid).map(|u| u.item_len < 3).unwrap_or(false)
                    });
                    if has_bag_fit || has_open_ally {
                        let det = env.use_wrench_detach(pc_uid);
                        if det[0] != u16::MAX {
                            for b_it in bad {
                                if (b_it as usize) < self.excluded_equip.len() {
                                    self.excluded_equip[b_it as usize] |= 1u64 << pc_role;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Equip bag items
        let equip_urgent = self.dna.affix_equip_urgency >= 0.5
            && env.modifiers.active_affix_ids[snap.eff_affix_start..]
                .iter()
                .any(|&aid| bundle.affixes[aid as usize].is_equip_urgency);

        for _ in 0..18 {
            if env.bag.is_empty() || env.budget_cutoff_this_round {
                break;
            }
            let mut progressed = false;
            let bag_near_full = equip_urgent || env.bag.len() + 1 >= env.max_bag_items;
            let Some(pc_u) = env.field.iter().find(|u| u.uid == pc_uid).cloned() else { break };
            let pc_role = pc_u.role_id;
            let pc_has_open = pc_u.item_len < bundle.chars[pc_role as usize].equip_slots;
            let pc_has_basic = pc_u.items_slice().iter().any(|&ex| (bundle.items[ex as usize].flags & IF_BASIC) != 0);

            for b_idx in 0..env.bag.len() {
                let item_id = env.bag[b_idx];
                let it = &bundle.items[item_id as usize];
                let forb = if (item_id as usize) < self.excluded_equip.len() {
                    self.excluded_equip[item_id as usize]
                } else {
                    0
                };
                let mut chosen_uid: Option<u32> = None;

                let pick_first = |uids: &[u32], need_fit: bool| -> Option<u32> {
                    for &uid in uids {
                        let Some(h) = env.field.iter().find(|u| u.uid == uid) else { continue };
                        let slots = bundle.chars[h.role_id as usize].equip_slots;
                        if slots == 0 || (forb & (1u64 << h.role_id)) != 0 || h.item_len >= slots {
                            continue;
                        }
                        if need_fit && Self::is_item_unsuitable(bundle, item_id, h) {
                            continue;
                        }
                        return Some(uid);
                    }
                    None
                };

                if (it.flags & IF_EMBLEM) != 0 {
                    chosen_uid = pick_first(&support_uids, false);
                    if chosen_uid.is_none() && bag_near_full && pc_has_open && (forb & (1u64 << pc_role)) == 0 {
                        chosen_uid = Some(pc_uid);
                    }
                } else if (it.flags & IF_BASIC) != 0 {
                    let bi = it.basic_idx as usize;
                    for &(uid, _) in &ordered {
                        let Some(h) = env.field.iter().find(|u| u.uid == uid) else { continue };
                        if (forb & (1u64 << h.role_id)) != 0 {
                            continue;
                        }
                        if uid != pc_uid && pc_has_open && !bag_near_full && pc_has_basic {
                            continue;
                        }
                        let mut good_synth = false;
                        for &ex in h.items_slice() {
                            let ex_it = &bundle.items[ex as usize];
                            if (ex_it.flags & IF_BASIC) != 0 {
                                let adv = bundle.synth_table[bi * bundle.n_basic + (ex_it.basic_idx as usize)];
                                if adv != u16::MAX && !Self::is_item_unsuitable(bundle, adv, h) {
                                    good_synth = true;
                                    break;
                                }
                            }
                        }
                        if good_synth {
                            chosen_uid = Some(uid);
                            break;
                        }
                    }
                    if chosen_uid.is_none() && (env.bag.len() >= 2 || plane >= 2) {
                        let is_def_basic = (it.flags & IF_DEF_BASIC) != 0;
                        let mut pref: Vec<u32> = Vec::with_capacity(ordered.len());
                        if is_def_basic {
                            pref.extend_from_slice(&support_uids);
                            pref.push(pc_uid);
                        } else {
                            pref.push(pc_uid);
                            pref.extend_from_slice(&support_uids);
                        }
                        for uid in pref {
                            let Some(h) = env.field.iter().find(|u| u.uid == uid) else { continue };
                            let slots = bundle.chars[h.role_id as usize].equip_slots;
                            if slots == 0 || (forb & (1u64 << h.role_id)) != 0 || h.item_len >= slots {
                                continue;
                            }
                            if uid == pc_uid && is_def_basic && pc_has_basic {
                                continue;
                            }
                            chosen_uid = Some(uid);
                            break;
                        }
                    }
                } else {
                    let is_def_sup = is_defensive_or_support_item(bundle, item_id, pc_role, 0);
                    if is_def_sup {
                        chosen_uid = pick_first(&support_uids, true);
                    } else if (forb & (1u64 << pc_role)) == 0
                        && pc_has_open
                        && !Self::is_item_unsuitable(bundle, item_id, &pc_u)
                    {
                        chosen_uid = Some(pc_uid);
                    } else {
                        let rest: Vec<u32> = ordered[1..].iter().map(|&(u, _)| u).collect();
                        chosen_uid = pick_first(&rest, true);
                    }
                    if chosen_uid.is_none() && bag_near_full {
                        let all: Vec<u32> = if is_def_sup {
                            let mut v = support_uids.clone();
                            v.push(pc_uid);
                            v
                        } else {
                            ordered.iter().map(|&(u, _)| u).collect()
                        };
                        chosen_uid = pick_first(&all, false);
                    }
                }

                if let Some(uid) = chosen_uid {
                    if env.equip_bag_item(b_idx, uid) {
                        progressed = true;
                        break;
                    }
                }
            }
            if !progressed {
                break;
            }
        }
    }

    fn score_env_card(&self, env: &SimEnv<'_>, card_id: usize) -> f64 {
        let c = &env.bundle.env_cards[card_id];
        let mut score = c.weight * self.dna.env_card_prior_weight;
        let start = Self::eff_affix_start(env);
        if c.mentioned_bonds_mask != 0 {
            let mut best = f64::NEG_INFINITY;
            let mut m = c.mentioned_bonds_mask;
            while m != 0 {
                let b = m.trailing_zeros() as u8;
                best = best.max(self.affix_bond_delta(env, b, start) * 0.75);
                m &= m - 1;
            }
            if best > f64::NEG_INFINITY {
                score += best;
            }
        }
        let affixes = &env.modifiers.active_affix_ids[start..];
        if !affixes.is_empty() {
            if (c.flags & MF_ECON) != 0 && affixes.iter().any(|&a| env.bundle.affixes[a as usize].is_econ_pressure) {
                score += self.dna.affix_avoid_weight * 0.35;
            }
            if (c.flags & MF_SURV) != 0
                && affixes.iter().any(|&a| {
                    let af = &env.bundle.affixes[a as usize];
                    af.is_surv_pressure || af.is_bad_start
                })
            {
                score += self.dna.affix_sustain_boost * 0.40;
            }
        }
        score
    }

    fn score_strategy_card(&self, env: &SimEnv<'_>, card_id: usize) -> f64 {
        let c = &env.bundle.strategy_cards[card_id];
        let syn_w = self.dna.strategy_lineup_synergy_weight;
        let mut score = c.weight;
        let start = Self::eff_affix_start(env);
        let ab = compute_active_bonds(env.bundle, &env.field);
        let mb = self.main_bond.or_else(|| {
            ab.iter()
                .enumerate()
                .filter(|&(_, &cnt)| cnt > 0)
                .max_by_key(|&(_, &cnt)| cnt)
                .map(|(i, _)| i as u8)
        });
        if c.mentioned_bonds_mask != 0 {
            if mb.map(|b| (c.mentioned_bonds_mask & (1u64 << b)) != 0).unwrap_or(false) {
                score += syn_w * 1.15;
            } else {
                let mut hit2 = false;
                let mut m = c.mentioned_bonds_mask;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    if ab[b] >= 2 {
                        hit2 = true;
                        break;
                    }
                    m &= m - 1;
                }
                if hit2 {
                    score += syn_w * 0.70;
                } else if mb.is_some() {
                    score -= syn_w * 0.55;
                }
            }
            let mut best_af = f64::NEG_INFINITY;
            let mut m = c.mentioned_bonds_mask;
            while m != 0 {
                let b = m.trailing_zeros() as u8;
                best_af = best_af.max(self.affix_bond_delta(env, b, start));
                m &= m - 1;
            }
            if best_af > f64::NEG_INFINITY {
                score += best_af * 0.45;
            }
        }
        let affixes = &env.modifiers.active_affix_ids[start..];
        if !affixes.is_empty() {
            if (c.flags & MF_ECON) != 0 && affixes.iter().any(|&a| env.bundle.affixes[a as usize].is_econ_pressure) {
                score += syn_w * 0.45;
            }
            if (c.flags & MF_SURV) != 0
                && affixes.iter().any(|&a| {
                    let af = &env.bundle.affixes[a as usize];
                    af.is_surv_pressure || af.is_bad_start
                })
            {
                score += self.dna.affix_sustain_boost * 0.45;
            }
            if (c.flags & MF_EQUIP) != 0 && affixes.iter().any(|&a| env.bundle.affixes[a as usize].is_equip_urgency) {
                score += syn_w * 0.40;
            }
        }
        if (env.hp as f64) <= self.dna.panic_hp_threshold + 15.0 {
            if (c.flags & MF_SURV) != 0 {
                score += syn_w * 0.65;
            }
            if (c.flags & MF_LOSS_RISK) != 0 {
                score -= syn_w * 0.75;
            }
        }
        if env.gold >= 40 && (c.flags & MF_ECON_LATE) != 0 {
            score += syn_w * 0.35;
        }
        score
    }

    fn score_halo_card(&mut self, env: &SimEnv<'_>, card_id: usize) -> f64 {
        let c = &env.bundle.halo_cards[card_id];
        let syn_w = self.dna.halo_lineup_synergy_weight;
        if c.max_hp_to_pick >= 0 && env.hp > c.max_hp_to_pick {
            return c.weight - 40.0;
        }
        let mut score = c.weight;
        let plane = if env.round_index < 13 { 2 } else { 3 };
        let snap = self.build_snap(env, plane);
        let fmask = env.field.iter().fold(0u64, |acc, u| acc | (1u64 << u.role_id));
        if let Some(pc) = snap.pc_role {
            if (c.suitable_roles_mask & (1u64 << pc)) != 0 {
                score += syn_w * 1.15;
            } else if (c.suitable_roles_mask & fmask) != 0 {
                score += syn_w * 0.60;
            }
        } else if (c.suitable_roles_mask & fmask) != 0 {
            score += syn_w * 0.60;
        }
        if self.main_bond.map(|mb| (c.suitable_bonds_mask & (1u64 << mb)) != 0).unwrap_or(false) {
            score += syn_w * 0.55;
        }
        let is_surv = (c.flags & MF_SURV) != 0;
        let affixes = &env.modifiers.active_affix_ids[snap.eff_affix_start..];
        if env.hp <= 45 && is_surv {
            score += syn_w * 0.70;
        } else if is_surv
            && affixes.iter().any(|&a| {
                let af = &env.bundle.affixes[a as usize];
                af.is_surv_pressure || af.is_bad_start
            })
        {
            score += self.dna.affix_sustain_boost * 0.50;
        }
        if !is_surv
            && affixes.iter().any(|&a| env.bundle.affixes[a as usize].is_stage_hog)
            && (snap.pc_role.map(|pc| (c.suitable_roles_mask & (1u64 << pc)) != 0).unwrap_or(false)
                || (c.flags & MF_OFFENSE) != 0)
        {
            score += syn_w * 0.45;
        }
        score
    }
}

impl<'a> SimAgent for HeuristicAgent<'a> {
    fn on_match_start(&mut self) {
        self.main_bond = None;
        self.locked_carry = None;
        self.excluded_equip.fill(0);
    }

    fn main_bond_id(&self) -> Option<u8> {
        self.main_bond
    }

    fn want_high_encounter(&self, env: &SimEnv<'_>) -> bool {
        (env.hp as f64) >= self.dna.encounter_high_risk_hp
    }

    fn should_refresh_modal(&mut self, env: &SimEnv<'_>, kind: u8, opt_ids: &[usize]) -> bool {
        if opt_ids.is_empty() {
            return false;
        }
        match kind {
            0 => {
                let best = opt_ids.iter().map(|&id| self.score_env_card(env, id)).fold(f64::NEG_INFINITY, f64::max);
                best < self.dna.modal_refresh_threshold
            }
            1 => {
                let best = opt_ids.iter().map(|&id| self.score_strategy_card(env, id)).fold(f64::NEG_INFINITY, f64::max);
                best < self.dna.strategy_refresh_threshold
            }
            6 => {
                if env.gold < 15 {
                    return false;
                }
                let best = opt_ids.iter().map(|&id| self.score_halo_card(env, id)).fold(f64::NEG_INFINITY, f64::max);
                best < self.dna.halo_refresh_threshold
            }
            _ => false,
        }
    }

    fn choose_modal_idx(&mut self, env: &SimEnv<'_>, kind: u8, opt_ids: &[usize]) -> usize {
        let mut best_i = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (i, &cid) in opt_ids.iter().enumerate() {
            let v = match kind {
                0 => self.score_env_card(env, cid),
                1 => self.score_strategy_card(env, cid),
                6 => self.score_halo_card(env, cid),
                _ => 50.0,
            };
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i
    }

    fn choose_supply_idx(&mut self, env: &SimEnv<'_>, opts: &[(Option<u8>, bool, u16)]) -> usize {
        let snap = self.build_snap(env, 2);
        let mut best_i = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (i, &(h, _, it_id)) in opts.iter().enumerate() {
            let h_sc = h.map(|rid| self.score_role(env, rid, 2, &snap)).unwrap_or(0.0);
            let it_sc = if (env.bundle.items[it_id as usize].flags & IF_EMBLEM) != 0 {
                35.0
            } else {
                10.0
            };
            if h_sc + it_sc > best_v {
                best_v = h_sc + it_sc;
                best_i = i;
            }
        }
        best_i
    }

    fn choose_halo_target(&self, env: &SimEnv<'_>, card_id: usize) -> u8 {
        if env.field.is_empty() {
            return 0;
        }
        let hc = &env.bundle.halo_cards[card_id];
        let mut halo_mask = 0u64;
        for &(_, t) in &env.modifiers.selected_halos {
            halo_mask |= 1u64 << t;
        }
        let prefer_low = (hc.flags & MF_PREFER_LOW) != 0 || hc.is_scapegoat;
        let avoid_carry = (hc.flags & MF_AVOID_CARRY) != 0 || prefer_low;
        let bundle = env.bundle;

        let mut pool: Vec<&Unit> = env
            .field
            .iter()
            .filter(|u| (halo_mask & (1u64 << u.role_id)) == 0)
            .collect();
        if pool.is_empty() {
            pool = env.field.iter().collect();
        }
        if prefer_low {
            let non_c: Vec<&Unit> = pool
                .iter()
                .copied()
                .filter(|u| (bundle.chars[u.role_id as usize].flags & CF_CARRY) == 0)
                .collect();
            let cands = if non_c.is_empty() { &pool } else { &non_c };
            return cands
                .iter()
                .min_by_key(|u| {
                    let is_c = u8::from((bundle.chars[u.role_id as usize].flags & CF_CARRY) != 0);
                    let in_mb = u8::from(
                        self.main_bond
                            .map(|mb| (u.effective_bonds(bundle) & (1u64 << mb)) != 0)
                            .unwrap_or(false),
                    );
                    (is_c, u.item_len, u.star, u.cost, in_mb)
                })
                .unwrap()
                .role_id;
        }
        if avoid_carry {
            let non_c: Vec<&Unit> = pool
                .iter()
                .copied()
                .filter(|u| (bundle.chars[u.role_id as usize].flags & CF_CARRY) == 0)
                .collect();
            if !non_c.is_empty() {
                pool = non_c;
            }
        }
        pool.iter()
            .max_by_key(|u| {
                let rbit = 1u64 << u.role_id;
                (
                    u8::from((hc.suitable_roles_mask & rbit) != 0),
                    u8::from(self.locked_carry == Some(u.role_id)),
                    u8::from((bundle.chars[u.role_id as usize].flags & CF_CARRY) != 0),
                    u8::from((hc.suitable_bonds_mask & u.effective_bonds(bundle)) != 0),
                    u.star,
                    u.cost,
                    u.item_len,
                )
            })
            .unwrap()
            .role_id
    }

    fn act_prep(&mut self, env: &mut SimEnv<'_>, plane: u8) {
        self.excluded_equip.fill(0);
        self.optimize_board(env, plane);
        self.update_main_bond(env);
        let buy_thresh = self.dna.buy_threshold;
        let panic = (env.hp as f64) <= self.dna.panic_hp_threshold
            || (plane == 3 && env.round_index + 3 >= env.bundle.stages.len());
        let gold_floor = if panic {
            0
        } else if plane == 1 {
            self.dna.interest_floor_early as i32
        } else {
            self.dna.interest_floor_mid as i32
        };

        for _ in 0..env.max_shop_steps {
            if env.budget_cutoff_this_round {
                break;
            }
            self.update_main_bond(env);
            let mut bought_any = false;
            let mut fmask = env.field.iter().fold(0u64, |acc, u| acc | (1u64 << u.role_id));
            let mut snap = self.build_snap(env, plane);
            let mut snap_dirty = false;

            // Collect & sort affordable unpurchased slots by score descending
            let mut order: [(usize, f64); 8] = [(0, 0.0); 8];
            let mut n_ord = 0usize;
            for (pos, s) in env.shop.iter().enumerate() {
                if !s.purchased && !s.ocr_missed && (s.cost as i32) <= env.gold && n_ord < 8 {
                    let sc = self.score_role(env, s.role_id, plane, &snap);
                    order[n_ord] = (pos, sc);
                    n_ord += 1;
                }
            }
            order[..n_ord].sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            for &(pos, _) in &order[..n_ord] {
                if env.budget_cutoff_this_round {
                    break;
                }
                if snap_dirty {
                    snap = self.build_snap(env, plane);
                    fmask = env.field.iter().fold(0u64, |acc, u| acc | (1u64 << u.role_id));
                    snap_dirty = false;
                }
                let s = env.shop[pos];
                if s.purchased || (s.cost as i32) > env.gold {
                    continue;
                }
                let sc = self.score_role(env, s.role_id, plane, &snap);
                let need_pop = env.field.len() + env.bench.len() < env.max_pop();
                let on_field = (fmask & (1u64 << s.role_id)) != 0;
                if !(sc >= buy_thresh || (on_field && sc >= buy_thresh - 20.0) || need_pop) {
                    continue;
                }
                if env.bench.len() >= env.bench_size && !env.can_immediate_merge(s.role_id) {
                    let mut worst_uid = env.bench[0].uid;
                    let mut worst_sc = f64::INFINITY;
                    for bu in &env.bench {
                        let bsc = self.score_unit(env, bu, plane, &snap);
                        if bsc < worst_sc {
                            worst_sc = bsc;
                            worst_uid = bu.uid;
                        }
                    }
                    if sc > worst_sc + 12.0 {
                        env.sell_unit(worst_uid);
                        snap_dirty = true;
                    } else {
                        continue;
                    }
                }
                if env.buy_shop_slot(pos) {
                    bought_any = true;
                    snap_dirty = true;
                    self.optimize_board(env, plane);
                }
            }
            if bought_any {
                continue;
            }

            // Exp vs Roll
            let exp_cost = env.bundle.buy_exp_cost;
            let ref_cost = env.refresh_cost();
            let want_exp = env.level < env.bundle.max_level
                && env.gold - exp_cost >= gold_floor
                && (env.level < 8 || (plane == 3 && env.level < 9))
                && (env.level < 6 || env.rng.next_f64() < self.dna.exp_aggressiveness);
            if want_exp && env.buy_exp() {
                self.optimize_board(env, plane);
                continue;
            }
            let can_roll = env.modifiers.free_refreshes_banked > 0
                || (env.gold - ref_cost >= gold_floor
                    && (panic || env.level >= 7 || env.rng.next_f64() < self.dna.roll_aggressiveness));
            if can_roll && env.refresh_shop(false) {
                continue;
            }
            break;
        }

        self.optimize_board(env, plane);

        // Plane 2+ sell idle unrelated pure carries on bench
        if plane >= 2 && !env.bench.is_empty() && !env.budget_cutoff_this_round {
            let snap = self.build_snap(env, plane);
            if snap.pc_role.is_some() {
                let to_sell: Vec<u32> = env
                    .bench
                    .iter()
                    .filter(|bu| bu.item_len == 0 && self.is_unrelated_pure_carry(env.bundle, bu.role_id, &snap))
                    .map(|bu| bu.uid)
                    .collect();
                for uid in to_sell {
                    if env.budget_cutoff_this_round {
                        break;
                    }
                    env.sell_unit(uid);
                }
            }
        }
        self.manage_equipment(env, plane);
    }
}

pub struct RandomAgent;

impl SimAgent for RandomAgent {
    fn on_match_start(&mut self) {}
    fn main_bond_id(&self) -> Option<u8> { None }
    fn want_high_encounter(&self, env: &SimEnv<'_>) -> bool { env.hp >= 60 }
    fn should_refresh_modal(&mut self, _env: &SimEnv<'_>, _kind: u8, _opt_ids: &[usize]) -> bool { false }
    fn choose_modal_idx(&mut self, _env: &SimEnv<'_>, _kind: u8, _opt_ids: &[usize]) -> usize { 0 }
    fn choose_supply_idx(&mut self, _env: &SimEnv<'_>, _opts: &[(Option<u8>, bool, u16)]) -> usize { 0 }
    fn choose_halo_target(&self, env: &SimEnv<'_>, _card_id: usize) -> u8 {
        env.field.first().map(|u| u.role_id).unwrap_or(0)
    }
    fn act_prep(&mut self, env: &mut SimEnv<'_>, _plane: u8) {
        for pos in 0..env.shop.len() {
            if env.budget_cutoff_this_round { break; }
            let s = env.shop[pos];
            if !s.purchased && !s.ocr_missed && (s.cost as i32) <= env.gold && env.rng.next_f64() < 0.45 {
                env.buy_shop_slot(pos);
            }
        }
        while env.field.len() < env.max_pop() && !env.bench.is_empty() && !env.budget_cutoff_this_round {
            let fmask = env.field.iter().fold(0u64, |acc, u| acc | (1u64 << u.role_id));
            let cands: Vec<u32> = env.bench.iter()
                .filter(|u| env.allow_duplicate_deploy || (fmask & (1u64 << u.role_id)) == 0)
                .map(|u| u.uid).collect();
            if cands.is_empty() { break; }
            let uid = cands[env.rng.gen_range(cands.len())];
            env.deploy_unit(uid);
        }
        if !env.bag.is_empty() && !env.field.is_empty() && !env.budget_cutoff_this_round {
            let uid = env.field[env.rng.gen_range(env.field.len())].uid;
            env.equip_bag_item(0, uid);
        }
    }
}
