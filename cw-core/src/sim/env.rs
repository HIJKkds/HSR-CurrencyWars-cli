//! High-speed `SharedCardPool`, `SimEnv`, and modal node resolution in Rust.

use crate::sim::combat::{compute_active_bonds, resolve_battle, ActiveModifiers, Unit};
use crate::sim::rng::FastRng;
use crate::sim::types::*;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug)]
pub struct ShopSlot {
    pub slot_idx: u8,
    pub role_id: u8,
    pub cost: u8,
    pub purchased: bool,
    pub drawn_from_pool: bool,
    pub ocr_missed: bool,
}

#[derive(Clone, Debug)]
pub struct CardPool {
    pub remaining: Vec<u16>, // indexed by source_group_id
    pub initial_total: i32,
}

impl CardPool {
    pub fn new(bundle: &CompiledBundle) -> Self {
        let initial_total: i32 = bundle.group_caps.iter().map(|&c| c as i32).sum();
        Self {
            remaining: bundle.group_caps.clone(),
            initial_total,
        }
    }

    pub fn reset(&mut self, bundle: &CompiledBundle) {
        self.remaining.copy_from_slice(&bundle.group_caps);
    }

    #[inline(always)]
    pub fn copies_left(&self, bundle: &CompiledBundle, role_id: u8) -> u16 {
        let gid = bundle.chars[role_id as usize].source_group_id as usize;
        self.remaining[gid]
    }

    #[inline(always)]
    pub fn consume(&mut self, bundle: &CompiledBundle, role_id: u8, n: u16) -> u16 {
        let gid = bundle.chars[role_id as usize].source_group_id as usize;
        let take = self.remaining[gid].min(n);
        self.remaining[gid] -= take;
        take
    }

    #[inline(always)]
    pub fn return_copies(&mut self, bundle: &CompiledBundle, role_id: u8, n: u16) {
        let gid = bundle.chars[role_id as usize].source_group_id as usize;
        let cap = bundle.group_caps[gid];
        self.remaining[gid] = (self.remaining[gid].saturating_add(n)).min(cap);
    }

    pub fn remaining_total(&self) -> i32 {
        self.remaining.iter().map(|&x| x as i32).sum()
    }

    #[inline]
    pub fn pick_cost(&self, bundle: &CompiledBundle, level: u8, rng: &mut FastRng, exclude_mask: u8) -> u8 {
        let lv = (level as usize).clamp(1, 10);
        let odds = &bundle.level_cost_odds[lv];
        let mut weights = [0.0f64; 6];
        let mut total = 0.0;
        for c in 1..=5 {
            if (exclude_mask & (1u8 << c)) == 0 && odds[c] > 0.0 && !bundle.chars_by_cost[c].is_empty() {
                weights[c] = odds[c];
                total += odds[c];
            }
        }
        if total <= 0.0 {
            for c in 1..=5 {
                if !bundle.chars_by_cost[c].is_empty() {
                    return c as u8;
                }
            }
            return 1;
        }
        let mut r = rng.next_f64() * total;
        let mut last = 1u8;
        for c in 1..=5 {
            if weights[c] > 0.0 {
                last = c as u8;
                r -= weights[c];
                if r <= 0.0 {
                    return last;
                }
            }
        }
        last
    }

    pub fn return_unpurchased_shop(&mut self, bundle: &CompiledBundle, shop: &[ShopSlot]) {
        for s in shop {
            if !s.purchased && s.drawn_from_pool {
                self.return_copies(bundle, s.role_id, 1);
            }
        }
    }

    pub fn roll_shop(
        &mut self,
        bundle: &CompiledBundle,
        level: u8,
        rng: &mut FastRng,
        shop: &mut Vec<ShopSlot>,
        three_star_mask: u64,
    ) {
        self.return_unpurchased_shop(bundle, shop);
        shop.clear();
        let mut cands = [0u8; MAX_CHARS];
        let mut weights = [0u32; MAX_CHARS];
        for idx in 0..bundle.shop_slots {
            let mut picked: Option<u8> = None;
            let mut tried_mask: u8 = 0;
            for _ in 0..5 {
                let cost = self.pick_cost(bundle, level, rng, tried_mask);
                tried_mask |= 1u8 << cost;
                let mut n = 0usize;
                for &rid in &bundle.chars_by_cost[cost as usize] {
                    if (three_star_mask & (1u64 << rid)) != 0 {
                        continue;
                    }
                    let cnt = self.copies_left(bundle, rid);
                    if cnt > 0 {
                        cands[n] = rid;
                        weights[n] = cnt as u32;
                        n += 1;
                    }
                }
                if n > 0 {
                    let pick_i = rng.pick_weighted_u32(&weights[..n]);
                    picked = Some(cands[pick_i]);
                    break;
                }
            }
            if picked.is_none() {
                let mut n = 0usize;
                for ch in &bundle.chars {
                    if n >= MAX_CHARS {
                        break;
                    }
                    if (three_star_mask & (1u64 << ch.id)) == 0 && self.copies_left(bundle, ch.id) > 0 {
                        cands[n] = ch.id;
                        n += 1;
                    }
                }
                if n > 0 {
                    picked = Some(cands[rng.gen_range(n)]);
                }
            }
            if let Some(rid) = picked {
                if self.consume(bundle, rid, 1) > 0 {
                    shop.push(ShopSlot {
                        slot_idx: idx as u8,
                        role_id: rid,
                        cost: bundle.chars[rid as usize].cost,
                        purchased: false,
                        drawn_from_pool: true,
                        ocr_missed: false,
                    });
                }
            }
        }
    }

    pub fn draw_crystal_hero(
        &mut self,
        bundle: &CompiledBundle,
        level: u8,
        rng: &mut FastRng,
        three_star_mask: u64,
        respect_pool_override: Option<bool>,
    ) -> Option<(u8, bool)> {
        let cost = self.pick_cost(bundle, level, rng, 0);
        let src = &bundle.chars_by_cost[cost as usize];
        let mut pool = [0u8; MAX_CHARS];
        let mut n = 0usize;
        for &rid in src {
            if n >= MAX_CHARS {
                break;
            }
            if (three_star_mask & (1u64 << rid)) == 0 {
                pool[n] = rid;
                n += 1;
            }
        }
        if n == 0 {
            for &rid in src {
                if n >= MAX_CHARS {
                    break;
                }
                pool[n] = rid;
                n += 1;
            }
        }
        if n == 0 {
            return None;
        }
        let independent = match respect_pool_override {
            Some(rp) => !rp,
            None => bundle.crystal_drop_independent,
        };
        let mut weights = [0u32; MAX_CHARS];
        if independent {
            for i in 0..n {
                weights[i] = self.copies_left(bundle, pool[i]).max(1) as u32;
            }
            let rid = pool[rng.pick_weighted_u32(&weights[..n])];
            let taken = self.consume(bundle, rid, 1) > 0;
            Some((rid, taken))
        } else {
            let mut avail = [0u8; MAX_CHARS];
            let mut an = 0usize;
            for i in 0..n {
                let c = self.copies_left(bundle, pool[i]);
                if c > 0 {
                    avail[an] = pool[i];
                    weights[an] = c as u32;
                    an += 1;
                }
            }
            if an == 0 {
                return None;
            }
            let rid = avail[rng.pick_weighted_u32(&weights[..an])];
            let taken = self.consume(bundle, rid, 1) > 0;
            Some((rid, taken))
        }
    }
}

/// Resolve `synth_table[a * n_basic + b]`; negative or out-of-range indices mean "no recipe".
#[inline]
fn synth_lookup(bundle: &CompiledBundle, a: i8, b: i8) -> Option<u16> {
    if a < 0 || b < 0 {
        return None;
    }
    let (a, b) = (a as usize, b as usize);
    if a >= bundle.n_basic || b >= bundle.n_basic {
        return None;
    }
    let &adv = bundle.synth_table.get(a * bundle.n_basic + b)?;
    (adv != u16::MAX).then_some(adv)
}

/// Sample up to `k` distinct indices from `0..n`, skipping already-used ones.
///
/// Falls back to the full pool when every candidate is excluded (Python `_draw_modal_options`
/// keeps offering a choice instead of dead-locking the modal).
fn sample_indices_excluding(
    rng: &mut FastRng,
    n: usize,
    k: usize,
    exclude: &[u16],
    out: &mut Vec<usize>,
) {
    out.clear();
    if n == 0 || k == 0 {
        return;
    }
    let mut pool: Vec<usize> = (0..n).filter(|&i| !exclude.contains(&(i as u16))).collect();
    if pool.is_empty() {
        pool = (0..n).collect();
    }
    let take = k.min(pool.len());
    for i in 0..take {
        let j = i + rng.gen_range(pool.len() - i);
        pool.swap(i, j);
        out.push(pool[i]);
    }
}

/// Roll a reforge replacement: never the item being reforged, same category preferred.
fn pick_reforged_item(rng: &mut FastRng, bundle: &CompiledBundle, old_id: u16) -> Option<u16> {
    let old_category = bundle.items.get(old_id as usize).map(|it| it.category_id);
    let mut any: Vec<u16> = Vec::new();
    let mut same_category: Vec<u16> = Vec::new();
    for &id in &bundle.advanced_item_ids {
        if id == old_id {
            continue;
        }
        let Some(data) = bundle.items.get(id as usize) else { continue };
        any.push(id);
        if old_category.is_some_and(|category| data.category_id == category) {
            same_category.push(id);
        }
    }
    let pool = if same_category.is_empty() { any } else { same_category };
    if pool.is_empty() {
        None
    } else {
        Some(pool[rng.gen_range(pool.len())])
    }
}

pub struct SimEnv<'a> {
    pub bundle: &'a CompiledBundle,
    pub difficulty: &'a DifficultyConfig,
    pub realism: &'a RealismCfg,
    pub rng: FastRng,
    pub pool: CardPool,
    pub next_uid: u32,
    pub round_index: usize,
    pub level: u8,
    pub exp: i32,
    pub gold: i32,
    pub hp: i32,
    pub win_streak: i32,
    pub wins: u32,
    pub losses: u32,
    pub total_gold_earned: i32,
    pub total_refreshes: u32,
    pub total_exp_buys: u32,
    pub total_crystal_drops: u32,
    pub bench_size: usize,
    pub max_bag_items: usize,
    pub max_shop_steps: usize,
    pub allow_duplicate_deploy: bool,
    pub shop_locked: bool,
    pub craft_fail_used: bool,
    pub craft_fail_plane: u8,
    pub fatal_guard_used: bool,
    pub scapegoat_used: bool,
    pub last_node_was_combat: bool,
    pub prev_base_income: i32,
    pub generated_hero_copies: i32,
    pub converted_hero_copies: i32,
    pub chimera_triggered_planes: u8,
    pub exp_cost_delta: f64,
    pub exp_cost_delta_lv8: f64,
    pub exp_cost_hp: f64,
    pub sold_out_chance: f64,
    pub craft_fail_chance: f64,
    pub refresh_cost_restore_refreshes: f64,
    pub delayed_gold_queue: Vec<(usize, i32)>,
    pub round_actions_used: u32,
    pub round_action_limit: u32,
    pub budget_cutoff_this_round: bool,
    pub field: Vec<Unit>,
    pub bench: Vec<Unit>,
    pub bag: Vec<u16>,
    pub wrench_count: u32,
    pub shop: Vec<ShopSlot>,
    pub modifiers: ActiveModifiers,
    pub done: bool,
    pub cleared: bool,
    pub pen_auto_affixes: u32,
    pub pen_shop_ocr: u32,
    pub pen_drag_fail: u32,
    pub pen_modal_misread: u32,
    pub pen_mineral_miss: u32,
    pub pen_budget_cutoff: u32,
    pub pen_equip_misplace: u32,
}

impl<'a> SimEnv<'a> {
    pub fn new(
        bundle: &'a CompiledBundle,
        difficulty: &'a DifficultyConfig,
        req: &'a BatchJob,
        seed: u64,
    ) -> Self {
        let mut env = Self {
            bundle,
            difficulty,
            realism: &req.realism,
            rng: FastRng::seed_from_u64(seed),
            pool: CardPool::new(bundle),
            next_uid: 1,
            round_index: 0,
            // Clamp hostile configs: `pop_by_level` / `exp_to_next` are `[_; 12]` tables.
            level: bundle.initial_level.min(bundle.max_level).clamp(1, (MAX_LEVELS - 1) as u8),
            exp: 0,
            gold: if req.initial_gold > 0 { req.initial_gold } else { 6 },
            hp: if req.initial_hp > 0 { req.initial_hp } else { 100 },
            win_streak: 0,
            wins: 0,
            losses: 0,
            total_gold_earned: if req.initial_gold > 0 { req.initial_gold } else { 6 },
            total_refreshes: 0,
            total_exp_buys: 0,
            total_crystal_drops: 0,
            // `free_bench_slot` packs slots into a `u32`, so a slot index must stay below 32.
            bench_size: if req.bench_size > 0 { req.bench_size.min(MAX_BENCH_SIZE - 1) } else { DEFAULT_BENCH_SIZE },
            max_bag_items: if req.max_bag_items > 0 { req.max_bag_items } else { 10 },
            max_shop_steps: if req.max_shop_steps_per_round > 0 { req.max_shop_steps_per_round } else { 24 },
            allow_duplicate_deploy: req.allow_duplicate_deploy,
            shop_locked: false,
            craft_fail_used: false,
            craft_fail_plane: 0,
            fatal_guard_used: false,
            scapegoat_used: false,
            last_node_was_combat: false,
            prev_base_income: 4,
            generated_hero_copies: 0,
            converted_hero_copies: 0,
            chimera_triggered_planes: 0,
            exp_cost_delta: 0.0,
            exp_cost_delta_lv8: 0.0,
            exp_cost_hp: 0.0,
            sold_out_chance: 0.0,
            craft_fail_chance: 0.0,
            refresh_cost_restore_refreshes: 0.0,
            delayed_gold_queue: Vec::new(),
            round_actions_used: 0,
            round_action_limit: 0,
            budget_cutoff_this_round: false,
            field: Vec::with_capacity(14),
            bench: Vec::with_capacity(12),
            bag: Vec::with_capacity(16),
            wrench_count: 0,
            shop: Vec::with_capacity(6),
            modifiers: ActiveModifiers::default(),
            done: false,
            cleared: false,
            pen_auto_affixes: 0,
            pen_shop_ocr: 0,
            pen_drag_fail: 0,
            pen_modal_misread: 0,
            pen_mineral_miss: 0,
            pen_budget_cutoff: 0,
            pen_equip_misplace: 0,
        };

        // Out-of-range ids must never reach `bundle.affixes[...]` (they would panic in combat/agent).
        let mut active_affixes: Vec<u16> = req
            .fixed_affix_ids
            .iter()
            .copied()
            .filter(|&id| (id as usize) < bundle.affixes.len())
            .collect();
        if active_affixes.is_empty() && req.realism.auto_affix_count > 0 && !bundle.affixes.is_empty() {
            let mut idx_buf = Vec::new();
            env.rng.sample_indices(bundle.affixes.len(), req.realism.auto_affix_count, &mut idx_buf);
            for i in idx_buf {
                active_affixes.push(i as u16);
            }
            env.pen_auto_affixes = active_affixes.len() as u32;
        }
        env.modifiers.active_affix_ids = active_affixes.clone();
        if let Some(adv) = &req.adventure_effect {
            env.apply_effect_delta(adv);
        }
        for aid in active_affixes {
            let Some(affix) = bundle.affixes.get(aid as usize) else { continue };
            let eff = affix.effect.clone();
            env.apply_effect_delta(&eff);
        }
        env.modifiers.enemy_ehp_soft_mult = req.realism.enemy_ehp_soft_mult.max(1.0);
        env
    }

    #[inline(always)]
    pub fn max_pop(&self) -> usize {
        let base = self.bundle.pop_by_level[(self.level as usize).clamp(1, 11)] as i32;
        (base + self.modifiers.extra_pop).max(1) as usize
    }

    #[inline(always)]
    pub fn refresh_cost(&self) -> i32 {
        let mut delta = self.modifiers.refresh_cost_delta;
        let thr = self.refresh_cost_restore_refreshes as u32;
        if delta > 0 && thr > 0 && (self.total_refreshes >= thr || self.level >= 9) {
            delta = 0;
        }
        (self.bundle.refresh_cost + delta).max(0)
    }

    #[inline]
    pub fn three_star_mask(&self) -> u64 {
        let mut m = 0u64;
        for u in self.field.iter().chain(self.bench.iter()) {
            if u.star >= 3 {
                m |= 1u64 << u.role_id;
            }
        }
        m
    }

    #[inline]
    pub fn consume_action_budget(&mut self) -> bool {
        if self.round_action_limit == 0 {
            return true;
        }
        if self.round_actions_used >= self.round_action_limit {
            if !self.budget_cutoff_this_round {
                self.pen_budget_cutoff += 1;
                self.budget_cutoff_this_round = true;
            }
            return false;
        }
        self.round_actions_used += 1;
        true
    }

    pub fn apply_effect_delta(&mut self, eff: &EffectDelta) {
        self.modifiers.extra_pop = (self.modifiers.extra_pop + eff.extra_pop).clamp(-1, 3);
        self.modifiers.interest_cap_delta += eff.interest_cap_delta;
        self.modifiers.round_gold_bonus += eff.round_gold_bonus;
        self.modifiers.refresh_cost_delta += eff.refresh_cost_delta;
        self.modifiers.free_refreshes_banked += eff.free_refreshes;
        self.modifiers.team_dps_mult *= eff.team_dps_mult;
        self.modifiers.team_ehp_mult *= eff.team_ehp_mult;
        self.modifiers.team_power_mult *= eff.team_power_mult;
        self.modifiers.enemy_hp_mult *= eff.enemy_hp_mult;
        self.modifiers.enemy_atk_mult *= eff.enemy_atk_mult;
        self.modifiers.boss_enemy_mult *= eff.boss_enemy_mult;
        self.modifiers.non_boss_enemy_mult *= eff.non_boss_enemy_mult;
        self.modifiers.hp_loss_mult *= eff.hp_loss_mult;
        self.modifiers.enemy_speed_pct += eff.enemy_speed_pct;
        self.modifiers.countdown_delta_pct += eff.countdown_delta_pct;
        self.modifiers.combat_countdown_delta_pct += eff.combat_countdown_delta_pct;
        self.modifiers.boss_countdown_delta_pct += eff.boss_countdown_delta_pct;
        if eff.initial_hp_delta != 0 {
            self.hp = (self.hp + eff.initial_hp_delta).max(1);
        }
        for p in 1..=3 {
            if eff.plane_enemy_mults[p] != 0.0 && eff.plane_enemy_mults[p] != 1.0 {
                self.modifiers.plane_enemy_mults[p] *= eff.plane_enemy_mults[p];
            }
        }
        self.exp_cost_delta += eff.exp_cost_delta;
        self.exp_cost_delta_lv8 += eff.exp_cost_delta_lv8;
        self.exp_cost_hp += eff.exp_cost_hp;
        self.sold_out_chance += eff.sold_out_chance;
        self.craft_fail_chance += eff.craft_fail_chance;
        self.refresh_cost_restore_refreshes += eff.refresh_cost_restore_refreshes;
        if eff.delayed_gold_nodes > 0 && eff.delayed_gold_amount > 0 {
            self.delayed_gold_queue
                .push((self.round_index + eff.delayed_gold_nodes as usize, eff.delayed_gold_amount));
        }
        if eff.unit_star_bonus != 0.0 {
            let m = 1.0 + 0.04 * eff.unit_star_bonus;
            self.modifiers.team_dps_mult *= m;
            self.modifiers.team_ehp_mult *= m;
        }
        if eff.bond_count_bonus != 0.0 {
            self.modifiers.team_power_mult *= 1.0 + 0.02 * eff.bond_count_bonus;
        }
        if eff.generic_buff != 1.0 && eff.generic_buff > 0.0 {
            self.modifiers.team_power_mult *= eff.generic_buff;
        }
        if eff.instant_gold != 0 {
            self.gold += eff.instant_gold;
            self.total_gold_earned += eff.instant_gold;
        }
        if eff.instant_exp > 0 {
            self.add_exp(eff.instant_exp);
        }
        if eff.hp_recover > 0 {
            self.hp = (self.hp + eff.hp_recover).min(self.bundle.max_hp);
        }
        if eff.wrench_drop > 0 {
            self.wrench_count += eff.wrench_drop as u32;
        }
        for _ in 0..eff.basic_item_drops {
            self.add_random_basic_item();
        }
        for _ in 0..eff.advanced_item_drops {
            if !self.bundle.advanced_item_ids.is_empty() {
                let it = self.bundle.advanced_item_ids[self.rng.gen_range(self.bundle.advanced_item_ids.len())];
                self.add_item_to_bag(it);
            }
        }
        if eff.emblem_item_id >= 0 {
            self.add_item_to_bag(eff.emblem_item_id as u16);
        }
        for _ in 0..eff.random_emblem {
            if !self.bundle.emblem_item_ids.is_empty() {
                let it = self.bundle.emblem_item_ids[self.rng.gen_range(self.bundle.emblem_item_ids.len())];
                self.add_item_to_bag(it);
            }
        }
        for _ in 0..eff.hero_copies {
            self.grant_halo_target_copy();
        }
        if eff.bond_focus_mask != 0 {
            if self.round_index <= 1 {
                self.modifiers.env_focus_mask |= eff.bond_focus_mask;
            }
            let mut m = eff.bond_focus_mask;
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                self.modifiers.bond_power_mults[b] *= eff.bond_power_bonus;
                m &= m - 1;
            }
        }
        if eff.grant_bond_id >= 0 && (eff.grant_bond_id as usize) < MAX_BONDS {
            let bbit = 1u64 << (eff.grant_bond_id as u8);
            let mut cands = [0u8; MAX_CHARS];
            let mut n = 0usize;
            for ch in &self.bundle.chars {
                if n >= MAX_CHARS {
                    break;
                }
                if ch.cost <= 2 && (ch.bond_mask & bbit) != 0 {
                    cands[n] = ch.id;
                    n += 1;
                }
            }
            if n > 0 {
                let rid = cands[self.rng.gen_range(n)];
                self.acquire_hero_copy(rid);
            }
        }
    }

    pub fn add_exp(&mut self, amount: i32) {
        if amount <= 0 || self.level >= self.bundle.max_level {
            return;
        }
        self.exp += amount;
        while self.level < self.bundle.max_level {
            let need = self
                .bundle
                .exp_to_next
                .get(self.level as usize)
                .copied()
                .unwrap_or(0);
            if need <= 0 || self.exp < need {
                break;
            }
            self.exp -= need;
            self.level += 1;
        }
    }

    pub fn buy_exp(&mut self) -> bool {
        if self.level >= self.bundle.max_level {
            return false;
        }
        let lv8_tax = if self.level >= 8 { self.exp_cost_delta_lv8 as i32 } else { 0 };
        let cost = (self.bundle.buy_exp_cost + (self.exp_cost_delta as i32) + lv8_tax).max(0);
        let hp_cost = self.exp_cost_hp as i32;
        if hp_cost > 0 {
            if self.hp <= hp_cost || !self.consume_action_budget() {
                return false;
            }
            self.hp -= hp_cost;
        } else {
            if self.gold < cost || !self.consume_action_budget() {
                return false;
            }
            self.gold -= cost;
        }
        self.total_exp_buys += 1;
        self.add_exp(self.bundle.buy_exp_gain);
        true
    }

    #[inline]
    pub fn add_item_to_bag(&mut self, item_id: u16) -> bool {
        if self.bag.len() >= self.max_bag_items {
            return false;
        }
        self.bag.push(item_id);
        true
    }

    #[inline]
    pub fn add_random_basic_item(&mut self) {
        if !self.bundle.basic_item_ids.is_empty() && self.bag.len() < self.max_bag_items {
            let it = self.bundle.basic_item_ids[self.rng.gen_range(self.bundle.basic_item_ids.len())];
            self.bag.push(it);
        }
    }

    #[inline]
    pub fn overflow_items(&mut self, items: &[u16]) {
        for &it in items {
            self.bag.push(it);
        }
    }

    fn free_bench_slot(&self) -> Option<u8> {
        let mut used = 0u32;
        for u in &self.bench {
            if (u.slot_idx as usize) < 32 {
                used |= 1u32 << u.slot_idx;
            }
        }
        for i in 0..self.bench_size {
            if (used & (1u32 << i)) == 0 {
                return Some(i as u8);
            }
        }
        None
    }

    #[inline]
    pub fn can_immediate_merge(&self, role_id: u8) -> bool {
        let mut cnt = 0u8;
        for u in self.field.iter().chain(self.bench.iter()) {
            if u.role_id == role_id && u.star == 1 {
                cnt += 1;
                if cnt >= 2 {
                    return true;
                }
            }
        }
        false
    }

    fn try_merge_stars(&mut self, role_id: u8) {
        for target_star in 1u8..=2u8 {
            loop {
                // Collect (is_field, idx, item_len, uid)
                let mut matches: [(bool, usize, u8, u32); 16] = [(false, 0, 0, 0); 16];
                let mut mn = 0usize;
                for (i, u) in self.field.iter().enumerate() {
                    if u.role_id == role_id && u.star == target_star && mn < 16 {
                        matches[mn] = (true, i, u.item_len, u.uid);
                        mn += 1;
                    }
                }
                for (i, u) in self.bench.iter().enumerate() {
                    if u.role_id == role_id && u.star == target_star && mn < 16 {
                        matches[mn] = (false, i, u.item_len, u.uid);
                        mn += 1;
                    }
                }
                if mn < 3 {
                    break;
                }
                matches[..mn].sort_by(|a, b| {
                    b.0.cmp(&a.0)
                        .then_with(|| b.2.cmp(&a.2))
                        .then_with(|| a.3.cmp(&b.3))
                });
                let host_uid = matches[0].3;
                let cons_uids = [matches[1].3, matches[2].3];
                let mut transfer_items = [0u16; 6];
                let mut tn = 0usize;
                for cuid in cons_uids {
                    if let Some(pos) = self.field.iter().position(|u| u.uid == cuid) {
                        let u = self.field.remove(pos);
                        for &it in u.items_slice() {
                            transfer_items[tn] = it;
                            tn += 1;
                        }
                    } else if let Some(pos) = self.bench.iter().position(|u| u.uid == cuid) {
                        let u = self.bench.remove(pos);
                        for &it in u.items_slice() {
                            transfer_items[tn] = it;
                            tn += 1;
                        }
                    }
                }
                let host_slots = self.bundle.chars[role_id as usize]
                    .equip_slots
                    .min(MAX_UNIT_ITEMS as u8);
                let mut overflow = [0u16; 6];
                let mut on = 0usize;
                let host = self
                    .field
                    .iter_mut()
                    .find(|u| u.uid == host_uid)
                    .or_else(|| self.bench.iter_mut().find(|u| u.uid == host_uid));
                if let Some(h) = host {
                    h.star = target_star + 1;
                    for &it in &transfer_items[..tn] {
                        if host_slots > 0 && h.item_len < host_slots {
                            h.items[h.item_len as usize] = it;
                            h.item_len += 1;
                            let eb = self.bundle.items[it as usize].emblem_bond_id;
                            if eb >= 0 {
                                h.emblem_bond_mask |= 1u64 << (eb as u8);
                            }
                        } else {
                            overflow[on] = it;
                            on += 1;
                        }
                    }
                }
                if on > 0 {
                    self.overflow_items(&overflow[..on]);
                }
            }
        }
    }

    pub fn add_hero_to_roster(&mut self, role_id: u8) -> bool {
        let ch = &self.bundle.chars[role_id as usize];
        if let Some(slot) = self.free_bench_slot() {
            let uid = self.next_uid;
            self.next_uid += 1;
            self.bench.push(Unit {
                uid,
                role_id,
                cost: ch.cost,
                star: 1,
                zone: 2,
                slot_idx: slot,
                items: [0; 3],
                item_len: 0,
                emblem_bond_mask: 0,
            });
            self.try_merge_stars(role_id);
            return true;
        }
        if self.can_immediate_merge(role_id) {
            let uid = self.next_uid;
            self.next_uid += 1;
            self.bench.push(Unit {
                uid,
                role_id,
                cost: ch.cost,
                star: 1,
                zone: 2,
                slot_idx: self.bench_size as u8,
                items: [0; 3],
                item_len: 0,
                emblem_bond_mask: 0,
            });
            self.try_merge_stars(role_id);
            for i in 0..self.bench.len() {
                if (self.bench[i].slot_idx as usize) >= self.bench_size {
                    let s = self.free_bench_slot().unwrap_or(i as u8);
                    self.bench[i].slot_idx = s;
                }
            }
            return true;
        }
        self.converted_hero_copies += 1;
        self.gold += ch.cost as i32;
        self.total_gold_earned += ch.cost as i32;
        false
    }

    pub fn acquire_hero_copy(&mut self, role_id: u8) {
        if self.pool.consume(self.bundle, role_id, 1) == 0 {
            self.generated_hero_copies += 1;
        }
        self.add_hero_to_roster(role_id);
    }

    pub fn grant_halo_target_copy(&mut self) {
        let rid = if let Some(&(_, t)) = self.modifiers.selected_halos.last() {
            t
        } else {
            let t3 = self.three_star_mask();
            let mut pool = [0u8; MAX_CHARS];
            let mut n = 0usize;
            for ch in &self.bundle.chars {
                if n >= MAX_CHARS {
                    break;
                }
                if (t3 & (1u64 << ch.id)) == 0 {
                    pool[n] = ch.id;
                    n += 1;
                }
            }
            if n == 0 {
                return;
            }
            pool[self.rng.gen_range(n)]
        };
        self.acquire_hero_copy(rid);
    }

    pub fn refresh_shop(&mut self, free: bool) -> bool {
        if !free {
            let rc = self.refresh_cost();
            if self.modifiers.free_refreshes_banked <= 0 && self.gold < rc {
                return false;
            }
            if !self.consume_action_budget() {
                return false;
            }
            if self.modifiers.free_refreshes_banked > 0 {
                self.modifiers.free_refreshes_banked -= 1;
            } else {
                self.gold -= rc;
            }
            self.total_refreshes += 1;
        }
        self.shop_locked = false;
        let t3 = self.three_star_mask();
        self.pool.roll_shop(self.bundle, self.level, &mut self.rng, &mut self.shop, t3);
        if self.sold_out_chance > 0.0 && !self.shop.is_empty() && self.rng.next_f64() < self.sold_out_chance {
            if let Some(dead) = self.shop.pop() {
                self.pool.return_copies(self.bundle, dead.role_id, 1);
            }
        }
        if self.realism.shop_ocr_miss_prob > 0.0 {
            for s in &mut self.shop {
                if self.rng.next_f64() < self.realism.shop_ocr_miss_prob {
                    s.ocr_missed = true;
                    self.pen_shop_ocr += 1;
                }
            }
        }
        true
    }

    pub fn buy_shop_slot(&mut self, slot_pos: usize) -> bool {
        if slot_pos >= self.shop.len() || self.shop[slot_pos].purchased {
            return false;
        }
        let cost = self.shop[slot_pos].cost as i32;
        let rid = self.shop[slot_pos].role_id;
        if self.gold < cost {
            return false;
        }
        if self.free_bench_slot().is_none() && !self.can_immediate_merge(rid) {
            return false;
        }
        if !self.consume_action_budget() {
            return false;
        }
        self.gold -= cost;
        self.shop[slot_pos].purchased = true;
        self.add_hero_to_roster(rid);
        true
    }

    pub fn sell_unit(&mut self, uid: u32) -> i32 {
        let bench_pos = self.bench.iter().position(|u| u.uid == uid);
        let field_pos = if bench_pos.is_none() {
            self.field.iter().position(|u| u.uid == uid)
        } else {
            None
        };
        if bench_pos.is_none() && field_pos.is_none() {
            return 0;
        }
        if !self.consume_action_budget() {
            return 0;
        }
        let u = if let Some(p) = bench_pos {
            self.bench.remove(p)
        } else {
            self.field.remove(field_pos.unwrap())
        };
        let refund = self.bundle.sell_refund[(u.cost as usize).clamp(1, 5)][(u.star as usize).clamp(1, 3)];
        self.gold += refund;
        self.total_gold_earned += refund;
        self.pool.return_copies(self.bundle, u.role_id, u.copies_consumed());
        self.overflow_items(u.items_slice());
        refund
    }

    fn has_duplicate_on_field(&self, role_id: u8, exclude_uid: Option<u32>) -> bool {
        if self.allow_duplicate_deploy {
            return false;
        }
        let gid = self.bundle.chars[role_id as usize].source_group_id;
        for u in &self.field {
            if Some(u.uid) == exclude_uid {
                continue;
            }
            if u.role_id == role_id || self.bundle.chars[u.role_id as usize].source_group_id == gid {
                return true;
            }
        }
        false
    }

    fn default_deploy_row(&self, rid: u8, star: u8, exclude_uid: Option<u32>) -> u8 {
        let ch = &self.bundle.chars[rid as usize];
        if ch.preferred_row == ROW_BACK {
            return ROW_BACK;
        }
        if ch.preferred_row == ROW_FRONT {
            return ROW_FRONT;
        }
        if ch.preferred_row == ROW_BOTH && (ch.flags & CF_PURE_CARRY) != 0 {
            for other in &self.field {
                if exclude_uid == Some(other.uid) {
                    continue;
                }
                let och = &self.bundle.chars[other.role_id as usize];
                if (och.flags & CF_CARRY) != 0
                    && (och.preferred_row == ROW_FRONT
                        || other.star > star
                        || (other.star == star && (och.flags & CF_PURE_CARRY) != 0))
                {
                    return ROW_BACK;
                }
            }
        }
        ROW_FRONT
    }

    pub fn deploy_unit(&mut self, uid: u32) -> bool {
        if self.field.len() >= self.max_pop() {
            return false;
        }
        let Some(pos) = self.bench.iter().position(|u| u.uid == uid) else {
            return false;
        };
        let rid = self.bench[pos].role_id;
        if self.has_duplicate_on_field(rid, None) {
            return false;
        }
        if !self.consume_action_budget() {
            return false;
        }
        if self.realism.drag_fail_prob > 0.0 && self.rng.next_f64() < self.realism.drag_fail_prob {
            self.pen_drag_fail += 1;
            return false;
        }
        let mut u = self.bench.remove(pos);
        u.zone = self.default_deploy_row(rid, u.star, None);
        u.slot_idx = self.field.len() as u8;
        self.field.push(u);
        true
    }

    pub fn replace_field_unit(&mut self, bench_uid: u32, field_uid: u32) -> bool {
        let Some(bpos) = self.bench.iter().position(|u| u.uid == bench_uid) else {
            return false;
        };
        let Some(fpos) = self.field.iter().position(|u| u.uid == field_uid) else {
            return false;
        };
        let brid = self.bench[bpos].role_id;
        if self.has_duplicate_on_field(brid, Some(field_uid)) {
            return false;
        }
        if !self.consume_action_budget() {
            return false;
        }
        if self.realism.drag_fail_prob > 0.0 && self.rng.next_f64() < self.realism.drag_fail_prob {
            self.pen_drag_fail += 1;
            return false;
        }
        let mut b = self.bench.remove(bpos);
        let mut f = self.field.remove(fpos);
        let (bs, fs) = (b.slot_idx, f.slot_idx);
        b.zone = self.default_deploy_row(brid, b.star, Some(field_uid));
        b.slot_idx = fs;
        f.zone = 2;
        f.slot_idx = bs;
        self.field.push(b);
        self.bench.push(f);
        true
    }

    pub fn equip_bag_item(&mut self, bag_idx: usize, target_uid: u32) -> bool {
        if bag_idx >= self.bag.len() {
            return false;
        }
        let item_id = self.bag[bag_idx];
        let it = &self.bundle.items[item_id as usize];
        let mut target_in_field = true;
        let mut target_pos = self.field.iter().position(|u| u.uid == target_uid);
        if target_pos.is_none() {
            target_in_field = false;
            target_pos = self.bench.iter().position(|u| u.uid == target_uid);
        }
        let Some(mut pos) = target_pos else {
            return false;
        };
        let u = if target_in_field { &self.field[pos] } else { &self.bench[pos] };
        // `Unit::items` is `[u16; 3]`: never trust a bundle that claims more slots than that.
        let slots = self.bundle.chars[u.role_id as usize]
            .equip_slots
            .min(MAX_UNIT_ITEMS as u8);
        if slots == 0 {
            return false;
        }
        // 随便骰子 hard constraint: only on 0-item unit, occupies all slots
        if (it.flags & IF_DICE) != 0 && u.item_len > 0 {
            return false;
        }
        if u.items_slice().iter().any(|&ex| (self.bundle.items[ex as usize].flags & IF_DICE) != 0) {
            return false;
        }
        let is_basic = (it.flags & IF_BASIC) != 0;
        let mut synth_slot: Option<(usize, u16)> = None;
        if is_basic {
            for (i, &ex) in u.items_slice().iter().enumerate() {
                let Some(ex_it) = self.bundle.items.get(ex as usize) else { continue };
                if (ex_it.flags & IF_BASIC) != 0 {
                    if let Some(adv) = synth_lookup(&self.bundle, it.basic_idx, ex_it.basic_idx) {
                        synth_slot = Some((i, adv));
                        break;
                    }
                }
            }
        }
        if synth_slot.is_none() && u.item_len >= slots {
            return false;
        }
        if !self.consume_action_budget() {
            return false;
        }
        if self.realism.drag_fail_prob > 0.0 && self.rng.next_f64() < self.realism.drag_fail_prob {
            self.pen_drag_fail += 1;
            return false;
        }
        if self.realism.equip_misplace_prob > 0.0
            && self.field.len() >= 2
            && self.rng.next_f64() < self.realism.equip_misplace_prob
        {
            let mut alts = [0usize; 16];
            let mut an = 0usize;
            for (fi, fu) in self.field.iter().enumerate() {
                let fs = self.bundle.chars[fu.role_id as usize].equip_slots;
                if fu.uid != target_uid && fs > 0 && fu.item_len < fs && an < 16 {
                    alts[an] = fi;
                    an += 1;
                }
            }
            if an > 0 {
                pos = alts[self.rng.gen_range(an)];
                target_in_field = true;
                self.pen_equip_misplace += 1;
                // Re-evaluate synth_slot for misplaced target
                synth_slot = None;
                if is_basic {
                    for (i, &ex) in self.field[pos].items_slice().iter().enumerate() {
                        let Some(ex_it) = self.bundle.items.get(ex as usize) else { continue };
                        if (ex_it.flags & IF_BASIC) != 0 {
                            if let Some(adv) = synth_lookup(&self.bundle, it.basic_idx, ex_it.basic_idx) {
                                synth_slot = Some((i, adv));
                                break;
                            }
                        }
                    }
                }
            }
        }

        if let Some((ex_idx, adv_id)) = synth_slot {
            self.bag.remove(bag_idx);
            let final_it = if self.craft_fail_chance > 0.0
                && !self.craft_fail_used
                && self.rng.next_f64() < self.craft_fail_chance
            {
                self.craft_fail_used = true;
                self.bundle.trash_item_id
            } else {
                adv_id
            };
            let u_mut = if target_in_field { &mut self.field[pos] } else { &mut self.bench[pos] };
            u_mut.items[ex_idx] = final_it;
            return true;
        }

        let u_mut = if target_in_field { &mut self.field[pos] } else { &mut self.bench[pos] };
        let slots2 = self.bundle.chars[u_mut.role_id as usize]
            .equip_slots
            .min(MAX_UNIT_ITEMS as u8);
        if u_mut.item_len >= slots2 || u_mut.item_len as usize >= MAX_UNIT_ITEMS {
            return false;
        }
        self.bag.remove(bag_idx);
        u_mut.items[u_mut.item_len as usize] = item_id;
        u_mut.item_len += 1;
        if it.emblem_bond_id >= 0 {
            u_mut.emblem_bond_mask |= 1u64 << (it.emblem_bond_id as u8);
        }
        true
    }

    pub fn use_wrench_detach(&mut self, target_uid: u32) -> [u16; 3] {
        let mut out = [u16::MAX; 3];
        if self.wrench_count == 0 {
            return out;
        }
        let fpos = self.field.iter().position(|u| u.uid == target_uid);
        let bpos = if fpos.is_none() {
            self.bench.iter().position(|u| u.uid == target_uid)
        } else {
            None
        };
        if fpos.is_none() && bpos.is_none() {
            return out;
        }
        let has_items = if let Some(p) = fpos {
            self.field[p].item_len > 0
        } else {
            self.bench[bpos.unwrap()].item_len > 0
        };
        if !has_items || !self.consume_action_budget() {
            return out;
        }
        if self.realism.drag_fail_prob > 0.0 && self.rng.next_f64() < self.realism.drag_fail_prob {
            self.pen_drag_fail += 1;
            return out;
        }
        self.wrench_count -= 1;
        let u_mut = if let Some(p) = fpos {
            &mut self.field[p]
        } else {
            &mut self.bench[bpos.unwrap()]
        };
        let len = (u_mut.item_len as usize).min(MAX_UNIT_ITEMS);
        for i in 0..len {
            out[i] = u_mut.items[i];
        }
        u_mut.item_len = 0;
        u_mut.emblem_bond_mask = 0;
        for &it in &out[..len] {
            self.bag.push(it);
        }
        out
    }

    pub fn pool_delta(&self) -> i32 {
        let shop_held: i32 = self
            .shop
            .iter()
            .filter(|s| !s.purchased && s.drawn_from_pool)
            .count() as i32;
        let roster: i32 = self
            .field
            .iter()
            .chain(self.bench.iter())
            .map(|u| u.copies_consumed() as i32)
            .sum();
        let rem = self.pool.remaining_total();
        let accounted = rem + shop_held + roster + self.converted_hero_copies - self.generated_hero_copies;
        self.pool.initial_total - accounted
    }

    pub fn step_round<A: crate::sim::agent::SimAgent>(&mut self, agent: &mut A) {
        if self.done {
            return;
        }
        if self.round_index >= self.bundle.stages.len() {
            self.done = true;
            self.cleared = true;
            return;
        }
        let stage = &self.bundle.stages[self.round_index];
        let plane = stage.plane;
        if plane != self.craft_fail_plane {
            self.craft_fail_plane = plane;
            self.craft_fail_used = false;
        }
        self.round_actions_used = 0;
        self.round_action_limit = if self.realism.action_budget_per_round <= 0.0 {
            0
        } else {
            let base = self.realism.action_budget_per_round as u32;
            let frac = self.realism.action_budget_per_round - (base as f64);
            if frac > 1e-6 && self.rng.next_f64() < frac {
                base + 1
            } else {
                base.max(1)
            }
        };
        self.budget_cutoff_this_round = false;

        // Delayed gold
        if !self.delayed_gold_queue.is_empty() {
            let r_idx = self.round_index;
            let mut keep = Vec::new();
            for &(trig, amt) in &self.delayed_gold_queue {
                if r_idx >= trig {
                    self.gold += amt;
                    self.total_gold_earned += amt;
                } else {
                    keep.push((trig, amt));
                }
            }
            self.delayed_gold_queue = keep;
        }

        // Round income & natural exp
        if self.round_index > 0 && self.last_node_was_combat {
            let step = self.bundle.interest_step.max(1);
            let max_bonus = (self.bundle.interest_max_bonus + self.modifiers.interest_cap_delta).max(0);
            let interest = ((self.gold / step) * self.bundle.interest_per_step).clamp(0, max_bonus);
            let streak = if self.win_streak <= 0 { 0 } else { self.win_streak.min(3) };
            let total_inc = self.prev_base_income + interest + streak + self.modifiers.round_gold_bonus;
            self.gold += total_inc;
            self.total_gold_earned += total_inc;
            self.add_exp(self.bundle.natural_exp_per_round);
        }

        // Shop refresh
        if self.shop_locked && !self.shop.is_empty() {
            self.shop_locked = false;
        } else {
            self.refresh_shop(true);
        }

        // Stage mineral orbs (gold, equip, crystal, wrench)
        let miss_p = self.realism.mineral_miss_prob;
        let n_gold = self.rng.randint(stage.gold_drop_lo, stage.gold_drop_hi);
        if n_gold > 0 {
            if miss_p > 0.0 && self.rng.next_f64() < miss_p {
                self.pen_mineral_miss += 1;
            } else {
                self.gold += n_gold;
                self.total_gold_earned += n_gold;
            }
        }
        let n_eq = self.rng.randint(stage.equip_drop_lo, stage.equip_drop_hi);
        for _ in 0..n_eq {
            let item_id = if (stage.node_type == 3 || stage.node_type == 2)
                && !self.bundle.advanced_item_ids.is_empty()
                && self.rng.next_f64() < 0.22
            {
                self.bundle.advanced_item_ids[self.rng.gen_range(self.bundle.advanced_item_ids.len())]
            } else if !self.bundle.basic_item_ids.is_empty() {
                self.bundle.basic_item_ids[self.rng.gen_range(self.bundle.basic_item_ids.len())]
            } else {
                continue;
            };
            if miss_p > 0.0 && self.rng.next_f64() < miss_p {
                self.pen_mineral_miss += 1;
            } else {
                self.add_item_to_bag(item_id);
            }
        }
        let n_crys = self.rng.randint(stage.crystal_drop_lo, stage.crystal_drop_hi);
        for _ in 0..n_crys {
            let t3 = self.three_star_mask();
            if let Some((rid, from_pool)) =
                self.pool.draw_crystal_hero(self.bundle, self.level, &mut self.rng, t3, None)
            {
                if miss_p > 0.0 && self.rng.next_f64() < miss_p {
                    self.pen_mineral_miss += 1;
                    if from_pool {
                        self.pool.return_copies(self.bundle, rid, 1);
                    }
                } else {
                    self.total_crystal_drops += 1;
                    if !from_pool {
                        self.generated_hero_copies += 1;
                    }
                    self.add_hero_to_roster(rid);
                }
            }
        }
        if plane >= 2 && (stage.node_type == 3 || stage.node_type == 2) && self.rng.next_f64() < 0.25 {
            if miss_p > 0.0 && self.rng.next_f64() < miss_p {
                self.pen_mineral_miss += 1;
            } else {
                self.wrench_count += 1;
            }
        }

        // Modals
        let mut extra_enemy_mult = 1.0f64;
        for &mk in &stage.triggers_modal {
            extra_enemy_mult *= self.resolve_modal(agent, mk, plane);
        }
        // Chimera garden auto-trigger
        let pbit = 1u8 << plane;
        if (self.chimera_triggered_planes & pbit) == 0 && !stage.triggers_modal.contains(&5) {
            if let Some(cb_idx) = self.bundle.bonds.iter().position(|b| b.is_chimera_bond) {
                let ab = compute_active_bonds(self.bundle, &self.field);
                if ab[cb_idx] >= 3 {
                    self.chimera_triggered_planes |= pbit;
                    extra_enemy_mult *= self.resolve_modal(agent, 5, plane);
                }
            }
        }

        // Agent prep phase
        agent.act_prep(self, plane);

        // Combat phase
        if stage.node_type != 1 {
            self.last_node_was_combat = true;
            let outcome = resolve_battle(
                self.bundle,
                stage,
                self.difficulty,
                &self.field,
                &self.modifiers,
                &mut self.rng,
                extra_enemy_mult,
                self.bag.len(),
                self.round_index,
            );
            if outcome.won {
                self.wins += 1;
                self.win_streak += 1;
                if stage.node_type == 3 && (plane == 1 || plane == 2) {
                    self.add_random_basic_item();
                }
            } else {
                // Scapegoat check
                let mut sg_pos: Option<(usize, u8)> = None;
                if !self.scapegoat_used {
                    for (hi, &(hid, target_role)) in self.modifiers.selected_halos.iter().enumerate() {
                        if self
                            .bundle
                            .halo_cards
                            .get(hid as usize)
                            .is_some_and(|card| card.is_scapegoat)
                        {
                            sg_pos = Some((hi, target_role));
                            break;
                        }
                    }
                }
                // Parity with Python `cw_sim/environment.py`: scapegoat only triggers when its
                // bound role is actually deployed on the field (never grant free win for an absent unit).
                let victim_hit = sg_pos.and_then(|(hi, target_role)| {
                    self.field.iter().position(|u| u.role_id == target_role).map(|vpos| (hi, vpos))
                });
                if let Some((hi, vpos)) = victim_hit {
                    self.scapegoat_used = true;
                    let victim = self.field.remove(vpos);
                    self.pool.return_copies(self.bundle, victim.role_id, victim.copies_consumed());
                    self.overflow_items(victim.items_slice());
                    let refund = (victim.cost as i32).max(1);
                    self.gold += refund;
                    self.total_gold_earned += refund;
                    self.modifiers.selected_halos.remove(hi);
                    self.wins += 1;
                    self.win_streak += 1;
                } else {
                    self.losses += 1;
                    self.win_streak = 0;
                    let next_hp = self.hp - outcome.hp_loss;
                    if next_hp <= 0 && self.hp > 1 && !self.fatal_guard_used {
                        self.fatal_guard_used = true;
                        self.hp = 1;
                    } else {
                        self.hp = next_hp.max(0);
                    }
                }
            }
        } else {
            self.last_node_was_combat = false;
        }

        self.prev_base_income = stage.base_income;
        self.round_index += 1;
        if self.hp <= 0 {
            self.done = true;
            self.cleared = false;
        } else if self.round_index >= self.bundle.stages.len() {
            self.done = true;
            self.cleared = true;
        }
    }

    fn apply_modal_noise(&mut self, chosen_idx: usize, n: usize) -> usize {
        if self.realism.modal_ocr_noise_prob > 0.0
            && n > 1
            && self.rng.next_f64() < self.realism.modal_ocr_noise_prob
        {
            self.pen_modal_misread += 1;
            let mut pick = self.rng.gen_range(n - 1);
            if pick >= chosen_idx {
                pick += 1;
            }
            return pick;
        }
        chosen_idx
    }

    fn resolve_modal<A: crate::sim::agent::SimAgent>(
        &mut self,
        agent: &mut A,
        kind: u8,
        plane: u8,
    ) -> f64 {
        match kind {
            // 0 = env_select
            0 => {
                let cards = &self.bundle.env_cards;
                if cards.is_empty() {
                    return 1.0;
                }
                let choices = self.bundle.env_choices.max(1);
                let mut opts = Vec::with_capacity(4);
                self.rng.sample_indices(cards.len(), choices, &mut opts);
                if agent.should_refresh_modal(self, 0, &opts) {
                    let mut opts2 = Vec::with_capacity(4);
                    self.rng.sample_indices(cards.len(), choices, &mut opts2);
                    if !opts2.is_empty() {
                        opts = opts2;
                    }
                }
                let ci = self.apply_modal_noise(agent.choose_modal_idx(self, 0, &opts), opts.len());
                let Some(&card_id) = opts.get(ci) else { return 1.0 };
                self.modifiers.selected_env_id = Some(card_id as u16);
                let eff = &self.bundle.env_cards[card_id].effect;
                self.apply_effect_delta(eff);
                1.0
            }
            // 1 = strategy_select
            1 => {
                let cards = &self.bundle.strategy_cards;
                if cards.is_empty() {
                    return 1.0;
                }
                // Parity with Python `nodes.py::_resolve_strategy_select`: an already-selected
                // strategy is never offered again.
                let exclude: Vec<u16> = self.modifiers.selected_strategy_ids.clone();
                let choices = self.bundle.strategy_choices.max(1);
                let mut opts = Vec::with_capacity(4);
                sample_indices_excluding(&mut self.rng, cards.len(), choices, &exclude, &mut opts);
                if agent.should_refresh_modal(self, 1, &opts) {
                    let mut opts2 = Vec::with_capacity(4);
                    sample_indices_excluding(&mut self.rng, cards.len(), choices, &exclude, &mut opts2);
                    if !opts2.is_empty() {
                        opts = opts2;
                    }
                }
                if opts.is_empty() {
                    return 1.0;
                }
                let ci = self.apply_modal_noise(agent.choose_modal_idx(self, 1, &opts), opts.len());
                let Some(&card_id) = opts.get(ci) else { return 1.0 };
                self.modifiers.selected_strategy_ids.push(card_id as u16);
                let eff = &self.bundle.strategy_cards[card_id].effect;
                self.apply_effect_delta(eff);
                1.0
            }
            // 2 = supply
            2 => {
                let n_opts = self.bundle.supply_option_count.max(1).min(8);
                let mut heroes: [(Option<u8>, bool, u16); 8] = [(None, false, 0); 8];
                for i in 0..n_opts {
                    let t3 = self.three_star_mask();
                    let h = self.pool.draw_crystal_hero(self.bundle, self.level, &mut self.rng, t3, None);
                    let mut item_id = if !self.bundle.basic_item_ids.is_empty() {
                        self.bundle.basic_item_ids[self.rng.gen_range(self.bundle.basic_item_ids.len())]
                    } else {
                        0
                    };
                    if i == n_opts - 1 && !self.bundle.emblem_item_ids.is_empty() && self.rng.next_f64() < 0.30 {
                        item_id = self.bundle.emblem_item_ids[self.rng.gen_range(self.bundle.emblem_item_ids.len())];
                    }
                    heroes[i] = match h {
                        Some((rid, fp)) => (Some(rid), fp, item_id),
                        None => (None, false, item_id),
                    };
                }
                let ci = self.apply_modal_noise(agent.choose_supply_idx(self, &heroes[..n_opts]), n_opts);
                let (chosen_hero, chosen_fp, chosen_item) = heroes[ci];
                if let Some(rid) = chosen_hero {
                    if !chosen_fp {
                        self.generated_hero_copies += 1;
                    }
                    self.add_hero_to_roster(rid);
                }
                // Refund unchosen drawn_from_pool heroes
                for (i, &(h, fp, _)) in heroes[..n_opts].iter().enumerate() {
                    if i != ci && fp {
                        if let Some(rid) = h {
                            self.pool.return_copies(self.bundle, rid, 1);
                        }
                    }
                }
                self.add_item_to_bag(chosen_item);
                1.0
            }
            // 3 = encounter
            3 => {
                let tiers = &self.bundle.encounter_tiers;
                if tiers.is_empty() {
                    return 1.0;
                }
                let want_high = agent.want_high_encounter(self);
                let mut ci = 0usize;
                for (i, t) in tiers.iter().enumerate() {
                    if t.is_high == want_high {
                        ci = i;
                        break;
                    }
                }
                ci = self.apply_modal_noise(ci, tiers.len());
                let t = &tiers[ci];
                if t.gold_bonus > 0 {
                    self.gold += t.gold_bonus;
                    self.total_gold_earned += t.gold_bonus;
                }
                for _ in 0..t.items {
                    self.add_random_basic_item();
                }
                t.enemy_mult
            }
            // 4 = tea_break
            4 => {
                let opts = &self.bundle.tea_break_options;
                if opts.is_empty() {
                    self.add_random_basic_item();
                    return 1.0;
                }
                let pk = (plane as usize).clamp(1, 3);
                let mut best_i = 0usize;
                let mut best_w = f64::NEG_INFINITY;
                for (i, o) in opts.iter().enumerate() {
                    let mut w = o.stage_weights[pk];
                    if o.low_hp_threshold >= 0 && self.hp <= o.low_hp_threshold {
                        w += o.low_hp_bonus;
                    }
                    if w > best_w {
                        best_w = w;
                        best_i = i;
                    }
                }
                let ci = self.apply_modal_noise(best_i, opts.len());
                let eff = &opts[ci].effect;
                self.apply_effect_delta(eff);
                1.0
            }
            // 5 = chimera_garden
            5 => {
                let opts = &self.bundle.chimera_options;
                if opts.is_empty() {
                    return 1.0;
                }
                let pk = (plane as usize).clamp(1, 3);
                let fmask = self.field.iter().fold(0u64, |acc, u| acc | (1u64 << u.role_id));
                let mut weights: Vec<f64> = opts
                    .iter()
                    .map(|o| {
                        let mut w = o.stage_weights[pk].max(1.0);
                        if o.proto_role_id >= 0 && (fmask & (1u64 << (o.proto_role_id as u8))) != 0 {
                            w += o.proto_bonus;
                        }
                        w
                    })
                    .collect();
                let k = self.bundle.chimera_choices.min(opts.len());
                let mut best_i = 0usize;
                let mut best_w = f64::NEG_INFINITY;
                for _ in 0..k {
                    let pick = self.rng.pick_weighted_f64(&weights);
                    if weights[pick] > best_w {
                        best_w = weights[pick];
                        best_i = pick;
                    }
                    weights[pick] = 0.0;
                }
                let eff = &opts[best_i].effect;
                self.apply_effect_delta(eff);
                1.0
            }
            // 6 = protagonist_halo
            6 => {
                let cards = &self.bundle.halo_cards;
                if cards.is_empty() || self.field.is_empty() {
                    return 1.0;
                }
                let choices = self.bundle.halo_choices.max(1);
                let mut opts = Vec::with_capacity(4);
                self.rng.sample_indices(cards.len(), choices, &mut opts);
                for _ in 0..2 {
                    if self.gold < self.bundle.halo_refresh_cost || !agent.should_refresh_modal(self, 6, &opts) {
                        break;
                    }
                    self.gold -= self.bundle.halo_refresh_cost;
                    let mut opts2 = Vec::with_capacity(4);
                    self.rng.sample_indices(cards.len(), choices, &mut opts2);
                    if !opts2.is_empty() {
                        opts = opts2;
                    }
                }
                if opts.is_empty() {
                    return 1.0;
                }
                let ci = self.apply_modal_noise(agent.choose_modal_idx(self, 6, &opts), opts.len());
                let Some(&card_id) = opts.get(ci) else { return 1.0 };
                if card_id >= self.bundle.halo_cards.len() {
                    return 1.0;
                }
                let target_role = agent.choose_halo_target(self, card_id);
                self.modifiers.selected_halos.push((card_id as u16, target_role));
                let eff = &self.bundle.halo_cards[card_id].effect;
                self.apply_effect_delta(eff);
                1.0
            }
            // 7 = train_shop
            7 => {
                // Pick gold (weight 70) / basic_item (65) / hero (60) / adv_item (55)
                let weights = [55.0, 65.0, 70.0, 60.0];
                let pick = self.rng.pick_weighted_f64(&weights);
                match pick {
                    0 if !self.bundle.advanced_item_ids.is_empty() => {
                        let it = self.bundle.advanced_item_ids[self.rng.gen_range(self.bundle.advanced_item_ids.len())];
                        self.add_item_to_bag(it);
                    }
                    1 if !self.bundle.basic_item_ids.is_empty() => {
                        for _ in 0..2 {
                            self.add_random_basic_item();
                        }
                    }
                    3 => {
                        let t3 = self.three_star_mask();
                        if let Some((rid, _)) = self.pool.draw_crystal_hero(self.bundle, self.level, &mut self.rng, t3, Some(true)) {
                            self.add_hero_to_roster(rid);
                        } else {
                            self.add_random_basic_item();
                        }
                    }
                    _ => {
                        self.gold += 3;
                        self.total_gold_earned += 3;
                    }
                }
                1.0
            }
            // 8 = equipment_reforge
            8 => {
                let target = self.bag.iter().position(|&it| {
                    self.bundle
                        .items
                        .get(it as usize)
                        .is_some_and(|data| (data.flags & IF_ADVANCED) != 0)
                });
                if let Some(pos) = target {
                    let old_it = self.bag[pos];
                    // The replacement must never be the item being reforged.
                    if let Some(pick) = pick_reforged_item(&mut self.rng, self.bundle, old_it) {
                        self.bag[pos] = pick;
                    }
                } else {
                    self.add_random_basic_item();
                }
                1.0
            }
            _ => 1.0,
        }
    }

    pub fn to_summary(&self, seed: u64, main_bond_id: Option<u8>) -> EpisodeSummary {
        let ab = compute_active_bonds(self.bundle, &self.field);
        let mut sorted_bonds: Vec<(u8, u8)> = ab
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 0)
            .map(|(i, &c)| (i as u8, c))
            .collect();
        sorted_bonds.sort_by(|a, b| b.1.cmp(&a.1));

        // Never index a static table blindly: a truncated bundle must not panic the summary.
        let bond_name = |b: usize| -> String {
            self.bundle
                .bonds
                .get(b)
                .map(|bond| bond.name.clone())
                .unwrap_or_default()
        };
        let char_name = |rid: usize| -> String {
            self.bundle
                .chars
                .get(rid)
                .map(|ch| ch.name.clone())
                .unwrap_or_default()
        };
        let item_name = |item: u16| -> String {
            self.bundle
                .items
                .get(item as usize)
                .map(|it| it.name.clone())
                .unwrap_or_default()
        };
        let main_bond = match main_bond_id {
            Some(mb) => bond_name(mb as usize),
            None => sorted_bonds
                .first()
                .map(|&(b, _)| bond_name(b as usize))
                .unwrap_or_default(),
        };
        let support_bonds: Vec<String> = sorted_bonds
            .iter()
            .map(|&(b, c)| (bond_name(b as usize), c))
            .filter(|(name, count)| *count >= 2 && *name != main_bond)
            .take(3)
            .map(|(name, _)| name)
            .collect();
        let final_bonds: HashMap<String, u8> = sorted_bonds
            .iter()
            .map(|&(b, c)| (bond_name(b as usize), c))
            .filter(|(name, _)| !name.is_empty())
            .collect();
        let final_board: Vec<BoardUnitSummary> = self
            .field
            .iter()
            .map(|u| BoardUnitSummary {
                role_name: char_name(u.role_id as usize),
                cost: u.cost,
                star: u.star,
                zone: if u.zone == ROW_BACK { "back".into() } else { "front".into() },
                items: u.items_slice().iter().map(|&it| item_name(it)).collect(),
            })
            .collect();
        let t3 = self.three_star_mask();
        let mut three_star_units = Vec::new();
        for ch in &self.bundle.chars {
            if (ch.id as usize) < MAX_CHARS && (t3 & (1u64 << ch.id)) != 0 {
                three_star_units.push(ch.name.clone());
            }
        }
        let grade = if !self.cleared {
            "FAIL"
        } else if self.hp >= 100 {
            "SSS"
        } else if self.hp >= 90 {
            "SS"
        } else if self.hp >= 70 {
            "S"
        } else if self.hp >= 40 {
            "A"
        } else {
            "B"
        };
        let last_stage = if self.round_index == 0 || self.bundle.stages.is_empty() {
            "1-1".to_string()
        } else {
            self.bundle
                .stages
                .get((self.round_index - 1).min(self.bundle.stages.len() - 1))
                .map(|stage| stage.stage_id.clone())
                .unwrap_or_else(|| "1-1".to_string())
        };
        let mut penalty_stats = HashMap::new();
        penalty_stats.insert("auto_affixes".into(), self.pen_auto_affixes);
        penalty_stats.insert("shop_ocr_misses".into(), self.pen_shop_ocr);
        penalty_stats.insert("drag_failures".into(), self.pen_drag_fail);
        penalty_stats.insert("modal_misreads".into(), self.pen_modal_misread);
        penalty_stats.insert("minerals_missed".into(), self.pen_mineral_miss);
        penalty_stats.insert("budget_cutoffs".into(), self.pen_budget_cutoff);
        penalty_stats.insert("equip_misplaces".into(), self.pen_equip_misplace);

        EpisodeSummary {
            seed,
            difficulty: self.difficulty.name.clone(),
            cleared: self.cleared,
            final_stage: last_stage,
            rounds_played: self.round_index,
            final_hp: self.hp,
            final_level: self.level,
            rank_grade: grade.to_string(),
            wins: self.wins,
            losses: self.losses,
            main_bond,
            support_bonds,
            final_board,
            final_bonds,
            three_star_units,
            total_gold_earned: self.total_gold_earned,
            total_refreshes: self.total_refreshes,
            total_exp_buys: self.total_exp_buys,
            total_crystal_drops: self.total_crystal_drops,
            selected_env: self.modifiers.selected_env_id.and_then(|id| {
                self.bundle
                    .env_cards
                    .get(id as usize)
                    .map(|card| card.title.clone())
            }),
            selected_strategies: self
                .modifiers
                .selected_strategy_ids
                .iter()
                .filter_map(|&id| {
                    self.bundle
                        .strategy_cards
                        .get(id as usize)
                        .map(|card| card.title.clone())
                })
                .collect(),
            selected_halos: self
                .modifiers
                .selected_halos
                .iter()
                .filter_map(|&(hid, rid)| {
                    self.bundle.halo_cards.get(hid as usize).map(|card| {
                        (card.title.clone(), char_name(rid as usize))
                    })
                })
                .collect(),
            affixes: self
                .modifiers
                .active_affix_ids
                .iter()
                .filter_map(|&id| self.bundle.affixes.get(id as usize).map(|a| a.name.clone()))
                .collect(),
            realism: self.realism.name.clone(),
            penalty_stats,
            pool_delta: self.pool_delta(),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn item(id: u16, flags: u16, basic_idx: i8, category_id: u8) -> ItemData {
        ItemData { id, name: format!("装备{id}"), flags, basic_idx, emblem_bond_id: -1, category_id }
    }

    #[test]
    fn exclusion_sampler_skips_used_cards_and_falls_back() {
        let mut rng = FastRng::seed_from_u64(11);
        let mut out = Vec::new();
        sample_indices_excluding(&mut rng, 6, 3, &[0, 1, 2], &mut out);
        assert_eq!(out.len(), 3);
        assert!(out.iter().all(|i| *i >= 3 && *i < 6), "已选策略必须被排除: {out:?}");
        assert_eq!({ let mut s = out.clone(); s.sort_unstable(); s.dedup(); s.len() }, 3, "不得重复抽同一张牌");
        // Everything excluded => fall back to the full pool instead of returning nothing.
        sample_indices_excluding(&mut rng, 3, 2, &[0, 1, 2], &mut out);
        assert_eq!(out.len(), 2);
        // No options at all stays empty (callers guard on it).
        sample_indices_excluding(&mut rng, 4, 0, &[], &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn reforge_never_rolls_the_same_item_back() {
        let mut bundle = CompiledBundle::default();
        bundle.items = vec![
            item(0, IF_BASIC, 0, 0),
            item(1, IF_ADVANCED, -1, 7),
            item(2, IF_ADVANCED, -1, 7),
            item(3, IF_ADVANCED, -1, 9),
        ];
        bundle.advanced_item_ids = vec![1, 2, 3];
        let mut rng = FastRng::seed_from_u64(5);
        for _ in 0..256 {
            let pick = pick_reforged_item(&mut rng, &bundle, 1).expect("必须给出替换件");
            assert_ne!(pick, 1, "重铸不得抽回同一件装备");
            assert!([2u16, 3].contains(&pick), "应优先抽同类别装备: {pick}");
        }
        // Only one advanced item in the pool => nothing comparable to reforge into.
        bundle.advanced_item_ids = vec![1];
        assert_eq!(pick_reforged_item(&mut rng, &bundle, 1), None);
    }

    #[test]
    fn synth_lookup_rejects_negative_and_out_of_range_indices() {
        let mut bundle = CompiledBundle::default();
        bundle.n_basic = 2;
        bundle.synth_table = vec![u16::MAX, 9, u16::MAX, 11];
        assert_eq!(synth_lookup(&bundle, 0, 1), Some(9));
        assert_eq!(synth_lookup(&bundle, 1, 1), Some(11));
        assert_eq!(synth_lookup(&bundle, 0, 0), None, "u16::MAX 表示无配方");
        assert_eq!(synth_lookup(&bundle, -1, 1), None);
        assert_eq!(synth_lookup(&bundle, 5, 1), None);
        bundle.synth_table.clear();
        assert_eq!(synth_lookup(&bundle, 0, 1), None, "截断的合成表不得越界");
    }
}

