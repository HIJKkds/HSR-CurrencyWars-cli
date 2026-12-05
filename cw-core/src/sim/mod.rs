//! Native Rust simulation engine (`cw_core::sim`) for 100x+ offline `cw_sim` throughput.

pub mod agent;
pub mod combat;
pub mod env;
pub mod rng;
pub mod types;

use crate::sim::agent::{HeuristicAgent, RandomAgent, SimAgent};
use crate::sim::env::SimEnv;
use crate::sim::types::*;
use std::collections::HashMap;
use std::time::Instant;

/// Highest set bit index (+1) of `mask`, or `0` for an empty mask.
fn mask_extent(mask: u64) -> usize { 64 - mask.leading_zeros() as usize }

/// A bitmask may only reference indices that exist in the target table.
fn check_mask(mask: u64, limit: usize, ctx: &str) -> Result<(), String> {
    let extent = mask_extent(mask);
    if extent > limit {
        return Err(format!("{ctx} 引用了不存在的索引 {}（上限 {limit}）", extent - 1));
    }
    Ok(())
}

/// Effects may carry indices (`grant_bond_id`, `emblem_item_id`, `bond_focus_mask`).
fn validate_effect(eff: &EffectDelta, n_bonds: usize, n_items: usize, ctx: &str) -> Result<(), String> {
    if eff.grant_bond_id >= 0 && eff.grant_bond_id as usize >= n_bonds {
        return Err(format!("{ctx}.grant_bond_id={} 越界（bonds.len()={n_bonds}）", eff.grant_bond_id));
    }
    if eff.emblem_item_id >= 0 && eff.emblem_item_id as usize >= n_items {
        return Err(format!("{ctx}.emblem_item_id={} 越界（items.len()={n_items}）", eff.emblem_item_id));
    }
    check_mask(eff.bond_focus_mask, n_bonds, &format!("{ctx}.bond_focus_mask"))
}

/// Validate the structural invariants the simulator indexes without bounds checks.
///
/// The engine keeps hot loops allocation- and branch-light (fixed `[_; MAX_CHARS]` masks), so a
/// malformed bundle is the one input that can still panic. Call this on every bundle that crosses
/// a process boundary (`cw_sim_fast`, the Python bridge) and treat `Err` as "do not simulate".
pub fn validate_bundle(bundle: &CompiledBundle) -> Result<(), String> {
    let (n_chars, n_bonds, n_items) = (bundle.chars.len(), bundle.bonds.len(), bundle.items.len());
    if n_chars > MAX_CHARS {
        return Err(format!("chars.len()={n_chars} 超过 MAX_CHARS={MAX_CHARS}"));
    }
    if n_bonds > MAX_BONDS {
        return Err(format!("bonds.len()={n_bonds} 超过 MAX_BONDS={MAX_BONDS}"));
    }
    if bundle.difficulties.is_empty() {
        return Err("difficulties 不能为空（至少需要一个难度配置）".to_string());
    }
    if bundle.max_level as usize >= MAX_LEVELS {
        return Err(format!("economy.max_level={} 必须 < MAX_LEVELS={MAX_LEVELS}", bundle.max_level));
    }
    if bundle.initial_level > bundle.max_level {
        return Err(format!("economy.initial_level={} 不能高于 max_level={}", bundle.initial_level, bundle.max_level));
    }
    if bundle.n_basic > MAX_BASIC_ITEMS {
        return Err(format!("n_basic={} 超过 MAX_BASIC_ITEMS={MAX_BASIC_ITEMS}", bundle.n_basic));
    }
    let synth_expected = bundle.n_basic * bundle.n_basic;
    if bundle.synth_table.len() != synth_expected {
        return Err(format!("synth_table.len()={} 必须等于 n_basic²={synth_expected}", bundle.synth_table.len()));
    }
    if bundle.shop_slots > MAX_CHARS {
        return Err(format!("shop_slots={} 超过 MAX_CHARS={MAX_CHARS}", bundle.shop_slots));
    }
    for (idx, bond) in bundle.bonds.iter().enumerate() {
        if bond.id as usize >= n_bonds {
            return Err(format!("bonds[{idx}].id={} 越界（bonds.len()={n_bonds}）", bond.id));
        }
        if bond.tier_dps.len() != bond.tiers.len() || bond.tier_ehp.len() != bond.tiers.len() {
            return Err(format!(
                "bonds[{idx}] 的 tier_dps/tier_ehp 长度必须与 tiers 一致（tiers={}, dps={}, ehp={}）",
                bond.tiers.len(),
                bond.tier_dps.len(),
                bond.tier_ehp.len()
            ));
        }
    }
    for (idx, ch) in bundle.chars.iter().enumerate() {
        if ch.id as usize >= n_chars {
            return Err(format!("chars[{idx}].id={} 越界（chars.len()={n_chars}）", ch.id));
        }
        if !bundle.group_caps.is_empty() && ch.source_group_id as usize >= bundle.group_caps.len() {
            return Err(format!(
                "chars[{idx}].source_group_id={} 越界（group_caps.len()={}）",
                ch.source_group_id,
                bundle.group_caps.len()
            ));
        }
        for &item in &ch.rec_item_ids {
            if item as usize >= n_items {
                return Err(format!("chars[{idx}].rec_item_ids 含越界装备 id {item}（items.len()={n_items}）"));
            }
        }
        check_mask(ch.bond_mask, n_bonds, &format!("chars[{idx}].bond_mask"))?;
        check_mask(ch.combat_bond_mask, n_bonds, &format!("chars[{idx}].combat_bond_mask"))?;
        check_mask(ch.mech_bond_mask, n_bonds, &format!("chars[{idx}].mech_bond_mask"))?;
        if let Some(rule) = &ch.specialist {
            check_mask(rule.targets_mask, n_chars, &format!("chars[{idx}].specialist.targets_mask"))?;
            if rule.sig_target_id >= 0 && rule.sig_target_id as usize >= n_chars {
                return Err(format!("chars[{idx}].specialist.sig_target_id={} 越界", rule.sig_target_id));
            }
        }
    }
    for (cost, ids) in bundle.chars_by_cost.iter().enumerate() {
        for &rid in ids {
            if rid as usize >= n_chars {
                return Err(format!("chars_by_cost[{cost}] 含越界角色 id {rid}（chars.len()={n_chars}）"));
            }
        }
    }
    for (idx, it) in bundle.items.iter().enumerate() {
        if it.basic_idx >= 0 && it.basic_idx as usize >= bundle.n_basic {
            return Err(format!("items[{idx}].basic_idx={} 越界（n_basic={}）", it.basic_idx, bundle.n_basic));
        }
        if it.emblem_bond_id >= 0 && it.emblem_bond_id as usize >= n_bonds {
            return Err(format!("items[{idx}].emblem_bond_id={} 越界（bonds.len()={n_bonds}）", it.emblem_bond_id));
        }
    }
    for (idx, &item) in bundle.synth_table.iter().enumerate() {
        if item != u16::MAX && item as usize >= n_items {
            return Err(format!("synth_table[{idx}]={item} 越界（items.len()={n_items}）"));
        }
    }
    for (name, ids) in [
        ("basic_item_ids", &bundle.basic_item_ids),
        ("advanced_item_ids", &bundle.advanced_item_ids),
        ("emblem_item_ids", &bundle.emblem_item_ids),
    ] {
        for &item in ids {
            if item as usize >= n_items {
                return Err(format!("{name} 含越界装备 id {item}（items.len()={n_items}）"));
            }
        }
    }
    if bundle.trash_item_id as usize >= n_items {
        return Err(format!("trash_item_id={} 越界（items.len()={n_items}）", bundle.trash_item_id));
    }
    for stage in &bundle.stages {
        if stage.plane > 3 {
            return Err(format!("stages[{}].plane={} 越界（0..=3）", stage.stage_id, stage.plane));
        }
        if stage.node_type > 3 {
            return Err(format!("stages[{}].node_type={} 越界（0..=3）", stage.stage_id, stage.node_type));
        }
        for &kind in &stage.triggers_modal {
            if kind > 9 {
                return Err(format!("stages[{}].triggers_modal 含未知节点类型 {kind}", stage.stage_id));
            }
        }
        if let Some(boss) = &stage.boss {
            check_mask(boss.counter_bonds_mask, n_bonds, &format!("stages[{}].boss.counter_bonds_mask", stage.stage_id))?;
            check_mask(boss.counter_roles_mask, n_chars, &format!("stages[{}].boss.counter_roles_mask", stage.stage_id))?;
            check_mask(boss.avoid_bonds_mask, n_bonds, &format!("stages[{}].boss.avoid_bonds_mask", stage.stage_id))?;
            check_mask(boss.avoid_roles_mask, n_chars, &format!("stages[{}].boss.avoid_roles_mask", stage.stage_id))?;
        }
    }
    for affix in &bundle.affixes {
        check_mask(affix.avoid_bonds_mask, n_bonds, &format!("affixes[{}].avoid_bonds_mask", affix.id))?;
        check_mask(affix.avoid_roles_mask, n_chars, &format!("affixes[{}].avoid_roles_mask", affix.id))?;
        validate_effect(&affix.effect, n_bonds, n_items, &format!("affixes[{}].effect", affix.id))?;
    }
    for (label, cards) in [
        ("env_cards", &bundle.env_cards),
        ("strategy_cards", &bundle.strategy_cards),
        ("halo_cards", &bundle.halo_cards),
    ] {
        for card in cards {
            check_mask(card.mentioned_bonds_mask, n_bonds, &format!("{label}[{}].mentioned_bonds_mask", card.id))?;
            check_mask(card.suitable_roles_mask, n_chars, &format!("{label}[{}].suitable_roles_mask", card.id))?;
            check_mask(card.suitable_bonds_mask, n_bonds, &format!("{label}[{}].suitable_bonds_mask", card.id))?;
            validate_effect(&card.effect, n_bonds, n_items, &format!("{label}[{}].effect", card.id))?;
        }
    }
    for (idx, opt) in bundle.tea_break_options.iter().enumerate() {
        validate_effect(&opt.effect, n_bonds, n_items, &format!("tea_break_options[{idx}].effect"))?;
    }
    for (idx, opt) in bundle.chimera_options.iter().enumerate() {
        if opt.proto_role_id >= 0 && opt.proto_role_id as usize >= n_chars {
            return Err(format!("chimera_options[{idx}].proto_role_id={} 越界", opt.proto_role_id));
        }
        validate_effect(&opt.effect, n_bonds, n_items, &format!("chimera_options[{idx}].effect"))?;
    }
    Ok(())
}

/// `fixed_affix_ids` arrive with a batch job, so they are checked against the loaded bundle.
pub fn validate_fixed_affix_ids(bundle: &CompiledBundle, ids: &[u16]) -> Result<(), String> {
    for &id in ids {
        if id as usize >= bundle.affixes.len() {
            return Err(format!(
                "fixed_affix_ids 含越界词缀索引 {id}（affixes.len()={}）",
                bundle.affixes.len()
            ));
        }
    }
    Ok(())
}

/// Validate a job against the loaded bundle (bundle invariants + per-job capacity limits).
pub fn validate_job(bundle: &CompiledBundle, job: &BatchJob) -> Result<(), String> {
    validate_bundle(bundle)?;
    let bench_size = if job.bench_size > 0 { job.bench_size } else { DEFAULT_BENCH_SIZE };
    if bench_size >= MAX_BENCH_SIZE {
        return Err(format!("bench_size={bench_size} 必须 < MAX_BENCH_SIZE={MAX_BENCH_SIZE}"));
    }
    if job.max_bag_items > 64 {
        return Err(format!("max_bag_items={} 过大（上限 64）", job.max_bag_items));
    }
    if job.seeds.is_empty() {
        return Err("seeds 不能为空".to_string());
    }
    validate_fixed_affix_ids(bundle, &job.fixed_affix_ids)
}

/// Validated entry point used by `cw_sim_fast` so a bad job never reaches the hot loop.
pub fn run_batch_checked(bundle: &CompiledBundle, job: &BatchJob) -> Result<BatchResponse, String> {
    validate_job(bundle, job)?;
    Ok(run_batch_with_bundle(bundle, job))
}

fn run_single_episode(bundle: &CompiledBundle, req: &BatchJob, diff: &DifficultyConfig, seed: u64) -> EpisodeSummary {
    let mut env = SimEnv::new(bundle, diff, req, seed);
    if req.use_random_baseline {
        let mut ag = RandomAgent;
        ag.on_match_start();
        while !env.done {
            env.step_round(&mut ag);
        }
        env.to_summary(seed, ag.main_bond_id())
    } else {
        let mut ag = HeuristicAgent::new(&req.dna);
        ag.on_match_start();
        while !env.done {
            env.step_round(&mut ag);
        }
        env.to_summary(seed, ag.main_bond_id())
    }
}

pub fn run_batch_with_bundle(bundle: &CompiledBundle, job: &BatchJob) -> BatchResponse {
    let t0 = Instant::now();
    // Never panic on a bundle without difficulties: fall back to the neutral config.
    let fallback_diff = DifficultyConfig {
        name: "default".to_string(),
        enemy_hp_mult: 1.0,
        enemy_atk_mult: 1.0,
        enemy_speed_pct: 0.0,
    };
    let diff = bundle
        .difficulties
        .get(&job.difficulty)
        .or_else(|| bundle.difficulties.get("A8_20"))
        .or_else(|| bundle.difficulties.values().next())
        .unwrap_or(&fallback_diff);

    let n = job.seeds.len();
    let avail = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1);
    let workers = if job.workers == 0 {
        avail.min(n.max(1))
    } else {
        job.workers.min(n.max(1)).max(1)
    };

    let mut summaries: Vec<EpisodeSummary> = if workers <= 1 || n < 4 {
        job.seeds.iter().map(|&s| run_single_episode(bundle, job, diff, s)).collect()
    } else {
        let chunk_size = (n + workers - 1) / workers;
        let mut parts: Vec<Vec<EpisodeSummary>> = Vec::with_capacity(workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for chunk in job.seeds.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    chunk.iter().map(|&s| run_single_episode(bundle, job, diff, s)).collect::<Vec<_>>()
                }));
            }
            for h in handles {
                // A panicking worker must not take the whole batch (or the `--serve` loop) down.
                match h.join() {
                    Ok(part) => parts.push(part),
                    Err(_) => tracing::error!(target: "cw_core::sim", "sim worker thread panicked; chunk skipped"),
                }
            }
        });
        let mut all = Vec::with_capacity(n);
        for mut p in parts {
            all.append(&mut p);
        }
        all
    };
    summaries.sort_by_key(|s| s.seed);

    let elapsed = t0.elapsed().as_secs_f64();
    let metrics = aggregate(&summaries, elapsed, workers);
    BatchResponse { metrics, summaries }
}

/// Flatten a one-shot `BatchRequest` into the lightweight `BatchJob` the engine consumes.
fn job_from_request(req: &BatchRequest) -> BatchJob {
    BatchJob {
        seeds: req.seeds.clone(),
        difficulty: req.difficulty.clone(),
        dna: req.dna.clone(),
        realism: req.realism.clone(),
        use_random_baseline: req.use_random_baseline,
        initial_hp: req.initial_hp,
        initial_gold: req.initial_gold,
        bench_size: req.bench_size,
        max_bag_items: req.max_bag_items,
        max_shop_steps_per_round: req.max_shop_steps_per_round,
        allow_duplicate_deploy: req.allow_duplicate_deploy,
        fixed_affix_ids: req.fixed_affix_ids.clone(),
        adventure_effect: req.adventure_effect.clone(),
        workers: req.workers,
    }
}

pub fn run_batch(req: &BatchRequest) -> BatchResponse {
    run_batch_with_bundle(&req.bundle, &job_from_request(req))
}

/// Validated one-shot entry point (`cw_sim_fast` default mode).
pub fn run_request_checked(req: &BatchRequest) -> Result<BatchResponse, String> {
    let job = job_from_request(req);
    validate_job(&req.bundle, &job)?;
    Ok(run_batch_with_bundle(&req.bundle, &job))
}

fn round_n(v: f64, digits: i32) -> f64 {
    let f = 10f64.powi(digits);
    (v * f).round() / f
}

fn aggregate(summaries: &[EpisodeSummary], elapsed: f64, workers: usize) -> BatchMetrics {
    let n = summaries.len();
    if n == 0 {
        return BatchMetrics {
            episodes: 0,
            realism: "ideal".into(),
            clear_rate: 0.0,
            sss_rate: 0.0,
            avg_final_hp: 0.0,
            avg_final_level: 0.0,
            avg_wins: 0.0,
            avg_losses: 0.0,
            avg_three_stars: 0.0,
            avg_refreshes: 0.0,
            avg_exp_buys: 0.0,
            fitness_score: 0.0,
            grade_distribution: HashMap::new(),
            top_main_bonds: HashMap::new(),
            elapsed_sec: round_n(elapsed, 4),
            episodes_per_sec: 0.0,
            workers_used: workers,
        };
    }
    let nf = n as f64;
    let cleared = summaries.iter().filter(|s| s.cleared).count() as f64;
    let sss = summaries.iter().filter(|s| s.rank_grade == "SSS").count() as f64;
    let sum_hp: f64 = summaries.iter().map(|s| s.final_hp as f64).sum();
    let sum_lv: f64 = summaries.iter().map(|s| s.final_level as f64).sum();
    let sum_w: f64 = summaries.iter().map(|s| s.wins as f64).sum();
    let sum_l: f64 = summaries.iter().map(|s| s.losses as f64).sum();
    let sum_3: f64 = summaries.iter().map(|s| s.three_star_units.len() as f64).sum();
    let sum_r: f64 = summaries.iter().map(|s| s.total_refreshes as f64).sum();
    let sum_e: f64 = summaries.iter().map(|s| s.total_exp_buys as f64).sum();

    let fitness = (cleared / nf) * 55.0
        + (sss / nf) * 25.0
        + (sum_hp / nf) * 0.35
        + (sum_w / nf) * 0.6;

    let mut grade_distribution: HashMap<String, usize> = HashMap::new();
    let mut bond_counts: HashMap<String, usize> = HashMap::new();
    for s in summaries {
        *grade_distribution.entry(s.rank_grade.clone()).or_insert(0) += 1;
        let mb = if s.main_bond.is_empty() {
            "未定型".to_string()
        } else {
            s.main_bond.clone()
        };
        *bond_counts.entry(mb).or_insert(0) += 1;
    }
    let mut bond_vec: Vec<(String, usize)> = bond_counts.into_iter().collect();
    bond_vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let top_main_bonds: HashMap<String, usize> = bond_vec.into_iter().take(6).collect();

    BatchMetrics {
        episodes: n,
        realism: summaries[0].realism.clone(),
        clear_rate: round_n(cleared / nf, 4),
        sss_rate: round_n(sss / nf, 4),
        avg_final_hp: round_n(sum_hp / nf, 2),
        avg_final_level: round_n(sum_lv / nf, 2),
        avg_wins: round_n(sum_w / nf, 2),
        avg_losses: round_n(sum_l / nf, 2),
        avg_three_stars: round_n(sum_3 / nf, 2),
        avg_refreshes: round_n(sum_r / nf, 2),
        avg_exp_buys: round_n(sum_e / nf, 2),
        fitness_score: round_n(fitness, 3),
        grade_distribution,
        top_main_bonds,
        elapsed_sec: round_n(elapsed, 4),
        episodes_per_sec: round_n(nf / elapsed.max(1e-6), 2),
        workers_used: workers,
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn char_row(id: u8, bond_mask: u64) -> CharData {
        CharData {
            id,
            name: format!("角色{id}"),
            cost: 1,
            preferred_row: ROW_FRONT,
            equip_slots: 1,
            base_score: 1.0,
            dps_factor: 1.0,
            ehp_factor: 1.0,
            bond_mask,
            combat_bond_mask: bond_mask,
            mech_bond_mask: 0,
            flags: CF_CARRY,
            source_group_id: 0,
            rec_item_ids: vec![0],
            soft_extra_penalty: 0.0,
            aha_bond_override_score: 0.0,
            specialist: None,
        }
    }

    /// Smallest bundle that satisfies every invariant (no stages => instant clear).
    fn valid_bundle() -> CompiledBundle {
        let mut bundle = CompiledBundle::default();
        bundle.chars.push(char_row(0, 1));
        bundle.bonds.push(BondData {
            id: 0,
            name: "测试羁绊".to_string(),
            flags: 0,
            tiers: vec![2, 4, 6],
            tier_dps: vec![0.1, 0.2, 0.3],
            tier_ehp: vec![0.1, 0.2, 0.3],
            is_break_bond: false,
            is_chimera_bond: false,
            is_aha_bond: false,
            is_mask_path_bond: false,
        });
        bundle.items.push(ItemData { id: 0, name: "测试装备".to_string(), flags: IF_BASIC, basic_idx: 0, emblem_bond_id: -1, category_id: 0 });
        bundle.basic_item_ids.push(0);
        bundle.trash_item_id = 0;
        bundle.n_basic = 1;
        bundle.synth_table = vec![u16::MAX];
        bundle.max_level = 9;
        bundle.initial_level = 2;
        bundle.pop_by_level = [0, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8];
        bundle.group_caps = vec![4];
        bundle.chars_by_cost[1] = vec![0];
        bundle.shop_slots = 3;
        bundle.difficulties.insert(
            "A8_20".to_string(),
            DifficultyConfig { name: "A8_20".to_string(), enemy_hp_mult: 1.0, enemy_atk_mult: 1.0, enemy_speed_pct: 0.0 },
        );
        bundle
    }

    #[test]
    fn validate_bundle_accepts_a_consistent_bundle() {
        assert!(validate_bundle(&valid_bundle()).is_ok());
    }

    #[test]
    fn validate_bundle_rejects_capacity_overflow_and_bad_indices() {
        let mut too_many = valid_bundle();
        for id in 1..=MAX_CHARS as u8 {
            too_many.chars.push(char_row(id, 1));
        }
        assert!(validate_bundle(&too_many).unwrap_err().contains("MAX_CHARS"));

        let mut no_difficulty = valid_bundle();
        no_difficulty.difficulties.clear();
        assert!(validate_bundle(&no_difficulty).unwrap_err().contains("difficulties"));

        let mut high_level = valid_bundle();
        high_level.max_level = MAX_LEVELS as u8;
        assert!(validate_bundle(&high_level).unwrap_err().contains("max_level"));

        let mut bad_synth = valid_bundle();
        bad_synth.synth_table.clear();
        assert!(validate_bundle(&bad_synth).unwrap_err().contains("synth_table"));

        let mut bad_synth_id = valid_bundle();
        bad_synth_id.synth_table = vec![7];
        assert!(validate_bundle(&bad_synth_id).unwrap_err().contains("synth_table[0]"));

        let mut bad_basic = valid_bundle();
        bad_basic.items[0].basic_idx = 3;
        assert!(validate_bundle(&bad_basic).unwrap_err().contains("basic_idx"));

        let mut bad_bond_mask = valid_bundle();
        bad_bond_mask.chars[0].bond_mask = 1u64 << 5;
        assert!(validate_bundle(&bad_bond_mask).unwrap_err().contains("bond_mask"));

        let mut short_tiers = valid_bundle();
        short_tiers.bonds[0].tier_dps.pop();
        assert!(validate_bundle(&short_tiers).unwrap_err().contains("tier_dps"));
    }

    #[test]
    fn validate_job_enforces_bench_and_affix_bounds() {
        let bundle = valid_bundle();
        let mut job = BatchJob { seeds: vec![1, 2], difficulty: "A8_20".to_string(), bench_size: 9, ..BatchJob::default() };
        assert!(validate_job(&bundle, &job).is_ok());

        job.bench_size = MAX_BENCH_SIZE;
        assert!(validate_job(&bundle, &job).unwrap_err().contains("bench_size"));
        job.bench_size = 9;

        job.fixed_affix_ids = vec![3];
        assert!(validate_fixed_affix_ids(&bundle, &job.fixed_affix_ids).is_err());
        assert!(validate_job(&bundle, &job).unwrap_err().contains("fixed_affix_ids"));
        job.fixed_affix_ids = Vec::new();

        job.seeds.clear();
        assert!(validate_job(&bundle, &job).unwrap_err().contains("seeds"));
    }

    #[test]
    fn checked_batch_runs_and_is_reachable_from_serve_contract() {
        let bundle = valid_bundle();
        let job = BatchJob { seeds: vec![7], difficulty: "A8_20".to_string(), ..BatchJob::default() };
        let response = run_batch_checked(&bundle, &job).expect("合法 job 必须能跑");
        assert_eq!(response.metrics.episodes, 1);
        assert_eq!(response.summaries[0].seed, 7);
        assert!(run_batch_checked(&bundle, &BatchJob { seeds: Vec::new(), ..job }).is_err());
    }
}

