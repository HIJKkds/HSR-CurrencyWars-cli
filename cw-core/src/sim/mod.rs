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
    let diff = bundle
        .difficulties
        .get(&job.difficulty)
        .or_else(|| bundle.difficulties.get("A8_20"))
        .or_else(|| bundle.difficulties.values().next())
        .expect("CompiledBundle must contain at least one difficulty");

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
                parts.push(h.join().expect("sim worker thread panicked"));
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

pub fn run_batch(req: &BatchRequest) -> BatchResponse {
    let job = BatchJob {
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
    };
    run_batch_with_bundle(&req.bundle, &job)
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
