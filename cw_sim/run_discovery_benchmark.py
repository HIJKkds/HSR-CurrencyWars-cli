from __future__ import annotations; import argparse, datetime, json, shutil, sys; from pathlib import Path; REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path: sys.path.insert(0, str(REPO_ROOT))

from cw_sim.agents import DEFAULT_CARRY_PARTNERS; from cw_sim.combat_model import SPECIALIST_SUPPORT_RULES, VIABLE_LOW_COST_LATE_CARRIES, WEAK_LATE_CARRY_ROLES
from cw_sim.self_iterate import COMBO_BIAS_CAP, COMBO_MIN_SAMPLES, run_self_iteration; PRIOR_SCHEMA_VERSION = "2.0"

def _gate_metadata() -> dict: return {"combo_min_samples": int(COMBO_MIN_SAMPLES), "combo_bias_cap": float(COMBO_BIAS_CAP), "wilson_lower_bound_shrinkage": True, "seed_split_isolation": True}

def _sample_stats(rep: dict, best_model_data: dict) -> dict:
    cfg = (rep or {}).get("config") or {}; disc = (rep or {}).get("discovered_combinations") or {}; dist = (rep or {}).get("distillation_report") or {}
    return {"iterations": int(cfg.get("iterations") or 0), "episodes_per_iter": int(cfg.get("episodes_per_iter") or 0),
            "val_episodes": int(cfg.get("val_episodes") or 0),
            "train_episodes": int(cfg.get("iterations") or 0) * int(cfg.get("episodes_per_iter") or 0),
            "total_episodes": int(disc.get("total_episodes") or 0),
            "pool_episodes": int(dist.get("pool_episodes") or 0),
            "history_rounds": len((rep or {}).get("history") or []),
            "unique_lineups": len(disc.get("top_lineups") or []),
            "unique_archetypes": len(disc.get("top_carry_archetypes") or []),
            "unique_triads": len(disc.get("top_triads") or []),
            "best_model_source": best_model_data.get("source")}

def _source_dir_label(path) -> str: return str(path.relative_to(REPO_ROOT)).replace("\\", "/") if path.is_relative_to(REPO_ROOT) else str(path)

def sync_outputs_to_autochess(out_dir: Path, rep: dict) -> None:
    ml_dir = REPO_ROOT / "autochess" / "data" / "ml"; best_src = out_dir / "best_model.json"
    if best_src.is_file():
        best_model_data = json.loads(best_src.read_text(encoding="utf-8")); learned = best_model_data.get("learned_model") or {}; hc = rep.get("heldout_test_comparison") or {}
        base_m = hc.get("baseline_on_realistic") or {}; iter_m = hc.get("iterative_on_realistic") or {}; dist_m = hc.get("evolved_on_realistic") or {}; curr_m = (hc.get("evolved_on_final_curriculum") or {}).get("metrics") or {}
        gprior_path = REPO_ROOT / "cw_sim" / "data" / "guide_structure_prior.json"; gprior_compact = {}
        if gprior_path.is_file():
            raw_gp = json.loads(gprior_path.read_text(encoding="utf-8"))
            gprior_compact = {"schema_version": raw_gp.get("schema_version", "1.0"),
                              "guides_used": raw_gp.get("guides_used", 0),
                              "universal_threshold": raw_gp.get("universal_threshold", 0.76),
                              "composition_target": raw_gp.get("composition_target") or {},
                              "universality": raw_gp.get("universality") or {},
                              "carry_ally_pmi": raw_gp.get("carry_ally_pmi") or {},
                              "carry_ally_prob": raw_gp.get("carry_ally_prob") or {},
                              "bond_ally_pmi": raw_gp.get("bond_ally_pmi") or {},
                              "bond_ally_prob": raw_gp.get("bond_ally_prob") or {}}
        cfg = rep.get("config") or {}
        prior = {
            "schema_version": PRIOR_SCHEMA_VERSION,
            "source": f"cw_sim.self_iterate.{best_model_data.get('source', 'distill')}",
            "synced_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source_dir": _source_dir_label(out_dir),
            "metadata": {
                "difficulty": best_model_data.get("difficulty", "A8_20"), "iterations": cfg.get("iterations"),
                "episodes_per_iter": cfg.get("episodes_per_iter"),
                "pool_episodes": (rep.get("distillation_report") or {}).get("pool_episodes"),
                "promoted_winner": best_model_data.get("source"), "target_clear_rate": cfg.get("target_clear_rate"),
                "final_intensity": best_model_data.get("final_intensity"),
                "final_realism_params": best_model_data.get("final_realism_params") or {},
                "heldout_baseline_clear_rate": base_m.get("clear_rate"),
                "heldout_iterative_clear_rate": iter_m.get("clear_rate"),
                "heldout_realistic_clear_rate": dist_m.get("clear_rate"),
                "heldout_realistic_gain": (hc.get("delta_on_realistic") or {}).get("clear_rate_diff"),
                "heldout_realistic_avg_hp": dist_m.get("avg_final_hp"),
                "heldout_realistic_fitness": dist_m.get("fitness_score"),
                "heldout_curriculum_clear_rate": curr_m.get("clear_rate"),
                "synergy_semantics": "carry_to_support_or_sustain_residual_lift_plus_guide_entropy_context_gate",
                "low_cost_soft_constraint": True, "break_nerf_applied": True, "guide_context_gating": True,
                "split_half_anti_overfit": True},
            "sample_stats": _sample_stats(rep, best_model_data),
            "gates": _gate_metadata(),
            "dna": best_model_data.get("dna") or {},
            "role_bias": learned.get("role_bias") or {}, "bond_bias": learned.get("bond_bias") or {},
            "synergy_bias": learned.get("synergy_bias") or {}, "combo_bias": learned.get("combo_bias") or {},
            "guide_structure_prior": gprior_compact,
            "viable_low_cost_late_carries": sorted(VIABLE_LOW_COST_LATE_CARRIES),
            "weak_late_carry_roles": sorted(WEAK_LATE_CARRY_ROLES),
            "carry_partners": {k: [p for p in v if p != "佩拉"] for k, v in sorted(DEFAULT_CARRY_PARTNERS.items())},
            "conditional_supports": {k: sorted(v["targets"]) for k, v in sorted(SPECIALIST_SUPPORT_RULES.items()) if k != "丹恒·腾荒"},
            "fusion_config": {"role_bias_scale": 0.55, "bond_bias_scale": 0.35, "synergy_bias_scale": 0.55,
                               "combo_bias_scale": 0.25, "universal_support_bonus": 5.0, "guide_mismatch_penalty": 9.5,
                               "weak_late_carry_penalty": -5.5, "partner_binding_bonus": 8.5, "reverse_carry_bonus": 5.5,
                               "unmatched_conditional_penalty": -10.0, "unrelated_pure_carry_penalty": -12.0,
                               "max_prior_delta": 16.0},
        }
        dst_prior = ml_dir / "models" / "self_play_prior.json"; dst_prior.parent.mkdir(parents=True, exist_ok=True); dst_prior.write_text(json.dumps(prior, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[SYNC] 已同步主程序自博弈蒸馏先验至: {dst_prior}", flush=True)
    for src_name, dst_name in (("discovered_lineups.json", "discovered_lineups.json"), ("ranking_pairs_final.jsonl", "self_play_ranking_pairs.jsonl")):
        src = out_dir / src_name; dst = ml_dir / dst_name
        if src.is_file(): dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst); print(f"[SYNC] 已同步 {src_name} -> {dst}", flush=True)

def export_model_to_autochess(model_dir=None) -> int:
    src_dir = Path(model_dir) if model_dir else (REPO_ROOT / "cw_sim" / "outputs" / "modal_joint_v5")
    if not (src_dir / "best_model.json").is_file():
        for cand in sorted((REPO_ROOT / "cw_sim" / "outputs").glob("*/best_model.json")): src_dir = cand.parent; break
    best_path = src_dir / "best_model.json"
    if not best_path.is_file(): print(f"  [FAIL] best_model.json not found under: {src_dir}", flush=True); return 1
    best_data = json.loads(best_path.read_text(encoding="utf-8")); rep: dict = {}
    if (src_dir / "report.json").is_file():
        try: rep = json.loads((src_dir / "report.json").read_text(encoding="utf-8")) or {}
        except ValueError as exc: print(f"  [WARN] report.json unreadable ({exc}); sample stats degrade", flush=True); rep = {}
    learned = best_data.get("learned_model") or {}; cfg = rep.get("config") or {}; hc = rep.get("heldout_test_comparison") or {}; dist_m = hc.get("evolved_on_realistic") or {}
    curr_m = (hc.get("evolved_on_final_curriculum") or {}).get("metrics") or {}
    prior = {
        "schema_version": PRIOR_SCHEMA_VERSION,
        "source": f"cw_sim.self_iterate.{best_data.get('source', 'distill')}",
        "synced_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_dir": _source_dir_label(src_dir),
        "metadata": {
            "difficulty": best_data.get("difficulty", cfg.get("difficulty", "A8_20")),
            "iterations": cfg.get("iterations"), "episodes_per_iter": cfg.get("episodes_per_iter"),
            "target_clear_rate": cfg.get("target_clear_rate"), "final_intensity": best_data.get("final_intensity"),
            "final_realism_params": best_data.get("final_realism_params") or {},
            "heldout_realistic_clear_rate": dist_m.get("clear_rate"),
            "heldout_realistic_gain": (hc.get("delta_on_realistic") or {}).get("clear_rate_diff"),
            "heldout_curriculum_clear_rate": curr_m.get("clear_rate"), "promoted_winner": best_data.get("source")},
        "sample_stats": _sample_stats(rep, best_data), "gates": _gate_metadata(),
        "dna": dict(best_data.get("dna") or {}),
        "role_bias": dict(sorted((learned.get("role_bias") or {}).items())),
        "bond_bias": dict(sorted((learned.get("bond_bias") or {}).items())),
        "synergy_bias": dict(sorted((learned.get("synergy_bias") or {}).items())),
        "combo_bias": dict(sorted((learned.get("combo_bias") or {}).items())),
        "weak_late_carry_roles": sorted(learned.get("weak_late_carry_roles") or ()),
        "carry_partners": {k: list(v) for k, v in sorted(DEFAULT_CARRY_PARTNERS.items())},
        "conditional_supports": {k: sorted(v["targets"]) for k, v in sorted(SPECIALIST_SUPPORT_RULES.items())},
        "env_bias": dict(sorted((learned.get("env_bias") or {}).items())),
        "strategy_bias": dict(sorted((learned.get("strategy_bias") or {}).items())),
        "halo_bias": dict(sorted((learned.get("halo_bias") or {}).items())),
        "env_bond_bias": dict(sorted((learned.get("env_bond_bias") or {}).items())),
        "bond_strategy_bias": dict(sorted((learned.get("bond_strategy_bias") or {}).items())),
        "bond_halo_bias": dict(sorted((learned.get("bond_halo_bias") or {}).items())),
        "affix_bond_bias": dict(sorted((learned.get("affix_bond_bias") or {}).items())),
        "affix_role_bias": dict(sorted((learned.get("affix_role_bias") or {}).items())),
    }
    modal_keys = ("modal_refresh_threshold", "strategy_refresh_threshold", "halo_refresh_threshold", "env_bond_steer_weight", "env_card_prior_weight", "strategy_lineup_synergy_weight", "halo_lineup_synergy_weight", "affix_avoid_weight", "affix_sustain_boost", "affix_equip_urgency")
    modal_prior = {"schema_version": PRIOR_SCHEMA_VERSION, "source": prior["source"], "synced_at": prior["synced_at"], "source_dir": prior["source_dir"], "metadata": prior["metadata"], "sample_stats": prior["sample_stats"], "gates": prior["gates"], "modal_dna": {k: prior["dna"][k] for k in modal_keys if k in prior["dna"]}}
    for suffix in ("env_bias", "strategy_bias", "halo_bias", "env_bond_bias", "bond_strategy_bias", "bond_halo_bias", "affix_bond_bias", "affix_role_bias"): modal_prior[suffix] = prior[suffix]
    models_dir = REPO_ROOT / "autochess" / "data" / "ml" / "models"; models_dir.mkdir(parents=True, exist_ok=True); prior_out = models_dir / "self_play_prior.json"
    prior_out.write_text(json.dumps(prior, ensure_ascii=False, indent=2), encoding="utf-8"); print(f"  [OK] exported self_play_prior (schema {PRIOR_SCHEMA_VERSION}) -> {prior_out}", flush=True)
    modal_out = models_dir / "modal_synergy_prior.json"; modal_out.write_text(json.dumps(modal_prior, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [OK] exported modal_synergy_prior (schema {PRIOR_SCHEMA_VERSION}) -> {modal_out}", flush=True); pairs_src = src_dir / "ranking_pairs_final.jsonl"
    if pairs_src.is_file():
        pairs_out = REPO_ROOT / "autochess" / "data" / "ml" / "self_play_ranking_pairs.jsonl"; pairs_out.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(pairs_src, pairs_out)
        n_rows = sum(1 for ln in pairs_src.read_text(encoding="utf-8").splitlines() if ln.strip()); print(f"  [OK] exported ranking pairs ({n_rows} rows) -> {pairs_out}", flush=True)
    return 0

def main() -> int:
    parser = argparse.ArgumentParser(description="S2 货币战争高胜率角色组合/阵容发掘训练"); parser.add_argument("--iterations", type=int, default=16, help="迭代轮数（默认 16）"); parser.add_argument("--episodes", type=int, default=240, help="每轮训练局数（默认 240）")
    parser.add_argument("--val-episodes", type=int, default=200, help="验证/盲测局数（默认 200）"); parser.add_argument("--population", type=int, default=6, help="每轮 DNA 候选池大小（默认 6）")
    parser.add_argument("--target-clear", type=float, default=0.25, help="软性惩罚目标通关率锚点（默认 0.25）"); parser.add_argument("--initial-intensity", type=float, default=0.50, help="初始软性惩罚强度（0.50=1.65x EHP）")
    parser.add_argument("--workers", type=int, default=8, help="并发 CPU 进程数（默认 8）"); parser.add_argument("--seed", type=int, default=20261203, help="随机种子")
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "cw_sim" / "outputs" / "discovery_run"), help="输出目录"); parser.add_argument("--sync-autochess", action="store_true", help="将 discovered_lineups.json 同步到 autochess/data/ml/")
    args = parser.parse_args(); out_dir = Path(args.out)
    print(f"🚀 启动 S2 高胜率组合发掘训练: {args.iterations} 轮 × {args.episodes} 局 " f"(val={args.val_episodes}, workers={args.workers}, target_clear={args.target_clear}, " f"init_intensity={args.initial_intensity}) -> {out_dir}", flush=True)
    rep = run_self_iteration(iterations=args.iterations, episodes_per_iter=args.episodes, population_size=args.population, val_episodes=args.val_episodes, difficulty="A8_20", target_clear_rate=args.target_clear, initial_intensity=args.initial_intensity, seed=args.seed, workers=args.workers, out_dir=out_dir, export_final_pairs=True)
    if args.sync_autochess: sync_outputs_to_autochess(out_dir, rep)
    print("\n=== ITERATION HISTORY ===", flush=True)
    for h in rep["history"]:
        ehp_m = h["realism_params"].get("enemy_ehp_soft_mult", 1.0)
        print(f"Iter {h['iteration']:2d}: EHPx{ehp_m:.2f} | train_best={h['train_best_clear_rate']:.3f} | " f"val={h['val_active_clear_rate']:.3f} (hp={h['val_active_avg_hp']:.1f}) | " f"anchor_1.65x={h['anchor_realistic_clear_rate']:.3f} | " f"winner={h['winner_candidate']} accepted={h['accepted']}", flush=True)
    hc = rep["heldout_test_comparison"]; print(f"\n=== HELD-OUT TEST (EHP x1.65 realistic, promoted={hc.get('promoted_model_source', 'evolved')}) ===", flush=True)
    print("Baseline: ", json.dumps(hc["baseline_on_realistic"], ensure_ascii=False), flush=True)
    if "iterative_on_realistic" in hc: print("Iterative:", json.dumps(hc["iterative_on_realistic"], ensure_ascii=False), flush=True)
    if "distilled_on_realistic" in hc: print("Distilled:", json.dumps(hc["distilled_on_realistic"], ensure_ascii=False), flush=True)
    print("Evolved:  ", json.dumps(hc["evolved_on_realistic"], ensure_ascii=False), flush=True); print("Delta:    ", json.dumps(hc["delta_on_realistic"], ensure_ascii=False), flush=True)
    if "distillation_report" in rep:
        print("\n=== DISTILLATION VALIDATION SWEEP ===", flush=True)
        for row in rep["distillation_report"].get("val_candidates", []):
            print(f"  {row['label']:18s} val_clear={row['val_realistic_clear_rate']:.3f} " f"hp={row['val_realistic_avg_hp']:.1f} fit={row['val_realistic_fitness']:.3f}", flush=True)
    disc = rep["discovered_combinations"]; print(f"\n=== TOP ARCHETYPES ({disc['total_episodes']} eps, avg clear={disc['overall_clear_rate']:.3f}) ===", flush=True)
    for a in disc["top_carry_archetypes"][:14]: print(f"  {a['primary_carry']:10s} [{a['main_bond']:6s}] n={a['n']:3d} clear={a['clear_rate']:.3f} " f"wlb={a['wilson_lb']:.3f} lift={a['lift_vs_avg']:+.3f} hp={a['avg_hp']:.1f}", flush=True)
    print("\n=== TOP 3-UNIT TRIAD CORES ===", flush=True)
    for t in disc["top_triad_combos"][:15]: print(f"  {t['combo']:28s} n={t['n']:3d} clear={t['clear_rate']:.3f} " f"wlb={t['wilson_lb']:.3f} lift={t['lift_over_marginals']:+.3f} hp={t['avg_hp']:.1f}", flush=True)
    return 0

if __name__ == "__main__": raise SystemExit(main())
