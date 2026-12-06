# -*- coding: utf-8 -*-
"""Attach the stage-2 *evidence appendix* to autochess/data/ml/models/llm_distilled_knowledge.json.

The canonical six-section knowledge file is produced by scripts/build_llm_distilled_artifacts.py
(schema llm_distilled_knowledge.v1, validated by scripts/qa_llm_distilled_artifacts.py).
This script only appends reproducible simulation evidence measured in this run, so a coach can
justify (or override) any recommendation with numbers instead of narrative:

  evidence_appendix.training_metrics          iteration history, held-out comparison, pool size
  evidence_appendix.forced_carry_bench        A8_20 rollouts with one role forced as the single absolute carry
  evidence_appendix.bond_locked_bench         A8_20 rollouts with the main bond locked to one bond
  evidence_appendix.modal_choice_evidence     env / strategy / halo clear-rate association (association, not A/B)
  evidence_appendix.carry_reliability         bench-vs-archetype reliability per carry
  evidence_appendix.ranking_pairs_signal      stage-matched winner/loser board value (role + concentration)
  evidence_appendix.trap_bench_counters       bench numbers behind every hard trap
  live_lesson_alignment                       pinned cross-match lessons vs the new role weights

Usage (repo root):
  python scripts/build_llm_distilled_artifacts.py --run-dir cw_sim/outputs/llm_stage2_run
  python scripts/stage2_modal_evidence.py      --run-dir cw_sim/outputs/llm_stage2_run
  python scripts/stage2_evidence_bench.py      --run-dir cw_sim/outputs/llm_stage2_run
  python scripts/attach_stage2_evidence.py     --run-dir cw_sim/outputs/llm_stage2_run
  python scripts/qa_llm_distilled_artifacts.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

KNOWLEDGE = ROOT / "autochess" / "data" / "ml" / "models" / "llm_distilled_knowledge.json"
LESSONS = ROOT / "autochess" / "data" / "knowledge" / "agent_lessons_memory.md"
WEAK_LATE_CARRY_ROLES = {
    "银狼LV.999", "银狼", "砂金·戏浪", "绯英", "景元", "万敌", "三月七·巡猎", "乱破",
}  # fallback only: the live list comes from cw_sim.combat_model.WEAK_LATE_CARRY_ROLES

TRAP_FALLBACK = ("幻月游戏", "奇兽花园")


def jload(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def jloadl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def wilson_lb(wins: int, total: int, z: float = 1.28) -> float:
    import math

    if total <= 0:
        return 0.0
    p = wins / float(total)
    center = p + z * z / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return round(max(0.0, (center - margin) / (1.0 + z * z / total)), 4)


def _weak_late_roles() -> set:
    try:
        from cw_sim.combat_model import WEAK_LATE_CARRY_ROLES as live  # type: ignore

        return set(live)
    except Exception:  # pragma: no cover - data module always present in this repo
        return set(WEAK_LATE_CARRY_ROLES)


def pair_signal(pairs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    app: Counter = Counter()
    win: Counter = Counter()
    delta: Dict[str, List[float]] = defaultdict(list)
    conc_w: List[float] = []
    conc_l: List[float] = []
    n_items_w: List[int] = []
    n_items_l: List[int] = []

    def items(unit: Dict[str, Any]) -> List[str]:
        return [str(x) for x in (unit.get("items") or unit.get("equipped_items") or ()) if str(x).strip()]

    def name(unit: Dict[str, Any]) -> str:
        return str(unit.get("role") or unit.get("role_name") or "").strip()

    def conc(board: Sequence[Dict[str, Any]]) -> tuple:
        counts = [len(items(u)) for u in board if name(u)]
        total = sum(counts)
        return (max(counts) / total if total else 0.0), total

    for row in pairs:
        for unit in row.get("winner_board") or ():
            if name(unit):
                app[name(unit)] += 1
                win[name(unit)] += 1
        for unit in row.get("loser_board") or ():
            if name(unit):
                app[name(unit)] += 1
        for role, val in (row.get("role_value_delta") or {}).items():
            if isinstance(val, (int, float)):
                delta[str(role)].append(float(val))
        if row.get("winner_board"):
            c, t = conc(row["winner_board"])
            conc_w.append(c)
            n_items_w.append(t)
        if row.get("loser_board"):
            c, t = conc(row["loser_board"])
            conc_l.append(c)
            n_items_l.append(t)

    rows = []
    for role, apps in app.items():
        wins = win.get(role, 0)
        d = delta.get(role) or []
        rows.append({
            "role": role, "apps": apps, "win_share": round(wins / apps, 4), "wilson_lb": wilson_lb(wins, apps),
            "mean_role_value_delta": round(sum(d) / len(d), 4) if d else 0.0,
        })
    rows.sort(key=lambda r: -r["wilson_lb"])
    return {
        "pairs": len(pairs),
        "winner_mean_top_slot_share": round(sum(conc_w) / max(1, len(conc_w)), 4),
        "loser_mean_top_slot_share": round(sum(conc_l) / max(1, len(conc_l)), 4),
        "winner_mean_items": round(sum(n_items_w) / max(1, len(n_items_w)), 2),
        "loser_mean_items": round(sum(n_items_l) / max(1, len(n_items_l)), 2),
        "role_signal_top": rows[:12],
        "role_signal_bottom": rows[-8:],
    }


def build_training_metrics(run: Path, report: Dict[str, Any], best: Dict[str, Any]) -> Dict[str, Any]:
    cfg = report.get("config") or {}
    hist = []
    for h in report.get("history") or ():
        params = h.get("realism_params") or {}
        hist.append({
            "iteration": h.get("iteration"), "enemy_ehp_soft_mult": params.get("enemy_ehp_soft_mult"),
            "intensity": h.get("intensity"), "train_best_clear_rate": h.get("train_best_clear_rate"),
            "val_active_clear_rate": h.get("val_active_clear_rate"), "val_active_sss_rate": h.get("val_active_sss_rate"),
            "val_active_avg_hp": h.get("val_active_avg_hp"), "val_active_fitness": h.get("val_active_fitness"),
            "anchor_realistic_clear_rate": h.get("anchor_realistic_clear_rate"),
            "winner_candidate": h.get("winner_candidate"), "accepted": bool(h.get("accepted")), "elapsed_sec": h.get("elapsed_sec"),
        })
    learned = best.get("learned_model") or {}
    return {
        "config": {k: cfg.get(k) for k in ("difficulty", "iterations", "episodes_per_iter", "population_size", "val_episodes",
                                           "target_clear_rate", "initial_intensity", "final_intensity", "seed", "workers") if k in cfg},
        "iterations_completed": len(hist),
        "elapsed_sec": report.get("elapsed_sec"),
        "history": hist,
        "heldout_test_comparison": report.get("heldout_test_comparison"),
        "distillation_report": report.get("distillation_report"),
        "exported_pairs": report.get("exported_pairs"),
        "learned_model_size": {k: len(learned.get(k) or {}) for k in ("role_bias", "bond_bias", "synergy_bias", "combo_bias",
                                                                     "env_bias", "strategy_bias", "halo_bias")},
        "pool_episodes": (report.get("distillation_report") or {}).get("pool_episodes"),
        "discovered_archetypes": [{k: a.get(k) for k in ("primary_carry", "main_bond", "n", "clear_rate", "wilson_lb", "avg_hp")}
                                  for a in ((report.get("discovered_combinations") or {}).get("top_carry_archetypes") or [])],
        "discovered_triads": [{k: t.get(k) for k in ("combo", "n", "clear_rate", "wilson_lb", "lift_over_marginals")}
                              for t in ((report.get("discovered_combinations") or {}).get("top_triad_combos") or [])],
        "run_dir": str(run.relative_to(ROOT)).replace("\\", "/") if run.is_relative_to(ROOT) else str(run),
    }


def build_carry_reliability(knowledge: Dict[str, Any], bench: Dict[str, Any], archetypes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    roles = ((knowledge.get("role_prior_weights") or {}).get("roles") or {})
    forced = (bench or {}).get("carry_forced") or {}
    if not forced:
        return {}
    mean = sum(float(v.get("clear_rate") or 0.0) for v in forced.values()) / len(forced)
    arch_best: Dict[str, float] = {}
    for a in archetypes:
        name = str(a.get("primary_carry") or "")
        rate = a.get("clear_rate")
        if name and rate is not None:
            arch_best[name] = max(arch_best.get(name, 0.0), float(rate))
    out: Dict[str, Any] = {}
    for role, row in sorted(forced.items(), key=lambda kv: -float(kv[1].get("clear_rate") or 0.0)):
        rate = float(row.get("clear_rate") or 0.0)
        ratio = round(rate / mean, 3) if mean else None
        if ratio is None:
            tier = "unknown"
        elif ratio >= 1.4:
            tier = "strong_single_core_bench"
        elif ratio >= 0.8:
            tier = "average_single_core_bench"
        else:
            tier = "weak_single_core_bench"
        arch = arch_best.get(role)
        out[role] = {
            "forced_clear_rate": rate, "episodes": row.get("episodes"), "wilson_lb": row.get("wilson_lb"),
            "avg_final_hp": row.get("avg_final_hp"), "cost": row.get("cost"),
            "bench_vs_mean_ratio": ratio, "reliability_tier": tier,
            "archetype_best_clear_rate": arch,
            "archetype_bench_gap": (round(arch - rate, 4) if arch is not None else None),
            "needs_bond_context": bool(arch is not None and arch - rate >= 0.3),
            "prior_weight": (roles.get(role) or {}).get("weight"),
        }
    return out


def build_modal_evidence(modal: Dict[str, Any]) -> Dict[str, Any]:
    if not modal:
        return {}
    return {
        "batch": modal.get("batch"),
        "settings": modal.get("settings"),
        "caveat": modal.get("caveat"),
        "environments": dict(list((modal.get("environments") or {}).items())[:12]),
        "strategies": dict(list((modal.get("strategies") or {}).items())[:16]),
        "halos": dict(list((modal.get("halos") or {}).items())[:12]),
        "env_bond_pairs": dict(list((modal.get("env_bond_pairs") or {}).items())[:10]),
    }


def build_live_alignment(knowledge: Dict[str, Any]) -> Dict[str, Any]:
    roles = ((knowledge.get("role_prior_weights") or {}).get("roles") or {})
    entries: List[Dict[str, Any]] = []
    if LESSONS.is_file():
        for line in LESSONS.read_text(encoding="utf-8").splitlines():
            row = line.strip()
            if not row.startswith("|") or "---" in row or "教训" in row:
                continue
            cells = [c.strip() for c in row.strip("|").split("|")]
            if len(cells) < 9 or not cells[0].isdigit():
                continue
            entries.append({
                "is_pinned": cells[1].startswith("★"), "updated_at": cells[2], "primary_carry": cells[4],
                "main_bond": cells[5], "outcome": cells[6], "rank_grade": cells[7], "lesson": cells[8],
            })
    entries.sort(key=lambda r: (not r["is_pinned"], r["updated_at"]))
    notes: List[str] = []
    for entry in entries[:6]:
        carry = entry.get("primary_carry") or ""
        weight = (roles.get(carry) or {}).get("weight")
        if weight is None:
            continue
        notes.append(
            f"{carry}（新先验权重 {weight}）有实战负面记录：{str(entry.get('lesson') or '')[:80]} "
            "→ 高上限不等于可强转；全试用/低容错条件下按保守核处理，优先保住天胡稳血核"
        )
    return {
        "source": str(LESSONS.relative_to(ROOT)).replace("\\", "/") if LESSONS.is_file() and LESSONS.is_relative_to(ROOT) else str(LESSONS),
        "pinned_lessons": entries[:8],
        "sim_vs_live_notes": notes,
        "rule": "权重与实战教训冲突时：『稳健运营吃低保』优先于『高上限强转』；禁止卖掉天胡稳血核去赌另一个核",
    }


def trap_counters(bench: Dict[str, Any], pair: Dict[str, Any]) -> Dict[str, Any]:
    if not bench:
        return {}
    forced = bench.get("carry_forced") or {}
    locked = bench.get("bond_locked") or {}
    vals = {k: float(v.get("clear_rate") or 0.0) for k, v in forced.items()}
    bvals = {k: float(v.get("clear_rate") or 0.0) for k, v in locked.items()}
    mean = round(sum(vals.values()) / len(vals), 4) if vals else None
    bmean = round(sum(bvals.values()) / len(bvals), 4) if bvals else None
    low = {k: v for k, v in vals.items() if int((forced.get(k) or {}).get("cost") or 0) <= 2}
    high = {k: v for k, v in vals.items() if int((forced.get(k) or {}).get("cost") or 0) >= 4}
    weak = {k: v for k, v in vals.items() if k in _weak_late_roles()}
    best_bond = max(bvals.items(), key=lambda kv: kv[1]) if bvals else None
    return {
        "carry_forced_mean": mean,
        "bond_locked_mean": bmean,
        "best_bond": ({"bond": best_bond[0], "clear_rate": best_bond[1]} if best_bond else None),
        "trap_bonds": {b: {"clear_rate": bvals.get(b),
                           "delta_vs_best": (round(bvals[b] - best_bond[1], 4) if (b in bvals and best_bond) else None),
                           "episodes": (locked.get(b) or {}).get("episodes")}
                       for b in TRAP_FALLBACK if b in bvals},
        "low_cost_carries": {"mean": (round(sum(low.values()) / len(low), 4) if low else None),
                             "n": len(low), "detail": dict(sorted(low.items(), key=lambda kv: -kv[1]))},
        "high_cost_carries": {"mean": (round(sum(high.values()) / len(high), 4) if high else None), "n": len(high)},
        "weak_late_carries": {"mean": (round(sum(weak.values()) / len(weak), 4) if weak else None),
                              "n": len(weak), "detail": dict(sorted(weak.items(), key=lambda kv: -kv[1]))},
        "single_carry_concentration": {
            "winner_mean_top_slot_share": (pair or {}).get("winner_mean_top_slot_share"),
            "loser_mean_top_slot_share": (pair or {}).get("loser_mean_top_slot_share"),
        },
        "no_sustain": {"calibrate_negative_case": "neg_no_sustain_glass (expect win_prob=0.0)"},
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Attach stage-2 evidence appendix to llm_distilled_knowledge.json")
    parser.add_argument("--run-dir", type=str, default=str(ROOT / "cw_sim" / "outputs" / "llm_stage2_run"))
    parser.add_argument("--knowledge", type=str, default=str(KNOWLEDGE))
    args = parser.parse_args(argv)

    run = Path(args.run_dir)
    knowledge_path = Path(args.knowledge)
    knowledge = jload(knowledge_path)
    if not isinstance(knowledge, dict):
        print("[FAIL] knowledge file missing/unreadable: %s" % knowledge_path, flush=True)
        return 1
    report = jload(run / "report.json", {}) or {}
    best = jload(run / "best_model.json", {}) or {}
    bench = jload(run / "bench_evidence.json", {}) or {}
    modal = jload(run / "modal_evidence.json", {}) or {}
    disc = jload(run / "discovered_lineups.json", {}) or {}
    pairs = jloadl(run / "ranking_pairs_final.jsonl")
    pair = pair_signal(pairs)
    archetypes = disc.get("top_carry_archetypes") or []

    appendix = {
        "attached_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_run": str(run.relative_to(ROOT)).replace("\\", "/") if run.is_relative_to(ROOT) else str(run),
        "how_to_read": ("数值先验：autochess/data/ml/models/self_play_prior.json；本附录只提供本次训练的"
                        "可复现实证（强制单核 / 锁定主羁绊 / 选项关联），用于支持或否决上面 6 个章节的建议。"),
        "training_metrics": build_training_metrics(run, report, best),
        "forced_carry_bench": {
            "settings": (bench or {}).get("settings"),
            "mean_clear_rate": (round(sum(float(v.get("clear_rate") or 0.0) for v in (bench.get("carry_forced") or {}).values())
                                      / max(1, len(bench.get("carry_forced") or {})), 4) if bench.get("carry_forced") else None),
            "roles": dict(sorted((bench.get("carry_forced") or {}).items(),
                                 key=lambda kv: -float(kv[1].get("clear_rate") or 0.0))),
        },
        "bond_locked_bench": {
            "settings": (bench or {}).get("settings"),
            "mean_clear_rate": (round(sum(float(v.get("clear_rate") or 0.0) for v in (bench.get("bond_locked") or {}).values())
                                      / max(1, len(bench.get("bond_locked") or {})), 4) if bench.get("bond_locked") else None),
            "bonds": dict(sorted((bench.get("bond_locked") or {}).items(),
                                 key=lambda kv: -float(kv[1].get("clear_rate") or 0.0))),
        },
        "modal_choice_evidence": build_modal_evidence(modal),
        "carry_reliability": build_carry_reliability(knowledge, bench, archetypes),
        "ranking_pairs_signal": pair,
        "trap_bench_counters": trap_counters(bench, pair),
    }
    knowledge["evidence_appendix"] = appendix
    knowledge["live_lesson_alignment"] = build_live_alignment(knowledge)
    prov = knowledge.get("provenance") or {}
    prov.setdefault("training_run", appendix["source_run"])
    prov.setdefault("bench_evidence", "cw_sim/outputs/llm_stage2_run/bench_evidence.json" if bench else "not run")
    prov.setdefault("modal_evidence", "cw_sim/outputs/llm_stage2_run/modal_evidence.json" if modal else "not run")
    knowledge["provenance"] = prov
    knowledge["generated_at"] = knowledge.get("generated_at") or time.strftime("%Y-%m-%d %H:%M:%S")

    knowledge_path.write_text(json.dumps(knowledge, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[OK] attached evidence appendix -> %s (%.1f KB)" % (knowledge_path, knowledge_path.stat().st_size / 1024.0), flush=True)
    print("  forced carries: %d | bonds: %d | modal envs: %d | pairs: %d" % (
        len(appendix["forced_carry_bench"]["roles"]), len(appendix["bond_locked_bench"]["bonds"]),
        len(appendix["modal_choice_evidence"].get("environments") or {}), len(pairs)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
