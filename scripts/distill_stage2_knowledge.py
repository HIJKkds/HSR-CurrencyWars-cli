# -*- coding: utf-8 -*-
"""Stage-2 knowledge distillation: cw_sim self-play evidence + official curated lineups
-> autochess/data/ml/models/llm_distilled_knowledge.json

Sections produced (schema llm_distilled_knowledge.v1):
  role_prior_weights / essential_combos / role_equipment_priorities /
  strategy_and_halo_choices / early_to_late_transitions / official_guide_traps

Usage: python scripts/distill_stage2_knowledge.py [--run-dir cw_sim/outputs/llm_stage2_run]
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cw_sim import agents as AG  # noqa: E402
from cw_sim import combat_model as CM  # noqa: E402
from cw_sim.data_loader import load_sim_data  # noqa: E402

SIM_DATA = ROOT / "cw_sim" / "data"
ML_DIR = ROOT / "autochess" / "data" / "ml"
OUT_PATH = ML_DIR / "models" / "llm_distilled_knowledge.json"


# --------------------------------------------------------------------------- utils
def _json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def _clip(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def _r(x: float, n: int = 2) -> float:
    return round(float(x), n)


def _tier(weight: float) -> str:
    if weight >= 82:
        return "S+"
    if weight >= 74:
        return "S"
    if weight >= 64:
        return "A"
    if weight >= 54:
        return "B"
    return "C"


def _pct(x: float) -> str:
    return f"{round(100.0 * float(x), 1)}%"


# --------------------------------------------------------------------------- data
class Knowledge:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.report = _json(run_dir / "report.json", {}) or {}
        self.best = _json(run_dir / "best_model.json", {}) or {}
        self.disc = _json(run_dir / "discovered_lineups.json", {}) or {}
        self.pairs_rows = sum(1 for _ in (run_dir / "ranking_pairs_final.jsonl").open(encoding="utf-8")) if (run_dir / "ranking_pairs_final.jsonl").is_file() else 0
        self.curated = _jsonl(ML_DIR / "official_curated_lineups.jsonl")
        self.char_eq = _json(ROOT / "autochess" / "data" / "character_equipment.json", {}) or {}
        self.eq_weights = _json(ROOT / "autochess" / "data" / "equipment_weights.json", {}) or {}
        self.equipment = _json(SIM_DATA / "equipment.json", {}) or {}
        self.modals = _json(SIM_DATA / "modals.json", {}) or {}
        self.bonds = (_json(SIM_DATA / "bonds.json", {}) or {}).get("by_name", {}) or {}
        self.bundle = load_sim_data()
        self.chars: Dict[str, Any] = dict(self.bundle.characters)
        self.model: Dict[str, Dict[str, float]] = {k: dict(self.best.get("learned_model", {}).get(k) or {}) for k in
                                                   ("role_bias", "bond_bias", "synergy_bias", "combo_bias", "env_bias", "strategy_bias",
                                                    "halo_bias", "env_bond_bias", "bond_strategy_bias", "bond_halo_bias", "affix_bond_bias", "affix_role_bias")}
        self.dna: Dict[str, float] = dict(self.best.get("dna") or AG.DEFAULT_POLICY_DNA)
        self.arch = list(self.disc.get("top_carry_archetypes") or [])
        self.triads = list(self.disc.get("top_triad_combos") or [])
        self.lineups = list(self.disc.get("top_full_lineups") or [])
        self.combo_bias = dict(self.disc.get("combo_bias") or self.model.get("combo_bias") or {})
        self._role_class_cache: Dict[str, str] = {}

    # -- role helpers -------------------------------------------------------
    def rc(self, name: str) -> str:
        """carry / support / sustain / flex"""
        if name in self._role_class_cache:
            return self._role_class_cache[name]
        sp = self.chars.get(name)
        if sp is None:
            out = "unknown"
        else:
            rts, bs = set(sp.role_types), set(sp.bonds)
            is_carry = "主c" in rts or "输出" in rts
            is_sus = "生存" in rts or bool({"治疗", "守护"} & bs)
            is_sup = "辅助" in rts
            if is_carry:
                out = "carry"
            elif is_sus:
                out = "sustain"
            elif is_sup:
                out = "support"
            else:
                out = "support"
        self._role_class_cache[name] = out
        return out

    def flags(self, name: str) -> Dict[str, bool]:
        sp = self.chars.get(name)
        if sp is None:
            return {"is_carry": False, "is_support": False, "is_sustain": False, "is_pure_carry": False}
        rts, bs = set(sp.role_types), set(sp.bonds)
        return {"is_carry": ("主c" in rts or "输出" in rts), "is_support": "辅助" in rts,
                "is_sustain": ("生存" in rts) or bool({"治疗", "守护"} & bs),
                "is_pure_carry": self.pure_carry(name)}

    def viable_late(self, name: str) -> bool:
        sp = self.chars.get(name)
        if sp is None:
            return False
        return bool(CM.is_viable_late_carry(name, int(sp.cost), tuple(sp.role_types), tuple(sp.bonds)))

    def pure_carry(self, name: str) -> bool:
        sp = self.chars.get(name)
        return bool(CM.is_pure_carry_roles(tuple(sp.role_types), tuple(sp.bonds))) if sp is not None else False

    def bond_type(self, bond: str) -> str:
        return str((self.bonds.get(bond) or {}).get("type") or "")

    def curated_roles(self, row: Dict[str, Any], stage: str) -> List[str]:
        sec = row.get(stage) or {}
        out: List[str] = []
        for zone in ("front_roles", "back_roles"):
            for u in sec.get(zone) or ():
                nm = str(u.get("name") or "").strip()
                if nm and nm not in out:
                    out.append(nm)
        return out

    def curated_final_carry(self, row: Dict[str, Any]) -> str:
        for u in ((row.get("final_stage") or {}).get("front_roles") or []) + ((row.get("final_stage") or {}).get("back_roles") or []):
            if u.get("is_carry") and str(u.get("name") or "").strip():
                return str(u["name"]).strip()
        for c in row.get("main_carries") or ():
            if self.rc(str(c)) in ("carry", "flex"):
                return str(c)
        return str((row.get("main_carries") or [""])[0] or "")


# --------------------------------------------------------------------------- evidence
def build_provenance(k: Knowledge) -> Dict[str, Any]:
    cfg = k.report.get("config") or {}
    hc = k.report.get("heldout_test_comparison") or {}
    base = hc.get("baseline_on_realistic") or {}
    evo = hc.get("evolved_on_realistic") or {}
    delta = hc.get("delta_on_realistic") or {}
    hist = k.report.get("history") or []
    return {
        "pipeline": "cw_sim self-iteration (HeuristicSelfPlayAgent DNA + learned prior distillation) -> cw_sim.run_discovery_benchmark.export_model_to_autochess",
        "training_dir": str(k.run_dir.relative_to(ROOT)).replace("\\", "/"),
        "difficulty": cfg.get("difficulty"),
        "iterations": cfg.get("iterations"),
        "episodes_per_iter": cfg.get("episodes_per_iter"),
        "val_episodes": cfg.get("val_episodes"),
        "target_clear_rate": cfg.get("target_clear_rate"),
        "initial_intensity": cfg.get("initial_intensity"),
        "final_intensity": cfg.get("final_intensity"),
        "final_realism_params": (k.best.get("final_realism_params") or {}),
        "promoted_model_source": hc.get("promoted_model_source") or k.best.get("source"),
        "pool_episodes": (k.report.get("distillation_report") or {}).get("pool_episodes"),
        "discovered_episodes": k.disc.get("total_episodes"),
        "discovered_overall_clear_rate": k.disc.get("overall_clear_rate"),
        "heldout": {
            "baseline_clear_rate": base.get("clear_rate"), "evolved_clear_rate": evo.get("clear_rate"),
            "baseline_avg_hp": base.get("avg_final_hp"), "evolved_avg_hp": evo.get("avg_final_hp"),
            "delta": delta, "evolved_sss_rate": evo.get("sss_rate"),
        },
        "intensity_curve": [{"iteration": h.get("iteration"), "intensity": h.get("intensity"), "enemy_ehp_soft_mult": (h.get("realism_params") or {}).get("enemy_ehp_soft_mult"),
                             "val_clear_rate": h.get("val_active_clear_rate"), "train_best_clear_rate": h.get("train_best_clear_rate"),
                             "anchor_clear_rate": h.get("anchor_realistic_clear_rate"), "accepted": h.get("accepted")} for h in hist],
        "signal_sizes": {"archetypes": len(k.arch), "triads": len(k.triads), "lineups": len(k.lineups), "combo_bias": len(k.combo_bias),
                         "role_bias": len(k.model["role_bias"]), "bond_bias": len(k.model["bond_bias"]), "synergy_bias": len(k.model["synergy_bias"]),
                         "env_bias": len(k.model["env_bias"]), "strategy_bias": len(k.model["strategy_bias"]), "halo_bias": len(k.model["halo_bias"]),
                         "ranking_pairs_rows": k.pairs_rows},
        "official_curated_lineups": len(k.curated),
        "inputs": ["cw_sim/outputs/llm_stage2_run/{report,best_model,discovered_lineups}.json", "autochess/data/ml/official_curated_lineups.jsonl",
                   "autochess/data/character_equipment.json", "autochess/data/equipment_weights.json",
                   "cw_sim/data/{characters,equipment,bonds,modals,guide_structure_prior}.json"],
    }


def sim_role_stats(k: Knowledge) -> Dict[str, Dict[str, Any]]:
    """Empirical per-role evidence collected from sim archetypes / triads / lineups."""
    stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"carry_weighted_clear": 0.0, "carry_n": 0, "triad_wins": 0, "triad_n": 0,
                                                               "carry_apps": 0, "ally_apps": 0, "best_clear_rate": 0.0})
    for a in k.arch:
        nm = str(a.get("primary_carry") or "")
        n = int(a.get("n") or 0)
        if nm and n:
            st = stats[nm]
            st["carry_weighted_clear"] += float(a.get("clear_rate") or 0.0) * n
            st["carry_n"] += n
            st["carry_apps"] += n
            st["best_clear_rate"] = max(st["best_clear_rate"], float(a.get("clear_rate") or 0.0))
    for t in k.triads:
        n = int(t.get("n") or 0)
        if not n:
            continue
        for key in ("carry", "support", "sustain"):
            nm = str(t.get(key) or "")
            if not nm:
                continue
            st = stats[nm]
            st["triad_wins"] += float(t.get("clear_rate") or 0.0) * n
            st["triad_n"] += n
    for lu in k.lineups:
        for nm in lu.get("core_board") or ():
            stats[str(nm)]["ally_apps"] += 1
    return stats


def official_role_freq(k: Knowledge) -> Dict[str, Dict[str, Any]]:
    """Official curated popularity & role tagging (weak prior, filtered downstream)."""
    out: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"lineups": 0, "as_final_carry": 0, "as_early": 0, "as_final": 0,
                                                            "use_count": 0.0, "tier0": 0, "mislabeled_carry": 0})
    for row in k.curated:
        names = set()
        final = k.curated_roles(row, "final_stage")
        early = k.curated_roles(row, "early_stage")
        for nm in final:
            names.add(nm)
            out[nm]["as_final"] += 1
        for nm in early:
            names.add(nm)
            out[nm]["as_early"] += 1
        fc = k.curated_final_carry(row)
        for c in row.get("main_carries") or ():
            nm = str(c)
            names.add(nm)
            if k.rc(nm) in ("support", "sustain"):
                out[nm]["mislabeled_carry"] += 1
        if fc:
            names.add(fc)
            out[fc]["as_final_carry"] += 1
        uc = float(row.get("use_count") or 0.0)
        for nm in names:
            out[nm]["lineups"] += 1
            out[nm]["use_count"] += uc / max(1, len(names))
            if str(row.get("tier_hint") or "") == "T0":
                out[nm]["tier0"] += 1
    return out


def simulate_archetype_keys(k: Knowledge) -> Dict[Tuple[str, str], Dict[str, Any]]:
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for a in k.arch:
        out[(str(a.get("primary_carry")), str(a.get("main_bond")))] = a
    return out


# --------------------------------------------------------------------------- section 1
def section_role_prior_weights(k: Knowledge, sim_stats: Dict[str, Dict[str, Any]], off: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    max_use = max([v["use_count"] for v in off.values()] or [1.0])
    rows: Dict[str, Dict[str, Any]] = {}
    for name in sorted(k.chars):
        sp = k.chars[name]
        cls = k.rc(name)
        sb = float(k.model["role_bias"].get(name, 0.0))
        st = sim_stats.get(name) or {}
        carry_cr = (st.get("carry_weighted_clear", 0.0) / st["carry_n"]) if st.get("carry_n") else None
        triad_cr = (st.get("triad_wins", 0.0) / st["triad_n"]) if st.get("triad_n") else None
        of = off.get(name) or {}
        off_norm = math.log1p(float(of.get("use_count") or 0.0)) / max(1e-6, math.log1p(max_use))
        premium_sup = name in AG.SOFT_BONUS_ROLES and name not in AG.SOFT_EXCELLENT_SUSTAIN_ROLES
        premium_sus = name in AG.SOFT_EXCELLENT_SUSTAIN_ROLES
        soft_prior = 0.0
        if name in AG.SOFT_BONUS_ROLES:
            soft_prior += AG.SOFT_ROLE_BONUS
        if premium_sus and ("生存" in sp.role_types or bool({"治疗", "守护"} & set(sp.bonds))):
            soft_prior += AG.SOFT_EXCELLENT_SUSTAIN_BONUS
        viable = k.viable_late(name)
        fl = k.flags(name)
        weight = 46.0
        signals: List[str] = []
        n_ev = int(st.get("carry_n") or 0) + int(st.get("triad_n") or 0)
        # 小样本收缩：role_bias 只按证据量打折释放，避免"只出现过 3 局"的角色冲上榜首
        shrink = 0.45 + 0.55 * min(1.0, n_ev / 30.0)
        if cls == "carry":
            weight += 6.0 * (int(sp.cost) - 2)
            if viable:
                weight += 10.0
                signals.append("viable_late_carry")
            else:
                weight -= 8.0
                signals.append("late_game_ceiling_limited")
            if carry_cr is not None:
                conf = 1.0 if int(st["carry_n"]) >= 8 else 0.5
                weight += 46.0 * (carry_cr - 0.30) * conf
                signals.append(f"sim_carry_clear={_pct(carry_cr)}(n={st['carry_n']})")
        else:
            weight += 3.0 * (int(sp.cost) - 2)
            if triad_cr is not None:
                weight += 26.0 * (triad_cr - 0.30)
                signals.append(f"sim_triad_clear={_pct(triad_cr)}(n={st['triad_n']})")
            if premium_sup:
                weight += 8.0
                signals.append("premium_support_prior")
            if premium_sus:
                weight += 10.0
                signals.append("premium_sustain_prior")
        weight += 1.25 * sb * shrink
        if sb > 0:
            signals.append(f"sim_role_bias=+{_r(sb, 1)}x{_r(shrink, 2)}")
        elif sb < 0:
            signals.append(f"sim_role_bias={_r(sb, 1)}")
        weight += 5.0 * off_norm
        if of.get("tier0"):
            signals.append(f"official_T0_picks={of['tier0']}")
        if of.get("mislabeled_carry"):
            signals.append(f"official_mislabel_as_carry={of['mislabeled_carry']}")
        if name in AG.SOFT_EXTRA_ROLE_PENALTIES:
            weight -= 0.35 * float(AG.SOFT_EXTRA_ROLE_PENALTIES[name])
            signals.append("soft_extra_penalty")
        if name in AG.SOFT_CARRY_EXEMPT_ROLES:
            signals.append("low_cost_carry_exempt_from_penalty")
        if not viable and cls == "carry" and int(sp.cost) <= 3:
            weight -= AG.SOFT_LOW_COST_CARRY_PENALTY * 0.35
            signals.append("low_cost_carry_discount")
        # 没有任何仿真证据、也不是显式优质先验的角色，不允许靠官方热度冲高
        if n_ev == 0 and not (premium_sup or premium_sus) and sb == 0.0:
            weight = min(weight, 62.0)
            signals.append("no_sim_evidence_capped")
        weight = _clip(weight, 0.0, 100.0)
        rows[name] = {
            "weight": _r(weight, 1), "tier": _tier(weight), "role_class": cls, "cost": int(sp.cost),
            "bonds": list(sp.bonds), "row": getattr(sp, "row", None), "viable_late_carry": viable,
            "hybrid_flags": fl,
            "sim_role_bias": _r(sb, 2), "sim_role_bias_shrink": _r(shrink, 2), "sim_evidence_n": n_ev,
            "sim_carry_clear_rate": _r(carry_cr, 3) if carry_cr is not None else None,
            "sim_triad_clear_rate": _r(triad_cr, 3) if triad_cr is not None else None,
            "official_usage_norm": _r(off_norm, 3), "soft_prior_bonus": _r(soft_prior, 1), "signals": signals,
        }

    carries = sorted([n for n, r in rows.items() if r["role_class"] == "carry"], key=lambda n: (-rows[n]["weight"], n))
    supports = sorted([n for n, r in rows.items() if r["role_class"] == "support"], key=lambda n: (-rows[n]["weight"], n))
    sustains = sorted([n for n, r in rows.items() if r["role_class"] == "sustain"], key=lambda n: (-rows[n]["weight"], n))
    premium_supports = []
    for nm in ("花火", "昔涟", "千冶·刃", "缇宝"):
        r = rows.get(nm) or {}
        premium_supports.append({"name": nm, "weight": r.get("weight"), "tier": r.get("tier"),
                                 "soft_prior_bonus": r.get("soft_prior_bonus"),
                                 "why": "跨体系通用辅助：低费即插即用/高费终结技增伤，能塞进任何单核体系；官方 260 套攻略中亦是高频拼图"})
    feng = rows.get("风堇") or {}
    premium_sustain = {"name": "风堇", "weight": feng.get("weight"), "tier": feng.get("tier"),
                       "soft_prior_explicit": {"SOFT_BONUS_ROLES": True, "SOFT_EXCELLENT_SUSTAIN_ROLES": True,
                                               "soft_role_bonus": AG.SOFT_ROLE_BONUS, "soft_excellent_sustain_bonus": AG.SOFT_EXCELLENT_SUSTAIN_BONUS,
                                               "total_soft_bonus": AG.SOFT_ROLE_BONUS + AG.SOFT_EXCELLENT_SUSTAIN_BONUS},
                       "why": "治疗+召唤双体系一线保活核心：既是唯一被显式认定为优质生存位的角色，又是多数主C（遐蝶/万敌/大黑塔/镜流/丹恒·饮月/那刻夏/瓦尔特）的绑定生存搭档，单核队伍的第二优先拼图"}
    low = sorted([n for n, r in rows.items() if r["weight"] < 52 and r["role_class"] == "carry"], key=lambda n: rows[n]["weight"])[:10]
    return {
        "scale": "0-100 综合先验分（46 基线 + 费用/后期上限 + 仿真 role_bias×证据收缩 + 实战通关率 + 软性先验 + 官方弱先验）",
        "formula": "w = 46 + cost/viable_late terms + 1.25*sim_role_bias*(0.45+0.55*min(1,n_ev/30)) + carry/triad clear-rate lift + premium soft prior + 5*official_usage_norm - trap penalties; clip 0..100; 无仿真证据且无软性先验者封顶 62",
        "single_absolute_carry_rule": "所有资源（经验/刷新/装备/星徽位/光环）只服务唯一绝对主C；其余位置=1 生存 + 2~4 辅助/副C。除非是更优的后期换核目标，否则不追第二个主C的星级。",
        "absolute_carry_shortlist": [{"name": n, "weight": rows[n]["weight"], "tier": rows[n]["tier"], "cost": rows[n]["cost"],
                                      "viable_late_carry": rows[n]["viable_late_carry"], "sim_carry_clear_rate": rows[n]["sim_carry_clear_rate"],
                                      "signals": rows[n]["signals"]} for n in carries[:14]],
        "premium_supports": premium_supports,
        "premium_sustain": premium_sustain,
        "support_shortlist": [{"name": n, "weight": rows[n]["weight"], "tier": rows[n]["tier"], "cost": rows[n]["cost"]} for n in supports[:16]],
        "sustain_shortlist": [{"name": n, "weight": rows[n]["weight"], "tier": rows[n]["tier"], "cost": rows[n]["cost"]} for n in sustains[:10]],
        "deprioritized_traps": [{"name": n, "weight": rows[n]["weight"], "tier": rows[n]["tier"], "reason": "/".join(rows[n]["signals"][:3]) or "低上限/低仿真贡献"} for n in low],
        "roles": rows,
        "notes": ["花火/昔涟/千冶·刃/缇宝 在 cw_sim/agents.py 中同时命中 SOFT_BONUS_ROLES 与 DEFAULT_EXCELLENT_SUPPORTS（千冶·刃走 SOFT_BONUS_ROLES）",
                  "风堇 同时命中 SOFT_BONUS_ROLES + SOFT_EXCELLENT_SUSTAIN_ROLES，Python 端 +18+12=+30 软性先验，Rust 快速引擎通过 soft_extra_penalty=-12 折算同分"],
    }


# --------------------------------------------------------------------------- section 2
def section_essential_combos(k: Knowledge, sim_stats: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    triad_by_carry: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in k.triads:
        triad_by_carry[str(t.get("carry") or "")].append(t)
    syn = k.model["synergy_bias"]
    by_carry = []
    top_carries = [a["primary_carry"] for a in k.arch[:10]] or [c for c, _ in sorted(syn.items(), key=lambda kv: -kv[1])[:5]]
    seen_carries: List[str] = []
    for carry in top_carries:
        if carry in seen_carries or not carry:
            continue
        seen_carries.append(carry)
        arch = next((a for a in k.arch if a.get("primary_carry") == carry), {})
        main_bond = str(arch.get("main_bond") or "")
        triads = sorted(triad_by_carry.get(carry, []), key=lambda t: (-float(t.get("wilson_lb") or 0.0), -int(t.get("n") or 0)))[:4]
        options = []
        for t in triads:
            sup, sus = str(t.get("support") or ""), str(t.get("sustain") or "")
            members = [carry, sup, sus]
            logic = []
            sp_c = k.chars.get(carry)
            for ally in (sup, sus):
                sp_a = k.chars.get(ally)
                if sp_c is None or sp_a is None:
                    continue
                shared = sorted((set(sp_c.bonds) - CM._NON_COMBAT_SHARED_BONDS) & (set(sp_a.bonds) - CM._NON_COMBAT_SHARED_BONDS))
                if shared:
                    logic.append(f"{ally} 与主C共享 {shared[0]} 战斗羁绊（同池/同增伤体系）")
                if ally in AG.DEFAULT_CARRY_PARTNERS.get(carry, ()):
                    logic.append(f"{ally} 在 cw_sim 主C↔绑定搭档先验表中属于 {carry} 的指定搭档")
                rule = CM.SPECIALIST_SUPPORT_RULES.get(ally)
                if rule is not None and carry in rule["targets"]:
                    logic.append(f"{ally} 是 {carry} 的条件专辅（门控命中，非该主C时不带）")
                if ally in CM.UNIVERSAL_SUPPORT_ROLES:
                    logic.append(f"{ally} 属跨体系通辅，可与任意体系共存")
            if [a for a in (sup, sus) if a in AG.SOFT_EXCELLENT_SUSTAIN_ROLES]:
                logic.append(f"{[a for a in (sup, sus) if a in AG.SOFT_EXCELLENT_SUSTAIN_ROLES][0]} 为优质生存位（保活铁三角核心，低血/高压词缀下价值陡增）")
            combo_key = "+".join(sorted(members))
            options.append({"triad": members, "combo_key": combo_key, "evidence": {
                "n": t.get("n"), "clear_rate": t.get("clear_rate"), "wilson_lb": t.get("wilson_lb"),
                "lift_over_marginals": t.get("lift_over_marginals"), "avg_final_hp": t.get("avg_hp")},
                "combo_bias": k.combo_bias.get(combo_key), "why": logic[:4] or ["仿真残差协同为正的实证铁三角"]})
        partner_hints = [{"partner": p, "source": "cw_sim DEFAULT_CARRY_PARTNERS"} for p in AG.DEFAULT_CARRY_PARTNERS.get(carry, ())[:4]]
        if not options:
            # 仿真三重奏样本不足时的兜底：用 cw_sim 绑定搭档先验 + synergy_bias + 优质先验合成"先验铁三角"
            synth_sup, synth_sus = "", ""
            scored_sup = []
            for p in AG.DEFAULT_CARRY_PARTNERS.get(carry, ()):
                if p not in k.chars:
                    continue
                fl = k.flags(p)
                pair_key = f"{carry}|{p}" if carry < p else f"{p}|{carry}"
                score = 8.0 + 3.0 * float(k.model["synergy_bias"].get(pair_key, 0.0))
                if fl["is_sustain"]:
                    score -= 1.5
                scored_sup.append((score, p, fl))
            scored_sup.sort(key=lambda x: -x[0])
            for _s, p, fl in scored_sup:
                if fl["is_sustain"] and not synth_sus:
                    synth_sus = p
                elif not fl["is_carry"] and not synth_sup:
                    synth_sup = p
                if synth_sup and synth_sus:
                    break
            if not synth_sus:
                for cand in ("风堇", "藿藿", "灵砂", "白露", "符玄", "砂金"):
                    if cand != carry and cand in k.chars:
                        synth_sus = cand
                        break
            if not synth_sup:
                for cand in ("花火", "昔涟", "缇宝", "千冶·刃", "开拓者·欢愉"):
                    if cand != carry and cand not in (synth_sus,) and cand in k.chars:
                        synth_sup = cand
                        break
            if synth_sup and synth_sus:
                members = [carry, synth_sup, synth_sus]
                options.append({"triad": members, "combo_key": "+".join(sorted(members)),
                                "evidence": {"n": 0, "clear_rate": None, "wilson_lb": None, "lift_over_marginals": None, "avg_final_hp": None,
                                             "prior_only": True},
                                "combo_bias": k.combo_bias.get("+".join(sorted(members))),
                                "why": [f"仿真中该主C 的三重奏样本不足，按 cw_sim 绑定搭档先验 + 优质辅助/生存先验合成推荐（{synth_sup} / {synth_sus}）"]})
        by_carry.append({
            "carry": carry, "main_bond": main_bond, "carry_weight": (k.model["role_bias"].get(carry) if k.model["role_bias"].get(carry) is not None else None),
            "core_triad": options[0]["triad"] if options else None,
            "options": options,
            "binding_logic": [x for o in options for x in o["why"]][:6],
            "partner_priors": partner_hints,
        })
    # universal supports: appear as support/sustain for >=2 different carries in sim triads
    support_spread: Dict[str, set] = defaultdict(set)
    for t in k.triads:
        for key in ("support", "sustain"):
            nm = str(t.get(key) or "")
            if nm:
                support_spread[nm].add(str(t.get("carry") or ""))
    universal = [{"name": nm, "distinct_carries": sorted(cs), "count": len(cs)} for nm, cs in support_spread.items() if len(cs) >= 2]
    universal.sort(key=lambda r: (-r["count"], r["name"]))
    sustain_rank = sorted([n for n in k.chars if k.rc(n) == "sustain"], key=lambda n: -(sim_stats.get(n, {}).get("triad_n", 0)))
    return {
        "rule": "1 绝对主C + 2 通用辅助/专辅 + 1 生存 = 8 人口前的铁三角骨架；第 5~8 人口优先补同羁绊辅助/星徽工具人，绝不再开第二个主C核心。",
        "by_carry": by_carry,
        "universal_supports": universal[:10],
        "sustain_policy": {
            "primary": "风堇",
            "secondary_pool": [s for s in sustain_rank if s != "风堇"][:6],
            "rules": ["1 盾 + 1 奶是高压/词缀局的合法双生存结构；第 3 个生存位只在主C 已 3 件输出成装后考虑",
                      "无风堇时优先同羁绊生存（如 遐蝶→长夜月、那刻夏/瓦尔特→藿藿）而不是硬塞风堇破坏羁绊",
                      "词缀含生存压力（吸星/追忆时耗）时，生存位装备优先级上调"],
        },
        "triad_evidence_summary": {"triads_considered": len(k.triads), "distinct_carries": len(triad_by_carry),
                                   "min_n": min([int(t.get("n") or 0) for t in k.triads] or [0])},
    }


# --------------------------------------------------------------------------- section 3
def _eq_index(k: Knowledge) -> Tuple[Dict[str, float], Dict[str, List[str]], Dict[str, Dict[str, Any]]]:
    w = {str(n): float(v) for n, v in (k.eq_weights or {}).items() if isinstance(v, (int, float))}
    recipes = {r["result"]: list(r.get("pair") or []) for r in (k.equipment.get("recipes") or []) if isinstance(r, dict) and r.get("result")}
    adv = {str(n): dict(v) for n, v in (k.equipment.get("advanced_items") or {}).items()}
    return w, recipes, adv


def official_role_equips(k: Knowledge) -> Dict[str, Counter]:
    out: Dict[str, Counter] = defaultdict(Counter)
    for row in k.curated:
        for stage in ("final_stage", "mid_stage"):
            sec = row.get(stage) or {}
            for zone in ("front_roles", "back_roles"):
                for u in sec.get(zone) or ():
                    nm = str(u.get("name") or "").strip()
                    if not nm:
                        continue
                    for it in (u.get("preferred_equipments") or ()):
                        out[nm][str(it)] += 1
        for nm, payload in (row.get("role_equipments") or {}).items():
            for it in (payload or {}).get("preferred") or ():
                out[str(nm)][str(it)] += 1
        for nm in row.get("main_carries") or ():
            pass
    return out


def section_role_equipment_priorities(k: Knowledge, role_rows: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    weights, recipes, adv = _eq_index(k)
    max_w = max(weights.values() or [1.0])
    off_counts = official_role_equips(k)
    ce = k.char_eq or {}

    def score_items(role: str, *, is_carry: bool) -> List[Dict[str, Any]]:
        sp = k.chars.get(role)
        rec = set(sp.recommended_items or ()) if sp is not None else set()
        ce_row = ce.get(role) or {}
        opt = [str(x) for x in (ce_row.get("optimal_advanced_equipments") or ())]
        codex = set(str(x) for x in list(ce_row.get("official_codex_advanced") or ()) + list(ce_row.get("official_codex_emblems") or ()))
        off = off_counts.get(role) or Counter()
        off_max = max(off.values() or [1])
        cands: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for it in rec:
            cands[it]["sim_recommended"] += 1.0
        for idx, it in enumerate(opt):
            cands[it]["character_equipment_rank"] += 1.0 - 0.12 * idx
        for it in codex:
            cands[it]["codex"] += 1.0
        for it, cnt in off.items():
            cands[it]["official_lineup_usage"] += float(cnt) / float(off_max)
        for it in adv:
            if it in cands:
                cands[it]["weight"] += weights.get(it, 0.0) / max_w
        for it in weights:
            if it not in cands and it in (off or {}) and not is_carry:
                cands[it]["weight"] += weights.get(it, 0.0) / max_w * 0.5
        out = []
        for it, parts in cands.items():
            if it not in adv and it not in weights:
                continue
            is_emblem = "星徽" in it
            is_def = bool(CM.is_defensive_or_support_item(it, role))
            base = (3.0 * parts["sim_recommended"] + 2.4 * parts["character_equipment_rank"] + 1.1 * parts["codex"]
                    + 2.0 * parts["official_lineup_usage"] + 1.2 * parts["weight"])
            if is_carry and (is_emblem or (is_def and it not in rec)):
                base -= 2.5
            if not is_carry and is_emblem:
                base += 1.2
            if base <= 0.1:
                continue
            out.append({"item": it, "score": _r(base, 2), "category": "星徽" if is_emblem else ("防御/辅助" if is_def else "输出成装"),
                        "components": recipes.get(it) or [], "weight_prior": weights.get(it),
                        "sources": [s for s in ("sim_recommended", "character_equipment", "official_codex", "official_lineup_usage") if parts.get(s)]})
        out.sort(key=lambda r: (-r["score"], r["item"]))
        ranked = out[:5]
        for i, row in enumerate(ranked):
            row["priority"] = i + 1
            row["tier"] = "核心" if i == 0 else ("次选" if i <= 2 else "可选")
        return ranked

    carries = [r["name"] for r in (role_rows.get("absolute_carry_shortlist") or [])][:8]
    supports = [r["name"] for r in (role_rows.get("support_shortlist") or [])][:8]
    sustains = [r["name"] for r in (role_rows.get("sustain_shortlist") or [])][:4]
    calib = _json(k.run_dir / "calibrate.json", {}) or {}
    sweep = (calib.get("concentration_sweep") or {}).get("rows") or []
    return {
        "evidence": {"calibration_concentration_sweep": [{"carry_items": r.get("carry_items"), "win_prob": r.get("win_prob"), "clear_time_ratio": r.get("clear_time_ratio")} for r in sweep],
                     "interpretation": "同一套 12 件装备预算下，主C 0/1/2/3 件输出成装的胜率分别为 0%→1%→84%→96%：装备必须 100% 向绝对主C 集中，散装平摊是最常见的失败原因。"},
        "global_rules": [
            "绝对主C 优先吃满 3 件输出成装；任何防御/辅助成装、星徽都不得占用主C 的输出格。",
            "星徽 = 羁绊补丁：给辅助/工具人开新羁绊或补 breakpoint，最忌讳星徽塞主C。",
            "防御/治疗成装优先给前排生存位，其次给最容易被切的近战辅助。",
            "散件（简易装备）优先按合成树合成主C 的成装；主C 未满 3 格时不要给辅助抢基础件。",
            "换核时用扳手拆下旧主C 的输出成装，集中转移到新主C，而不是重新合成。",
            "「随便骰子」等 0 装备槽角色不吃装备，别把成装浪费在它们身上。",
        ],
        "carry_priorities": {nm: {"items": score_items(nm, is_carry=True), "row": (role_rows["roles"].get(nm) or {}).get("row"),
                                  "bonds": (role_rows["roles"].get(nm) or {}).get("bonds")} for nm in carries},
        "support_priorities": {nm: {"items": score_items(nm, is_carry=False)} for nm in supports
                               if nm not in carries},
        "sustain_priorities": {nm: {"items": score_items(nm, is_carry=False)} for nm in sustains if nm not in carries},
        "craft_tree": {str(base): sorted({r for r, pair in recipes.items() if base in (pair or [])}) for base in (k.equipment.get("tree_by_base_item") or {})},
        "emblem_pool": sorted([str(n) for n in (k.equipment.get("emblems") or {})])[:24],
        "recommended_wearers": {nm: (ce.get(nm) or {}).get("optimal_advanced_equipments") for nm in carries if ce.get(nm)},
    }


# --------------------------------------------------------------------------- section 4
_TIER_SCORE = {"T0": 10.0, "T1": 8.0, "T2": 5.0, "T3": 2.0, "T4": 0.0, "": 3.0}


def _modal_rows(k: Knowledge, kind: str) -> List[Dict[str, Any]]:
    return [dict(r) for r in (k.modals.get(kind) or []) if isinstance(r, dict)]


def section_strategy_and_halo_choices(k: Knowledge, role_rows: Dict[str, Any]) -> Dict[str, Any]:
    curated_env = Counter()
    curated_strat = Counter()
    curated_halo = Counter()
    for row in k.curated:
        for e in row.get("recommended_environments") or ():
            curated_env[str(e)] += 1
        for s in list(row.get("preferred_strategies") or ()) + list(row.get("secondary_strategies") or ()):
            curated_strat[str(s)] += 1
        for _nm, payload in (row.get("protagonist_halos") or {}).items():
            for h in (payload or {}).get("preferred") or ():
                curated_halo[str(h)] += 1

    def rank(kind: str, bias: Dict[str, float], curated: Counter, limit: int = 10) -> List[Dict[str, Any]]:
        rows = _modal_rows(k, kind)
        cur_max = max(curated.values() or [1])
        out = []
        for r in rows:
            nm = str(r.get("name") or "")
            sim_b = float(bias.get(nm, 0.0))
            score = _TIER_SCORE.get(str(r.get("tier") or ""), 3.0) + float(r.get("weight") or 0.0) / 12.0 + 2.6 * sim_b + 4.0 * (curated.get(nm, 0) / cur_max)
            risk = ""
            if any(b in nm for b in _TRAP_BONDS):
                risk = "trap_bond_reference"
                score -= 2.5
            out.append({"name": nm, "tier": r.get("tier"), "weight": r.get("weight"), "sim_bias": _r(sim_b, 2), "score": _r(score, 2),
                        "official_mentions": int(curated.get(nm, 0)), "rarity": r.get("rarity"), "risk": risk,
                        "desc": str(r.get("description") or "")[:120],
                        "suitable_roles": r.get("suitable_roles"), "suitable_bonds": r.get("suitable_bonds"),
                        "prefer_low_weight_role": r.get("prefer_low_weight_role"), "avoid_main_carry": r.get("avoid_main_carry"),
                        "max_hp_to_pick": r.get("max_hp_to_pick")})
        out.sort(key=lambda x: (-x["score"], x["name"]))
        return out[:limit]

    env_top = rank("env", k.model["env_bias"], curated_env)
    strat_top = rank("strategy", k.model["strategy_bias"], curated_strat, limit=14)
    halo_top = rank("halo", k.model["halo_bias"], curated_halo, limit=12)
    by_bond: Dict[str, Any] = {}
    bonds_with_signal = set()
    for key in ("bond_strategy_bias", "bond_halo_bias", "env_bond_bias"):
        for kk in k.model[key]:
            if "|" in kk:
                bonds_with_signal.add(kk.split("|", 1)[0] if key != "env_bond_bias" else kk.split("|", 1)[1])
    for bond in sorted(bonds_with_signal or {a.get("main_bond") for a in k.arch if a.get("main_bond")}):
        def _top(key: str, idx: int, n: int = 3) -> List[Dict[str, Any]]:
            pairs = [(kk.split("|")[0] if idx == 0 else kk.split("|")[1], v) for kk, v in k.model[key].items() if kk.split("|")[idx] == bond and "|" in kk]
            pairs.sort(key=lambda kv: -kv[1])
            return [{"name": a, "sim_bias": _r(b, 2)} for a, b in pairs[:n]]
        by_bond[bond] = {"strategies": _top("bond_strategy_bias", 0), "halos": _top("bond_halo_bias", 0), "environments": _top("env_bond_bias", 1)}
    dna = k.dna
    return {
        "selection_principle": "先看主羁绊与主C 的匹配（羁绊型策略/光环只在主羁绊命中时加分），再看仿真收益（sim_bias），最后才用稀有度/官方热度兜底。",
        "global": {"environments": env_top, "strategies": strat_top, "protagonist_halos": halo_top},
        "by_main_bond": by_bond,
        "modal_policy": {
            "dna_thresholds": {kk: dna.get(kk) for kk in ("modal_refresh_threshold", "strategy_refresh_threshold", "halo_refresh_threshold",
                                                           "env_bond_steer_weight", "env_card_prior_weight", "strategy_lineup_synergy_weight",
                                                           "halo_lineup_synergy_weight", "affix_avoid_weight", "affix_sustain_boost", "affix_equip_urgency")},
            "dna_changes_vs_default": k.report.get("dna_changes_vs_default") or {},
            "rules": [
                "环境卡：优先能给主羁绊角色/初始简易装备的概念股；无匹配时宁可保留刷新费。",
                "策略卡：命中主羁绊 > 通用经济/生存 > 无关羁绊（无关联羁绊型策略要降权）。",
                "主角光环：单核局优先装主C（增伤/上限类）；保活/献祭类（替罪羊/意志传承/薪火相传）必须装在最低权重挂件身上。",
                "低血（<=45）或生存压词缀时，保活光环显著加分；「与死神赛跑」等 max_hp_to_pick 光环血量不满足时直接跳过。",
                "词缀含装备紧迫（AFFIX_EQUIP_URGENCY_SET）时保留散件、优先合成主C 成装。",
            ],
        },
        "halo_targeting_rules": [
            "prefer_low_weight_role / avoid_main_carry 光环 -> 最低星级、最少装备的非主C 挂件。",
            "增伤/暴击/终结技类光环 -> 绝对主C（且优先已被锁定并吃满装备的主C）。",
            "光环不叠加在重复目标上：已带光环的角色不进候选池。",
        ],
        "evidence": {"env_candidates": len(_modal_rows(k, "env")), "strategy_candidates": len(_modal_rows(k, "strategy")), "halo_candidates": len(_modal_rows(k, "halo")),
                     "sim_env_signal": len(k.model["env_bias"]), "sim_strategy_signal": len(k.model["strategy_bias"]), "sim_halo_signal": len(k.model["halo_bias"]),
                     "bond_strategy_pairs": len(k.model["bond_strategy_bias"]), "bond_halo_pairs": len(k.model["bond_halo_bias"]), "env_bond_pairs": len(k.model["env_bond_bias"])},
    }


# --------------------------------------------------------------------------- section 5
def section_early_to_late_transitions(k: Knowledge, role_rows: Dict[str, Any]) -> Dict[str, Any]:
    rows_by_carry: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in k.curated:
        fc = k.curated_final_carry(row)
        if fc:
            rows_by_carry[fc].append(row)

    def _names(row: Dict[str, Any], stage: str) -> List[str]:
        return k.curated_roles(row, stage)

    def _cost(nm: str) -> int:
        sp = k.chars.get(nm)
        return int(sp.cost) if sp is not None else 99

    templates = []
    carry_pool = [r["name"] for r in (role_rows.get("absolute_carry_shortlist") or [])][:7]
    for c, extra in (("遐蝶", None), ("万敌", None), ("大黑塔", None), ("那刻夏", None), ("丹恒·饮月", None), ("镜流", None)):
        if c in k.chars and c not in carry_pool:
            carry_pool.append(c)
    for carry in carry_pool:
        rows = rows_by_carry.get(carry) or []
        if not rows:
            continue
        early, mid, final = Counter(), Counter(), Counter()
        pivot_levels, tempos, envs, strats = Counter(), Counter(), Counter(), Counter()
        basic_items, carry_items, transition_bonds = Counter(), Counter(), Counter()
        for row in rows:
            for nm in _names(row, "early_stage"):
                early[nm] += 1
            for nm in _names(row, "mid_stage"):
                mid[nm] += 1
            for nm in _names(row, "final_stage"):
                final[nm] += 1
            oc = row.get("opening_conditions") or {}
            if oc.get("roll_level"):
                pivot_levels[int(oc["roll_level"])] += 1
            if oc.get("tempo_mode"):
                tempos[str(oc["tempo_mode"])] += 1
            for e in row.get("recommended_environments") or ():
                envs[str(e)] += 1
            for s in row.get("preferred_strategies") or ():
                strats[str(s)] += 1
            for it in row.get("basic_equip_priority") or ():
                basic_items[str(it)] += 1
            payload = (row.get("role_equipments") or {}).get(carry) or {}
            for it in payload.get("preferred") or ():
                carry_items[str(it)] += 1
            for b in (oc.get("opening_transition_bonds") or {}):
                transition_bonds[str(b)] += 1
        early_top = [nm for nm, _ in early.most_common(8)]
        mid_top = [nm for nm, _ in mid.most_common(8)]
        final_top = [nm for nm, _ in final.most_common(10)]
        early_cheap = [nm for nm in early_top if _cost(nm) <= 2][:5]
        retained = [nm for nm in early_cheap if nm in final_top]
        dropped = [nm for nm in early_cheap if nm not in final_top][:4]
        added = [nm for nm in final_top if nm not in early_top][:6]
        bond_c = next((a.get("main_bond") for a in k.arch if a.get("primary_carry") == carry), None)
        target_triad = next((t for t in k.triads if t.get("carry") == carry), None)
        pivot = pivot_levels.most_common(1)[0][0] if pivot_levels else None
        templates.append({
            "final_carry": carry,
            "carry_weight": (role_rows["roles"].get(carry) or {}).get("weight"),
            "target_main_bond": bond_c,
            "target_triad": [target_triad.get("carry"), target_triad.get("support"), target_triad.get("sustain")] if target_triad else None,
            "early_board": early_cheap or early_top[:5],
            "mid_board": mid_top[:6],
            "final_board": final_top[:8],
            "retained_units": retained,
            "dropped_units": dropped,
            "added_units": added,
            "pivot_level": pivot,
            "tempo_modes": [{"mode": m, "count": n} for m, n in tempos.most_common(3)],
            "transition_bonds": [{"bond": b, "count": n} for b, n in transition_bonds.most_common(4)],
            "preferred_environments": [e for e, _ in envs.most_common(4)],
            "preferred_strategies": [s for s, _ in strats.most_common(4)],
            "item_migration": {"early_basic": [i for i, _ in basic_items.most_common(4)], "final_carry_advanced": [i for i, _ in carry_items.most_common(4)]},
            "sample_size": len(rows),
            "pivot_logic": [
                f"前期用 {('、'.join(early_cheap[:3]) or '低费打工卡')} 稳血/吃利息，保留与 {bond_c or '目标羁绊'} 共羁绊的单位",
                f"Lv{pivot or '-'} 起停刷新只搜 {carry} 与绑定辅助（{'/'.join((target_triad or {}).get('support') and [target_triad.get('support')] or []) or '同羁绊专辅'}）",
                ("换核时优先保留 " + "、".join(retained)) if retained else "前期打工卡全部在换核时变现，回收经济",
                f"输出成装从旧C 拆下（扳手）直接给 {carry}，不要重新合成；辅助/星徽接管防御件",
            ],
        })

    arch_bond = defaultdict(lambda: {"n": 0, "wins": 0.0})
    for a in k.arch:
        b = str(a.get("main_bond") or "")
        n = int(a.get("n") or 0)
        arch_bond[b]["n"] += n
        arch_bond[b]["wins"] += float(a.get("clear_rate") or 0.0) * n
    return {
        "principle": [
            "过渡阵容的唯一 KPI 是「别掉血 + 攒经济 + 保住共享羁绊的挂件」，不是追星。",
            "换核触发点：目标 3 费以上合格后期主C 出现（无论是否已有过渡C），立刻换核；旧C 直接卖/下场，装备用扳手迁移。",
            "共羁绊过渡：打工卡与目标主C 同战斗羁绊（或同为通辅/生存）时才值得留在场上，否则一律变现。",
            "平滑路径 = 通用辅助（花火/昔涟/千冶·刃/缇宝）+ 优质生存（风堇）先立骨架，再补主C 与同羁绊专辅。",
            "过渡期只给主C 方向合装，辅助吃散件/防御件；不要把输出成装摊给打工卡。",
        ],
        "templates": templates,
        "sim_bond_performance": [{"main_bond": b, "n": v["n"], "clear_rate": _r(v["wins"] / v["n"], 4) if v["n"] else None} for b, v in sorted(arch_bond.items(), key=lambda kv: -kv[1]["n"])],
        "generic_pivot_rules": [
            "位面 2 起，备战席滞留的无关纯主C 立刻卖掉吃利息（仿真中该类冗余会显著拖低通关率）。",
            "升到 Lv6~7 后若目标主C 仍未到手，允许一次大刷新（保留 >=30/50 利息底线）。",
            "换核后旧主C 的光环（若为增伤类）随主C 一起转移；献祭类光环留给挂件。",
            "双生存（1 盾 + 1 奶）只在主C 三件套成型后考虑，且优先同羁绊。",
        ],
    }


# --------------------------------------------------------------------------- section 6
_TRAP_BONDS = ("幻月游戏", "奇兽花园")


def _trap_flags(k: Knowledge, row: Dict[str, Any]) -> List[Dict[str, str]]:
    flags: List[Dict[str, str]] = []
    bond = str(row.get("main_bond") or "")
    final = k.curated_roles(row, "final_stage")
    carries = [str(c) for c in (row.get("main_carries") or [])]
    fc = k.curated_final_carry(row)
    if bond in _TRAP_BONDS:
        flags.append({"id": "trap_bond_core", "detail": f"主核羁绊 {bond} 非战斗共享/高熵羁绊，仿真中不作为可成长主线"})
    if k.bond_type(bond).find("陷阱") >= 0:
        flags.append({"id": "trap_bond_core", "detail": f"{bond} 在 bond_types 中标注为陷阱羁绊"})
    sup_labeled = [c for c in carries if k.rc(c) in ("support", "sustain")]
    if sup_labeled:
        flags.append({"id": "mislabeled_carry", "detail": f"把 {'/'.join(sup_labeled)} 当主C：实际是辅助/生存，直接导致没有绝对主C"})
    if fc and k.rc(fc) not in ("carry", "flex"):
        flags.append({"id": "no_absolute_carry", "detail": f"终盘主C 位是 {fc}（{k.rc(fc)}），队伍无绝对主C"})
    if fc and k.rc(fc) in ("carry", "flex") and not k.viable_late(fc):
        sp = k.chars.get(fc)
        if sp is not None and int(sp.cost) <= 2:
            flags.append({"id": "low_cost_carry", "detail": f"{fc} 为 {sp.cost} 费过渡主C，后期上限不足（非 VIABLE_LOW_COST_LATE_CARRIES）"})
    if final and not any(k.rc(nm) in ("sustain", "flex") for nm in final):
        flags.append({"id": "no_sustain", "detail": "终盘无生存位，高难/词缀局直接被秒"})
    oc = row.get("opening_conditions") or {}
    if oc.get("requires_emblem"):
        flags.append({"id": "emblem_dependency", "detail": "需要特定星徽才成型（赌星徽）"})
    tempo = str(row.get("tempo_tag") or "") + " " + str(oc.get("tempo_mode") or "")
    if "速升9" in tempo and (not fc or k.rc(fc) not in ("carry", "flex")):
        flags.append({"id": "greedy_level9", "detail": "速升9 级但没有可用的后期主C：经济全部压在等级上"})
    bd = k.bonds.get(bond) or {}
    bps = [int(x) for x in (bd.get("breakpoints") or []) if isinstance(x, (int, float))]
    if bps and bd.get("type") == "多人通用羁绊" and max(bps) > len(bd.get("characters") or []):
        flags.append({"id": "bond_gap", "detail": f"{bond} 最高 breakpoint {max(bps)} 超过可用角色数 {len(bd.get('characters') or [])}，终局断档"})
    bond_counts = Counter()
    for nm in final:
        sp = k.chars.get(nm)
        if sp is None:
            continue
        for b in sp.bonds:
            if b not in ("奇兽花园",):
                bond_counts[b] += 1
    if final and (not bond_counts or max(bond_counts.values()) < 3):
        flags.append({"id": "scattered_board", "detail": "终盘散装：没有任何羁绊达到 3 层"})
    pure = [nm for nm in final if k.pure_carry(nm)]
    if len(pure) >= 2 and k.viable_late(pure[0]) and k.viable_late(pure[1]):
        mech0 = CM._MECHANISM_BONDS & set(k.chars[pure[0]].bonds)
        mech1 = CM._MECHANISM_BONDS & set(k.chars[pure[1]].bonds)
        if not (mech0 & mech1):
            flags.append({"id": "dual_carry_conflict", "detail": f"终盘 {'/'.join(pure[:2])} 两个纯主C 机制不共用，资源被摊薄"})
    carry_items = set(((row.get("role_equipments") or {}).get(fc) or {}).get("preferred") or ())
    if fc and carry_items and all(CM.is_defensive_or_support_item(it, fc) for it in carry_items):
        flags.append({"id": "carry_defensive_items", "detail": f"主C {fc} 三件全是防御/辅助装，输出格浪费"})
    return flags


def section_official_guide_traps(k: Knowledge, role_rows: Dict[str, Any]) -> Dict[str, Any]:
    sim_arch = {(str(a.get("primary_carry")), str(a.get("main_bond"))): a for a in k.arch}
    sim_bond_perf = defaultdict(lambda: {"n": 0, "wins": 0.0})
    for a in k.arch:
        b = str(a.get("main_bond") or "")
        n = int(a.get("n") or 0)
        sim_bond_perf[b]["n"] += n
        sim_bond_perf[b]["wins"] += float(a.get("clear_rate") or 0.0) * n
    catalog: Dict[str, Dict[str, Any]] = {}
    verified: List[Dict[str, Any]] = []
    flag_row_counts = Counter()
    rows_with_avoid = 0
    info_ids = {"bond_gap"}
    for row in k.curated:
        flags = _trap_flags(k, row)
        fc = k.curated_final_carry(row)
        bond = str(row.get("main_bond") or "")
        hit = sim_arch.get((fc, bond))
        sim_ok = bool(hit) and int(hit.get("n") or 0) >= 4 and float(hit.get("clear_rate") or 0.0) >= 0.35
        if hit:
            verified.append({"title": row.get("title"), "carry": fc, "main_bond": bond, "tier_hint": row.get("tier_hint"),
                             "sim_n": hit.get("n"), "sim_clear_rate": hit.get("clear_rate"), "sim_verified_strong": sim_ok})
        if sim_ok:
            continue
        if any(f["id"] not in info_ids for f in flags):
            rows_with_avoid += 1
        for f in flags:
            fid = f["id"]
            flag_row_counts[fid] += 1
            entry = catalog.setdefault(fid, {"id": fid, "detail": f["detail"], "count": 0, "examples": [], "official_use_count": 0.0, "bonds": Counter(), "carries": Counter()})
            entry["count"] += 1
            entry["official_use_count"] += float(row.get("use_count") or 0.0)
            entry["bonds"][bond] += 1
            entry["carries"][str(fc or "?")] += 1
            if len(entry["examples"]) < 4:
                entry["examples"].append({"title": str(row.get("title") or "")[:70], "carry": fc, "main_bond": bond,
                                          "tier_hint": row.get("tier_hint"), "use_count": row.get("use_count"),
                                          "tempo": row.get("tempo_tag")})
    _WHY = {
        "trap_bond_core": "幻月游戏/奇兽花园 属非战斗共享或高熵羁绊，除特定星徽路线外不提供稳定战斗增益；以它们当主线等于把资源投在没有上限的池子里。",
        "mislabeled_carry": "官方把通辅/生存写成 main_carries，会让单核队误以为有两个C；实际必须另立唯一绝对主C，否则装备与经验双摊薄。",
        "no_absolute_carry": "单核机制要求资源集中，无绝对主C 的阵容在中后期必然输出断层。",
        "low_cost_carry": "1~2 费主C 的成长系数与三星收益远低于 3 费以上合格后期主C，终盘清怪速度不达标。",
        "no_sustain": "高难与词缀（生存压力/爆发）下无治疗/护盾，一次失误即掉大血，前期经济节奏被打断。",
        "emblem_dependency": "依赖特定星徽的构筑在没吃到星徽时整体强度腰斩，属于赌狗分支。",
        "greedy_level9": "速升9 而不预设可用的后期主C，会把经济锁在等级上，血量与经济双崩。",
        "bond_gap": "breakpoint 超过可得角色数，意味着官方示例的终盘羁绊在实机无解，属于数据错误型陷阱。",
        "scattered_board": "终盘散装（无 3 层羁绊）在仿真中通关率显著低于成型羁绊，正是「散装低上限阵容」。",
        "dual_carry_conflict": "两个机制不共用的纯主C 同时在场=双核摊薄，违背单绝对主C 原则。",
        "carry_defensive_items": "把防御/辅助装给主C 等于放弃 3 件套输出峰值（仿真胜率 0/1/2/3 件成装 = 0%/1%/84%/96%）。",
    }
    traps = []
    info_notes = []
    n_total = max(1, len(k.curated))
    for fid, e in sorted(catalog.items(), key=lambda kv: -kv[1]["count"]):
        top_bonds = [b for b, _ in e["bonds"].most_common(4)]
        evidence = {"curated_lineups_flagged": e["count"], "share_of_curated": _r(e["count"] / n_total, 3),
                    "official_use_count_sum": int(e["official_use_count"]),
                    "top_bonds": [{"bond": b, "count": c} for b, c in e["bonds"].most_common(4)],
                    "top_carries": [{"carry": c, "count": n} for c, n in e["carries"].most_common(4)]}
        sim_ev = {b: ({"n": sim_bond_perf[b]["n"], "clear_rate": _r(sim_bond_perf[b]["wins"] / sim_bond_perf[b]["n"], 4)}
                      if sim_bond_perf.get(b) and sim_bond_perf[b]["n"] else None) for b in top_bonds}
        record = {"id": fid, "severity": "info" if fid in info_ids else "avoid", "category": fid, "evidence": evidence,
                  "sim_bond_evidence": sim_ev, "examples": e["examples"], "avoid_reason": _WHY.get(fid, e["detail"])}
        if fid in info_ids:
            info_notes.append(record)
        else:
            record["verdict"] = "avoid"
            traps.append(record)
    traps.sort(key=lambda r: (-r["evidence"]["curated_lineups_flagged"], r["id"]))
    bond_usage = Counter()
    for row in k.curated:
        bond_usage[str(row.get("main_bond") or "")] += 1
    divergence = []
    for bond, cnt in bond_usage.most_common(12):
        perf = sim_bond_perf.get(bond)
        divergence.append({"main_bond": bond, "official_lineups": cnt,
                           "sim_n": (perf or {}).get("n"), "sim_clear_rate": _r(perf["wins"] / perf["n"], 4) if perf and perf["n"] else None,
                           "verdict": ("sim_unverified" if not perf or not perf["n"] else ("keep" if perf["wins"] / perf["n"] >= 0.30 else "suspect"))})
    return {
        "method": "对 260 套官方攻略逐条做结构化校验（主C 是否真主C/是否合格后期主C、是否有生存位、主羁绊是否陷阱/不可达 breakpoint、是否赌星徽、终盘是否散装或双核冲突、装备是否错配），再用本次自博弈的 (主C,主羁绊) 实证通关率交叉验证：仿真已复现且 n>=4、通关率>=35% 的配方进 keep_list，未复现或未达标且命中风险项的判为陷阱。",
        "summary": {"curated_total": len(k.curated), "flagged_categories": len(traps), "flagged_lineups": rows_with_avoid,
                    "info_notes": len(info_notes), "sim_verified_keep": len(verified),
                    "sim_verified_strong": sum(1 for v in verified if v["sim_verified_strong"]),
                    "category_counts": {k2: v for k2, v in sorted(flag_row_counts.items(), key=lambda kv: -kv[1])}},
        "traps": traps,
        "info_notes": info_notes,
        "keep_list_sample": [v for v in verified if v["sim_verified_strong"]][:12],
        "official_vs_sim_bond_divergence": divergence,
        "usage_rules": [
            "官方攻略只当「配队方向 + 装备/光环灵感」用，绝不照抄终盘名单与 economy 节奏。",
            "任何以幻月游戏/奇兽花园为主核、或需要特定星徽才成型的配方一律跳过。",
            "官方推荐的装备/光环优先取其高频项，但必须与 character_equipment.json 的最优装和仿真集中度结论交叉核对。",
            "官方把辅助写进 main_carries 的，按「主C = 单核输出位」重新指定，辅助只保留 1~2 个。",
        ],
        "trap_bond_blacklist": list(_TRAP_BONDS) + [b for b, v in k.bonds.items() if k.bond_type(b).find("陷阱") >= 0],
    }


# --------------------------------------------------------------------------- main
def build(run_dir: Path) -> Dict[str, Any]:
    k = Knowledge(run_dir)
    sim_stats = sim_role_stats(k)
    off = official_role_freq(k)
    provenance = build_provenance(k)
    role_section = section_role_prior_weights(k, sim_stats, off)
    combos = section_essential_combos(k, sim_stats)
    equip = section_role_equipment_priorities(k, role_section)
    strat = section_strategy_and_halo_choices(k, role_section)
    transitions = section_early_to_late_transitions(k, role_section)
    traps = section_official_guide_traps(k, role_section)
    return {
        "schema_version": "llm_distilled_knowledge.v1",
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "generator": "scripts/distill_stage2_knowledge.py",
        "provenance": provenance,
        "design_principles": [
            "单绝对主C：经验/刷新/装备/光环全部围绕一名后期合格主C；副C 只做过渡或同机制共生，不作第二套资源。",
            "1 生存 + 2~4 辅助的骨架优先于强行凑羁绊：风堇(优质生存) + 花火/昔涟/千冶·刃/缇宝(优质辅助) 是可插进任何体系的通用拼图。",
            "装备集中度是胜率第一杠杆：主C 3 件输出成装 = 96% 胜率，2 件 84%，1 件 1%（本次 calibrate 实测）。",
            "羁绊只为主体服务：优先主羁绊 breakpoint，其次同羁绊专辅，最后才是通用经济/生存补强。",
            "官方 260 套攻略是灵感库不是答案库：凡是赌星徽、幻月游戏/奇兽花园主核、把辅助当主C、终盘散装或无生存的配方都要剔除。",
            "换核（过渡C -> 绝对主C）要平滑：共羁绊打工卡留场、旧C 立即变现、装备用扳手迁移而不是重合成。",
        ],
        "role_prior_weights": role_section,
        "essential_combos": combos,
        "role_equipment_priorities": equip,
        "strategy_and_halo_choices": strat,
        "early_to_late_transitions": transitions,
        "official_guide_traps": traps,
        "simulation_verified_archetypes": {
            "total_episodes": k.disc.get("total_episodes"),
            "overall_clear_rate": k.disc.get("overall_clear_rate"),
            "top_carry_archetypes": k.arch[:12],
            "top_triad_combos": k.triads[:12],
            "top_full_lineups": k.lineups[:8],
            "combo_bias": dict(sorted(k.combo_bias.items(), key=lambda kv: -kv[1])[:24]),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(ROOT / "cw_sim" / "outputs" / "llm_stage2_run"))
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()
    doc = build(Path(args.run_dir))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "out": str(out.relative_to(ROOT)).replace("\\", "/"),
        "bytes": out.stat().st_size,
        "roles": len(doc["role_prior_weights"]["roles"]),
        "carry_shortlist": len(doc["role_prior_weights"]["absolute_carry_shortlist"]),
        "combos": len(doc["essential_combos"]["by_carry"]),
        "trap_categories": len(doc["official_guide_traps"]["traps"]),
        "traps_summary": doc["official_guide_traps"]["summary"],
        "transition_templates": len(doc["early_to_late_transitions"]["templates"]),
        "equip_carries": len(doc["role_equipment_priorities"]["carry_priorities"]),
        "top_strategies": [s["name"] for s in doc["strategy_and_halo_choices"]["global"]["strategies"][:5]],
        "top_envs": [s["name"] for s in doc["strategy_and_halo_choices"]["global"]["environments"][:5]],
        "top_halos": [s["name"] for s in doc["strategy_and_halo_choices"]["global"]["protagonist_halos"][:5]],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

