# -*- coding: utf-8 -*-
"""
autochess/sim/calibrator.py - 社区高段位通关样本（A8 SSS）战力校准与对标工具

读取 `autochess/data/community_lineup_samples/**/samples.json`，
使用仿真器的 `CombatEvaluator` 计算真实 A8 SSS 满血通关阵容的理论战力、高费比例与多羁绊覆盖率，
用于检验战力曲线（3-7 首领基准）是否合理，并为后续 `lineup_ranker` 提供高段位真值样本。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from sim.combat_evaluator import CombatEvaluator
from sim.data_loader import SimDataBundle, load_sim_data
from sim.schemas import SimActiveModifiers, SimUnit


def load_community_samples(samples_root: Optional[Path] = None) -> List[Dict[str, Any]]:
    root = samples_root or (Path(__file__).resolve().parents[1] / "data" / "community_lineup_samples")
    if not root.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for p in sorted(root.rglob("samples.json")):
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            items = payload.get("samples", []) if isinstance(payload, dict) else payload
            if isinstance(items, list):
                for entry in items:
                    if isinstance(entry, dict):
                        rec = dict(entry)
                        rec["_source_file"] = str(p)
                        out.append(rec)
        except Exception:
            continue
    return out


def evaluate_community_benchmarks(
    bundle: Optional[SimDataBundle] = None,
    samples_root: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """用仿真器战力评估器给真实 A8 SSS 样本打分，对比 3-7 首领门槛。"""
    data_bundle = bundle or load_sim_data()
    evaluator = CombatEvaluator(data_bundle)
    samples = load_community_samples(samples_root)
    results: List[Dict[str, Any]] = []

    for idx, sample in enumerate(samples):
        units: List[SimUnit] = []
        for u_i, u in enumerate(sample.get("lineup") or []):
            rname = str(u.get("role_name") or "").strip()
            spec = data_bundle.characters.get(rname)
            cost = int(u.get("cost") or (spec.cost if spec else 3))
            bonds = tuple(spec.bonds) if spec else tuple(u.get("bonds") or ())
            pref_row = spec.preferred_row if spec else "front"
            zone = "back" if pref_row == "back" else "front"
            item_cnt = int(u.get("item_count", 0) or 0)
            items = list(u.get("items") or [f"进阶装备_{k}" for k in range(item_cnt)])
            units.append(
                SimUnit(
                    uid=u_i + 1,
                    role_name=rname,
                    cost=cost,
                    star=int(u.get("star", 2) or 2),
                    bonds=bonds,
                    preferred_row=pref_row,
                    zone=zone,
                    slot_idx=u_i,
                    equipped_items=items,
                )
            )

        mods = SimActiveModifiers(
            selected_adventure=sample.get("adventure"),
            selected_env=sample.get("env") or "sample_env",
            selected_strategies=list(sample.get("strategies") or ["s1", "s2", "s3"]),
            selected_halos=[(f"halo_{k}", r) for k, r in enumerate(sample.get("halo_targets") or [])],
            active_affixes=list(sample.get("affixes") or []),
        )
        # 叠加该局词缀对 3-7 首领的加成
        affix_map = data_bundle.combat_benchmark.get("affix_modifiers", {})
        for af in mods.active_affixes:
            eff = affix_map.get(af, {}) if isinstance(affix_map, dict) else {}
            if eff.get("boss_enemy_mult"):
                mods.boss_enemy_mult *= float(eff["boss_enemy_mult"])
            if eff.get("enemy_power_mult"):
                mods.enemy_power_mult *= float(eff["enemy_power_mult"])

        team_power, active_bonds = evaluator.compute_team_power(units, mods)
        diff = str(sample.get("difficulty_tier") or "A8_20")
        boss_power = evaluator.get_enemy_power("3-7", 3, "boss", diff, mods)
        results.append(
            {
                "id": sample.get("id", f"sample_{idx}"),
                "rank_grade": sample.get("rank_grade", "SSS"),
                "final_hp": sample.get("final_hp", 100),
                "unit_count": len(units),
                "high_cost_count": sum(1 for u in units if u.cost >= 4),
                "team_power": round(team_power, 1),
                "boss_3_7_power": round(boss_power, 1),
                "power_ratio": round(team_power / max(1.0, boss_power), 3),
                "active_bonds": active_bonds,
            }
        )
    return results
