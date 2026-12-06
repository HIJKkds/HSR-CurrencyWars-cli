# -*- coding: utf-8 -*-
"""QA gate for the LLM-distilled artifacts.

Checks (and repairs where it is unambiguous):
  * autochess/data/ml/models/llm_distilled_knowledge.json
      - the 6 required sections exist and are non-empty
      - no empty strings in transition lineups / guide samples (tier_hint -> 未评级)
      - premium supports (花火/昔涟/千冶·刃/缇宝) and premium sustain (风堇) present in role weights
      - trap summary arithmetic: curated_total == kept + excluded, categories non-empty
  * autochess/data/ml/llm_distilled_lineups.jsonl
      - round-trips through core.ml.schema.load_lineup_records_jsonl
      - every record has post_id / roles / final_stage
      - sim records have exactly one absolute carry and a sustain on the final board
      - no empty unit names, no 幻月游戏 / 奇兽花园 main bond

Usage:
  python scripts/qa_llm_distilled_artifacts.py [--fix]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
AUTOCHESS = ROOT / "autochess"
if str(AUTOCHESS) not in sys.path:
    sys.path.insert(0, str(AUTOCHESS))

from core.ml.schema import load_lineup_records_jsonl  # noqa: E402

KNOWLEDGE = AUTOCHESS / "data" / "ml" / "models" / "llm_distilled_knowledge.json"
LINEUPS = AUTOCHESS / "data" / "ml" / "llm_distilled_lineups.jsonl"

REQUIRED_SECTIONS = (
    "role_prior_weights",
    "essential_combos",
    "role_equipment_priorities",
    "strategy_and_halo_choices",
    "early_to_late_transitions",
    "official_guide_traps",
)
PREMIUM_SUPPORTS = ("花火", "昔涟", "千冶·刃", "缇宝")
PREMIUM_SUSTAIN = "风堇"
TRAP_BONDS = ("幻月游戏", "奇兽花园")
SUSTAIN_ROLES = ("风堇", "灵砂", "白露", "砂金", "符玄", "藿藿", "真珠", "罗刹", "娜塔莎")


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def repair_knowledge(k: Dict[str, Any]) -> List[str]:
    fixes: List[str] = []
    # 1) transition templates: replace empty mid slots with a real bridge role
    tpls = (k.get("early_to_late_transitions") or {}).get("templates") or []
    for tpl in tpls:
        mid = list(tpl.get("mid_lineup") or [])
        if any(not str(x or "").strip() for x in mid):
            carry = str(tpl.get("primary_carry") or "")
            late = [x for x in (tpl.get("late_lineup") or []) if str(x or "").strip() and x != carry]
            filler = next((x for x in late if x in PREMIUM_SUPPORTS), None) or (late[0] if late else PREMIUM_SUSTAIN)
            tpl["mid_lineup"] = [x if str(x or "").strip() else filler for x in mid]
            fixes.append("mid_lineup repaired for %s -> %s" % (carry or "?", tpl["mid_lineup"]))
    # 2) empty tier hints in samples
    traps = (k.get("official_guide_traps") or {})
    changed = 0
    for trap in traps.get("traps") or []:
        for ex in trap.get("examples") or []:
            if not str(ex.get("tier_hint") or "").strip():
                ex["tier_hint"] = "未评级"
                changed += 1
    for ex in traps.get("kept_lineups_sample") or []:
        if not str(ex.get("tier_hint") or "").strip():
            ex["tier_hint"] = "未评级"
            changed += 1
    if changed:
        fixes.append("tier_hint normalised on %d samples" % changed)
    return fixes


def enrich(k: Dict[str, Any], run_dir: Path) -> List[str]:
    """Attach the explicit premium skeleton (主C + 花火/昔涟/千冶·刃/缇宝 + 风堇) and run lineage."""
    notes: List[str] = []
    chars_path = ROOT / "cw_sim" / "data" / "characters.json"
    bonds: Dict[str, List[str]] = {}
    try:
        raw = json.loads(chars_path.read_text(encoding="utf-8"))
        bonds = {c["name"]: list(c.get("bonds") or []) for c in raw.get("characters") or [] if c.get("name")}
    except (OSError, ValueError):
        pass
    roles = ((k.get("role_prior_weights") or {}).get("roles") or {})

    for entry in (k.get("essential_combos") or {}).get("by_carry") or []:
        carry = str(entry.get("carry") or "")
        if not carry:
            continue
        pool = [p for p in PREMIUM_SUPPORTS if p != carry]
        if not pool:
            continue
        carry_bonds = set(bonds.get(carry) or [])
        support = max(
            pool,
            key=lambda p: (len(carry_bonds & set(bonds.get(p) or [])) * 12.0) + float((roles.get(p) or {}).get("weight") or 0.0),
        )
        sustain = PREMIUM_SUSTAIN if carry != PREMIUM_SUSTAIN else "灵砂"
        entry["premium_skeleton"] = {
            "carry": carry,
            "premium_support": support,
            "premium_sustain": sustain,
            "triad": [carry, support, sustain],
            "rule": "只要主C 已确定，第二件优先 premium support（花火/昔涟/千冶·刃/缇宝 中最适配的一个），第三件固定 风堇；其余人口再补同羁绊专辅。",
        }
        notes.append("premium skeleton for %s -> %s" % (carry, entry["premium_skeleton"]["triad"]))

    # lineage
    prov = k.get("provenance") or {}
    disc_path = run_dir / "discovered_lineups.json"
    try:
        disc = json.loads(disc_path.read_text(encoding="utf-8"))
        prov.setdefault("total_episodes", disc.get("total_episodes"))
        prov.setdefault("overall_clear_rate", disc.get("overall_clear_rate"))
        k["provenance"] = prov
        notes.append("lineage episodes=%s clear=%s" % (disc.get("total_episodes"), disc.get("overall_clear_rate")))
    except (OSError, ValueError):
        pass
    return notes


def check_knowledge(k: Dict[str, Any]) -> List[str]:
    problems: List[str] = []
    for sec in REQUIRED_SECTIONS:
        if sec not in k:
            problems.append("missing section %s" % sec)
        elif not k[sec]:
            problems.append("empty section %s" % sec)
    rw = k.get("role_prior_weights") or {}
    roles = rw.get("roles") or {}
    for name in PREMIUM_SUPPORTS + (PREMIUM_SUSTAIN,):
        if name not in roles:
            problems.append("role weights missing premium role %s" % name)
    summ = (k.get("official_guide_traps") or {}).get("summary") or {}
    total = int(summ.get("curated_total") or 0)
    kept = int(summ.get("kept_total") or summ.get("kept") or 0)
    excluded = int(summ.get("excluded_total") or summ.get("removed") or 0)
    if total and kept + excluded != total:
        problems.append("trap summary arithmetic mismatch: %d != %d + %d" % (total, kept, excluded))
    if total and not (summ.get("hard_trap_category_counts") or summ.get("category_counts")):
        problems.append("trap category counts missing")
    if not (k.get("early_to_late_transitions") or {}).get("templates"):
        problems.append("no transition templates")
    return problems


def check_lineups() -> Dict[str, Any]:
    records = load_lineup_records_jsonl(LINEUPS)
    problems: List[str] = []
    sim = [r for r in records if r.source and "sim" in str(r.source)]
    for rec in records:
        if not rec.post_id:
            problems.append("record without post_id")
        if not rec.roles or rec.final_stage is None:
            problems.append("%s missing roles/final_stage" % (rec.post_id or "?"))
            continue
        units = rec.final_stage.front_roles + rec.final_stage.back_roles
        if any(not u.name for u in units):
            problems.append("%s has empty unit name" % rec.post_id)
        if rec.main_bond in TRAP_BONDS:
            problems.append("%s uses trap main bond %s" % (rec.post_id, rec.main_bond))
    for rec in sim:
        carries = [u for u in rec.final_stage.front_roles + rec.final_stage.back_roles if u.is_carry]
        if len(rec.main_carries) != 1 or len(carries) != 1:
            problems.append("%s is not single-carry" % rec.post_id)
        if not any(u.name in SUSTAIN_ROLES for u in rec.final_stage.front_roles + rec.final_stage.back_roles):
            problems.append("%s has no sustain" % rec.post_id)
        if rec.early_stage is None or rec.mid_stage is None:
            problems.append("%s missing early/mid transition stages" % rec.post_id)
    return {
        "records": len(records),
        "official": len(records) - len(sim),
        "sim": len(sim),
        "problems": problems,
    }


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--enrich", action="store_true")
    ap.add_argument("--run-dir", default=str(ROOT / "cw_sim" / "outputs" / "llm_stage2_run"))
    args = ap.parse_args(argv)

    knowledge = _load(KNOWLEDGE)
    fixes = repair_knowledge(knowledge) if args.fix else []
    if args.enrich:
        fixes += enrich(knowledge, Path(args.run_dir))
    problems = check_knowledge(knowledge)
    lineup = check_lineups()

    if fixes and (args.fix or args.enrich):
        KNOWLEDGE.write_text(json.dumps(knowledge, ensure_ascii=False, indent=1), encoding="utf-8")
        problems = check_knowledge(knowledge)

    report = {
        "knowledge_fixes": fixes,
        "knowledge_problems": problems,
        "sections": {sec: (len(knowledge[sec]) if sec in knowledge and hasattr(knowledge[sec], "__len__") else 0) for sec in REQUIRED_SECTIONS},
        "roles": len((knowledge.get("role_prior_weights") or {}).get("roles") or {}),
        "traps": ((knowledge.get("official_guide_traps") or {}).get("summary") or {}),
        "lineups": lineup,
        "ok": not problems and not lineup["problems"],
    }
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
