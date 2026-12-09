# -*- coding: utf-8 -*-
"""scripts/build_kb_views.py - S2 Knowledge Base SSOT Builder, Lineup Cleaner & Semantic Gate.

Maintains 4 atomic Single-Source-of-Truth (SSOT) tables under `autochess/data/ssot/`:
  1. `characters_ssot.json`    - per-character cost, bonds, row, ult-bar, zero-DPS flag, equips, tier/trap/banned
  2. `items_ssot.json`         - per-item/emblem synthesis recipe, category, pure-DPS/ult-only flags, tier, carriers
  3. `bosses_affixes_ssot.json`- deduplicated boss counter matrix + affix priors
  4. `investments_ssot.json`   - investment environments (72) & strategies (304)

Usage:
  python scripts/build_kb_views.py --build-ssot          # Build/refresh the 4 atomic SSOT tables
  python scripts/build_kb_views.py --clean-lineups       # Clean llm_distilled & official_curated JSONLs in-place
  python scripts/build_kb_views.py --check               # Run the 4 semantic redline checks across SSOT & lineups
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Set

DATA_DIR = Path(__file__).resolve().parents[1] / "autochess" / "data"

S1_REMOVED_ROLES = {"开拓者·欢愉", "阮梅"}
S1_ROLE_REMAP = {"三月七·巡猎": "三月七"}
PURE_BACKLINE_ROLES = {"藿藿", "白露", "符玄", "不死途", "娜塔莎", "真珠"}
PURE_FRONTLINE_ROLES = {"丹恒·饮月"}
TRAP_COMP_KEYWORDS = ("白厄", "银狼LV.999", "黄金大饭店")
LIGHTSPEED_EXCEPTIONS = {"大丽花", "飞霄", "阿格莱雅", "三月七"}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _strip_priv(name: str) -> str:
    s = str(name or "").strip()
    return s[:-3] if s.endswith("·特权") else s


def build_ssot_tables(data_dir: Path = DATA_DIR) -> Dict[str, int]:
    """Compile the 4 atomic SSOT tables from the authoritative cleaned S2 data files."""
    ssot_dir = data_dir / "ssot"
    chars_raw = _read_json(data_dir / "characters.json")
    char_eq_raw = _read_json(data_dir / "character_equipment.json")
    pos_priors = _read_json(data_dir / "ml" / "priors" / "positioning_tech_priors.json")
    role_tags_doc = _read_json(data_dir / "ml" / "priors" / "role_mechanic_tags.json")
    _raw_rt = role_tags_doc.get("roles") if isinstance(role_tags_doc, dict) else {}
    if isinstance(_raw_rt, list):
        role_tags = {
            str(x.get("role_name") or x.get("name") or "").strip(): x
            for x in _raw_rt
            if isinstance(x, dict) and (x.get("role_name") or x.get("name"))
        }
    elif isinstance(_raw_rt, dict):
        role_tags = _raw_rt
    else:
        role_tags = {}
    equip_raw = _read_json(data_dir / "equipment.json")
    synth_raw = _read_json(data_dir / "equipment_synthesis_tree.json")
    equip_tiers_doc = _read_json(data_dir / "ml" / "priors" / "equipment_tier_priors.json")
    _raw_et = equip_tiers_doc.get("items") if isinstance(equip_tiers_doc, dict) else {}
    if isinstance(_raw_et, list):
        equip_tiers = {
            str(x.get("name") or x.get("item_name") or "").strip(): x
            for x in _raw_et
            if isinstance(x, dict) and (x.get("name") or x.get("item_name"))
        }
    elif isinstance(_raw_et, dict):
        equip_tiers = _raw_et
    else:
        equip_tiers = {}
    emblem_priors = _read_json(data_dir / "ml" / "priors" / "emblem_synergy_priors.json")
    boss_doc = _read_json(data_dir / "boss_counters.json")
    affix_doc = _read_json(data_dir / "ml" / "priors" / "affix_priors.json")
    env_doc = _read_json(data_dir / "investment_environment_weights.json")
    strat_doc = _read_json(data_dir / "investment_strategy_weights.json")

    eq_cls = pos_priors.get("equipment_role_classification") or {}
    pure_dps_only: Set[str] = {str(x).strip() for x in (eq_cls.get("pure_dps_only") or ()) if str(x).strip()}
    ult_only_equips: Set[str] = {str(x).strip() for x in (eq_cls.get("ult_only_equips") or ()) if str(x).strip()}
    cross_row_by_role: Dict[str, List[Dict[str, Any]]] = {}
    for r in pos_priors.get("cross_row_rules") or ():
        if isinstance(r, dict) and r.get("role_name"):
            cross_row_by_role.setdefault(str(r["role_name"]).strip(), []).append(r)

    # 1. characters_ssot.json
    bwiki_details_path = ssot_dir / "bwiki_character_details.json"
    bwiki_details_map: Dict[str, Any] = {}
    if bwiki_details_path.is_file():
        try:
            bwiki_doc = _read_json(bwiki_details_path)
            if isinstance(bwiki_doc, dict) and isinstance(bwiki_doc.get("characters"), dict):
                bwiki_details_map = bwiki_doc["characters"]
        except Exception:
            bwiki_details_map = {}

    chars_map: Dict[str, Any] = {}
    char_list = chars_raw if isinstance(chars_raw, list) else list(chars_raw.values())
    for c in char_list:
        if not isinstance(c, dict):
            continue
        name = str(c.get("name") or "").strip()
        if not name:
            continue
        ce = char_eq_raw.get(name) if isinstance(char_eq_raw, dict) else {}
        ce = ce if isinstance(ce, dict) else {}
        rt = role_tags.get(name) if isinstance(role_tags, dict) else {}
        rt = rt if isinstance(rt, dict) else {}
        bw = bwiki_details_map.get(name) or bwiki_details_map.get(name.replace("·", "")) or {}
        if not bw and name == "三月七":
            bw = bwiki_details_map.get("三月七·巡猎") or {}
        if not bw and name == "开拓者":
            bw = bwiki_details_map.get("开拓者·欢愉") or {}
        if not isinstance(bw, dict):
            bw = {}
        raw_bonds: List[str] = []
        for b in (c.get("bonds") or ()):
            bn = str(b.get("name") if isinstance(b, dict) else b).strip()
            if bn and bn not in raw_bonds:
                raw_bonds.append(bn)
        for b in (c.get("multi_bonds") or ()):
            bn = str(b.get("name") if isinstance(b, dict) else b).strip()
            if bn and bn not in raw_bonds:
                raw_bonds.append(bn)
        sb = c.get("single_bond")
        if sb:
            sbn = str(sb.get("name") if isinstance(sb, dict) else sb).strip()
            if sbn and sbn not in raw_bonds:
                raw_bonds.append(sbn)
        if not raw_bonds:
            for b in (bw.get("bonds") or ()):
                bn = str(b).strip()
                if bn and bn not in raw_bonds:
                    raw_bonds.append(bn)
        bonds = raw_bonds
        bond_set = set(bonds)
        role_types = list(c.get("role_types") or ()) or [str(t).strip() for t in (bw.get("tags") or ()) if str(t).strip()]
        emblems = [
            e for e in (ce.get("community_best_emblems") or ())
            if str(e).strip() and str(e).strip().replace("星徽", "") not in bond_set
        ]
        chars_map[name] = {
            "name": name,
            "cost": int(c.get("cost", 1) or 1),
            "bonds": bonds,
            "role_types": role_types,
            "default_row": ce.get("default_row") or c.get("preferred_row") or "front",
            "has_ult_in_default_row": bool(ce.get("has_ult_in_default_row", True)),
            "is_zero_dps_support": bool(ce.get("is_zero_dps_support", False)),
            "community_tier": rt.get("community_tier") or "B",
            "is_trap": str(rt.get("community_tier") or "").strip().lower() == "trap",
            "early_trap": bool(rt.get("early_trap", False)),
            "late_synergy_filler_only": bool(rt.get("late_synergy_filler_only", False)),
            "banned_auto": name == "白厄",
            "optimal_advanced_equipments": list(ce.get("optimal_advanced_equipments") or ()),
            "forbidden_equips": list(ce.get("forbidden_equips") or ()),
            "community_best_emblems": emblems,
            "cross_row_rules": cross_row_by_role.get(name, []),
            "bwiki_position": str(bw.get("position") or c.get("position") or "").strip(),
            "bwiki_url": str(bw.get("url") or "").strip(),
            "kit_source": str(bw.get("kit_source") or "").strip(),
            "bwiki_is_wip_stub": bool(bw.get("bwiki_is_wip_stub", False)),
            "official_s2_skill": str((bw.get("official_s2_summary") or {}).get("official_s2_skill") or "").strip(),
            "bwiki_stats_1_2_3_star": dict(bw.get("stats_1_2_3_star") or {}),
            "bwiki_row_kits": dict(bw.get("row_kits") or {}),
            "bwiki_eidolons_and_lightcone": list(bw.get("eidolons_and_lightcone") or ()),
        }
    _write_json(ssot_dir / "characters_ssot.json", {
        "schema_version": "3.3-ssot",
        "count": len(chars_map),
        "characters": chars_map,
    })

    # 2. items_ssot.json
    items_map: Dict[str, Any] = {}
    equip_list = equip_raw if isinstance(equip_raw, list) else list(equip_raw.values())
    adv_recipes = synth_raw.get("advanced_items") if isinstance(synth_raw, dict) else {}
    emblem_recipes = synth_raw.get("emblems") if isinstance(synth_raw, dict) else {}
    emblem_matrix = emblem_priors.get("emblem_tech_matrix") if isinstance(emblem_priors, dict) else {}
    for it in equip_list:
        if not isinstance(it, dict):
            continue
        iname = str(it.get("name") or "").strip()
        if not iname:
            continue
        base = _strip_priv(iname)
        et = equip_tiers.get(iname) or equip_tiers.get(base) or {}
        et = et if isinstance(et, dict) else {}
        recipe = adv_recipes.get(base) if isinstance(adv_recipes, dict) else None
        emb_meta = emblem_recipes.get(base) if isinstance(emblem_recipes, dict) else None
        emb_tech = emblem_matrix.get(base) if isinstance(emblem_matrix, dict) else None
        items_map[iname] = {
            "name": iname,
            "base_name": base,
            "is_privilege": iname.endswith("·特权"),
            "is_pure_dps_only": base in pure_dps_only,
            "is_ult_only": base in ult_only_equips,
            "tier": et.get("tier") or et.get("community_tier") or "",
            "components": list(recipe.get("components") or ()) if isinstance(recipe, dict) else [],
            "granted_bond": emb_meta.get("granted_bond", "") if isinstance(emb_meta, dict) else "",
            "best_carriers": list(emb_tech.get("best_carriers") or ()) if isinstance(emb_tech, dict) else [],
            "official_recommended_characters": list(it.get("official_recommended_characters") or ()),
        }
    _write_json(ssot_dir / "items_ssot.json", {
        "schema_version": "3.3-ssot",
        "count": len(items_map),
        "pure_dps_only": sorted(pure_dps_only),
        "ult_only_equips": sorted(ult_only_equips),
        "items": items_map,
    })

    # 3. bosses_affixes_ssot.json
    bosses_map = boss_doc.get("bosses") if isinstance(boss_doc, dict) else {}
    affixes_map = affix_doc.get("affixes") if isinstance(affix_doc, dict) else {}
    _write_json(ssot_dir / "bosses_affixes_ssot.json", {
        "schema_version": "3.3-ssot",
        "boss_count": len(bosses_map) if isinstance(bosses_map, dict) else 0,
        "affix_count": len(affixes_map) if isinstance(affixes_map, dict) else 0,
        "bosses": bosses_map,
        "affixes": affixes_map,
    })

    # 4. investments_ssot.json
    envs_map = env_doc.get("by_title") if isinstance(env_doc, dict) and isinstance(env_doc.get("by_title"), dict) else {}
    strats_map = strat_doc.get("by_title") if isinstance(strat_doc, dict) and isinstance(strat_doc.get("by_title"), dict) else {}
    _write_json(ssot_dir / "investments_ssot.json", {
        "schema_version": "3.3-ssot",
        "environment_count": len(envs_map),
        "strategy_count": len(strats_map),
        "environments": envs_map,
        "strategies": strats_map,
    })

    return {
        "characters": len(chars_map),
        "items": len(items_map),
        "bosses": len(bosses_map) if isinstance(bosses_map, dict) else 0,
        "affixes": len(affixes_map) if isinstance(affixes_map, dict) else 0,
        "environments": len(envs_map),
        "strategies": len(strats_map),
    }


def _filter_role_equips(
    role_name: str,
    equips: Any,
    chars_ssot: Dict[str, Any],
    pure_dps_only: Set[str],
    ult_only: Set[str],
) -> tuple[List[str], int]:
    cmeta = chars_ssot.get(role_name) or {}
    forbid = set(cmeta.get("forbidden_equips") or ())
    is_zero = bool(cmeta.get("is_zero_dps_support", False))
    has_ult = bool(cmeta.get("has_ult_in_default_row", True))
    native_bonds = set(cmeta.get("bonds") or ())
    kept: List[str] = []
    stripped = 0
    for it in (equips or ()):
        iname = str(it or "").strip()
        if not iname:
            continue
        base = _strip_priv(iname)
        if base in forbid or iname in forbid:
            stripped += 1; continue
        if is_zero and base in pure_dps_only:
            stripped += 1; continue
        if base == "光速螺旋桨" and is_zero and role_name not in LIGHTSPEED_EXCEPTIONS:
            stripped += 1; continue
        if (not has_ult) and base in ult_only:
            stripped += 1; continue
        if base.endswith("星徽") and base[:-2] in native_bonds:
            stripped += 1; continue
        if iname not in kept:
            kept.append(iname)
    return kept, stripped


def clean_lineups_against_ssot(data_dir: Path = DATA_DIR) -> Dict[str, Dict[str, int]]:
    """Clean llm_distilled_lineups.jsonl & official_curated_lineups.jsonl in-place preserving full dict schema."""
    chars_ssot = _read_json(data_dir / "ssot" / "characters_ssot.json")["characters"]
    items_ssot = _read_json(data_dir / "ssot" / "items_ssot.json")
    pure_dps_only = set(items_ssot.get("pure_dps_only") or ())
    ult_only = set(items_ssot.get("ult_only_equips") or ())
    valid_roster = set(chars_ssot.keys())

    stats: Dict[str, Dict[str, int]] = {}
    for fname in ("llm_distilled_lineups.jsonl", "official_curated_lineups.jsonl"):
        p = data_dir / "ml" / fname
        if not p.is_file():
            continue
        st = {
            "lines": 0,
            "s1_fixed": 0,
            "equips_stripped": 0,
            "zero_dps_carries_removed": 0,
            "rows_fixed": 0,
            "tiers_downgraded": 0,
        }
        out_lines: List[str] = []
        for raw in p.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            rec = json.loads(raw)
            st["lines"] += 1

            def _clean_str_roles(lst: Any) -> List[str]:
                res: List[str] = []
                for x in (lst or ()):
                    rn = str(x or "").strip()
                    if rn in S1_ROLE_REMAP:
                        rn = S1_ROLE_REMAP[rn]; st["s1_fixed"] += 1
                    if rn in S1_REMOVED_ROLES or (valid_roster and rn not in valid_roster):
                        st["s1_fixed"] += 1; continue
                    if rn not in res:
                        res.append(rn)
                return res

            if isinstance(rec.get("roles"), list):
                rec["roles"] = _clean_str_roles(rec["roles"])

            if isinstance(rec.get("main_carries"), list):
                cleaned_mc = _clean_str_roles(rec["main_carries"])
                non_zero = [r for r in cleaned_mc if not (chars_ssot.get(r) or {}).get("is_zero_dps_support", False)]
                removed = len(cleaned_mc) - len(non_zero)
                if removed > 0:
                    st["zero_dps_carries_removed"] += removed
                if not non_zero and isinstance(rec.get("roles"), list):
                    cands = [r for r in rec["roles"] if not (chars_ssot.get(r) or {}).get("is_zero_dps_support", False)]
                    if cands:
                        cands.sort(key=lambda r: int((chars_ssot.get(r) or {}).get("cost", 1)), reverse=True)
                        non_zero = [cands[0]]
                rec["main_carries"] = non_zero

            # Clean role_equipments (dict[role, {"preferred": [...], "secondary": [...]}] or dict[role, list])
            req = rec.get("role_equipments")
            if isinstance(req, dict):
                new_req: Dict[str, Any] = {}
                for raw_r, val in req.items():
                    rn = S1_ROLE_REMAP.get(str(raw_r).strip(), str(raw_r).strip())
                    if rn in S1_REMOVED_ROLES or (valid_roster and rn not in valid_roster):
                        st["s1_fixed"] += 1; continue
                    if isinstance(val, dict):
                        pref, s1 = _filter_role_equips(rn, val.get("preferred"), chars_ssot, pure_dps_only, ult_only)
                        sec, s2 = _filter_role_equips(rn, val.get("secondary"), chars_ssot, pure_dps_only, ult_only)
                        st["equips_stripped"] += s1 + s2
                        new_val = dict(val)
                        new_val["preferred"] = pref
                        new_val["secondary"] = sec
                        new_req[rn] = new_val
                    elif isinstance(val, list):
                        kept, s1 = _filter_role_equips(rn, val, chars_ssot, pure_dps_only, ult_only)
                        st["equips_stripped"] += s1
                        new_req[rn] = kept
                    else:
                        new_req[rn] = val
                rec["role_equipments"] = new_req

            # Clean stages (early_stage / mid_stage / final_stage) preserving full dict objects
            for st_key in ("early_stage", "mid_stage", "final_stage"):
                st_obj = rec.get(st_key)
                if not isinstance(st_obj, dict):
                    continue
                new_fr: List[Any] = []
                new_br: List[Any] = []
                for bucket_key, target_list in (("front_roles", new_fr), ("back_roles", new_br)):
                    for item in (st_obj.get(bucket_key) or ()):
                        if isinstance(item, dict):
                            rn = S1_ROLE_REMAP.get(str(item.get("name") or "").strip(), str(item.get("name") or "").strip())
                            if rn in S1_REMOVED_ROLES or (valid_roster and rn not in valid_roster):
                                st["s1_fixed"] += 1; continue
                            entry = dict(item)
                            entry["name"] = rn
                            if "preferred_equipments" in entry:
                                pref, s1 = _filter_role_equips(rn, entry.get("preferred_equipments"), chars_ssot, pure_dps_only, ult_only)
                                entry["preferred_equipments"] = pref; st["equips_stripped"] += s1
                            if "secondary_equipments" in entry:
                                sec, s2 = _filter_role_equips(rn, entry.get("secondary_equipments"), chars_ssot, pure_dps_only, ult_only)
                                entry["secondary_equipments"] = sec; st["equips_stripped"] += s2
                            # Row enforcement on final_stage
                            if st_key == "final_stage":
                                star_val = int(entry.get("star", 1) or 1)
                                must_back = (rn in PURE_BACKLINE_ROLES) or (rn == "刻律德菈" and star_val >= 2)
                                must_front = rn in PURE_FRONTLINE_ROLES
                                if bucket_key == "front_roles" and must_back:
                                    entry["row"] = "back"
                                    new_br.append(entry); st["rows_fixed"] += 1; continue
                                if bucket_key == "back_roles" and must_front:
                                    entry["row"] = "front"
                                    new_fr.append(entry); st["rows_fixed"] += 1; continue
                            target_list.append(entry)
                        elif isinstance(item, str):
                            rn = S1_ROLE_REMAP.get(item.strip(), item.strip())
                            if rn in S1_REMOVED_ROLES or (valid_roster and rn not in valid_roster):
                                st["s1_fixed"] += 1; continue
                            target_list.append(rn)
                st_obj["front_roles"] = new_fr
                st_obj["back_roles"] = new_br

            # Downgrade trap-centered comps
            blob = " ".join([
                str(rec.get("title") or ""),
                str(rec.get("main_bond") or ""),
                " ".join(rec.get("main_carries") or ()),
            ])
            if any(k in blob for k in TRAP_COMP_KEYWORDS):
                if str(rec.get("tier_hint") or "").upper() in ("T0", "T0.5", "T1", "T2", "S", "A"):
                    rec["tier_hint"] = "T3"
                    st["tiers_downgraded"] += 1

            out_lines.append(json.dumps(rec, ensure_ascii=False))
        p.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        stats[fname] = st
    return stats


def check_ssot_semantic_integrity(data_dir: Path = DATA_DIR) -> List[str]:
    """Run the 4 semantic redline checks across SSOT tables and lineup corpora."""
    errors: List[str] = []
    chars_ssot = _read_json(data_dir / "ssot" / "characters_ssot.json")["characters"]
    items_ssot = _read_json(data_dir / "ssot" / "items_ssot.json")
    pure_dps_only = set(items_ssot.get("pure_dps_only") or ())
    ult_only = set(items_ssot.get("ult_only_equips") or ())
    valid_roster = set(chars_ssot.keys())

    # 1. Self-bond emblems check
    for rn, cm in chars_ssot.items():
        native = set(cm.get("bonds") or ())
        for emb in cm.get("community_best_emblems") or ():
            if str(emb).replace("星徽", "") in native:
                errors.append(f"[self-emblem] {rn} -> {emb}")

    # 2-4. Lineup corpus semantic checks
    for fname in ("llm_distilled_lineups.jsonl", "official_curated_lineups.jsonl"):
        p = data_dir / "ml" / fname
        if not p.is_file():
            continue
        for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not raw.strip():
                continue
            rec = json.loads(raw)
            for r in rec.get("roles") or ():
                if r not in valid_roster:
                    errors.append(f"[{fname}:{lineno}] non-S2 role in roles: {r}")
            for r in rec.get("main_carries") or ():
                if (chars_ssot.get(r) or {}).get("is_zero_dps_support", False):
                    errors.append(f"[{fname}:{lineno}] zero-DPS support in main_carries: {r}")
            req = rec.get("role_equipments") or {}
            if isinstance(req, dict):
                for rn, val in req.items():
                    eqs = (val.get("preferred", []) + val.get("secondary", [])) if isinstance(val, dict) else (val if isinstance(val, list) else [])
                    _, bad = _filter_role_equips(rn, eqs, chars_ssot, pure_dps_only, ult_only)
                    if bad > 0:
                        errors.append(f"[{fname}:{lineno}] {rn} has {bad} forbidden/invalid equips")
            fs = rec.get("final_stage") or {}
            if isinstance(fs, dict):
                for item in fs.get("front_roles") or ():
                    rn = item.get("name") if isinstance(item, dict) else item
                    if rn in PURE_BACKLINE_ROLES:
                        errors.append(f"[{fname}:{lineno}] pure backline {rn} in final_stage.front_roles")
                for item in fs.get("back_roles") or ():
                    rn = item.get("name") if isinstance(item, dict) else item
                    if rn in PURE_FRONTLINE_ROLES:
                        errors.append(f"[{fname}:{lineno}] pure frontline {rn} in final_stage.back_roles")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="S2 Knowledge Base SSOT Builder, Cleaner & Semantic Gate")
    ap.add_argument("--build-ssot", action="store_true", help="Compile 4 atomic SSOT tables under autochess/data/ssot/")
    ap.add_argument("--clean-lineups", action="store_true", help="Clean both JSONL lineup corpora against SSOT rules")
    ap.add_argument("--check", action="store_true", help="Run semantic redline checks across SSOT & lineups")
    args = ap.parse_args()
    if not (args.build_ssot or args.clean_lineups or args.check):
        args.build_ssot = True
    if args.build_ssot:
        res = build_ssot_tables()
        print("SSOT built:", json.dumps(res, ensure_ascii=False))
    if args.clean_lineups:
        res = clean_lineups_against_ssot()
        print("Lineups cleaned:", json.dumps(res, ensure_ascii=False))
    if args.check:
        errs = check_ssot_semantic_integrity()
        print(f"Semantic check: {'PASS (0 errors)' if not errs else f'FAIL ({len(errs)} errors)'}")
        for e in errs[:20]:
            print(" ", e)
        if errs:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
