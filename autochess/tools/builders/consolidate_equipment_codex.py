# -*- coding: utf-8 -*-
"""将实机装备图鉴数据整合进项目 SSOT 数据集（equipment.json / character_equipment.json）。"""
from __future__ import annotations
import datetime, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import DATA_DIR, get_logger, load_json, save_json
logger = get_logger("ConsolidateCodex")
CANON_ITEM_RENAME = {"金垃圾袋": "黄金垃圾袋"}
CANON_CHAR_RENAME = {"开拓者·欢愉": "开拓者", "三月七·巡猎": "三月七"}; MIN_VALID_AVATAR_SCORE = 0.45
def _dedup_preserve(items):
    out = []
    for x in items:
        s = str(x or "").strip()
        if s and s not in out: out.append(s)
    return out
def consolidate(data_dir=DATA_DIR):
    codex_path = data_dir / "equipment_codex_official.json"; wiki_path = data_dir / "sr_wiki_equipment_8195.json"
    eq_path = data_dir / "equipment.json"; ce_path = data_dir / "character_equipment.json"; chars_path = data_dir / "characters.json"
    codex = load_json(codex_path); wiki = load_json(wiki_path); eq_list = load_json(eq_path); ce_map = load_json(ce_path); chars_list = load_json(chars_path)
    wiki_by_name = {str(e["name"]).strip(): e for e in wiki.get("equipment", []) if isinstance(e, dict) and e.get("name")}
    valid_s2_chars = {str(c["name"]).strip() for c in chars_list if isinstance(c, dict) and c.get("name")}; clean_items = {}
    for raw_k, rec in codex.get("items", {}).items():
        canon_k = CANON_ITEM_RENAME.get(raw_k, raw_k); rec = dict(rec); rec["name"] = canon_k
        new_details = []; new_chars = []
        for det in rec.get("recommended_characters_detail", []):
            if float(det.get("score", 0.0)) < MIN_VALID_AVATAR_SCORE: continue
            cname = CANON_CHAR_RENAME.get(str(det.get("name") or "").strip(), str(det.get("name") or "").strip())
            if not cname or cname == "UNKNOWN": continue
            new_details.append(dict(det, name=cname)); cname not in new_chars and new_chars.append(cname)
        rec["recommended_characters_detail"] = new_details; rec["recommended_characters"] = new_chars
        w_info = wiki_by_name.get(canon_k, {})
        rec["category"] = str(w_info.get("category") or rec.get("category") or ""); rec["description"] = str(w_info.get("description") or rec.get("description") or "")
        clean_items[canon_k] = rec
    twin_fixes = 0
    for eq_name, rec in list(clean_items.items()):
        if eq_name.endswith("·特权") or not (priv_rec := clean_items.get(f"{eq_name}·特权")): continue
        d_base = rec.get("recommended_characters_detail", []); d_priv = priv_rec.get("recommended_characters_detail", [])
        if len(d_base) != len(d_priv) or not d_base: continue
        for b_det, p_det in zip(d_base, d_priv):
            b_low = bool(b_det.get("low_confidence", False)); p_low = bool(p_det.get("low_confidence", False))
            if b_det["name"] == p_det["name"] or b_low == p_low: continue
            (p_det.update(name=b_det["name"], low_confidence=False) if not b_low else b_det.update(name=p_det["name"], low_confidence=False)); twin_fixes += 1
        rec["recommended_characters"] = _dedup_preserve([d["name"] for d in d_base]); priv_rec["recommended_characters"] = _dedup_preserve([d["name"] for d in d_priv])
    by_character = {}; by_character_grouped = {ch: {"advanced": [], "privilege": [], "emblem": [], "mod": [], "all": []} for ch in sorted(valid_s2_chars)}
    for eq_name, rec in sorted(clean_items.items()):
        for ch in rec.get("recommended_characters", []):
            by_character.setdefault(ch, [])
            if eq_name not in by_character[ch]: by_character[ch].append(eq_name)
            grp = by_character_grouped.setdefault(ch, {"advanced": [], "privilege": [], "emblem": [], "mod": [], "all": []})
            if eq_name not in grp["all"]: grp["all"].append(eq_name)
            bucket = "advanced" if rec.get("category", "") == "进阶装备" else ("privilege" if (rec.get("category", "") == "特权装备" or eq_name.endswith("·特权")) else ("emblem" if ("星徽" in rec.get("category", "") or eq_name.endswith("星徽")) else "mod"))
            if eq_name not in grp[bucket]: grp[bucket].append(eq_name)
    low_conf_items = [n for n, rec in sorted(clean_items.items()) if any(c.get("low_confidence") for c in rec.get("recommended_characters_detail", []))]
    updated_codex = {"schema_version": "1.2", "source": "in_game_equipment_codex_visual_capture + sr_wiki_8195", "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "total_count": len(clean_items), "character_count": len(by_character), "low_confidence_count": len(low_conf_items), "low_confidence_items": low_conf_items, "items": dict(sorted(clean_items.items())), "by_character": dict(sorted(by_character.items())), "by_character_grouped": dict(sorted(by_character_grouped.items()))}
    save_json(codex_path, updated_codex, indent=2)
    eq_by_name = {str(item["name"]).strip(): item for item in eq_list if isinstance(item, dict) and item.get("name")}; added_eq_count = 0
    for w_name, w_info in wiki_by_name.items():
        if w_name in eq_by_name: continue
        eq_list.append(new_entry := {"name": w_name, "category": w_info.get("category", "其他"), "description": w_info.get("description", ""), "source": None}); eq_by_name[w_name] = new_entry; added_eq_count += 1
    tagged_eq_count = 0
    for item in eq_list:
        if not isinstance(item, dict) or not item.get("name"): continue
        if (c_rec := clean_items.get(CANON_ITEM_RENAME.get(str(item["name"]).strip(), str(item["name"]).strip()))) is None: continue
        item["official_recommended_characters"] = list(c_rec.get("recommended_characters", [])); tagged_eq_count += 1; c_rec.get("icon_crop") and item.__setitem__("codex_icon", c_rec["icon_crop"])
    save_json(eq_path, eq_list, indent=2); updated_ce_chars = 0
    for ch_name, info in ce_map.items():
        if not isinstance(info, dict) or not (grp := by_character_grouped.get(ch_name)): continue
        info["official_codex_advanced"] = list(grp["advanced"]); info["official_codex_emblems"] = list(grp["emblem"])
        info["official_codex_mods"] = list(grp["mod"]); info["official_codex_all"] = list(grp["all"]); updated_ce_chars += 1
    save_json(ce_path, ce_map, indent=2)
    summary = {"codex_total": len(clean_items), "twin_fixes": twin_fixes, "low_conf_items": len(low_conf_items), "equipment_json_total": len(eq_list), "equipment_json_added": added_eq_count, "equipment_json_tagged": tagged_eq_count, "character_equipment_enriched": updated_ce_chars, "characters_with_codex": sum(1 for v in by_character_grouped.values() if v["all"])}
    logger.info("整合完成: %s", json.dumps(summary, ensure_ascii=False)); return summary
if __name__ == "__main__":
    print(json.dumps(consolidate(), ensure_ascii=False, indent=2))
