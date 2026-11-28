# -*- coding: utf-8 -*-
"""
tools/builders/consolidate_equipment_codex.py - 将 154 件实机装备图鉴数据整合进项目 SSOT 数据集

整合内容（零删减、向后兼容）：
  1. 规范化并增强 data/equipment_codex_official.json：
     - 统一 "金垃圾袋" -> "黄金垃圾袋"，剔除极低分幻影误检框 (score < 0.45)；
     - 利用「本体装备 ↔ 特权装备」双生一致性做置信度交叉择优；
     - 补齐 sr_wiki_equipment_8195.json 的官方分类 (category) 与效果描述 (description)；
     - 生成按类别分组的反向索引 by_character_grouped (advanced / privilege / emblem / mod / all)
       与扁平反向索引 by_character。
  2. 增量同步 data/equipment.json：
     - 保留原有全部条目（含功能消耗品/武装箱等），仅补充缺失的 S2 官方特权装备、改件与黄金垃圾袋；
     - 为每件装备附加 official_recommended_characters 字段（来自实机图鉴）。
  3. 增量丰富 data/character_equipment.json：
     - 保留原有 id/name/position/bonds/optimal_advanced_equipments 结构（零破坏）；
     - 新增 official_codex_advanced、official_codex_emblems、official_codex_mods、
       official_codex_all 四个官方图鉴适配字段。
"""
from __future__ import annotations

import datetime
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Set

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ConsolidateCodex")

CANON_ITEM_RENAME = {
    "金垃圾袋": "黄金垃圾袋",
}
CANON_CHAR_RENAME = {
    "开拓者·欢愉": "开拓者",
    "三月七·巡猎": "三月七",
}
MIN_VALID_AVATAR_SCORE = 0.45


def _dedup_preserve(items: List[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for x in items:
        s = str(x or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def consolidate(data_dir: Path = DATA_DIR) -> Dict[str, Any]:
    codex_path = data_dir / "equipment_codex_official.json"
    wiki_path = data_dir / "sr_wiki_equipment_8195.json"
    eq_path = data_dir / "equipment.json"
    ce_path = data_dir / "character_equipment.json"
    chars_path = data_dir / "characters.json"

    codex = json.loads(codex_path.read_text(encoding="utf-8"))
    wiki = json.loads(wiki_path.read_text(encoding="utf-8"))
    eq_list: List[Dict[str, Any]] = json.loads(eq_path.read_text(encoding="utf-8"))
    ce_map: Dict[str, Dict[str, Any]] = json.loads(ce_path.read_text(encoding="utf-8"))
    chars_list: List[Dict[str, Any]] = json.loads(chars_path.read_text(encoding="utf-8"))

    wiki_by_name: Dict[str, Dict[str, Any]] = {
        str(e["name"]).strip(): e for e in wiki.get("equipment", []) if isinstance(e, dict) and e.get("name")
    }
    valid_s2_chars = {str(c["name"]).strip() for c in chars_list if isinstance(c, dict) and c.get("name")}

    # 1. 清洗与规范化 codex["items"]
    raw_items: Dict[str, Dict[str, Any]] = codex.get("items", {})
    clean_items: Dict[str, Dict[str, Any]] = {}
    for raw_k, rec in raw_items.items():
        canon_k = CANON_ITEM_RENAME.get(raw_k, raw_k)
        rec = dict(rec)
        rec["name"] = canon_k
        # 过滤极低分幻影误检并规范角色名
        new_details: List[Dict[str, Any]] = []
        new_chars: List[str] = []
        for det in rec.get("recommended_characters_detail", []):
            score = float(det.get("score", 0.0))
            if score < MIN_VALID_AVATAR_SCORE:
                continue
            cname = CANON_CHAR_RENAME.get(str(det.get("name") or "").strip(), str(det.get("name") or "").strip())
            if not cname or cname == "UNKNOWN":
                continue
            det_copy = dict(det)
            det_copy["name"] = cname
            new_details.append(det_copy)
            if cname not in new_chars:
                new_chars.append(cname)
        rec["recommended_characters_detail"] = new_details
        rec["recommended_characters"] = new_chars

        # 补齐官方分类与描述
        w_info = wiki_by_name.get(canon_k, {})
        rec["category"] = str(w_info.get("category") or rec.get("category") or "")
        rec["description"] = str(w_info.get("description") or rec.get("description") or "")
        clean_items[canon_k] = rec

    # 2. 本体装备 ↔ 特权装备 双生置信度交叉择优
    twin_fixes = 0
    for eq_name, rec in list(clean_items.items()):
        if eq_name.endswith("·特权"):
            continue
        priv_name = f"{eq_name}·特权"
        priv_rec = clean_items.get(priv_name)
        if not priv_rec:
            continue
        d_base = rec.get("recommended_characters_detail", [])
        d_priv = priv_rec.get("recommended_characters_detail", [])
        if len(d_base) != len(d_priv) or not d_base:
            continue
        for i in range(len(d_base)):
            b_det, p_det = d_base[i], d_priv[i]
            if b_det["name"] != p_det["name"]:
                # 仅当一侧为 low_confidence 而另一侧高置信时才做双生同步，避免覆盖已核验差异项（如 绝对热量 vs 特权）
                b_low = bool(b_det.get("low_confidence", False))
                p_low = bool(p_det.get("low_confidence", False))
                if b_low != p_low:
                    if not b_low:
                        p_det["name"] = b_det["name"]
                        p_det["low_confidence"] = False
                    else:
                        b_det["name"] = p_det["name"]
                        b_det["low_confidence"] = False
                    twin_fixes += 1
        rec["recommended_characters"] = _dedup_preserve([d["name"] for d in d_base])
        priv_rec["recommended_characters"] = _dedup_preserve([d["name"] for d in d_priv])

    # 3. 重建扁平与分组反向索引
    by_character: Dict[str, List[str]] = {}
    by_character_grouped: Dict[str, Dict[str, List[str]]] = {}
    for ch in sorted(valid_s2_chars):
        by_character_grouped[ch] = {
            "advanced": [],
            "privilege": [],
            "emblem": [],
            "mod": [],
            "all": [],
        }

    for eq_name, rec in sorted(clean_items.items()):
        cat = rec.get("category", "")
        for ch in rec.get("recommended_characters", []):
            by_character.setdefault(ch, [])
            if eq_name not in by_character[ch]:
                by_character[ch].append(eq_name)

            grp = by_character_grouped.setdefault(
                ch,
                {"advanced": [], "privilege": [], "emblem": [], "mod": [], "all": []},
            )
            if eq_name not in grp["all"]:
                grp["all"].append(eq_name)
            if cat == "进阶装备":
                bucket = "advanced"
            elif cat == "特权装备" or eq_name.endswith("·特权"):
                bucket = "privilege"
            elif "星徽" in cat or eq_name.endswith("星徽"):
                bucket = "emblem"
            else:
                bucket = "mod"
            if eq_name not in grp[bucket]:
                grp[bucket].append(eq_name)

    low_conf_items = [
        eq_name
        for eq_name, rec in sorted(clean_items.items())
        if any(c.get("low_confidence") for c in rec.get("recommended_characters_detail", []))
    ]

    updated_codex = {
        "schema_version": "1.2",
        "source": "in_game_equipment_codex_visual_capture + sr_wiki_8195",
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_count": len(clean_items),
        "character_count": len(by_character),
        "low_confidence_count": len(low_conf_items),
        "low_confidence_items": low_conf_items,
        "items": dict(sorted(clean_items.items())),
        "by_character": dict(sorted(by_character.items())),
        "by_character_grouped": dict(sorted(by_character_grouped.items())),
    }
    codex_path.write_text(json.dumps(updated_codex, ensure_ascii=False, indent=2), encoding="utf-8")

    # 4. 增量同步 data/equipment.json（保留全部旧条目 + 补充 S2 官方缺失的 53 件 + 附加官方适配角色）
    eq_by_name: Dict[str, Dict[str, Any]] = {}
    for item in eq_list:
        if isinstance(item, dict) and item.get("name"):
            nm = str(item["name"]).strip()
            eq_by_name[nm] = item

    added_eq_count = 0
    for w_name, w_info in wiki_by_name.items():
        if w_name not in eq_by_name:
            new_entry = {
                "name": w_name,
                "category": w_info.get("category", "其他"),
                "description": w_info.get("description", ""),
                "source": None,
            }
            eq_list.append(new_entry)
            eq_by_name[w_name] = new_entry
            added_eq_count += 1

    # 为所有在图鉴中出现的装备写入 official_recommended_characters
    tagged_eq_count = 0
    for item in eq_list:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        nm = CANON_ITEM_RENAME.get(str(item["name"]).strip(), str(item["name"]).strip())
        c_rec = clean_items.get(nm)
        if c_rec is not None:
            item["official_recommended_characters"] = list(c_rec.get("recommended_characters", []))
            if c_rec.get("icon_crop"):
                item["codex_icon"] = c_rec["icon_crop"]
            tagged_eq_count += 1

    eq_path.write_text(json.dumps(eq_list, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5. 增量丰富 data/character_equipment.json（完全保留原有 optimal_advanced_equipments 结构）
    updated_ce_chars = 0
    for ch_name, info in ce_map.items():
        if not isinstance(info, dict):
            continue
        grp = by_character_grouped.get(ch_name)
        if not grp:
            continue
        info["official_codex_advanced"] = list(grp["advanced"])
        info["official_codex_emblems"] = list(grp["emblem"])
        info["official_codex_mods"] = list(grp["mod"])
        info["official_codex_all"] = list(grp["all"])
        updated_ce_chars += 1

    ce_path.write_text(json.dumps(ce_map, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "codex_total": len(clean_items),
        "twin_fixes": twin_fixes,
        "low_conf_items": len(low_conf_items),
        "equipment_json_total": len(eq_list),
        "equipment_json_added": added_eq_count,
        "equipment_json_tagged": tagged_eq_count,
        "character_equipment_enriched": updated_ce_chars,
        "characters_with_codex": sum(1 for v in by_character_grouped.values() if v["all"]),
    }
    logger.info("整合完成: %s", json.dumps(summary, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    print(json.dumps(consolidate(), ensure_ascii=False, indent=2))
