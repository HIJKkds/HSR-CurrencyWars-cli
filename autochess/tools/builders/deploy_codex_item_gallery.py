# -*- coding: utf-8 -*-
"""将实机装备图鉴图标按拼音首字母部署至 DINOv2 模板库并同步别名字典。"""
from __future__ import annotations
import json, pathlib, shutil, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import CAPTURES_DIR, DATA_DIR, PROJECT_ROOT, ensure_paths, get_logger, load_json, save_json
ensure_paths()
YOLO_DIR = PROJECT_ROOT.parent / "YOLO"; GALLERY_DIR = YOLO_DIR / "deep_metric" / "gallery"
ITEMS_DIR = GALLERY_DIR / "items"; ARCHIVE_DIR = YOLO_DIR / "deep_metric" / "_archive_unlabeled_items"
logger = get_logger("DeployItemGallery")
ALIAS_UPDATES = {"hjljd": "黄金垃圾袋", "jljd": "黄金垃圾袋", "glyst": "管理员手套？！", "xkmj": "炫酷墨镜LV.1"}
def deploy():
    codex = load_json(DATA_DIR / "equipment_codex_official.json", {}); eq_list = load_json(DATA_DIR / "equipment.json", [])
    eq_map = {str(e["name"]).strip(): e for e in eq_list if isinstance(e, dict) and e.get("name")}
    from core.season._manager.loaders import normalize_equipment_variant_name
    alias_map = load_json(DATA_DIR / "character_alias.json", {}); alias_map.update(ALIAS_UPDATES)
    [save_json(ap, alias_map, indent=2) for ap in (DATA_DIR / "character_alias.json", GALLERY_DIR / "character_alias.json") if ap.parent.exists()]
    val_to_key = {}
    for k, v in alias_map.items():
        if not any(ch in k for ch in '\\/:*?"<>|') and (v not in val_to_key or (v == "黄金垃圾袋" and k == "hjljd")): val_to_key[v] = k
    ITEMS_DIR.mkdir(parents=True, exist_ok=True); ARCHIVE_DIR.mkdir(parents=True, exist_ok=True); archived = 0
    for old_f in list(ITEMS_DIR.glob("snapshot_*.png")): dst = ARCHIVE_DIR / old_f.name; dst.unlink(missing_ok=True); shutil.move(str(old_f), str(dst)); archived += 1
    logger.info("已归档旧的未命名装备截图: %d 张 -> %s", archived, ARCHIVE_DIR)
    groups = {}; unmapped = []
    for eq_name, rec in sorted(codex.get("items", {}).items()):
        if not (src_icon := CAPTURES_DIR / rec["icon_crop"] if rec.get("icon_crop") else None) or not src_icon.exists(): src_icon = CAPTURES_DIR / "codex_equipment_raw" / "icons" / f"{eq_name}.png"
        if not src_icon or not src_icon.exists(): unmapped.append(f"{eq_name} (missing icon)"); continue
        base_name = normalize_equipment_variant_name(eq_name, known_equipment=eq_map); base_key = val_to_key.get(base_name) or val_to_key.get(eq_name)
        if not base_key: unmapped.append(f"{eq_name} -> base={base_name} (no alias key)"); continue
        groups.setdefault(base_key, []).append((eq_name, src_icon, base_name != eq_name))
    [existing.unlink() for existing in list(ITEMS_DIR.glob("*.png"))]; deployed_manifest = {}; total_deployed = 0; variant_count = 0
    for base_key, entries in sorted(groups.items()):
        entries.sort(key=lambda item: (item[2], item[0]))
        for idx, (eq_name, src_icon, is_variant) in enumerate(entries):
            fname = f"{base_key}.png" if idx == 0 else f"{base_key}_v{idx + 1}.png"
            shutil.copy2(src_icon, ITEMS_DIR / fname); total_deployed += 1; variant_count += 1 if is_variant else 0
            deployed_manifest[fname] = {"source_equipment": eq_name, "canonical_key": base_key, "mapped_base_equipment": alias_map.get(base_key, base_name), "is_variant": is_variant}
    save_json(CAPTURES_DIR / "codex_equipment_raw" / "deployed_items_manifest.json", deployed_manifest, indent=2)
    logger.info("已部署装备模板至 %s: 总计 %d 张（本体 %d + 特权/改件多版本 %d），未映射 %d", ITEMS_DIR, total_deployed, total_deployed - variant_count, variant_count, len(unmapped))
    if unmapped: logger.warning("未映射条目: %s", unmapped)
    from deep_metric.metric_engine import DeepMetricEngine, get_canonical_label; engine = DeepMetricEngine(); engine.refresh_gallery(force=True)
    from core.season.manager import get_season_manager
    mgr = get_season_manager(); mgr.load()
    resolve_failures = [(f, r, m["mapped_base_equipment"]) for f, m in deployed_manifest.items() if (r := mgr.resolve_equipment_name(get_canonical_label(pathlib.Path(f).stem))) != m["mapped_base_equipment"]]
    summary = {"archived_unlabeled_snapshots": archived, "deployed_total": total_deployed, "base_templates": total_deployed - variant_count, "variant_templates_mapped_to_base": variant_count, "unique_base_keys": len(groups), "unmapped": unmapped, "resolve_failures": resolve_failures, "gallery_total_templates": len(engine.gallery.labels)}
    logger.info("校验汇总: %s", json.dumps(summary, ensure_ascii=False)); return summary
if __name__ == "__main__":
    res = deploy(); print(json.dumps(res, ensure_ascii=False, indent=2)); sys.exit(1 if (res["unmapped"] or res["resolve_failures"]) else 0)
