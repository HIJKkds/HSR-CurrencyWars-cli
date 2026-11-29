# -*- coding: utf-8 -*-
"""
tools/builders/deploy_codex_item_gallery.py - 将 154 张实机装备图鉴图标按首字母拼音部署至 DINOv2 模板库

规则：
  1. 归档旧的未命名 snapshot_*.png 至 YOLO/deep_metric/_archive_unlabeled_items/（gallery 之外，避免被扫描）；
  2. 普通/本体装备按拼音首字母命名：<initials>.png（优先复用 character_alias.json 已有缩写）；
  3. 特权装备（如 幻造巨铠·特权）与分级/增强改件（如 数据拷贝仪LV.1~3、炫酷墨镜LV.2~3、
     幻月游戏卡带+、管理员手套ProMax）命名为本体首字母的多版本模板：<base_initials>_v2.png / _v3.png；
     DeepMetricEngine.get_canonical_label() 会自动剥离 _v2/_v3 归并至本体首字母标签，
     逻辑上直接映射到原装备；
  4. 同步更新 autochess/data/character_alias.json 与 YOLO/deep_metric/gallery/character_alias.json，
     并强制重建 DINOv2 特征与 HSV 直方图缓存。
"""
from __future__ import annotations

import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
YOLO_DIR = WORKSPACE_ROOT / "YOLO"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if YOLO_DIR.exists() and str(YOLO_DIR) not in sys.path:
    sys.path.append(str(YOLO_DIR))

from core.season._manager.loaders import normalize_equipment_variant_name

DATA_DIR = PROJECT_ROOT / "data"
CAPTURES_DIR = PROJECT_ROOT / "captures"
GALLERY_DIR = YOLO_DIR / "deep_metric" / "gallery"
ITEMS_DIR = GALLERY_DIR / "items"
ARCHIVE_DIR = YOLO_DIR / "deep_metric" / "_archive_unlabeled_items"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DeployItemGallery")

# 明确的首字母别名补全 / 修正（仅补充缺失或含非法文件名字符 '?' 的旧键）
ALIAS_UPDATES: Dict[str, str] = {
    "hjljd": "黄金垃圾袋",
    "jljd": "黄金垃圾袋",
    "glyst": "管理员手套？！",
    "xkmj": "炫酷墨镜LV.1",
}


def deploy() -> Dict[str, Any]:
    codex = json.loads((DATA_DIR / "equipment_codex_official.json").read_text(encoding="utf-8"))
    eq_list = json.loads((DATA_DIR / "equipment.json").read_text(encoding="utf-8"))
    eq_map = {str(e["name"]).strip(): e for e in eq_list if isinstance(e, dict) and e.get("name")}

    # 1. 同步更新两份 character_alias.json
    working_alias_path = DATA_DIR / "character_alias.json"
    yolo_alias_path = GALLERY_DIR / "character_alias.json"
    alias_map: Dict[str, str] = json.loads(working_alias_path.read_text(encoding="utf-8"))
    alias_map.update(ALIAS_UPDATES)
    alias_payload = json.dumps(alias_map, ensure_ascii=False, indent=2)
    working_alias_path.write_text(alias_payload, encoding="utf-8")
    if yolo_alias_path.parent.exists():
        yolo_alias_path.write_text(alias_payload, encoding="utf-8")

    # 反向索引：本体中文名 -> 合法 Windows 文件名的拼音首字母 key
    val_to_key: Dict[str, str] = {}
    for k, v in alias_map.items():
        if any(ch in k for ch in '\\/:*?"<>|'):
            continue
        # 优先保留更简短规范的 key（例如 hjljd 优先于 jljd 给黄金垃圾袋）
        if v not in val_to_key or (v == "黄金垃圾袋" and k == "hjljd"):
            val_to_key[v] = k

    # 2. 归档旧的未命名 snapshot_*.png（移至 gallery 目录之外，防止被 DeepMetricEngine 扫描）
    ITEMS_DIR.mkdir(parents=True, exist_ok=True)
    archived = 0
    for old_f in list(ITEMS_DIR.glob("snapshot_*.png")):
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
        dst = ARCHIVE_DIR / old_f.name
        if dst.exists():
            dst.unlink()
        shutil.move(str(old_f), str(dst))
        archived += 1
    logger.info("已归档旧的未命名装备截图: %d 张 -> %s", archived, ARCHIVE_DIR)

    # 3. 收集并分组：本体装备优先占 <key>.png，特权/改件变体按顺序占 <key>_v2.png, _v3.png ...
    groups: Dict[str, List[Tuple[str, Path, bool]]] = {}  # base_key -> [(eq_name, icon_path, is_variant)]
    unmapped: List[str] = []

    for eq_name, rec in sorted(codex.get("items", {}).items()):
        icon_rel = rec.get("icon_crop", "")
        src_icon = CAPTURES_DIR / icon_rel if icon_rel else None
        if not src_icon or not src_icon.exists():
            # 兜底按名称找 icons/<name>.png
            cand = CAPTURES_DIR / "codex_equipment_raw" / "icons" / f"{eq_name}.png"
            if cand.exists():
                src_icon = cand
        if not src_icon or not src_icon.exists():
            unmapped.append(f"{eq_name} (missing icon)")
            continue

        base_name = normalize_equipment_variant_name(eq_name, known_equipment=eq_map)
        is_variant = base_name != eq_name
        base_key = val_to_key.get(base_name) or val_to_key.get(eq_name)
        if not base_key:
            unmapped.append(f"{eq_name} -> base={base_name} (no alias key)")
            continue
        groups.setdefault(base_key, []).append((eq_name, src_icon, is_variant))

    # 清理旧的已部署同名装备图，确保干净一致
    for existing in list(ITEMS_DIR.glob("*.png")):
        existing.unlink()

    deployed_manifest: Dict[str, Dict[str, Any]] = {}
    total_deployed = 0
    variant_count = 0

    for base_key, entries in sorted(groups.items()):
        # 本体排第一，变体（·特权 / + / LV.2 / LV.3 / ProMax）排其后
        entries.sort(key=lambda item: (item[2], item[0]))
        for idx, (eq_name, src_icon, is_variant) in enumerate(entries):
            if idx == 0:
                fname = f"{base_key}.png"
            else:
                fname = f"{base_key}_v{idx + 1}.png"
            dst = ITEMS_DIR / fname
            shutil.copy2(src_icon, dst)
            total_deployed += 1
            if is_variant:
                variant_count += 1
            deployed_manifest[fname] = {
                "source_equipment": eq_name,
                "canonical_key": base_key,
                "mapped_base_equipment": alias_map.get(base_key, base_name),
                "is_variant": is_variant,
            }

    manifest_path = CAPTURES_DIR / "codex_equipment_raw" / "deployed_items_manifest.json"
    manifest_path.write_text(json.dumps(deployed_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "已部署装备模板至 %s: 总计 %d 张（本体 %d + 特权/改件多版本 %d），未映射 %d",
        ITEMS_DIR,
        total_deployed,
        total_deployed - variant_count,
        variant_count,
        len(unmapped),
    )
    if unmapped:
        logger.warning("未映射条目: %s", unmapped)

    # 4. 强制重建 DINOv2 特征与 HSV 缓存
    from deep_metric.metric_engine import DeepMetricEngine, get_canonical_label

    engine = DeepMetricEngine()
    engine.refresh_gallery(force=True)

    # 5. 全量校验：每一张 gallery/items/*.png 剥离 _vN 后均能通过 SeasonAssetManager 准确解析到本体装备名
    from core.season.manager import get_season_manager

    mgr = get_season_manager()
    mgr.load()
    resolve_failures: List[Tuple[str, str, str]] = []
    for fname, meta in deployed_manifest.items():
        stem = Path(fname).stem
        canon_key = get_canonical_label(stem)
        resolved = mgr.resolve_equipment_name(canon_key)
        expected = meta["mapped_base_equipment"]
        if resolved != expected:
            resolve_failures.append((fname, resolved, expected))

    summary = {
        "archived_unlabeled_snapshots": archived,
        "deployed_total": total_deployed,
        "base_templates": total_deployed - variant_count,
        "variant_templates_mapped_to_base": variant_count,
        "unique_base_keys": len(groups),
        "unmapped": unmapped,
        "resolve_failures": resolve_failures,
        "gallery_total_templates": len(engine.gallery.labels),
    }
    logger.info("校验汇总: %s", json.dumps(summary, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    res = deploy()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if res["unmapped"] or res["resolve_failures"]:
        raise SystemExit(1)
