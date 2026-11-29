# -*- coding: utf-8 -*-
"""
deep_metric/arcface_taxonomy.py
==============================
L2 闭集 ArcFace 槽位分类模型的【类目账本】(Class Taxonomy)。

数据来源(只读引用, 不修改 autochess/ 下任何文件):
  * YOLO/deep_metric/gallery/characters/*.png      : 商店大卡 (slot_shop)
  * YOLO/deep_metric/gallery/characters_low/*.png  : 棋盘/备战席小卡 (slot_front/slot_bench)
  * YOLO/deep_metric/gallery/items/*.png           : 装备图标 (slot_item)
  * YOLO/deep_metric/gallery/partners/*.png        : 奇遇伙伴卡
  * YOLO/deep_metric/gallery/specials/*.png        : 可点击非英雄道具 (武装箱/盲袋/聘用书)
  * autochess/captures/codex_gallery/characters_rgba : 61 张官方立绘 (160x160 RGBA)
  * autochess/captures/codex_equipment_raw/icons     : 官方装备图标 (147x147)
  * autochess/captures/skin_assets                   : 角色头像/半身像补充视角
  * autochess/data/character_alias.json              : 拼音码 -> 中文名
  * autochess/data/characters.json                   : 61 名 S2 角色花名册
  * autochess/data/equipment.json                    : 装备表 (名称 -> 官方图标)

规范化规则:
  1. 角色: gallery 码 -> alias 中文名 -> characters.json 的 C01..C61 花名册 id;
     同一 id 的多个码 (dh/dhyy, be/be1, ls/shen) 合并为同一类;
  2. 装备: 去掉 _v2/_v3 变体后缀后的 base code 作为类名;
  3. specials (可点击非英雄道具): jjwzx/jywzx/xhmd/1~5fpys 等移出排除表并归入独立闭集切片
     category_slices['specials'], 命中后直接打标 is_clickable_box=True, 严禁写入英雄台账;
  4. v2 默认 exclude_empty_from_closed_set=True (empty 拆入独立 64x64 空槽二分类头),
     同时 load_or_build_taxonomy 100% 兼容旧版含 empty 的 179 类 class_index.json;
  5. 无 alias 的历史残留图 (bossck/fcsdck/kllck/lcck/mjjzck/zbck) 不进入闭集。
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

try:
    from deep_metric.paths import APP_DIR, DEEP_METRIC_DIR, PROJECT_ROOT
except ImportError:
    from paths import APP_DIR, DEEP_METRIC_DIR, PROJECT_ROOT

WORKING_DIR = APP_DIR
GALLERY_DIR = DEEP_METRIC_DIR / "gallery"
ASSETS_DIR = DEEP_METRIC_DIR / "assets"
MODELS_DIR = DEEP_METRIC_DIR / "models"

CHAR_CATEGORY = "characters"
ITEM_CATEGORY = "items"
PARTNER_CATEGORY = "partners"
SPECIAL_CATEGORY = "specials"
EMPTY_CATEGORY = "empty"

# 显式排除的 gallery 码(历史无 alias 残留图; 武装箱/盲袋/聘用书已移出并纳入 specials 闭集)
EXCLUDED_CODES = {"bossck", "fcsdck", "kllck", "lcck", "mjjzck", "zbck"}

# 可点击非英雄特殊道具码 (武装箱 / 星徽盲袋 / 1~5 费聘用书)
SPECIAL_ITEM_CODES: FrozenSet[str] = frozenset({
    "jywzx",
    "jjwzx",
    "jrwzx",
    "gjwzx",
    "tqwzx",
    "ahajywzx",
    "wzx",
    "xhmd",
    "yqmh",
    "jywqx",
    "1fpys",
    "2fpys",
    "3fpys",
    "4fpys",
    "5fpys",
})

SPECIAL_ITEM_ALIASES: FrozenSet[str] = frozenset({
    "简易武装箱",
    "进阶武装箱",
    "精锐武装箱",
    "高级武装箱",
    "特权武装箱",
    "阿哈·简易武装箱",
    "武装箱",
    "简易武器箱",
    "星徽秘典",
    "星徽盲袋",
    "星辉漫道",
    "星徽特典",
    "盲袋",
    "盲盒",
    "特典",
    "1费聘用书",
    "2费聘用书",
    "3费聘用书",
    "4费聘用书",
    "5费聘用书",
})

_RE_VARIANT = re.compile(r"_v\d+$")


def is_special_clickable_code(code_or_name: object) -> bool:
    """判断码/中文名是否属于可点击非英雄道具 (specials 闭集)。"""
    raw = str(code_or_name or "").strip()
    if not raw:
        return False
    low = _strip_variant(raw.lower())
    if low in SPECIAL_ITEM_CODES:
        return True
    if raw in SPECIAL_ITEM_ALIASES or raw.lower() in SPECIAL_ITEM_ALIASES:
        return True
    return False


@dataclass(frozen=True)
class AssetView:
    """单个训练视角(同一身份的另一种画法/分辨率)。"""
    path: str
    kind: str                 # char_low / char_high / portrait / skin / item / equip_icon / empty / partner / special
    heldout: bool = False     # True: 不进训练, 仅用于真实素材留出验证


@dataclass
class ClassEntry:
    index: int
    code: str
    name: str
    category: str
    roster_id: Optional[str]
    aliases: Tuple[str, ...] = ()
    views: List[AssetView] = field(default_factory=list)

    def to_json(self) -> Dict[str, object]:
        return {
            "index": self.index,
            "code": self.code,
            "name": self.name,
            "category": self.category,
            "roster_id": self.roster_id,
            "aliases": list(self.aliases),
            "views": [{"path": v.path, "kind": v.kind, "heldout": v.heldout} for v in self.views],
        }


@dataclass
class Taxonomy:
    classes: List[ClassEntry]
    empty_views: List[AssetView] = field(default_factory=list)

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def code_to_index(self) -> Dict[str, int]:
        return {c.code: c.index for c in self.classes}

    def class_indices(self, category: str) -> List[int]:
        return [c.index for c in self.classes if c.category == category]

    def slices(self) -> Dict[str, List[int]]:
        chars = self.class_indices(CHAR_CATEGORY)
        items = self.class_indices(ITEM_CATEGORY)
        partners = self.class_indices(PARTNER_CATEGORY)
        specials = self.class_indices(SPECIAL_CATEGORY)
        empty = self.class_indices(EMPTY_CATEGORY)
        return {
            "characters": chars,
            "characters_low": list(chars),   # 高/低分辨率角色卡共用同一套 61 类
            "characters_all": list(chars),
            "items": items,
            "partners": partners,
            "specials": specials,
            "empty": empty,
            "all": list(range(self.num_classes)),
        }

    def to_json(self) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "num_classes": self.num_classes,
            "classes": [c.to_json() for c in self.classes],
            "category_slices": self.slices(),
        }
        if self.empty_views:
            payload["empty_views"] = [{"path": v.path, "kind": v.kind, "heldout": v.heldout} for v in self.empty_views]
        return payload

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_json(), fh, ensure_ascii=False, indent=1)


def _load_json(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _strip_variant(stem: str) -> str:
    return _RE_VARIANT.sub("", stem)


def _list_pngs(path: Path) -> List[str]:
    if not path.is_dir():
        return []
    return sorted(f for f in os.listdir(path) if f.lower().endswith(".png"))


def _rel(p: Path) -> str:
    """相对项目根目录的 posix 路径(跨平台稳定, 统一存 A:/StarRailAutoChess 下的相对路径)。"""
    try:
        return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def resolve_view_path(rel: str) -> Path:
    """把账本中记录的相对路径还原为绝对路径（兼容旧版 working/ -> autochess/ 重命名回退）。"""
    p = Path(rel)
    if p.is_absolute():
        return p.resolve()
    cand = (PROJECT_ROOT / rel).resolve()
    if cand.exists():
        return cand
    norm = str(rel).replace("\\", "/")
    if norm.startswith("working/"):
        alt = (PROJECT_ROOT / ("autochess/" + norm[len("working/"):])).resolve()
        if alt.exists():
            return alt
    return cand


def collect_empty_views(gallery_dir: Path = GALLERY_DIR) -> List[AssetView]:
    """收集 gallery 中所有空槽背景样本 (empty*.png)，供独立 64x64 空槽二分类头使用。"""
    empty_views: List[AssetView] = []
    for sub in ("characters", "characters_low", "empty"):
        for fname in _list_pngs(gallery_dir / sub):
            if sub == "empty" or Path(fname).stem.lower().startswith("empty"):
                empty_views.append(AssetView(_rel(gallery_dir / sub / fname), "empty"))
    return empty_views


def _choose_primary_code(codes: Sequence[str], folder_of: Dict[str, set]) -> str:
    """同一花名册 id 的多个拼音码中选出主码(优先出现在商店大卡目录, 其次更短)。"""
    def score(code: str) -> Tuple[int, int, str]:
        folders = folder_of.get(code, set())
        has_high = 0 if "characters" in folders else 1
        return (has_high, len(code), code)
    return sorted(codes, key=score)[0]


def build_taxonomy(
    gallery_dir: Path = GALLERY_DIR,
    working_dir: Path = WORKING_DIR,
    include_partners: bool = True,
    include_specials: bool = True,
    heldout_variants: bool = True,
    exclude_empty_from_closed_set: bool = True,
) -> Taxonomy:
    """扫描全部素材, 构建 61 角色 + N 装备 + 11 伙伴 + specials (+ 可选 empty) 的闭集账本。"""
    alias = _load_json(gallery_dir / "character_alias.json")
    roster = _load_json(working_dir / "data" / "characters.json")
    name_to_roster = {str(c["name"]): str(c["id"]) for c in roster}
    roster_meta = {str(c["id"]): c for c in roster}

    # ---------- 1. 角色 (同时分流 characters/characters_low 中的可点击 specials) ----------
    folder_of: Dict[str, set] = {}
    char_views: Dict[str, List[AssetView]] = {}
    code_to_roster: Dict[str, str] = {}
    special_views: Dict[str, List[AssetView]] = {}
    special_names: Dict[str, str] = {}
    for sub, kind in (("characters", "char_high"), ("characters_low", "char_low")):
        for fname in _list_pngs(gallery_dir / sub):
            stem = Path(fname).stem
            if stem.lower().startswith("empty"):
                continue
            base = _strip_variant(stem)
            if base in EXCLUDED_CODES:
                continue
            held = bool(heldout_variants and "_v2" in stem)
            if is_special_clickable_code(base):
                if include_specials:
                    special_views.setdefault(base, []).append(AssetView(_rel(gallery_dir / sub / fname), "special", held))
                    cn_sp = alias.get(base)
                    if cn_sp:
                        special_names[base] = str(cn_sp)
                continue
            folder_of.setdefault(base, set()).add(sub)
            char_views.setdefault(base, []).append(AssetView(_rel(gallery_dir / sub / fname), kind, held))
            cn = alias.get(base)
            rid = name_to_roster.get(cn) if cn else None
            if rid:
                code_to_roster[base] = rid

    # ---------- 2. 伙伴 ----------
    partner_views: Dict[str, List[AssetView]] = {}
    partner_names: Dict[str, str] = {}
    if include_partners:
        for fname in _list_pngs(gallery_dir / "partners"):
            stem = Path(fname).stem
            partner_views.setdefault(stem, []).append(AssetView(_rel(gallery_dir / "partners" / fname), "partner"))
            partner_names[stem] = str(alias.get(stem) or stem)

    # ---------- 3. 官方立绘 / 皮肤视角并入角色 ----------
    portrait_dir = working_dir / "captures" / "codex_gallery" / "characters_rgba"
    id_to_codes: Dict[str, List[str]] = {}
    for code, rid in code_to_roster.items():
        id_to_codes.setdefault(rid, []).append(code)

    merged_views: Dict[str, List[AssetView]] = {}
    for rid, codes in id_to_codes.items():
        primary = _choose_primary_code(codes, folder_of)
        views: List[AssetView] = []
        for code in codes:
            views.extend(char_views.get(code, []))
        cn = alias.get(primary)
        portrait = (portrait_dir / f"{cn}.png") if cn else None
        if portrait is not None and portrait.is_file():
            views.append(AssetView(_rel(portrait), "portrait"))
        merged_views[primary] = views
    char_views = merged_views

    skin_dir = working_dir / "captures" / "skin_assets"
    for fname in _list_pngs(skin_dir):
        stem = Path(fname).stem
        for suffix in ("_avatar", "_bust"):
            if stem.endswith(suffix):
                code = stem[: -len(suffix)]
                primary = code if code in char_views else None
                if primary is None:
                    rid = code_to_roster.get(code)
                    if rid and rid in id_to_codes:
                        primary = _choose_primary_code(id_to_codes[rid], folder_of)
                if primary and primary in char_views:
                    char_views[primary].append(AssetView(_rel(skin_dir / fname), "skin"))
                break

    # ---------- 4. 装备 (若 specials 误放于 items/ 也分流到 specials) ----------
    item_views: Dict[str, List[AssetView]] = {}
    item_cn: Dict[str, str] = {}
    for fname in _list_pngs(gallery_dir / "items"):
        stem = Path(fname).stem
        base = _strip_variant(stem)
        if base in EXCLUDED_CODES:
            continue
        held = bool(heldout_variants and "_v2" in stem)
        if is_special_clickable_code(base):
            if include_specials:
                special_views.setdefault(base, []).append(AssetView(_rel(gallery_dir / "items" / fname), "special", held))
                cn_sp = alias.get(base)
                if cn_sp:
                    special_names[base] = str(cn_sp)
            continue
        item_views.setdefault(base, []).append(AssetView(_rel(gallery_dir / "items" / fname), "item", held))
        cn = alias.get(base)
        if cn:
            item_cn[base] = cn

    # ---------- 4b. gallery/specials 目录独立补充 (星徽盲袋 / 1~5 费聘用书 / 武装箱) ----------
    if include_specials:
        for fname in _list_pngs(gallery_dir / "specials"):
            stem = Path(fname).stem
            base = _strip_variant(stem)
            if base in EXCLUDED_CODES:
                continue
            held = bool(heldout_variants and "_v2" in stem)
            special_views.setdefault(base, []).append(AssetView(_rel(gallery_dir / "specials" / fname), "special", held))
            cn_sp = alias.get(base)
            if cn_sp:
                special_names[base] = str(cn_sp)

    icon_dir = working_dir / "captures" / "codex_equipment_raw" / "icons"
    if icon_dir.is_dir():
        available = {Path(f).stem: f for f in _list_pngs(icon_dir)}
        for base, cn in item_cn.items():
            fname = available.get(cn)
            if fname:
                item_views[base].append(AssetView(_rel(icon_dir / fname), "equip_icon"))
        for base, cn in special_names.items():
            fname = available.get(cn)
            if fname:
                special_views[base].append(AssetView(_rel(icon_dir / fname), "special"))

    # ---------- 5. 空槽视角 (v2 架构默认从闭集拆出，供独立空槽头使用) ----------
    empty_views = collect_empty_views(gallery_dir)

    # ---------- 6. 组装闭集 ----------
    entries: List[ClassEntry] = []
    idx = 0
    for rid in sorted(roster_meta):
        codes = sorted(id_to_codes.get(rid, []))
        if not codes:
            continue
        primary = _choose_primary_code(codes, folder_of)
        meta = roster_meta[rid]
        entries.append(
            ClassEntry(
                index=idx,
                code=primary,
                name=str(meta.get("name") or primary),
                category=CHAR_CATEGORY,
                roster_id=rid,
                aliases=tuple(sorted(set(codes) | {str(meta.get("name") or "")} - {""})),
                views=char_views.get(primary, []),
            )
        )
        idx += 1
    for code in sorted(item_views):
        entries.append(
            ClassEntry(
                index=idx,
                code=code,
                name=str(item_cn.get(code) or code),
                category=ITEM_CATEGORY,
                roster_id=None,
                aliases=tuple(sorted({code, str(item_cn.get(code) or "")} - {""})),
                views=item_views[code],
            )
        )
        idx += 1
    for code in sorted(partner_views):
        entries.append(
            ClassEntry(
                index=idx,
                code=code,
                name=str(partner_names.get(code) or code),
                category=PARTNER_CATEGORY,
                roster_id=None,
                aliases=tuple(sorted({code, str(partner_names.get(code) or "")} - {""})),
                views=partner_views[code],
            )
        )
        idx += 1
    if include_specials:
        for code in sorted(special_views):
            disp = str(special_names.get(code) or alias.get(code) or code)
            entries.append(
                ClassEntry(
                    index=idx,
                    code=code,
                    name=disp,
                    category=SPECIAL_CATEGORY,
                    roster_id=None,
                    aliases=tuple(sorted({code, disp} - {""})),
                    views=special_views[code],
                )
            )
            idx += 1
    if not exclude_empty_from_closed_set:
        entries.append(
            ClassEntry(
                index=idx,
                code="empty",
                name="空槽",
                category=EMPTY_CATEGORY,
                roster_id=None,
                aliases=("empty", "空"),
                views=empty_views,
            )
        )
    return Taxonomy(classes=entries, empty_views=empty_views)


def load_or_build_taxonomy(path: Optional[Path] = None, **kwargs) -> Taxonomy:
    """加载已落盘的账本(用于评测与训练保持完全一致的类序; 兼容旧版 179 类含 empty 账本)。"""
    path = Path(path) if path else (MODELS_DIR / "class_index.json")
    if path.is_file():
        data = _load_json(path)
        classes = []
        for c in data["classes"]:
            classes.append(
                ClassEntry(
                    index=int(c["index"]),
                    code=str(c["code"]),
                    name=str(c.get("name") or c["code"]),
                    category=str(c["category"]),
                    roster_id=c.get("roster_id"),
                    aliases=tuple(c.get("aliases") or ()),
                    views=[AssetView(v["path"], v["kind"], bool(v.get("heldout"))) for v in c.get("views", [])],
                )
            )
        raw_empty = [
            AssetView(v["path"], v["kind"], bool(v.get("heldout")))
            for v in (data.get("empty_views") or [])
        ]
        if not raw_empty:
            raw_empty = [v for c in classes if c.category == EMPTY_CATEGORY for v in c.views]
        if not raw_empty:
            raw_empty = collect_empty_views(GALLERY_DIR)
        return Taxonomy(classes=classes, empty_views=raw_empty)
    tax = build_taxonomy(**kwargs)
    tax.save(path)
    return tax


def taxonomy_summary(tax: Taxonomy) -> Dict[str, object]:
    """统计各类目数量与视角覆盖率, 供训练脚本打印/落盘。"""
    from collections import Counter

    per_cat = Counter(c.category for c in tax.classes)
    views = Counter()
    heldout = 0
    empty_views = 0
    for c in tax.classes:
        for v in c.views:
            views[v.kind] += 1
            if v.heldout:
                heldout += 1
        if not c.views:
            empty_views += 1
    return {
        "num_classes": tax.num_classes,
        "per_category": dict(per_cat),
        "views_per_kind": dict(views),
        "heldout_views": heldout,
        "classes_without_assets": empty_views,
        "views_total": int(sum(views.values())),
        "empty_views_pool": len(tax.empty_views),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="构建/检验 L2 ArcFace 类目账本")
    ap.add_argument("--out", default=str(DEEP_METRIC_DIR / "runs" / "arcface_v2_candidate" / "class_index.json"))
    ap.add_argument("--include-empty", action="store_true", help="将 empty 保留在闭集内 (v1 兼容模式)")
    args = ap.parse_args()
    tax = build_taxonomy(exclude_empty_from_closed_set=not args.include_empty)
    tax.save(Path(args.out))
    print(json.dumps(taxonomy_summary(tax), ensure_ascii=False, indent=2))
    for c in tax.classes:
        if c.category != CHAR_CATEGORY:
            continue
        kinds = sorted({v.kind for v in c.views})
        if "portrait" not in kinds:
            print("NO PORTRAIT:", c.code, c.name, kinds)
