# -*- coding: utf-8 -*-
"""deep_metric/arcface_taxonomy.py — L2 闭集类目账本 + 离线模块共享工具层 (最低层, 无 deep_metric 内部依赖)。"""
from __future__ import annotations

import json
import os; import re; import time; from dataclasses import dataclass, field
from datetime import datetime; from pathlib import Path; from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from deep_metric.paths import APP_DIR, DEEP_METRIC_DIR, PROJECT_ROOT
except ImportError: from paths import APP_DIR, DEEP_METRIC_DIR, PROJECT_ROOT

WORKING_DIR = APP_DIR
GALLERY_DIR = DEEP_METRIC_DIR / "gallery"; ASSETS_DIR = DEEP_METRIC_DIR / "assets"
MODELS_DIR = DEEP_METRIC_DIR / "models"; CHAR_CATEGORY, ITEM_CATEGORY, PARTNER_CATEGORY, SPECIAL_CATEGORY, EMPTY_CATEGORY = (
    "characters", "items", "partners", "specials", "empty")
# 显式排除的 gallery 码 (历史无 alias 残留图)
EXCLUDED_CODES = {"bossck", "fcsdck", "kllck", "lcck", "mjjzck", "zbck"}
# 可点击非英雄特殊道具码 (武装箱 / 星徽盲袋 / 1~5 费聘用书)
SPECIAL_ITEM_CODES: FrozenSet[str] = frozenset({
    "jywzx", "jjwzx", "jrwzx", "gjwzx", "tqwzx", "ahajywzx", "wzx", "xhmd", "yqmh", "jywqx",
    "1fpys", "2fpys", "3fpys", "4fpys", "5fpys"})
SPECIAL_ITEM_ALIASES: FrozenSet[str] = frozenset({
    "简易武装箱", "进阶武装箱", "精锐武装箱", "高级武装箱", "特权武装箱", "阿哈·简易武装箱", "武装箱", "简易武器箱",
    "星徽秘典", "星徽盲袋", "星辉漫道", "星徽特典", "盲袋", "盲盒", "特典",
    "1费聘用书", "2费聘用书", "3费聘用书", "4费聘用书", "5费聘用书"})
_RE_VARIANT = re.compile(r"_v\d+$")

# ============================== 共享工具层 ==============================
def log(msg: str) -> None:
    """统一带时间戳的离线日志行。"""; print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def atomic_write_text(path: Path, text: str) -> None:
    """临时文件 + os.replace 原子写文本。"""; path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8"); os.replace(str(tmp), str(path))

def atomic_copy(src: Path, dst: Path) -> None:
    """临时文件 + os.replace 原子复制。"""; import shutil

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.with_name(f"{dst.name}.tmp"); shutil.copy2(str(src), str(tmp)); os.replace(str(tmp), str(dst))

def imread_unicode(path: Any, flags: int = cv2.IMREAD_UNCHANGED) -> Optional[np.ndarray]:
    """Windows 中文路径安全的图像读取 (np.fromfile + cv2.imdecode)。"""
    try: data = np.fromfile(str(path), dtype=np.uint8); return cv2.imdecode(data, flags) if data.size else None
    except Exception: return None

def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """按指定轴 L2 归一化 (float32)。"""; arr = np.asarray(x, dtype=np.float32); return arr / np.maximum(np.linalg.norm(arr, axis=axis, keepdims=True), eps)

def make_ort_session(path, provider: str = "cpu", threads: int = 8, log_severity: int = 3):
    """构建 onnxruntime 会话, 返回 (session, providers)。"""; import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads); so.inter_op_num_threads = 1; so.log_severity_level = int(log_severity); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if provider == "cuda" else ["CPUExecutionProvider"]; sess = ort.InferenceSession(str(path), so, providers=providers)
    return sess, list(sess.get_providers())

def bench_session(sess, input_name: str, shape: Sequence[int], runs: int = 30, warmup: int = 5) -> float:
    """固定 shape 单次推理的平均耗时 (ms)。"""; x = np.random.randn(*[int(v) for v in shape]).astype(np.float32)
    for _ in range(int(warmup)): sess.run(None, {input_name: x})
    t0 = time.perf_counter()
    for _ in range(int(runs)): sess.run(None, {input_name: x})
    return (time.perf_counter() - t0) / max(1, int(runs)) * 1000.0

class WorkerSeededRng:
    """torch DataLoader 多 worker 安全的确定性 RNG 基类 (子类覆写 _rng_seed_offset)。"""

    _rng_seed_offset = 7919

    def _get_rng(self) -> np.random.Generator:
        try:
            import torch.utils.data as tud

            info = tud.get_worker_info()
            wid = info.id if info is not None else 0
        except Exception: wid = 0
        if self._rng is None or self._worker_id != wid: self._rng = np.random.default_rng(self.seed + self._rng_seed_offset * wid); self._worker_id = wid
        return self._rng

# ============================== 类目账本 ==============================
def _load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def _strip_variant(stem: str) -> str:
    return _RE_VARIANT.sub("", stem)

def _list_pngs(path: Path) -> List[str]:
    return sorted(f for f in os.listdir(path) if f.lower().endswith(".png")) if path.is_dir() else []

def _rel(p: Path) -> str:
    """相对项目根目录的 posix 路径 (跨平台稳定)。"""
    try: return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError: return p.resolve().as_posix()

def resolve_view_path(rel: str) -> Path:
    """把账本中记录的相对路径还原为绝对路径 (兼容旧版 working/ -> autochess/ 回退)。"""; p = Path(rel)
    if p.is_absolute(): return p.resolve()
    cand = (PROJECT_ROOT / rel).resolve()
    if cand.exists(): return cand
    norm = str(rel).replace("\\", "/")
    if norm.startswith("working/"):
        alt = (PROJECT_ROOT / ("autochess/" + norm[len("working/"):])).resolve()
        if alt.exists(): return alt
    return cand

def is_special_clickable_code(code_or_name: object) -> bool:
    """判断码/中文名是否属于可点击非英雄道具 (specials 闭集)。"""; raw = str(code_or_name or "").strip()
    if not raw: return False
    return (_strip_variant(raw.lower()) in SPECIAL_ITEM_CODES or raw in SPECIAL_ITEM_ALIASES
            or raw.lower() in SPECIAL_ITEM_ALIASES)

@dataclass(frozen=True)
class AssetView:
    """单个训练视角 (同一身份的另一种画法/分辨率)。"""

    path: str
    kind: str                # char_low/char_high/portrait/skin/item/equip_icon/empty/partner/special
    heldout: bool = False    # True: 不进训练, 仅用于真实素材留出验证

@dataclass
class ClassEntry:
    index: int; code: str; name: str; category: str; roster_id: Optional[str]; aliases: Tuple[str, ...] = (); views: List[AssetView] = field(default_factory=list)

    def to_json(self) -> Dict[str, object]:
        return {"index": self.index, "code": self.code, "name": self.name, "category": self.category,
                "roster_id": self.roster_id, "aliases": list(self.aliases),
                "views": [{"path": v.path, "kind": v.kind, "heldout": v.heldout} for v in self.views]}

@dataclass
class Taxonomy:
    classes: List[ClassEntry]; empty_views: List[AssetView] = field(default_factory=list)

    @property
    def num_classes(self) -> int: return len(self.classes)

    @property
    def code_to_index(self) -> Dict[str, int]: return {c.code: c.index for c in self.classes}

    def class_indices(self, category: str) -> List[int]:
        return [c.index for c in self.classes if c.category == category]

    def slices(self) -> Dict[str, List[int]]:
        chars = self.class_indices(CHAR_CATEGORY); return {"characters": chars, "characters_low": list(chars), "characters_all": list(chars),
                "items": self.class_indices(ITEM_CATEGORY), "partners": self.class_indices(PARTNER_CATEGORY),
                "specials": self.class_indices(SPECIAL_CATEGORY), "empty": self.class_indices(EMPTY_CATEGORY),
                "all": list(range(self.num_classes))}

    def to_json(self) -> Dict[str, object]:
        payload: Dict[str, object] = {"num_classes": self.num_classes, "classes": [c.to_json() for c in self.classes],
                                      "category_slices": self.slices()}
        if self.empty_views:
            payload["empty_views"] = [{"path": v.path, "kind": v.kind, "heldout": v.heldout} for v in self.empty_views]
        return payload

    def save(self, path: Path) -> None:
        atomic_write_text(path, json.dumps(self.to_json(), ensure_ascii=False, indent=1))

def collect_empty_views(gallery_dir: Path = GALLERY_DIR) -> List[AssetView]:
    """收集 gallery 中所有空槽背景样本 (empty*.png), 供独立 64x64 空槽二分类头使用。"""; return [AssetView(_rel(gallery_dir / sub / fname), "empty")
            for sub in ("characters", "characters_low", "empty")
            for fname in _list_pngs(gallery_dir / sub)
            if sub == "empty" or Path(fname).stem.lower().startswith("empty")]

def _choose_primary_code(codes: Sequence[str], folder_of: Dict[str, set]) -> str:
    """同一花名册 id 的多个拼音码中选出主码 (优先出现在商店大卡目录, 其次更短)。"""
    def score(code: str) -> Tuple[int, int, str]: return (0 if "characters" in folder_of.get(code, set()) else 1, len(code), code)

    return sorted(codes, key=score)[0]

def build_taxonomy(
    gallery_dir: Path = GALLERY_DIR,
    working_dir: Path = WORKING_DIR,
    include_partners: bool = True,
    include_specials: bool = True,
    heldout_variants: bool = True,
    exclude_empty_from_closed_set: bool = True,
) -> Taxonomy:
    """扫描全部素材, 构建 61 角色 + N 装备 + 伙伴 + specials (+ 可选 empty) 的闭集账本。"""
    alias = _load_json(gallery_dir / "character_alias.json"); roster = _load_json(working_dir / "data" / "characters.json")
    name_to_roster = {str(c["name"]): str(c["id"]) for c in roster}; roster_meta = {str(c["id"]): c for c in roster}

    # 1. 角色 (同时分流 characters/characters_low 中的可点击 specials)
    folder_of: Dict[str, set] = {}
    char_views: Dict[str, List[AssetView]] = {}; code_to_roster: Dict[str, str] = {}; special_views: Dict[str, List[AssetView]] = {}; special_names: Dict[str, str] = {}

    def add_special(base: str, rel: str, held: bool) -> None:
        special_views.setdefault(base, []).append(AssetView(rel, "special", held))
        if alias.get(base): special_names[base] = str(alias[base])

    for sub, kind in (("characters", "char_high"), ("characters_low", "char_low")):
        for fname in _list_pngs(gallery_dir / sub):
            stem = Path(fname).stem
            if stem.lower().startswith("empty"): continue
            base = _strip_variant(stem)
            if base in EXCLUDED_CODES: continue
            held, rel = bool(heldout_variants and "_v2" in stem), _rel(gallery_dir / sub / fname)
            if is_special_clickable_code(base):
                if include_specials: add_special(base, rel, held)
                continue
            folder_of.setdefault(base, set()).add(sub); char_views.setdefault(base, []).append(AssetView(rel, kind, held)); rid = name_to_roster.get(alias.get(base) or "")
            if rid: code_to_roster[base] = rid

    # 2. 伙伴
    partner_views: Dict[str, List[AssetView]] = {}
    partner_names: Dict[str, str] = {}
    if include_partners:
        for fname in _list_pngs(gallery_dir / "partners"):
            partner_views.setdefault(Path(fname).stem, []).append(
                AssetView(_rel(gallery_dir / "partners" / fname), "partner"))
            partner_names[Path(fname).stem] = str(alias.get(Path(fname).stem) or Path(fname).stem)

    # 3. 官方立绘 / 皮肤视角并入角色
    portrait_dir = working_dir / "captures" / "codex_gallery" / "characters_rgba"
    id_to_codes: Dict[str, List[str]] = {}
    for code, rid in code_to_roster.items(): id_to_codes.setdefault(rid, []).append(code)
    merged: Dict[str, List[AssetView]] = {}
    for rid, codes in id_to_codes.items():
        primary = _choose_primary_code(codes, folder_of); views = [v for code in codes for v in char_views.get(code, [])]
        cn = alias.get(primary); portrait = (portrait_dir / f"{cn}.png") if cn else None
        if portrait is not None and portrait.is_file(): views.append(AssetView(_rel(portrait), "portrait"))
        merged[primary] = views
    char_views = merged

    skin_dir = working_dir / "captures" / "skin_assets"
    for fname in _list_pngs(skin_dir):
        stem = Path(fname).stem
        for suffix in ("_avatar", "_bust"):
            if not stem.endswith(suffix): continue
            code = stem[: -len(suffix)]; primary = code if code in char_views else None
            if primary is None:
                rid = code_to_roster.get(code)
                if rid and rid in id_to_codes: primary = _choose_primary_code(id_to_codes[rid], folder_of)
            if primary and primary in char_views: char_views[primary].append(AssetView(_rel(skin_dir / fname), "skin"))
            break

    # 4. 装备 (若 specials 误放于 items/ 也分流到 specials)
    item_views: Dict[str, List[AssetView]] = {}
    item_cn: Dict[str, str] = {}
    for fname in _list_pngs(gallery_dir / "items"):
        stem = Path(fname).stem; base = _strip_variant(stem)
        if base in EXCLUDED_CODES: continue
        held, rel = bool(heldout_variants and "_v2" in stem), _rel(gallery_dir / "items" / fname)
        if is_special_clickable_code(base):
            if include_specials: add_special(base, rel, held)
            continue
        item_views.setdefault(base, []).append(AssetView(rel, "item", held))
        if alias.get(base): item_cn[base] = str(alias[base])

    # 4b. gallery/specials 目录独立补充 (星徽盲袋 / 1~5 费聘用书 / 武装箱)
    if include_specials:
        for fname in _list_pngs(gallery_dir / "specials"):
            base = _strip_variant(Path(fname).stem)
            if base not in EXCLUDED_CODES: add_special(base, _rel(gallery_dir / "specials" / fname), bool(heldout_variants and "_v2" in Path(fname).stem))

    icon_dir = working_dir / "captures" / "codex_equipment_raw" / "icons"
    if icon_dir.is_dir():
        available = {Path(f).stem: f for f in _list_pngs(icon_dir)}
        for bucket, views in ((item_cn, item_views), (special_names, special_views)):
            for base, cn in bucket.items():
                if available.get(cn): views[base].append(AssetView(_rel(icon_dir / available[cn]), "equip_icon" if views is item_views else "special"))

    # 5. 空槽视角 (v2 架构默认从闭集拆出, 供独立空槽头使用)
    empty_views = collect_empty_views(gallery_dir)

    # 6. 组装闭集
    entries: List[ClassEntry] = []

    def add(code: str, name: str, category: str, roster_id: Optional[str], aliases: Sequence[str], views: List[AssetView]) -> None:
        entries.append(ClassEntry(len(entries), code, name, category, roster_id, tuple(sorted({a for a in aliases if a})), views))

    for rid in sorted(roster_meta):
        codes = sorted(id_to_codes.get(rid, []))
        if not codes: continue
        primary, meta = _choose_primary_code(codes, folder_of), roster_meta[rid]; name = str(meta.get("name") or primary)
        add(primary, name, CHAR_CATEGORY, rid, list(codes) + [name], char_views.get(primary, []))
    for code in sorted(item_views): add(code, str(item_cn.get(code) or code), ITEM_CATEGORY, None, [code, str(item_cn.get(code) or "")], item_views[code])
    for code in sorted(partner_views):
        add(code, str(partner_names.get(code) or code), PARTNER_CATEGORY, None,
            [code, str(partner_names.get(code) or "")], partner_views[code])
    if include_specials:
        for code in sorted(special_views): disp = str(special_names.get(code) or alias.get(code) or code); add(code, disp, SPECIAL_CATEGORY, None, [code, disp], special_views[code])
    if not exclude_empty_from_closed_set: add("empty", "空槽", EMPTY_CATEGORY, None, ["empty", "空"], empty_views)
    return Taxonomy(classes=entries, empty_views=empty_views)

def load_or_build_taxonomy(path: Optional[Path] = None, **kwargs) -> Taxonomy:
    """加载已落盘账本 (兼容旧版 179 类含 empty 账本), 不存在则构建并落盘。"""; path = Path(path) if path else (MODELS_DIR / "class_index.json")
    if not path.is_file(): tax = build_taxonomy(**kwargs); tax.save(path); return tax
    data = _load_json(path); classes = [ClassEntry(int(c["index"]), str(c["code"]), str(c.get("name") or c["code"]), str(c["category"]),
                          c.get("roster_id"), tuple(c.get("aliases") or ()),
                          [AssetView(v["path"], v["kind"], bool(v.get("heldout"))) for v in c.get("views", [])])
               for c in data["classes"]]
    raw_empty = [AssetView(v["path"], v["kind"], bool(v.get("heldout"))) for v in (data.get("empty_views") or [])]
    if not raw_empty: raw_empty = [v for c in classes if c.category == EMPTY_CATEGORY for v in c.views]
    if not raw_empty: raw_empty = collect_empty_views(GALLERY_DIR)
    return Taxonomy(classes=classes, empty_views=raw_empty)

def taxonomy_summary(tax: Taxonomy) -> Dict[str, object]:
    """统计各类目数量与视角覆盖率, 供训练脚本打印/落盘。"""; from collections import Counter

    per_cat = Counter(c.category for c in tax.classes)
    views = Counter(v.kind for c in tax.classes for v in c.views); return {"num_classes": tax.num_classes, "per_category": dict(per_cat), "views_per_kind": dict(views),
            "heldout_views": sum(1 for c in tax.classes for v in c.views if v.heldout),
            "classes_without_assets": sum(1 for c in tax.classes if not c.views),
            "views_total": int(sum(views.values())), "empty_views_pool": len(tax.empty_views)}

__all__ = [
    "APP_DIR", "DEEP_METRIC_DIR", "PROJECT_ROOT", "WORKING_DIR", "GALLERY_DIR", "ASSETS_DIR", "MODELS_DIR",
    "CHAR_CATEGORY", "ITEM_CATEGORY", "PARTNER_CATEGORY", "SPECIAL_CATEGORY", "EMPTY_CATEGORY",
    "EXCLUDED_CODES", "SPECIAL_ITEM_CODES", "SPECIAL_ITEM_ALIASES", "AssetView", "ClassEntry", "Taxonomy",
    "build_taxonomy", "load_or_build_taxonomy", "taxonomy_summary", "collect_empty_views", "resolve_view_path",
    "is_special_clickable_code", "log", "atomic_write_text", "atomic_copy", "imread_unicode", "l2_normalize",
    "make_ort_session", "bench_session", "WorkerSeededRng",
]

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="构建/检验 L2 ArcFace 类目账本")
    ap.add_argument("--out", default=str(DEEP_METRIC_DIR / "runs" / "arcface_v2_candidate" / "class_index.json"))
    ap.add_argument("--include-empty", action="store_true", help="将 empty 保留在闭集内 (v1 兼容模式)"); args = ap.parse_args()
    tax = build_taxonomy(exclude_empty_from_closed_set=not args.include_empty); tax.save(Path(args.out)); print(json.dumps(taxonomy_summary(tax), ensure_ascii=False, indent=2))
    for c in tax.classes:
        if c.category == CHAR_CATEGORY and "portrait" not in {v.kind for v in c.views}: print("NO PORTRAIT:", c.code, c.name, sorted({v.kind for v in c.views}))
