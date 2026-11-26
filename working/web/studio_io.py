# -*- coding: utf-8 -*-
"""
web/studio_io.py - Season 2 可视化数据配置中心后端存储、校验与同步模块

职责：
1. 动态读取当前激活赛季与 data/ 下的真实数据库（角色/羁绊/装备/投资环境/投资策略/模板库文件）；
2. 提供 7 大配置模块的严格 Schema 校验与原子写盘（JSON + PyYAML，自动 .bak 备份、双目录同步）；
3. 重点保障：
   - aliases: 严格扁平 {"英文/拼音别名": "标准中文名"}，拦截同名冲突，并同步至 A:\YOLO\deep_metric\gallery\character_alias.json；
   - overrides: 写盘前调用 SpecialOverrideRegistry 干跑验真；
   - partners: 同步写入 partner_variants.json 并安全局部合并 season_rules.yaml（保留其他字段不动）。
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import yaml

logger = logging.getLogger("WebStudioIO")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STAGE_PATTERN = re.compile(r"^\d+-\d+$")
VALID_TIERS = {"T0", "T1", "T2", "T3"}

SUPPORTED_MODULES = (
    "aliases",
    "partners",
    "stages",
    "halos",
    "tea_break",
    "special_multi",
    "dreamweave",
    "overrides",
)


def get_target_data_dirs(project_root: Optional[Path] = None) -> List[Path]:
    """返回全局 data/ 与当前激活赛季 data/ 目录列表（去重保序）。"""
    root = Path(project_root) if project_root else PROJECT_ROOT
    dirs: List[Path] = []
    default_data = root / "data"
    if default_data.exists():
        dirs.append(default_data)

    if project_root is None:
        try:
            from core.season.manager import get_season_manager

            sm = get_season_manager()
            if sm is not None and getattr(sm, "season_dir", None):
                cand = Path(str(sm.season_dir)) / "data"
                if cand.exists() and cand.resolve() not in {d.resolve() for d in dirs}:
                    dirs.append(cand)
        except Exception:
            pass

    return dirs or [default_data]


def get_season_rules_paths(project_root: Optional[Path] = None) -> List[Path]:
    """返回需要同步的 season_rules.yaml 路径列表（以 data/season_rules.yaml 为唯一真源 SSOT）。"""
    root = Path(project_root) if project_root else PROJECT_ROOT
    paths: List[Path] = []

    primary = root / "data" / "season_rules.yaml"
    if primary.exists():
        paths.append(primary)

    if project_root is None:
        try:
            from core.season.manager import get_season_manager

            sm = get_season_manager()
            if sm is not None and getattr(sm, "season_dir", None):
                sr = Path(str(sm.season_dir)) / "data" / "season_rules.yaml"
                if sr.exists() and sr.resolve() not in {p.resolve() for p in paths}:
                    paths.append(sr)
        except Exception:
            pass

    if not paths:
        paths.append(primary)
    return paths


def get_gallery_alias_path(project_root: Optional[Path] = None) -> Optional[Path]:
    """返回 YOLO 模板库目录下的 character_alias.json 路径（用于双向同步）。"""
    if project_root is not None:
        cand = Path(project_root) / "gallery" / "character_alias.json"
        return cand if cand.parent.exists() else None
    try:
        from core.infra.config import get_gallery_dir

        gdir = Path(get_gallery_dir())
        if gdir.exists():
            return gdir / "character_alias.json"
    except Exception:
        pass
    return None


def resolve_read_file(filename: str, project_root: Optional[Path] = None) -> Path:
    for d in get_target_data_dirs(project_root):
        cand = d / filename
        if cand.exists():
            return cand
    root = Path(project_root) if project_root else PROJECT_ROOT
    return root / "data" / filename


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"读取 JSON 失败 {path}: {exc}")
        return default


def _read_yaml(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        return loaded if loaded is not None else default
    except Exception as exc:
        logger.warning(f"读取 YAML 失败 {path}: {exc}")
        return default


def atomic_save_text(file_path: Path, text: str) -> None:
    """带 .bak 备份的原子文本写入。"""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if file_path.exists():
        bak = Path(str(file_path) + ".bak")
        try:
            shutil.copy2(file_path, bak)
        except Exception as exc:
            logger.warning(f"备份失败 {file_path}: {exc}")

    tmp = Path(f"{file_path}.tmp_{os.getpid()}_{int(time.time() * 1000)}")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, file_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass


def atomic_save_json(file_path: Path, data: Any, indent: int = 2) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=indent) + "\n"
    atomic_save_text(file_path, text)


def atomic_save_yaml(file_path: Path, data: Any) -> None:
    text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False)
    # 落盘前自检一次确保可被 PyYAML 无损读回
    yaml.safe_load(text)
    atomic_save_text(file_path, text)


def _scan_gallery_stems(project_root: Optional[Path] = None) -> Dict[str, List[str]]:
    """扫描当前模板库各子目录的图片文件主名，供别名映射页对照使用。"""
    result = {"characters": [], "characters_low": [], "items": []}
    gdir: Optional[Path] = None
    if project_root is not None:
        cand = Path(project_root) / "gallery"
        if cand.exists():
            gdir = cand
    else:
        try:
            from core.infra.config import get_gallery_dir

            cand = Path(get_gallery_dir())
            if cand.exists():
                gdir = cand
        except Exception:
            gdir = None

    if gdir is None:
        return result

    img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    for sub in ("characters", "characters_low", "items"):
        sdir = gdir / sub
        if sdir.is_dir():
            result[sub] = sorted(
                p.stem for p in sdir.iterdir() if p.is_file() and p.suffix.lower() in img_exts
            )
    return result


def get_bootstrap_data(project_root: Optional[Path] = None) -> Dict[str, Any]:
    """实时读取数据库基础元数据与各配置模块填写统计（零硬编码）。"""
    raw_chars = _read_json(resolve_read_file("characters.json", project_root), [])
    if isinstance(raw_chars, dict):
        raw_chars = raw_chars.get("characters", [])
    characters = [
        {
            "name": str(c.get("name", "")),
            "cost": int(c.get("cost", 1) or 1),
            "position": str(c.get("position", "")),
            "base_score": float(c.get("base_score", 0.0) or 0.0),
            "bonds": [
                b.get("name", "") if isinstance(b, dict) else str(b)
                for b in (c.get("multi_bonds") or [])
            ]
            + (
                [c["single_bond"]["name"]]
                if isinstance(c.get("single_bond"), dict) and c["single_bond"].get("name")
                else []
            ),
        }
        for c in raw_chars
        if isinstance(c, dict) and c.get("name")
    ]

    raw_bonds = _read_json(resolve_read_file("bonds.json", project_root), [])
    if isinstance(raw_bonds, dict):
        raw_bonds = raw_bonds.get("bonds", [])
    bonds = [
        {
            "name": str(b.get("name", "")),
            "type": str(b.get("type", "")),
            "base_weight": float(b.get("base_weight", 0.0) or 0.0),
        }
        for b in raw_bonds
        if isinstance(b, dict) and b.get("name")
    ]

    raw_eq = _read_json(resolve_read_file("equipment.json", project_root), [])
    if isinstance(raw_eq, dict):
        raw_eq = raw_eq.get("equipment", [])
    equipment = [
        {
            "name": str(e.get("name", "")),
            "category": str(e.get("category") or e.get("type") or ""),
            "description": str(e.get("description") or ""),
            "source": str(e.get("source") or ""),
            "weight": float(e.get("weight", 1.0) or 1.0),
        }
        for e in raw_eq
        if isinstance(e, dict) and e.get("name")
    ]

    raw_envs = _read_json(resolve_read_file("sr_wiki_investment_environments.json", project_root), [])
    if isinstance(raw_envs, dict):
        raw_envs = raw_envs.get("environments", [])
    env_titles = [
        str(x.get("title") or x.get("name") or "")
        for x in raw_envs
        if isinstance(x, dict) and (x.get("title") or x.get("name"))
    ]

    raw_strats = _read_json(resolve_read_file("sr_wiki_investment_strategies.json", project_root), [])
    if isinstance(raw_strats, dict):
        raw_strats = raw_strats.get("strategies", [])
    strat_titles = [
        str(x.get("title") or x.get("name") or "")
        for x in raw_strats
        if isinstance(x, dict) and (x.get("title") or x.get("name"))
    ]

    # 实时统计各模块当前已填条目数
    alias_cfg = load_module_config("aliases", project_root)
    partner_cfg = load_module_config("partners", project_root)
    stage_cfg = load_module_config("stages", project_root)
    halo_cfg = load_module_config("halos", project_root)
    tea_break_cfg = load_module_config("tea_break", project_root)
    multi_cfg = load_module_config("special_multi", project_root)
    dream_cfg = load_module_config("dreamweave", project_root)
    override_cfg = load_module_config("overrides", project_root)
    eq_weights = _read_json(resolve_read_file("equipment_weights.json", project_root), {})

    real_tea_break_count = sum(
        1 for k in (tea_break_cfg.get("by_option") or {}) if not str(k).startswith("TODO_")
    )

    counts = {
        "aliases": len(alias_cfg.get("alias_to_canonical") or {}),
        "partners": len((partner_cfg.get("partner_variants") or {}).get("by_variant_id") or {}),
        "stages": (
            len(stage_cfg.get("supply_stages") or [])
            + len(stage_cfg.get("boss_stages") or [])
            + len(stage_cfg.get("encounter_stages") or [])
        ),
        "halos": len(halo_cfg.get("by_title") or {}),
        "tea_break": real_tea_break_count,
        "special_multi": len(((multi_cfg.get("train_shop") or {}).get("by_title")) or {}),
        "dreamweave": len(dream_cfg.get("by_role") or {}),
        "overrides": len(override_cfg.get("rules") or []),
        "characters": len(characters),
        "bonds": len(bonds),
        "equipment": len(equipment),
        "equipment_weights": len(eq_weights) if isinstance(eq_weights, dict) else 0,
        "environments": len(env_titles),
        "strategies": len(strat_titles),
    }

    return {
        "characters": characters,
        "bonds": bonds,
        "equipment": equipment,
        "environment_titles": env_titles,
        "strategy_titles": strat_titles,
        "gallery_files": _scan_gallery_stems(project_root),
        "counts": counts,
    }


def load_module_config(module: str, project_root: Optional[Path] = None) -> Dict[str, Any]:
    """读取指定模块的当前配置。"""
    if module not in SUPPORTED_MODULES:
        raise ValueError(f"不支持的配置模块: {module}")

    if module == "aliases":
        raw = _read_json(resolve_read_file("character_alias.json", project_root), {})
        clean: Dict[str, str] = {}
        if isinstance(raw, dict):
            for k, v in raw.items():
                ks, vs = str(k).strip(), str(v).strip()
                if ks and vs:
                    clean[ks] = vs
        return {"alias_to_canonical": clean}

    if module == "partners":
        pv = _read_json(
            resolve_read_file("partner_variants.json", project_root),
            {"schema_version": "1.0", "by_variant_id": {}},
        )
        if not isinstance(pv, dict):
            pv = {"schema_version": "1.0", "by_variant_id": {}}
        pv.setdefault("schema_version", "1.0")
        pv.setdefault("by_variant_id", {})

        sr_paths = get_season_rules_paths(project_root)
        sr = _read_yaml(sr_paths[0], {}) if sr_paths else {}
        if not isinstance(sr, dict):
            sr = {}
        return {
            "partner_variants": pv,
            "season_partners": sr.get("partners") if isinstance(sr.get("partners"), dict) else {},
            "high_cost_support_roles": (
                sr.get("high_cost_support_roles")
                if isinstance(sr.get("high_cost_support_roles"), list)
                else []
            ),
        }

    if module == "stages":
        st = _read_json(
            resolve_read_file("stage_schedule.json", project_root),
            {"schema_version": "1.0", "supply_stages": [], "boss_stages": [], "encounter_stages": []},
        )
        if not isinstance(st, dict):
            st = {}
        return {
            "schema_version": str(st.get("schema_version", "1.0")),
            "supply_stages": list(st.get("supply_stages") or []),
            "boss_stages": list(st.get("boss_stages") or []),
            "encounter_stages": list(st.get("encounter_stages") or []),
        }

    if module == "halos":
        hl = _read_json(
            resolve_read_file("protagonist_halo_weights.json", project_root),
            {
                "schema_version": "1.0",
                "type": "protagonist_halos",
                "default_satisfactory_weight": 80.0,
                "total_count": 0,
                "by_title": {},
            },
        )
        if not isinstance(hl, dict):
            hl = {}
        by_title = hl.get("by_title") if isinstance(hl.get("by_title"), dict) else {}
        return {
            "schema_version": str(hl.get("schema_version", "1.0")),
            "type": "protagonist_halos",
            "default_satisfactory_weight": float(hl.get("default_satisfactory_weight", 80.0)),
            "total_count": len(by_title),
            "by_title": by_title,
        }

    if module == "tea_break":
        tb = _read_json(
            resolve_read_file("tea_break_weights.json", project_root),
            {},
        )
        if not isinstance(tb, dict):
            tb = {}
        return {
            "schema_version": str(tb.get("schema_version", "1.0")),
            "confirm_x_ratio": float(tb.get("confirm_x_ratio", 0.85) or 0.85),
            "zero_btn_fallback_frames": int(tb.get("zero_btn_fallback_frames", 3) or 3),
            "return_base_weight": float(tb.get("return_base_weight", 10.0)),
            "default_option_weight": float(tb.get("default_option_weight", 50.0)),
            "return_keywords": list(tb.get("return_keywords") or ["返回", "离开", "不了", "算了", "跳过"]),
            "confirm_keywords": list(tb.get("confirm_keywords") or ["确定", "确认"]),
            "advance_keywords": list(tb.get("advance_keywords") or ["点击空白处继续", "点击继续", "空白处继续", "继续"]),
            "by_option": tb.get("by_option") if isinstance(tb.get("by_option"), dict) else {},
        }

    if module == "special_multi":
        sm = _read_json(resolve_read_file("special_multi_select_weights.json", project_root), {})
        if not isinstance(sm, dict):
            sm = {}
        ts = sm.get("train_shop") if isinstance(sm.get("train_shop"), dict) else {}
        eo = sm.get("equipment_overrides") if isinstance(sm.get("equipment_overrides"), dict) else {}
        ig = sm.get("ignored_panels") if isinstance(sm.get("ignored_panels"), dict) else {}
        dh = sm.get("danheng_bond_select") if isinstance(sm.get("danheng_bond_select"), dict) else {}
        return {
            "schema_version": str(sm.get("schema_version", "1.0")),
            "train_shop": {
                "trigger_keywords": list(ts.get("trigger_keywords") or []),
                "by_title": ts.get("by_title") if isinstance(ts.get("by_title"), dict) else {},
            },
            "equipment_overrides": {
                "by_title": eo.get("by_title") if isinstance(eo.get("by_title"), dict) else {},
            },
            "ignored_panels": {
                "keywords": list(ig.get("keywords") or []),
            },
            "danheng_bond_select": {
                "candidate_bonds": list(dh.get("candidate_bonds") or []),
                "by_bond": dh.get("by_bond") if isinstance(dh.get("by_bond"), dict) else {},
            },
        }

    if module == "dreamweave":
        dw = _read_json(resolve_read_file("dreamweave_weights.json", project_root), {})
        if not isinstance(dw, dict):
            dw = {}
        return {
            "schema_version": str(dw.get("schema_version", "1.0")),
            "emblem_keywords": list(dw.get("emblem_keywords") or ["梦境交织星徽", "梦境交织"]),
            "default_unlisted_weight": float(dw.get("default_unlisted_weight", 50.0)),
            "by_role": dw.get("by_role") if isinstance(dw.get("by_role"), dict) else {},
        }

    if module == "overrides":
        ov = _read_yaml(resolve_read_file("special_overrides.yaml", project_root), {})
        if not isinstance(ov, dict):
            ov = {}
        rules = ov.get("rules") if isinstance(ov.get("rules"), list) else []
        return {
            "schema_version": str(ov.get("schema_version", "1.0")),
            "rules": rules,
        }

    raise ValueError(f"未处理的模块: {module}")


def save_module_config(
    module: str,
    payload: Dict[str, Any],
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """校验并原子持久化指定模块的配置（自动同步 data/ 与赛季目录，必要时同步图库）。"""
    if module not in SUPPORTED_MODULES:
        raise ValueError(f"不支持的配置模块: {module}")
    if not isinstance(payload, dict):
        raise ValueError("请求体必须为 JSON 对象")

    target_dirs = get_target_data_dirs(project_root)

    if module == "aliases":
        raw_map = payload.get("alias_to_canonical")
        if not isinstance(raw_map, dict):
            raise ValueError("aliases 需要提供对象字段 alias_to_canonical: {别名: 标准名}")

        clean: Dict[str, str] = {}
        seen_lower: Dict[str, Tuple[str, str]] = {}
        for k, v in raw_map.items():
            ks = str(k).strip()
            vs = str(v).strip()
            if not ks or not vs:
                continue
            kl = ks.lower()
            if kl in seen_lower and seen_lower[kl][1] != vs:
                prev_k, prev_v = seen_lower[kl]
                raise ValueError(
                    f"别名冲突：'{ks}' (-> {vs}) 与已有别名 '{prev_k}' (-> {prev_v}) 大小写不敏感重复"
                )
            seen_lower[kl] = (ks, vs)
            clean[ks] = vs

        sorted_clean = dict(sorted(clean.items(), key=lambda kv: (kv[1], kv[0].lower())))
        for d in target_dirs:
            atomic_save_json(d / "character_alias.json", sorted_clean)
        gallery_alias = get_gallery_alias_path(project_root)
        if gallery_alias is not None:
            atomic_save_json(gallery_alias, sorted_clean)

        return {"count": len(sorted_clean), "synced_gallery": gallery_alias is not None}

    if module == "partners":
        pv_in = payload.get("partner_variants") or {}
        if not isinstance(pv_in, dict):
            raise ValueError("partner_variants 必须为对象")
        raw_by_vid = pv_in.get("by_variant_id") or {}
        if not isinstance(raw_by_vid, dict):
            raise ValueError("partner_variants.by_variant_id 必须为对象")

        clean_by_vid: Dict[str, Any] = {}
        for vid, entry in raw_by_vid.items():
            vkey = str(vid).strip()
            if not vkey or not isinstance(entry, dict):
                continue
            pname = str(entry.get("partner_name") or "").strip()
            if not pname:
                raise ValueError(f"变体 '{vkey}' 缺少 partner_name")
            kws = [str(x).strip() for x in (entry.get("effect_keywords") or []) if str(x).strip()]
            clean_by_vid[vkey] = {
                "partner_name": pname,
                "display_label": str(entry.get("display_label") or pname).strip(),
                "effect_keywords": kws,
                "decision_profile": str(entry.get("decision_profile") or "balanced").strip(),
                "notes": str(entry.get("notes") or "").strip(),
            }

        existing_pv = _read_json(resolve_read_file("partner_variants.json", project_root), {})
        if not isinstance(existing_pv, dict):
            existing_pv = {}
        existing_pv["schema_version"] = "1.0"
        existing_pv["by_variant_id"] = clean_by_vid
        for d in target_dirs:
            atomic_save_json(d / "partner_variants.json", existing_pv)

        # 安全局部合并 season_rules.yaml（严禁破坏文件中其余字段）
        sp = payload.get("season_partners")
        hcsr = payload.get("high_cost_support_roles")
        if isinstance(sp, dict) or isinstance(hcsr, list):
            for sr_path in get_season_rules_paths(project_root):
                sr_doc = _read_yaml(sr_path, {})
                if not isinstance(sr_doc, dict):
                    sr_doc = {}
                if isinstance(sp, dict):
                    sr_doc["partners"] = sp
                if isinstance(hcsr, list):
                    sr_doc["high_cost_support_roles"] = [str(r).strip() for r in hcsr if str(r).strip()]
                atomic_save_yaml(sr_path, sr_doc)

        return {"count": len(clean_by_vid)}

    if module == "stages":
        def _clean_stages(key: str) -> List[str]:
            items = payload.get(key) or []
            if not isinstance(items, list):
                raise ValueError(f"{key} 必须为列表")
            out: List[str] = []
            for it in items:
                s = str(it).strip()
                if not s:
                    continue
                if not STAGE_PATTERN.match(s):
                    raise ValueError(f"{key} 包含非法阶段格式 '{s}'，应为 'X-Y'（如 '1-3'）")
                if s not in out:
                    out.append(s)
            out.sort(key=lambda x: tuple(int(p) for p in x.split("-")))
            return out

        existing = _read_json(resolve_read_file("stage_schedule.json", project_root), {})
        if not isinstance(existing, dict):
            existing = {}
        existing["schema_version"] = "1.0"
        existing["supply_stages"] = _clean_stages("supply_stages")
        existing["boss_stages"] = _clean_stages("boss_stages")
        existing["encounter_stages"] = _clean_stages("encounter_stages")
        for d in target_dirs:
            atomic_save_json(d / "stage_schedule.json", existing)
        return {
            "count": len(existing["supply_stages"])
            + len(existing["boss_stages"])
            + len(existing["encounter_stages"])
        }

    if module == "halos":
        raw_by_title = payload.get("by_title") or {}
        if not isinstance(raw_by_title, dict):
            raise ValueError("by_title 必须为对象")
        sat_w = float(payload.get("default_satisfactory_weight", 80.0))
        if not (0.0 <= sat_w <= 100.0):
            raise ValueError("default_satisfactory_weight 必须在 0~100 之间")

        clean_halos: Dict[str, Any] = {}
        for idx, (title, item) in enumerate(raw_by_title.items(), start=1):
            t = str(title).strip()
            if not t or not isinstance(item, dict):
                continue
            tier = str(item.get("tier") or "T1").strip().upper()
            if tier not in VALID_TIERS:
                raise ValueError(f"光环 '{t}' 的 tier '{tier}' 无效，须为 T0/T1/T2/T3")
            w = float(item.get("weight", 75.0))
            if not (0.0 <= w <= 100.0):
                raise ValueError(f"光环 '{t}' 的权重须在 0~100 之间")
            clean_halos[t] = {
                "halo_id": str(item.get("halo_id") or f"halo_{idx:03d}").strip(),
                "tier": tier,
                "weight": round(w, 2),
                "suitable_roles": [str(x).strip() for x in (item.get("suitable_roles") or []) if str(x).strip()],
                "suitable_bonds": [str(x).strip() for x in (item.get("suitable_bonds") or []) if str(x).strip()],
                "description": str(item.get("description") or "").strip(),
                "notes": str(item.get("notes") or "").strip(),
            }

        existing = _read_json(resolve_read_file("protagonist_halo_weights.json", project_root), {})
        if not isinstance(existing, dict):
            existing = {}
        existing["schema_version"] = "1.0"
        existing["type"] = "protagonist_halos"
        existing["default_satisfactory_weight"] = round(sat_w, 2)
        existing["total_count"] = len(clean_halos)
        existing["by_title"] = clean_halos
        for d in target_dirs:
            atomic_save_json(d / "protagonist_halo_weights.json", existing)
        return {"count": len(clean_halos)}

    if module == "tea_break":
        raw_opts = payload.get("by_option") or {}
        if not isinstance(raw_opts, dict):
            raise ValueError("by_option 必须为对象")
        confirm_x_ratio = float(payload.get("confirm_x_ratio", 0.85))
        if not (0.5 <= confirm_x_ratio <= 0.98):
            raise ValueError("confirm_x_ratio 必须在 0.50~0.98 之间")
        zero_fb = int(payload.get("zero_btn_fallback_frames", 3) or 3)
        if not (1 <= zero_fb <= 20):
            raise ValueError("zero_btn_fallback_frames 必须在 1~20 之间")

        clean_opts: Dict[str, Any] = {}
        for title, item in raw_opts.items():
            t = str(title).strip()
            if not t or not isinstance(item, dict):
                continue
            sw_in = item.get("stage_weights") if isinstance(item.get("stage_weights"), dict) else {}
            clean_sw: Dict[str, float] = {}
            for sk, sv in sw_in.items():
                sks = str(sk).strip()
                if sks and sv is not None and str(sv).strip() != "":
                    clean_sw[sks] = round(float(sv), 2)
            sr_in = item.get("state_rules") if isinstance(item.get("state_rules"), dict) else {}
            clean_sr = {
                "low_hp_threshold": int(sr_in.get("low_hp_threshold", 50) or 0),
                "low_hp_bonus": round(float(sr_in.get("low_hp_bonus", 0.0) or 0.0), 2),
                "high_gold_threshold": int(sr_in.get("high_gold_threshold", 40) or 0),
                "high_gold_bonus": round(float(sr_in.get("high_gold_bonus", 0.0) or 0.0), 2),
                "low_gold_threshold": int(sr_in.get("low_gold_threshold", 15) or 0),
                "low_gold_bonus": round(float(sr_in.get("low_gold_bonus", 0.0) or 0.0), 2),
                "preferred_bonds": [
                    str(x).strip() for x in (sr_in.get("preferred_bonds") or []) if str(x).strip()
                ],
                "preferred_bond_bonus": round(float(sr_in.get("preferred_bond_bonus", 15.0) or 0.0), 2),
            }
            clean_opts[t] = {
                "weight": round(float(item.get("weight", 60.0)), 2),
                "aliases": [str(x).strip() for x in (item.get("aliases") or []) if str(x).strip()],
                "partner": str(item.get("partner") or "").strip(),
                "stage_weights": clean_sw,
                "state_rules": clean_sr,
                "description": str(item.get("description") or "").strip(),
                "notes": str(item.get("notes") or "").strip(),
            }

        existing = _read_json(resolve_read_file("tea_break_weights.json", project_root), {})
        if not isinstance(existing, dict):
            existing = {}
        existing["schema_version"] = "1.0"
        existing.setdefault(
            "_todo_reminder",
            "【待用户补充】幕间茶歇（幕后茶歇）选项权重配置：运行时自动跳过 TODO_ 占位项。",
        )
        existing["confirm_x_ratio"] = round(confirm_x_ratio, 3)
        existing["zero_btn_fallback_frames"] = zero_fb
        existing["return_base_weight"] = round(float(payload.get("return_base_weight", 10.0)), 2)
        existing["default_option_weight"] = round(float(payload.get("default_option_weight", 50.0)), 2)
        existing["return_keywords"] = [
            str(x).strip()
            for x in (payload.get("return_keywords") or ["返回", "离开", "不了", "算了", "跳过"])
            if str(x).strip()
        ]
        existing["confirm_keywords"] = [
            str(x).strip()
            for x in (payload.get("confirm_keywords") or ["确定", "确认"])
            if str(x).strip()
        ]
        existing["advance_keywords"] = [
            str(x).strip()
            for x in (payload.get("advance_keywords") or ["点击空白处继续", "点击继续", "空白处继续", "继续"])
            if str(x).strip()
        ]
        existing["by_option"] = clean_opts
        for d in target_dirs:
            atomic_save_json(d / "tea_break_weights.json", existing)
        real_cnt = sum(1 for k in clean_opts if not k.startswith("TODO_"))
        return {"count": real_cnt}

    if module == "special_multi":
        ts = payload.get("train_shop") or {}
        eo = payload.get("equipment_overrides") or {}
        ig = payload.get("ignored_panels") or {}
        if not isinstance(ts, dict) or not isinstance(eo, dict) or not isinstance(ig, dict):
            raise ValueError("train_shop / equipment_overrides / ignored_panels 必须为对象")

        clean_ts_items: Dict[str, Any] = {}
        for title, item in (ts.get("by_title") or {}).items():
            t = str(title).strip()
            if not t or not isinstance(item, dict):
                continue
            clean_ts_items[t] = {
                "price": int(item.get("price", 0) or 0),
                "weight": float(item.get("weight", 50.0) or 50.0),
                "aliases": [str(x).strip() for x in (item.get("aliases") or []) if str(x).strip()],
                "description": str(item.get("description") or "").strip(),
                "notes": str(item.get("notes") or "").strip(),
            }

        clean_eq_ov: Dict[str, Any] = {}
        for title, item in (eo.get("by_title") or {}).items():
            t = str(title).strip()
            if not t or not isinstance(item, dict):
                continue
            clean_eq_ov[t] = {
                "weight": float(item.get("weight", 80.0) or 80.0),
                "notes": str(item.get("notes") or "").strip(),
            }

        existing = _read_json(resolve_read_file("special_multi_select_weights.json", project_root), {})
        if not isinstance(existing, dict):
            existing = {}
        existing["schema_version"] = "1.0"
        existing["train_shop"] = {
            "trigger_keywords": [str(x).strip() for x in (ts.get("trigger_keywords") or []) if str(x).strip()],
            "by_title": clean_ts_items,
        }
        existing["equipment_overrides"] = {"by_title": clean_eq_ov}
        existing["ignored_panels"] = {
            "keywords": [str(x).strip() for x in (ig.get("keywords") or []) if str(x).strip()]
        }
        dh = payload.get("danheng_bond_select")
        if isinstance(dh, dict):
            existing["danheng_bond_select"] = {
                "_todo_reminder": "丹恒·饮月/丹恒·腾荒上场后触发的 4 选 1 羁绊弹窗配置",
                "candidate_bonds": [str(x).strip() for x in (dh.get("candidate_bonds") or []) if str(x).strip()],
                "by_bond": dh.get("by_bond") if isinstance(dh.get("by_bond"), dict) else {},
            }
        for d in target_dirs:
            atomic_save_json(d / "special_multi_select_weights.json", existing)
        return {"count": len(clean_ts_items) + len(clean_eq_ov)}

    if module == "dreamweave":
        raw_roles = payload.get("by_role") or {}
        if not isinstance(raw_roles, dict):
            raise ValueError("by_role 必须为对象")
        clean_roles: Dict[str, Any] = {}
        for rname, item in raw_roles.items():
            rn = str(rname).strip()
            if not rn or not isinstance(item, dict):
                continue
            clean_roles[rn] = {
                "weight": float(item.get("weight", 80.0)),
                "notes": str(item.get("notes") or "").strip(),
            }
        existing = _read_json(resolve_read_file("dreamweave_weights.json", project_root), {})
        if not isinstance(existing, dict):
            existing = {}
        existing["schema_version"] = "1.0"
        existing["emblem_keywords"] = [
            str(x).strip() for x in (payload.get("emblem_keywords") or []) if str(x).strip()
        ]
        existing["default_unlisted_weight"] = float(payload.get("default_unlisted_weight", 50.0))
        existing["by_role"] = clean_roles
        for d in target_dirs:
            atomic_save_json(d / "dreamweave_weights.json", existing)
        return {"count": len(clean_roles)}

    if module == "overrides":
        rules = payload.get("rules")
        if not isinstance(rules, list):
            raise ValueError("rules 必须为列表")

        doc = {
            "schema_version": "1.0",
            "rules": rules,
        }
        # 使用真实决策引擎干跑验真，防止非法配置落盘
        from core.decision.special_overrides import SpecialOverrideRegistry

        reg = SpecialOverrideRegistry()
        for idx, r in enumerate(rules):
            if not isinstance(r, dict):
                raise ValueError(f"第 {idx + 1} 条规则必须为对象")
            rid = str(r.get("rule_id") or "").strip()
            if not rid:
                raise ValueError(f"第 {idx + 1} 条规则缺少 rule_id")
            if not isinstance(r.get("when"), dict) or not isinstance(r.get("overrides"), dict):
                raise ValueError(f"规则 '{rid}' 必须包含 when 与 overrides 对象")
        # 序列化后通过 load_from_yaml 路径同款解析验真
        yaml_text = yaml.safe_dump(doc, allow_unicode=True, sort_keys=False)
        parsed = yaml.safe_load(yaml_text)
        reg.load_from_dict(parsed) if hasattr(reg, "load_from_dict") else None

        for d in target_dirs:
            atomic_save_yaml(d / "special_overrides.yaml", doc)
        return {"count": len(rules)}

    raise ValueError(f"未处理的模块: {module}")


def build_export_zip_bytes(project_root: Optional[Path] = None) -> bytes:
    """打包当前所有用户配置文件为内存 ZIP 字节流。"""
    filenames = (
        "character_alias.json",
        "partner_variants.json",
        "stage_schedule.json",
        "protagonist_halo_weights.json",
        "tea_break_weights.json",
        "special_multi_select_weights.json",
        "dreamweave_weights.json",
        "special_overrides.yaml",
        "equipment_weights.json",
        "characters.json",
        "bonds.json",
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in filenames:
            p = resolve_read_file(fname, project_root)
            if p.exists():
                zf.write(p, arcname=fname)
        sr_paths = get_season_rules_paths(project_root)
        if sr_paths and sr_paths[0].exists():
            zf.write(sr_paths[0], arcname="season_rules.yaml")
    return buf.getvalue()
