# -*- coding: utf-8 -*-
"""web/studio_io.py - Season 2 可视化数据配置中心：读取/严格校验/原子落盘（.bak 备份 + 双目录同步），
aliases 扁平映射 + 图库同步、overrides 干跑验真、partners 安全局部合并 season_rules.yaml。"""
from __future__ import annotations
import io
import logging
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import yaml
from core.infra.atomic_io import read_json_safe, read_yaml_safe
from core.season.config_write_service import get_config_write_service
logger = logging.getLogger("WebStudioIO")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
STAGE_PATTERN = re.compile(r"^\d+-\d+$")
VALID_TIERS = {"T0", "T1", "T2", "T3"}
SUPPORTED_MODULES = ("aliases", "partners", "stages", "halos", "tea_break", "special_multi", "dreamweave", "overrides", "account_profile")
EXPORT_FILES = ("character_alias.json", "partner_variants.json", "stage_schedule.json", "protagonist_halo_weights.json", "tea_break_weights.json", "special_multi_select_weights.json", "dreamweave_weights.json", "special_overrides.yaml", "equipment_weights.json", "characters.json", "bonds.json", "user_account_profile.json"); DEFAULT_RETURN_KEYWORDS = ["返回", "离开", "不了", "算了", "跳过"]
DEFAULT_CONFIRM_KEYWORDS = ["确定", "确认"]; DEFAULT_ADVANCE_KEYWORDS = ["点击空白处继续", "点击继续", "空白处继续", "继续"]
def _season_dir() -> Optional[Path]:
    try:
        from core.season.manager import get_season_manager
        sd = getattr(get_season_manager(), "season_dir", None)
        return Path(str(sd)) if sd else None
    except Exception:
        return None
def _extra_season_path(primary: Path, rel: str) -> List[Path]:
    """赛季镜像目录里的同名文件（存在且不是同一个文件时才追加）。"""
    season = _season_dir()
    cand = season / rel if season else None
    if cand is None or not cand.exists() or cand.resolve() == primary.resolve():
        return []
    return [cand]
def get_target_data_dirs(project_root: Optional[Path] = None) -> List[Path]:
    """全局 data/ 与当前激活赛季 data/ 目录列表（去重保序）。"""
    default_data = (Path(project_root) if project_root else PROJECT_ROOT) / "data"
    extra = _extra_season_path(default_data, "data") if project_root is None else []
    return ([default_data] if default_data.exists() else []) + extra or [default_data]
def get_season_rules_paths(project_root: Optional[Path] = None) -> List[Path]:
    """需要同步的 season_rules.yaml 路径列表（data/season_rules.yaml 为唯一真源 SSOT）。"""
    primary = (Path(project_root) if project_root else PROJECT_ROOT) / "data" / "season_rules.yaml"
    extra = _extra_season_path(primary, "data/season_rules.yaml") if project_root is None else []
    return ([primary] if primary.exists() else []) + extra or [primary]
def _gallery_dir(project_root: Optional[Path] = None) -> Optional[Path]:
    if project_root is not None:
        cand = Path(project_root) / "gallery"
        return cand if cand.is_dir() else None
    try:
        from core.infra.config import get_gallery_dir
        cand = Path(get_gallery_dir())
        return cand if cand.is_dir() else None
    except Exception:
        return None
def get_gallery_alias_path(project_root: Optional[Path] = None) -> Optional[Path]:
    """YOLO 模板库目录下的 character_alias.json 路径（用于双向同步）。"""
    gdir = _gallery_dir(project_root)
    return (gdir / "character_alias.json") if gdir is not None else None
def resolve_read_file(filename: str, project_root: Optional[Path] = None) -> Path:
    for d in get_target_data_dirs(project_root):
        cand = d / filename
        if cand.exists():
            return cand
    return (Path(project_root) if project_root else PROJECT_ROOT) / "data" / filename
def _read_json(path: Path, default: Any) -> Any: return read_json_safe(path, default=default)
def _read_yaml(path: Path, default: Any) -> Any: return read_yaml_safe(path, default=default)
def _obj(value: Any) -> Dict[str, Any]: return value if isinstance(value, dict) else {}
def _lst(value: Any) -> List[Any]: return value if isinstance(value, list) else []
def _strs(value: Any) -> List[str]: return [str(x).strip() for x in _lst(value) if str(x).strip()]
def _txt(value: Any) -> str: return str(value or "").strip()
def _num(value: Any, default: float) -> float:
    if value is None or isinstance(value, bool) or str(value).strip() == "":
        return default
    try: return float(value)
    except (TypeError, ValueError): return default
def _req_map(payload: Dict[str, Any], key: str, message: str) -> Dict[str, Any]:
    """严格取对象字段：类型不符直接抛出 400 语义错误。"""
    value = payload.get(key)
    if not isinstance(value, dict): raise ValueError(message)
    return value
def _config_writer_for(file_path: Path):
    """按目标目录取得唯一 ConfigWriteService（备份/仓储失效均落在该目录树内）。"""
    return get_config_write_service(Path(file_path).resolve().parent)
def atomic_save_json(file_path: Path, data: Any, indent: int = 2) -> None:
    """原子写 JSON 配置：统一委托 ConfigWriteService（版本化备份 + 仓储失效）。"""
    path = Path(file_path)
    _config_writer_for(path).write_json(path.name, data, indent=indent)
def atomic_save_yaml(file_path: Path, data: Any) -> None:
    """原子写 YAML 配置：统一委托 ConfigWriteService。"""
    path = Path(file_path)
    _config_writer_for(path).write_yaml(path.name, data)
def _scan_gallery_stems(project_root: Optional[Path] = None) -> Dict[str, List[str]]:
    """扫描当前模板库各子目录的图片文件主名，供别名映射页对照使用。"""
    gdir = _gallery_dir(project_root)
    result: Dict[str, List[str]] = {"characters": [], "characters_low": [], "items": []}
    if gdir is None: return result
    img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    for sub in result:
        sdir = gdir / sub
        if sdir.is_dir():
            result[sub] = sorted(p.stem for p in sdir.iterdir() if p.is_file() and p.suffix.lower() in img_exts)
    return result
def _titles_of(raw: Any, key: str) -> List[str]:
    items = raw.get(key, []) if isinstance(raw, dict) else _lst(raw)
    return [str(x.get("title") or x.get("name")) for x in _lst(items) if isinstance(x, dict) and (x.get("title") or x.get("name"))]
def _norm_characters(raw: Any) -> List[Dict[str, Any]]:
    items = raw.get("characters", []) if isinstance(raw, dict) else _lst(raw)
    out: List[Dict[str, Any]] = []
    for c in items:
        if not isinstance(c, dict) or not c.get("name"): continue
        bonds = [b.get("name", "") if isinstance(b, dict) else str(b) for b in _lst(c.get("multi_bonds"))]
        single = c.get("single_bond")
        if isinstance(single, dict) and single.get("name"): bonds.append(single["name"])
        out.append({"name": str(c.get("name", "")), "cost": int(c.get("cost", 1) or 1), "position": str(c.get("position", "")), "base_score": float(c.get("base_score", 0.0) or 0.0), "bonds": bonds})
    return out
def get_bootstrap_data(project_root: Optional[Path] = None) -> Dict[str, Any]:
    """实时读取数据库基础元数据与各配置模块填写统计（零硬编码）。"""
    characters = _norm_characters(_read_json(resolve_read_file("characters.json", project_root), []))
    raw_bonds = _read_json(resolve_read_file("bonds.json", project_root), [])
    raw_bonds = raw_bonds.get("bonds", []) if isinstance(raw_bonds, dict) else _lst(raw_bonds)
    bonds = [{"name": str(b.get("name", "")), "type": str(b.get("type", "")), "base_weight": float(b.get("base_weight", 0.0) or 0.0)} for b in raw_bonds if isinstance(b, dict) and b.get("name")]
    raw_eq = _read_json(resolve_read_file("equipment.json", project_root), [])
    raw_eq = raw_eq.get("equipment", []) if isinstance(raw_eq, dict) else _lst(raw_eq)
    equipment = [{"name": str(e.get("name", "")), "category": str(e.get("category") or e.get("type") or ""), "description": str(e.get("description") or ""), "source": str(e.get("source") or ""), "weight": _num(e.get("weight"), 1.0)} for e in raw_eq if isinstance(e, dict) and e.get("name")]
    env_titles = _titles_of(_read_json(resolve_read_file("sr_wiki_investment_environments.json", project_root), []), "environments")
    strat_titles = _titles_of(_read_json(resolve_read_file("sr_wiki_investment_strategies.json", project_root), []), "strategies")
    cfgs = {m: load_module_config(m, project_root) for m in SUPPORTED_MODULES}
    eq_weights = _read_json(resolve_read_file("equipment_weights.json", project_root), {})
    counts = {"aliases": len(_obj(cfgs["aliases"].get("alias_to_canonical"))), "partners": len(_obj(_obj(cfgs["partners"].get("partner_variants")).get("by_variant_id"))), "stages": len(_lst(cfgs["stages"].get("supply_stages"))) + len(_lst(cfgs["stages"].get("boss_stages"))) + len(_lst(cfgs["stages"].get("encounter_stages"))), "halos": len(_obj(cfgs["halos"].get("by_title"))), "tea_break": sum(1 for k in _obj(cfgs["tea_break"].get("by_option")) if not str(k).startswith("TODO_")), "special_multi": len(_obj(_obj(_obj(cfgs["special_multi"].get("train_shop")).get("by_title")))), "dreamweave": len(_obj(cfgs["dreamweave"].get("by_role"))), "overrides": len(_lst(cfgs["overrides"].get("rules"))), "account_profile": len(_obj(cfgs["account_profile"].get("characters"))), "characters": len(characters), "bonds": len(bonds), "equipment": len(equipment), "equipment_weights": len(eq_weights) if isinstance(eq_weights, dict) else 0, "environments": len(env_titles), "strategies": len(strat_titles),}
    return {"characters": characters, "bonds": bonds, "equipment": equipment, "environment_titles": env_titles, "strategy_titles": strat_titles, "gallery_files": _scan_gallery_stems(project_root), "counts": counts}
def load_module_config(module: str, project_root: Optional[Path] = None) -> Dict[str, Any]:
    """读取指定模块的当前配置（默认值与旧版逐字段一致）。"""
    if module not in SUPPORTED_MODULES: raise ValueError(f"不支持的配置模块: {module}")
    def read(name: str, default: Any) -> Any: return _read_json(resolve_read_file(name, project_root), default)
    if module == "aliases":
        return {"alias_to_canonical": {_txt(k): _txt(v) for k, v in _obj(read("character_alias.json", {})).items() if _txt(k) and _txt(v)}}
    if module == "partners":
        pv = _obj(read("partner_variants.json", {})) or {"schema_version": "1.0", "by_variant_id": {}}
        pv["schema_version"] = pv.get("schema_version") or "1.0"; pv["by_variant_id"] = _obj(pv.get("by_variant_id"))
        sr = _obj(_read_yaml(get_season_rules_paths(project_root)[0], {}))
        return {"partner_variants": pv, "season_partners": _obj(sr.get("partners")), "high_cost_support_roles": _lst(sr.get("high_cost_support_roles"))}
    if module == "stages":
        st = _obj(read("stage_schedule.json", {}))
        return {"schema_version": str(st.get("schema_version", "1.0")), "supply_stages": _lst(st.get("supply_stages")), "boss_stages": _lst(st.get("boss_stages")), "encounter_stages": _lst(st.get("encounter_stages"))}
    if module == "halos":
        hl = _obj(read("protagonist_halo_weights.json", {}))
        by_title = _obj(hl.get("by_title"))
        return {"schema_version": str(hl.get("schema_version", "1.0")), "type": "protagonist_halos", "default_satisfactory_weight": _num(hl.get("default_satisfactory_weight", 80.0), 80.0), "total_count": len(by_title), "by_title": by_title}
    if module == "tea_break":
        tb = _obj(read("tea_break_weights.json", {}))
        return {"schema_version": str(tb.get("schema_version", "1.0")), "confirm_x_ratio": _num(tb.get("confirm_x_ratio"), 0.85), "zero_btn_fallback_frames": int(_num(tb.get("zero_btn_fallback_frames"), 3)), "return_base_weight": _num(tb.get("return_base_weight", 10.0), 10.0), "default_option_weight": _num(tb.get("default_option_weight", 50.0), 50.0), "return_keywords": _lst(tb.get("return_keywords")) or list(DEFAULT_RETURN_KEYWORDS), "confirm_keywords": _lst(tb.get("confirm_keywords")) or list(DEFAULT_CONFIRM_KEYWORDS), "advance_keywords": _lst(tb.get("advance_keywords")) or list(DEFAULT_ADVANCE_KEYWORDS), "by_option": _obj(tb.get("by_option"))}
    if module == "special_multi":
        sm = _obj(read("special_multi_select_weights.json", {}))
        ts = _obj(sm.get("train_shop")); dh = _obj(sm.get("danheng_bond_select"))
        return {"schema_version": str(sm.get("schema_version", "1.0")), "train_shop": {"trigger_keywords": _lst(ts.get("trigger_keywords")), "by_title": _obj(ts.get("by_title"))}, "equipment_overrides": {"by_title": _obj(_obj(sm.get("equipment_overrides")).get("by_title"))}, "ignored_panels": {"keywords": _lst(_obj(sm.get("ignored_panels")).get("keywords"))}, "danheng_bond_select": {"candidate_bonds": _lst(dh.get("candidate_bonds")), "by_bond": _obj(dh.get("by_bond"))}}
    if module == "dreamweave":
        dw = _obj(read("dreamweave_weights.json", {}))
        return {"schema_version": str(dw.get("schema_version", "1.0")), "emblem_keywords": _lst(dw.get("emblem_keywords")) or ["梦境交织星徽", "梦境交织"], "default_unlisted_weight": _num(dw.get("default_unlisted_weight", 50.0), 50.0), "by_role": _obj(dw.get("by_role"))}
    if module == "account_profile":
        ap = _obj(read("user_account_profile.json", {}))
        raw_chars = _obj(ap.get("characters"))
        clean_chars = {}
        for k, v in raw_chars.items():
            ks = _txt(k)
            if not ks or ks.startswith("_") or not isinstance(v, dict):
                continue
            clean_chars[ks] = {
                "owned": bool(v.get("owned", True)),
                "eidolon": max(0, min(6, int(_num(v.get("eidolon"), 0)))),
                "qiyuan_eidolon": bool(v.get("qiyuan_eidolon", False)),
                "signature_lightcone": bool(v.get("signature_lightcone", False)),
                "investment_score": round(max(0.5, min(2.0, _num(v.get("investment_score"), 1.0))), 2),
            }
        return {
            "schema_version": str(ap.get("schema_version", "2.0")),
            "enabled": bool(ap.get("enabled", True)),
            "high_eidolon_threshold": max(1, min(6, int(_num(ap.get("high_eidolon_threshold"), 2)))),
            "default_unowned_transition_multiplier": _num(ap.get("default_unowned_transition_multiplier"), 0.35),
            "default_owned_multiplier": _num(ap.get("default_owned_multiplier"), 1.0),
            "characters": clean_chars,
        }
    ov = _obj(_read_yaml(resolve_read_file("special_overrides.yaml", project_root), {}))
    return {"schema_version": str(ov.get("schema_version", "1.0")), "rules": _lst(ov.get("rules"))}
def _clean_stage_list(key: str, payload: Dict[str, Any]) -> List[str]:
    """校验 "X-Y" 阶段号：缺失/非法格式直接拒绝，去重后按位面+节点升序。"""
    items = payload.get(key) or []
    if not isinstance(items, list): raise ValueError(f"{key} 必须为列表")
    out: List[str] = []
    for it in items:
        s = str(it).strip()
        if not s or s in out: continue
        if not STAGE_PATTERN.match(s): raise ValueError(f"{key} 包含非法阶段格式 '{s}'，应为 'X-Y'（如 '1-3'）")
        out.append(s)
    out.sort(key=lambda x: tuple(int(p) for p in x.split("-")))
    return out
def _clean_entries(raw: Any, build: Any) -> Dict[str, Any]:
    """按 build(item) 规则清洗 {标题: 条目} 映射（跳过空标题/非对象条目）。"""
    return {_txt(k): build(v) for k, v in _obj(raw).items() if _txt(k) and isinstance(v, dict)}
def _clean_state_rules(raw: Any) -> Dict[str, Any]:
    """幕间茶歇的血量/金币/羁绊动态调权字段（缺省值与旧版完全一致）。"""
    sr = _obj(raw)
    return {"low_hp_threshold": int(_num(sr.get("low_hp_threshold") or 0, 0)), "low_hp_bonus": round(_num(sr.get("low_hp_bonus") or 0.0, 0.0), 2), "high_gold_threshold": int(_num(sr.get("high_gold_threshold") or 0, 0)), "high_gold_bonus": round(_num(sr.get("high_gold_bonus") or 0.0, 0.0), 2), "low_gold_threshold": int(_num(sr.get("low_gold_threshold") or 0, 0)), "low_gold_bonus": round(_num(sr.get("low_gold_bonus") or 0.0, 0.0), 2), "preferred_bonds": _strs(sr.get("preferred_bonds")), "preferred_bond_bonus": round(_num(sr.get("preferred_bond_bonus") or 0.0, 0.0), 2)}
def _commit(write: Any, fname: str, doc: Dict[str, Any], count: int) -> Dict[str, Any]:
    """落盘并返回统一的 {count} 响应。"""
    write(fname, doc)
    return {"count": count}
def save_module_config(module: str, payload: Dict[str, Any], project_root: Optional[Path] = None) -> Dict[str, Any]:
    """校验并原子持久化指定模块的配置（自动同步 data/ 与赛季目录，必要时同步图库）。"""
    if module not in SUPPORTED_MODULES: raise ValueError(f"不支持的配置模块: {module}")
    if not isinstance(payload, dict): raise ValueError("请求体必须为 JSON 对象")
    dirs = get_target_data_dirs(project_root)
    def _write(fname: str, doc: Any) -> None:
        for d in dirs: atomic_save_json(d / fname, doc)
    def _read_doc(fname: str) -> Dict[str, Any]:
        return _obj(_read_json(resolve_read_file(fname, project_root), {}))
    if module == "aliases":
        raw_map = _req_map(payload, "alias_to_canonical", "aliases 需要提供对象字段 alias_to_canonical: {别名: 标准名}")
        clean: Dict[str, str] = {}; seen: Dict[str, Tuple[str, str]] = {}
        for k, v in raw_map.items():
            ks, vs = _txt(k), _txt(v)
            if not ks or not vs: continue
            key = ks.lower()
            if key in seen and seen[key][1] != vs:
                raise ValueError(f"别名冲突：'{ks}' (-> {vs}) 与已有别名 '{seen[key][0]}' (-> {seen[key][1]}) 大小写不敏感重复")
            seen[key] = (ks, vs); clean[ks] = vs
        ordered = dict(sorted(clean.items(), key=lambda kv: (kv[1], kv[0].lower())))
        gallery_alias = get_gallery_alias_path(project_root)
        get_config_write_service(dirs[0]).upsert_aliases(ordered, replace=True, gallery_path=gallery_alias, mirror_dirs=dirs[1:])
        return {"count": len(ordered), "synced_gallery": gallery_alias is not None}
    if module == "partners":
        pv_in = payload.get("partner_variants") or {}
        if not isinstance(pv_in, dict): raise ValueError("partner_variants 必须为对象")
        raw_by_vid = pv_in.get("by_variant_id") or {}
        if not isinstance(raw_by_vid, dict): raise ValueError("partner_variants.by_variant_id 必须为对象")
        clean_by_vid: Dict[str, Any] = {}
        for vid, entry in raw_by_vid.items():
            vkey = str(vid).strip()
            if not vkey or not isinstance(entry, dict): continue
            pname = _txt(entry.get("partner_name"))
            if not pname: raise ValueError(f"变体 '{vkey}' 缺少 partner_name")
            clean_by_vid[vkey] = {"partner_name": pname, "display_label": _txt(entry.get("display_label")) or pname, "effect_keywords": _strs(entry.get("effect_keywords")), "decision_profile": _txt(entry.get("decision_profile")) or "balanced", "notes": _txt(entry.get("notes"))}
        existing_pv = _read_doc("partner_variants.json")
        existing_pv["schema_version"] = "1.0"; existing_pv["by_variant_id"] = clean_by_vid
        _write("partner_variants.json", existing_pv)
        sp = payload.get("season_partners"); hcsr = payload.get("high_cost_support_roles")
        if isinstance(sp, dict) or isinstance(hcsr, list):
            for sr_path in get_season_rules_paths(project_root):
                sr_doc = _obj(_read_yaml(sr_path, {}))
                if isinstance(sp, dict): sr_doc["partners"] = sp
                if isinstance(hcsr, list): sr_doc["high_cost_support_roles"] = _strs(hcsr)
                atomic_save_yaml(sr_path, sr_doc)
        return {"count": len(clean_by_vid)}
    if module == "stages":
        existing = _read_doc("stage_schedule.json")
        existing["schema_version"] = "1.0"
        for key in ("supply_stages", "boss_stages", "encounter_stages"):
            existing[key] = _clean_stage_list(key, payload)
        return _commit(_write, "stage_schedule.json", existing, sum(len(existing[k]) for k in ("supply_stages", "boss_stages", "encounter_stages")))
    if module == "halos":
        raw = _req_map(payload, "by_title", "by_title 必须为对象")
        sat_w = _num(payload.get("default_satisfactory_weight", 80.0), 80.0)
        if not (0.0 <= sat_w <= 100.0): raise ValueError("default_satisfactory_weight 必须在 0~100 之间")
        clean_halos: Dict[str, Any] = {}
        for idx, (title, item) in enumerate(raw.items(), start=1):
            t = str(title).strip()
            if not t or not isinstance(item, dict): continue
            tier = (str(item.get("tier") or "T1")).strip().upper()
            if tier not in VALID_TIERS: raise ValueError(f"光环 '{t}' 的 tier '{tier}' 无效，须为 T0/T1/T2/T3")
            w = _num(item.get("weight", 75.0), 75.0)
            if not (0.0 <= w <= 100.0): raise ValueError(f"光环 '{t}' 的权重须在 0~100 之间")
            clean_halos[t] = {"halo_id": _txt(item.get("halo_id")) or f"halo_{idx:03d}", "tier": tier, "weight": round(w, 2), "suitable_roles": _strs(item.get("suitable_roles")), "suitable_bonds": _strs(item.get("suitable_bonds")), "description": _txt(item.get("description")), "notes": _txt(item.get("notes"))}
        existing = _read_doc("protagonist_halo_weights.json")
        existing.update({"schema_version": "1.0", "type": "protagonist_halos", "default_satisfactory_weight": round(sat_w, 2), "total_count": len(clean_halos), "by_title": clean_halos})
        return _commit(_write, "protagonist_halo_weights.json", existing, len(clean_halos))
    if module == "tea_break":
        raw_opts = _req_map(payload, "by_option", "by_option 必须为对象")
        ratio = _num(payload.get("confirm_x_ratio", 0.85), 0.85)
        if not (0.5 <= ratio <= 0.98): raise ValueError("confirm_x_ratio 必须在 0.50~0.98 之间")
        zero_fb = int(_num(payload.get("zero_btn_fallback_frames"), 3))
        if not (1 <= zero_fb <= 20): raise ValueError("zero_btn_fallback_frames 必须在 1~20 之间")
        clean_opts = _clean_entries(raw_opts, lambda it: {"weight": round(_num(it.get("weight", 60.0), 60.0), 2), "aliases": _strs(it.get("aliases")), "partner": _txt(it.get("partner")), "stage_weights": {_txt(k): round(_num(v, 0.0), 2) for k, v in _obj(it.get("stage_weights")).items() if _txt(k) and v is not None and str(v).strip() != ""}, "state_rules": _clean_state_rules(it.get("state_rules")), "description": _txt(it.get("description")), "notes": _txt(it.get("notes"))})
        existing = _read_doc("tea_break_weights.json")
        existing.pop("_todo_reminder", None)
        existing.update({"schema_version": "1.0", "confirm_x_ratio": round(ratio, 3), "zero_btn_fallback_frames": zero_fb, "return_base_weight": round(_num(payload.get("return_base_weight", 10.0), 10.0), 2), "default_option_weight": round(_num(payload.get("default_option_weight", 50.0), 50.0), 2), "return_keywords": _strs(payload.get("return_keywords")) or list(DEFAULT_RETURN_KEYWORDS), "confirm_keywords": _strs(payload.get("confirm_keywords")) or list(DEFAULT_CONFIRM_KEYWORDS), "advance_keywords": _strs(payload.get("advance_keywords")) or list(DEFAULT_ADVANCE_KEYWORDS), "by_option": clean_opts})
        return _commit(_write, "tea_break_weights.json", existing, sum(1 for k in clean_opts if not k.startswith("TODO_")))
    if module == "special_multi":
        for key in ("train_shop", "equipment_overrides", "ignored_panels"):
            if not isinstance(payload.get(key) or {}, dict): raise ValueError("train_shop / equipment_overrides / ignored_panels 必须为对象")
        ts = _obj(payload.get("train_shop")); eo = _obj(payload.get("equipment_overrides")); ig = _obj(payload.get("ignored_panels"))
        clean_ts = _clean_entries(ts.get("by_title"), lambda it: {"price": int(_num(it.get("price") or 0, 0)), "weight": _num(it.get("weight"), 50.0), "aliases": _strs(it.get("aliases")), "description": _txt(it.get("description")), "notes": _txt(it.get("notes"))})
        clean_eq = _clean_entries(eo.get("by_title"), lambda it: {"weight": _num(it.get("weight"), 80.0), "notes": _txt(it.get("notes"))})
        existing = _read_doc("special_multi_select_weights.json")
        existing.update({"schema_version": "1.0", "train_shop": {"trigger_keywords": _strs(ts.get("trigger_keywords")), "by_title": clean_ts}, "equipment_overrides": {"by_title": clean_eq}, "ignored_panels": {"keywords": _strs(ig.get("keywords"))}})
        dh = payload.get("danheng_bond_select")
        if isinstance(dh, dict): existing["danheng_bond_select"] = {"candidate_bonds": _strs(dh.get("candidate_bonds")), "by_bond": _obj(dh.get("by_bond"))}
        return _commit(_write, "special_multi_select_weights.json", existing, len(clean_ts) + len(clean_eq))
    if module == "dreamweave":
        clean_roles = _clean_entries(_req_map(payload, "by_role", "by_role 必须为对象"), lambda it: {"weight": _num(it.get("weight", 80.0), 80.0), "notes": _txt(it.get("notes"))})
        existing = _read_doc("dreamweave_weights.json")
        existing.update({"schema_version": "1.0", "emblem_keywords": _strs(payload.get("emblem_keywords")), "default_unlisted_weight": _num(payload.get("default_unlisted_weight", 50.0), 50.0), "by_role": clean_roles})
        return _commit(_write, "dreamweave_weights.json", existing, len(clean_roles))
    if module == "account_profile":
        raw_chars = _req_map(payload, "characters", "account_profile 需要提供对象字段 characters: {角色名: 配置}")
        clean_chars = {}
        for k, v in raw_chars.items():
            ks = _txt(k).replace("•", "·")
            if not ks or ks.startswith("_") or not isinstance(v, dict):
                continue
            clean_chars[ks] = {
                "owned": bool(v.get("owned", True)),
                "eidolon": max(0, min(6, int(_num(v.get("eidolon"), 0)))),
                "qiyuan_eidolon": bool(v.get("qiyuan_eidolon", False)),
                "signature_lightcone": bool(v.get("signature_lightcone", False)),
                "investment_score": round(max(0.5, min(2.0, _num(v.get("investment_score"), 1.0))), 2),
            }
        prev = _read_doc("user_account_profile.json")
        doc = {
            "_comment": prev.get("_comment") or "用户账号角色练度与星魂档案 (v2.2)。同时对模型推理与 Agent 模式生效。",
            "schema_version": "2.0",
            "enabled": bool(payload.get("enabled", True)),
            "high_eidolon_threshold": max(1, min(6, int(_num(payload.get("high_eidolon_threshold"), 2)))),
            "default_unowned_transition_multiplier": round(max(0.1, min(1.0, _num(payload.get("default_unowned_transition_multiplier"), 0.35))), 2),
            "default_owned_multiplier": round(max(0.5, min(2.0, _num(payload.get("default_owned_multiplier"), 1.0))), 2),
            "characters": dict(sorted(clean_chars.items())),
        }
        return _commit(_write, "user_account_profile.json", doc, len(clean_chars))
    rules = payload.get("rules")
    if not isinstance(rules, list): raise ValueError("rules 必须为列表")
    from core.decision.special_overrides import SpecialOverrideRegistry
    for idx, r in enumerate(rules):
        if not isinstance(r, dict): raise ValueError(f"第 {idx + 1} 条规则必须为对象")
        rid = _txt(r.get("rule_id"))
        if not rid: raise ValueError(f"第 {idx + 1} 条规则缺少 rule_id")
        if not isinstance(r.get("when"), dict) or not isinstance(r.get("overrides"), dict):
            raise ValueError(f"规则 '{rid}' 必须包含 when 与 overrides 对象")
    doc = {"schema_version": "1.0", "rules": rules}
    reg = SpecialOverrideRegistry()        # 用真实决策引擎干跑验真，防止非法配置落盘
    if hasattr(reg, "load_from_dict"):
        reg.load_from_dict(yaml.safe_load(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False)))
    for d in dirs: atomic_save_yaml(d / "special_overrides.yaml", doc)
    return {"count": len(rules)}
def build_export_zip_bytes(project_root: Optional[Path] = None) -> bytes:
    """打包当前所有用户配置文件为内存 ZIP 字节流。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in EXPORT_FILES:
            p = resolve_read_file(fname, project_root)
            if p.exists(): zf.write(p, arcname=fname)
        sr_paths = get_season_rules_paths(project_root)
        if sr_paths and sr_paths[0].exists(): zf.write(sr_paths[0], arcname="season_rules.yaml")
    return buf.getvalue()
