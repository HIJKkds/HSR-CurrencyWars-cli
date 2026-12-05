# -*- coding: utf-8 -*-
"""高级调参工作台（Data Studio）路由：6 个 HTML 页面 + 全部 /api/* 数据端点；写盘统一走 ConfigWriteService。"""
from __future__ import annotations
import functools, inspect, json, logging, os, threading, time, urllib.parse
from typing import Any, List, Optional
from fastapi import APIRouter, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, JSONResponse, Response
from core.infra.atomic_io import atomic_write_json as _shared_atomic_write_json
from core.season.config_write_service import get_config_write_service
from core.season.recommender import Recommender
from web import studio_io
logger = logging.getLogger("API.Studio")
router = APIRouter(tags=["studio"])
base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "web")
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_project_root_override_value: Optional[str] = None
MAX_PAYLOAD_SIZE = 10 * 1024 * 1024  # 10MB 请求体上限，防 DoS
board_characters: List[str] = []
shop_characters: List[str] = ["-"] * 5
is_capture_active = False
recommender_inst = Recommender()
sync_thread: Optional[threading.Thread] = None
sync_stop = threading.Event()
sync_lock, file_write_lock, recommender_lock = threading.RLock(), threading.RLock(), threading.RLock()
def set_project_root(path: Optional[Any]) -> None:
    global _project_root_override_value
    _project_root_override_value = None if path is None else str(path)
def get_studio_root() -> str: return str(_project_root_override_value or project_root)
def _resp(payload: Any, status_code: int = 200) -> JSONResponse: return JSONResponse(
    status_code=status_code, content=jsonable_encoder(payload))
def _bad(error: str, status_code: int = 400) -> JSONResponse:
    return _resp({"success": False, "error": error}, status_code)
class _PayloadTooLargeError(Exception):
    pass
def _content_length(request: Request) -> Optional[int]:
    raw = request.headers.get("content-length")
    if raw is None: return None
    try: return int(raw)
    except (TypeError, ValueError): return 0
async def _read_body_limited(request: Request, max_bytes: int = MAX_PAYLOAD_SIZE) -> bytes:
    declared = _content_length(request)
    if declared is not None and declared > max_bytes:
        raise _PayloadTooLargeError("Payload too large: exceeds 10MB limit")
    chunks, total = [], 0
    async for chunk in request.stream():
        if not chunk: continue
        total += len(chunk)
        if total > max_bytes:
            raise _PayloadTooLargeError("Payload too large: exceeds 10MB limit")
        chunks.append(chunk)
    return b"".join(chunks)
async def _read_json(request: Request) -> Any:
    try: raw = await _read_body_limited(request, MAX_PAYLOAD_SIZE)
    except _PayloadTooLargeError: raise
    except Exception: return None
    try: return json.loads(raw.decode("utf-8")) if raw else None
    except Exception: return None
def _get_target_data_dirs() -> list:
    default_data = os.path.join(project_root, "data")
    dirs = [default_data] if os.path.exists(default_data) else []
    try:
        from core.season.manager import get_season_manager
        sm = get_season_manager()
        cand = os.path.join(str(sm.season_dir), "data") if sm is not None and getattr(sm, "season_dir", None) else None
        if cand and os.path.exists(cand) and os.path.abspath(cand) not in {os.path.abspath(d) for d in dirs}:
            dirs.append(cand)
    except Exception: pass
    return dirs or [default_data]
def _resolve_read_data_file(filename: str) -> str:
    for d_path in _get_target_data_dirs():
        cand = os.path.join(d_path, filename)
        if os.path.exists(cand): return cand
    return os.path.join(project_root, "data", filename)
def _load_json(filename: str, default: Any = None) -> Any:
    path = _resolve_read_data_file(filename)
    if not os.path.exists(path): return default
    with open(path, "r", encoding="utf-8") as f: return json.load(f)
def _load_json_safe(filename: str, default: Any) -> Any:
    try: return _load_json(filename, default)
    except Exception: return default
def _load_yaml_safe(filename: str, default: Any) -> Any:
    import yaml
    path = _resolve_read_data_file(filename)
    if not os.path.exists(path): return default
    try:
        with open(path, "r", encoding="utf-8") as f: loaded = yaml.safe_load(f)
        return loaded if loaded is not None else default
    except Exception: return default
def _save_config_json(filename: str, payload: Any, *, allow_protected_classification: bool = False) -> list:
    return [get_config_write_service(d).write_json(
        filename, payload, allow_protected_classification=allow_protected_classification).path
        for d in _get_target_data_dirs()]
def _atomic_save(filename: str, payload: Any, *, protected: bool = False, sync: bool = True) -> list:
    with file_write_lock: written = _save_config_json(filename, payload, allow_protected_classification=protected)
    if sync: _sync_in_memory_caches()
    return written
def _publish_studio_updated(request: Request, module: str, **extra: Any) -> None:
    try:
        app = getattr(request, "app", None)
        state = getattr(app, "state", None)
        ctx = getattr(state, "ctx", None)
        event_bus = getattr(ctx, "event_bus", None)
        if event_bus is not None and hasattr(event_bus, "publish"):
            event_bus.publish("studio.updated", {"source": "studio", "module": module, **extra})
    except Exception as exc:
        logger.warning("发布 studio.updated 事件失败: %s", exc)
def _sync_in_memory_caches() -> None:
    try:
        from core.season.repository import get_data_repository
        get_data_repository().invalidate()
    except Exception as exc: logger.warning("DataRepository 缓存失效同步异常: %s", exc)
    try:
        with recommender_lock:
            if recommender_inst is not None and hasattr(recommender_inst, "load_data"): recommender_inst.load_data()
    except Exception as exc: logger.warning("Recommender 内存同步异常: %s", exc)
    try:
        from core.season.manager import get_season_manager
        sm = get_season_manager()
        if sm is not None and hasattr(sm, "load"): sm.load()
    except Exception as exc: logger.warning("SeasonAssetManager 内存同步异常: %s", exc)
def is_safe_origin(origin_or_referer: str) -> bool:
    if not origin_or_referer: return True
    try:
        from core.infra.local_auth import is_allowed_origin
        parsed = urllib.parse.urlparse(origin_or_referer)
        origin_only = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else origin_or_referer
        if is_allowed_origin(origin_only):
            return True
    except Exception:
        pass
    try: host = urllib.parse.urlparse(origin_or_referer).hostname or ""
    except Exception: return False
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0", "tauri.localhost"): return True
    return host.startswith("192.168.") or host.startswith("10.") or any(
        host.startswith(f"172.{i}.") for i in range(16, 32))
def check_csrf(req):
    if req.headers.get("Sec-Fetch-Site", "").lower() == "cross-site":
        return _resp({"success": False, "error": "CSRF Forbidden: cross-site request blocked"}, 403)
    for header, label in (("Origin", "origin"), ("Referer", "referer")):
        if (value := req.headers.get(header)) and not is_safe_origin(value):
            return _resp({"success": False, "error": f"CSRF Forbidden: untrusted {label} '{value}'"}, 403)
    return None
def atomic_save_json(file_path: str, data: Any, indent: int = 2) -> None:
    with file_write_lock: _shared_atomic_write_json(file_path, data, indent=indent, backup=True)
def _route(path: str, name: str, fn, method: str = "GET", *, csrf: bool = False, bad400: bool = False):
    takes_request = "request" in inspect.signature(fn).parameters
    async def _ep(request: Request):
        if csrf and (err := check_csrf(request)): return err
        try: return await (fn(request) if takes_request else fn())
        except _PayloadTooLargeError as pte:
            return _bad(str(pte), 413)
        except ValueError as ve:
            return _bad(str(ve)) if bad400 else _resp({"success": False, "error": str(ve)}, 500)
        except Exception as e: return _resp({"success": False, "error": str(e)}, 500)
    _ep.__name__ = name
    router.add_api_route(path, _ep, methods=[method], name=name)
_perception_lock = threading.RLock()
class SharedPerceptionBridge:
    def __init__(self) -> None:
        self._engine_service: Any = None
    def bind_engine_service(self, engine_service: Any) -> None: self._engine_service = engine_service
    def _shared_capture(self) -> Any:
        from core.infra.capture import get_shared_capture
        return get_shared_capture()
    def _is_engine_using_capture(self) -> bool:
        es = self._engine_service
        if es is None: return False
        return (getattr(es, "_engine_state", "idle") in ("running", "starting", "paused", "stopping")
                or getattr(es, "_runner", None) is not None
                or getattr(es, "_stopping_runner", None) is not None)
    def _rec_lock(self) -> Any:
        lock = getattr(self._engine_service, "_recognizer_lock", None) if self._engine_service is not None else None
        return lock if lock is not None else _perception_lock
    def start(self) -> bool:
        try:
            cap = self._shared_capture()
            if not getattr(cap, "is_running", False): cap.start()
            return bool(getattr(cap, "is_running", True))
        except Exception as exc: logger.warning("共享捕获启动失败: %s", exc)
        return False
    def stop(self) -> None:
        if self._is_engine_using_capture():
            logger.info("对局引擎正在使用共享捕获器，Studio 跳过停止全局捕获")
            return
        try: self._shared_capture().stop()
        except Exception as exc: logger.warning("共享捕获停止失败: %s", exc)
    def _recognizer(self) -> Any:
        if self._engine_service is None: raise RuntimeError("对局引擎服务尚未就绪")
        return self._engine_service.get_shared_recognizer()
    def recognize_shop(self) -> List[Optional[str]]:
        cap = self._shared_capture()
        frame = cap.capture_single_frame() if hasattr(cap, "capture_single_frame") else None
        if frame is None: frame = cap.get_latest_frame(timeout=1.0)
        if frame is None: return [None] * 5
        with self._rec_lock():
            report = self._recognizer().process_and_identify(frame)
        dets = sorted([d for d in (list(report.get("detections") or []) if isinstance(report, dict) else [])
                       if isinstance(d, dict) and str(d.get("class_name") or "") == "slot_shop"],
                      key=lambda d: float((d.get("box") or [0, 0, 0, 0])[0]))
        slots: List[Optional[str]] = [None] * 5
        for idx, det in enumerate(dets[:5]):
            if (name := str(det.get("ocr_text") or "").strip()): slots[idx] = name
        return slots
    def learn_shop_slot(self, name: str, slot_idx: int) -> bool:
        with self._rec_lock():
            try: recognizer = self._recognizer()
            except Exception as exc:
                logger.warning("学习槽位失败（识别器不可用）: %s", exc)
                return False
            learn = getattr(recognizer, "learn_shop_slot", None)
            if not callable(learn):
                logger.warning("学习槽位失败：识别器未提供 learn_shop_slot 导师接口")
                return False
            try: return bool(learn(name, slot_idx))
            except Exception as exc: logger.warning("学习槽位异常: %s", exc)
            return False
perception_inst = SharedPerceptionBridge()
def bind_runtime(engine_service: Any) -> None:
    perception_inst.bind_engine_service(engine_service)
def shutdown_studio() -> None:
    """应用退出时安全停止 Studio 后台同步线程并清理本地只读策略缓存。"""
    global is_capture_active, sync_thread, _lineup_policy_engine
    with sync_lock:
        is_capture_active = False
        if sync_stop: sync_stop.set()
        th = sync_thread
        sync_thread = None
    if th and th.is_alive():
        th.join(timeout=2.0)
    try: perception_inst.stop()
    except Exception: pass
    with _lineup_model_lock:
        _lineup_policy_engine = None
def bg_perception_sync(stop_ev: threading.Event) -> None:
    global shop_characters
    logger.info("Background perception capture thread started.")
    while not stop_ev.is_set():
        with sync_lock:
            if not is_capture_active: break
        try:
            recognized = list(perception_inst.recognize_shop() or [])[:5]
            with sync_lock:
                for idx, name in enumerate(recognized):
                    if name is not None: shop_characters[idx] = name
        except Exception as e: logger.exception("Perception sync error: %s", e)
        stop_ev.wait(1.0)  # 可被立即唤醒，替代 time.sleep(1.0)
def _page(template: str, label: str) -> FileResponse:
    try: return FileResponse(os.path.join(base_dir, "templates", template), media_type="text/html")
    except Exception as e: raise HTTPException(status_code=500, detail=f"{label} template missing. Error: {str(e)}")
_PAGES = (("/studio", "data_studio", "studio.html", "Studio"), ("/role-classifier", "role_classifier_page", "role_classifier.html", "Role classifier"),
          ("/bond-classifier", "bond_classifier_page", "bond_classifier.html", "Bond classifier"), ("/weights", "weight_editor", "weight_editor.html", "Weight editor"),
          ("/equipment", "equipment_customizer", "equipment_customizer.html", "Equipment customizer"), ("/special-rules", "special_rules_page", "special_rules.html", "Special rules"))
for _p, _n, _t, _l in _PAGES: router.add_api_route(_p, functools.partial(_page, _t, _l), methods=["GET"], name=_n)
_VALID_NOTE_STATUS = ("pending", "applied", "ignored")
_VALID_NOTE_PRIORITY = ("high", "medium", "low")
_RULE_KEYS = ("target_constraints", "runtime_effects", "override_patch", "bond_biases", "cost_tier_bonuses",
              "behavior_flags", "active_planes", "roll_weight_mult", "item_weight_bonuses", "undroppable_items")
def _format_rule_summary_yaml(rule: dict) -> str:
    import yaml
    compact = {k: rule.get(k) for k in _RULE_KEYS if rule.get(k)}
    try: return yaml.safe_dump(compact, allow_unicode=True, sort_keys=False).strip() if compact else ""
    except Exception: return json.dumps(compact, ensure_ascii=False, indent=2)
def _rule_item(category: str, item_id: str, title: str, tier: str = "", rarity: str = "", planes: str = "",
               desc: str = "", srule: Any = None) -> dict:
    return {"category": category, "item_id": item_id, "title": title, "tier": tier, "rarity": rarity, "planes": planes,
            "official_description": desc, "has_system_rule": srule is not None,
            "impact_level": str((srule or {}).get("impact_level") or ""),
            "system_notes": str((srule or {}).get("decision_notes") or ""),
            "system_summary": _format_rule_summary_yaml(srule) if srule else ""}
def _yaml_index(fname: str, *keys: str) -> dict:
    idx = {k: {} for k in keys}
    for r in (_load_yaml_safe(fname, {}).get("rules") or []):
        if isinstance(r, dict):
            for k in keys:
                if r.get(k): idx[k][str(r[k]).strip()] = r
    return idx
def _build_special_rules_catalog() -> dict:
    halo = _yaml_index("protagonist_halo_rules.yaml", "halo_id", "title")
    halo_items = []
    for title, info in sorted((_load_json_safe("protagonist_halo_weights.json", {}).get("by_title") or {}).items(),
                              key=lambda kv: str((kv[1] or {}).get("halo_id", kv[0]))):
        if not isinstance(info, dict): continue
        hid = str(info.get("halo_id") or title).strip()
        halo_items.append(_rule_item("halo", hid, str(title).strip(), str(info.get("tier") or "").strip(), "", "",
                                     str(info.get("description") or "").strip(),
                                     halo["halo_id"].get(hid) or halo["title"].get(title)))
    inv = {"environment": {}, "strategy": {}}
    for r in (_load_yaml_safe("high_impact_investment_rules.yaml", {}).get("rules") or []):
        if not isinstance(r, dict): continue
        stype = str(r.get("source_type") or "").strip().lower()
        try: cid = int(r.get("content_id") or 0)
        except (TypeError, ValueError): cid = 0
        if cid > 0 and stype in inv: inv[stype][cid] = r
    def _wiki_items(fname: str, list_key: str, category: str, rules: dict, rk: str = "", pk: str = "") -> list:
        raw = _load_json_safe(fname, [])
        if isinstance(raw, dict): raw = raw.get(list_key) or raw.get("items") or []
        items = []
        for e in sorted(raw, key=lambda x: int(x.get("content_id") or 0)):
            if not isinstance(e, dict): continue
            cid, bi = int(e.get("content_id") or 0), (e.get("basic_info") or {})
            items.append(_rule_item(category, str(cid), str(e.get("title") or "").strip(), "",
                                    str(bi.get(rk) or "").strip() if rk else "",
                                    str(bi.get(pk) or "").strip() if pk else "",
                                    str(bi.get("介绍") or "").strip(), rules.get(cid)))
        return items
    rules_by_variant = _yaml_index("partner_rules.yaml", "variant_id")["variant_id"]
    partner_items = []
    for vid, info in sorted((_load_json_safe("partner_variants.json", {}).get("by_variant_id") or {}).items()):
        if not isinstance(info, dict): continue
        kws = [str(k) for k in (info.get("effect_keywords") or []) if str(k).strip()]
        parts = ([str(info["notes"]).strip()] if info.get("notes") else []) + (
            ["关键词：" + " / ".join(kws)] if kws else [])
        partner_items.append(_rule_item(
            "partner", str(vid).strip(), str(info.get("display_label") or info.get("partner_name") or vid).strip(),
            str(info.get("decision_profile") or "").strip(), "", "", "\n".join(parts), rules_by_variant.get(vid)))
    return {"halo": halo_items,
            "environment": _wiki_items("sr_wiki_investment_environments.json", "environments", "environment",
                                       inv["environment"]),
            "strategy": _wiki_items("sr_wiki_investment_strategies.json", "strategies", "strategy",
                                    inv["strategy"], "稀有度", "来源"),
            "partner": partner_items}
def _load_user_special_rule_notes() -> dict:
    loaded = _load_json_safe("user_special_rule_notes.json", {})
    if not isinstance(loaded, dict): return {"items": {}, "custom_rules": []}
    return {"items": loaded.get("items") if isinstance(loaded.get("items"), dict) else {},
            "custom_rules": loaded.get("custom_rules") if isinstance(loaded.get("custom_rules"), list) else []}
async def get_special_rule_notes():
    saved = _load_user_special_rule_notes()
    return {"success": True, "catalog": _build_special_rules_catalog(),
            "notes": saved["items"], "custom_rules": saved["custom_rules"]}
_route("/api/special-rule-notes", "get_special_rule_notes", get_special_rule_notes)
def _note_meta(val: dict):
    st = str(val.get("status") or "pending").strip().lower()
    prio = str(val.get("priority") or "medium").strip().lower()
    return ((st if st in _VALID_NOTE_STATUS else "pending"), (prio if prio in _VALID_NOTE_PRIORITY else "medium"),
            str(val.get("natural_rule") or "").strip())
async def save_special_rule_notes(request: Request):
    """原子保存用户自然语言规则至 data/user_special_rule_notes.json"""
    data = await _read_json(request)
    if not isinstance(data, dict): return _bad("Invalid JSON schema: expected object")
    raw_items, raw_custom = data.get("items"), data.get("custom_rules")
    if raw_items is not None and not isinstance(raw_items, dict): return _bad("'items' must be a dict")
    if raw_custom is not None and not isinstance(raw_custom, list): return _bad("'custom_rules' must be a list")
    now, items, custom, pending = time.strftime("%Y-%m-%dT%H:%M:%S"), {}, [], 0
    for key, val in (raw_items or {}).items():
        if not isinstance(val, dict): continue
        st, prio, nl = _note_meta(val)
        if not nl and st == "pending": continue
        items[str(key).strip()] = {"category": str(val.get("category") or "").strip(), "item_id": str(val.get("item_id") or "").strip(),
                                   "title": str(val.get("title") or "").strip(), "natural_rule": nl, "status": st, "priority": prio,
                                   "updated_at": str(val.get("updated_at") or now)}
        pending += 1 if (nl and st == "pending") else 0
    for cr in (raw_custom or []):
        if not isinstance(cr, dict): continue
        st, prio, nl = _note_meta(cr)
        title = str(cr.get("title") or "").strip()
        if not (nl or title): continue
        custom.append({"id": str(cr.get("id") or f"custom_{int(time.time() * 1000)}").strip(), "scope": str(cr.get("scope") or "全局运营").strip(),
                       "title": title, "natural_rule": nl, "status": st, "priority": prio, "updated_at": str(cr.get("updated_at") or now)})
        pending += 1 if (nl and st == "pending") else 0
    _atomic_save("user_special_rule_notes.json", {"schema_version": "1.0", "updated_at": now, "items": items, "custom_rules": custom}, protected=True, sync=False)
    _publish_studio_updated(request, "special_rule_notes", count=len(items) + len(custom))
    return {"success": True, "saved_count": len(items) + len(custom), "pending_count": pending, "items": items, "custom_rules": custom}
_route("/api/special-rule-notes", "save_special_rule_notes", save_special_rule_notes, "POST", csrf=True)
async def export_special_rule_notes_md():
    """导出用户填写的待同步自然语言规则为 Markdown"""
    catalog, saved = _build_special_rules_catalog(), _load_user_special_rule_notes()
    cat_labels = {"halo": "主角光环", "environment": "投资环境", "strategy": "投资策略", "partner": "奇遇伙伴"}
    cat = {f"{c}::{it['item_id']}": it for c, items in catalog.items() for it in items}
    po, pc = {"high": 0, "medium": 1, "low": 2}, {"high": "高", "medium": "中", "low": "低"}
    pend = sorted([(k, v) for k, v in saved["items"].items()
                   if (v.get("natural_rule") or "").strip() and v.get("status", "pending") == "pending"],
                  key=lambda kv: (po.get(kv[1].get("priority", "medium"), 1), kv[0]))
    lines = ["# 待同步特殊规则清单（自然语言描述）", ""]
    for cname in ("halo", "environment", "strategy", "partner"):
        group = [(k, v) for k, v in pend if v.get("category") == cname]
        if not group: continue
        lines.append(f"## {cat_labels[cname]}（{len(group)} 条）")
        for k, v in group:
            meta = cat.get(k) or {}
            lines.append(f"### [{pc.get(v.get('priority', 'medium'), '中')}] {v.get('title')} (@BT@{v.get('item_id')}@BT@)")
            if meta.get("official_description"): lines.append(f"- **官方描述**：{meta['official_description']}")
            if meta.get("system_notes"): lines.append(f"- **当前系统规则**：{meta['system_notes']}")
            lines += [f"- **用户要求**：{v['natural_rule']}", ""]
    custom = [cr for cr in saved["custom_rules"] if (cr.get("natural_rule") or "").strip() and cr.get("status", "pending") == "pending"]
    if custom: lines.append(f"## 自由补充规则（{len(custom)} 条）")
    for cr in custom:
        lines += [f"### [{pc.get(cr.get('priority', 'medium'), '中')}][{cr.get('scope', '全局')}] {cr.get('title')}",
                  f"- **用户要求**：{cr['natural_rule']}", ""]
    if len(lines) <= 2:
        return {"success": True, "markdown": "当前没有状态为「待 AI 同步」的自然语言规则。\n（在任意卡片输入框中填写规则后会自动标记为待同步并保存。）"}
    return {"success": True, "markdown": "\n".join(lines).strip() + "\n"}
_route("/api/special-rule-notes/export-md", "export_special_rule_notes_md", export_special_rule_notes_md)
_VALID_ROLE_CLASS_TYPES = ("主c", "辅助", "生存")
_VALID_BOND_CLASS_TYPES = ("主攻", "辅助", "陷阱")
def _read_entity_list(filename: str, key: str) -> list:
    raw = _load_json(filename, [])
    if isinstance(raw, dict) and key in raw: return raw[key]
    return raw if isinstance(raw, list) else []
def _load_class_map(filename: str, field: str, valid: tuple) -> dict:
    loaded, out = _load_json(filename, {}), {}
    if isinstance(loaded, dict) and isinstance(loaded.get(field), dict):
        for k, v in loaded[field].items():
            if isinstance(v, list): out[str(k).strip()] = [str(t).strip() for t in v if str(t).strip() in valid]
    return out
def _clean_class_map(raw: dict, valid: tuple, label: str):
    cleaned = {}
    for k, v in raw.items():
        name = str(k or "").strip()
        if not name: continue
        if not isinstance(v, list): return None, _bad(f"{label} '{name}' value must be a list")
        types = []
        for t in v:
            ts = str(t or "").strip()
            if ts not in valid: return None, _bad(f"Invalid {label.lower()} type '{ts}' for '{name}'")
            if ts not in types: types.append(ts)
        cleaned[name] = types
    return cleaned, None
async def _save_classifications(request: Request, filename: str, field: str, valid: tuple, label: str,
                                aliases: tuple, schema: str):
    data = await _read_json(request)
    raw = next((data.get(a) for a in aliases if isinstance(data, dict) and data.get(a) is not None), None)
    if not isinstance(raw, dict): return _bad(f"Invalid JSON schema: expected {schema}")
    cleaned, err = _clean_class_map(raw, valid, label)
    if err: return err
    _atomic_save(filename, {"schema_version": "1.0", "valid_types": list(valid), field: cleaned}, protected=True)
    _publish_studio_updated(request, field, count=len(cleaned))
    return {"success": True, "count": len(cleaned), field: cleaned}
async def get_role_classifications():
    active_chars = [c for c in _read_entity_list("characters.json", "characters")
                    if isinstance(c, dict) and c.get("name") and c.get("status") != "deprecated"
                    and (not c.get("season") or "S2" in c.get("season"))]
    roles_map = _load_class_map("role_classifications.json", "roles", _VALID_ROLE_CLASS_TYPES)
    for c in active_chars:  # 缺省角色按 tags 补齐默认值（仅展示，不强写磁盘）
        tags = set(str(t).strip() for t in (c.get("tags") or []))
        roles_map.setdefault(str(c["name"]).strip(),
                             (["主c"] if "输出" in tags else []) + (["辅助"] if "辅助" in tags else [])
                             + (["生存"] if ("治疗" in tags or "护盾" in tags) else []))
    return {"success": True, "valid_types": list(_VALID_ROLE_CLASS_TYPES),
            "characters": active_chars, "roles": roles_map}
_route("/api/role-classifications", "get_role_classifications", get_role_classifications)
async def save_role_classifications(request: Request):
    return await _save_classifications(request, "role_classifications.json", "roles", _VALID_ROLE_CLASS_TYPES,
                                       "Role", ("roles",), "{'roles': {...}}")
_route("/api/role-classifications", "save_role_classifications", save_role_classifications, "POST", csrf=True)
async def get_bond_classifications():
    bonds_list = _read_entity_list("bonds.json", "bonds")
    bonds_map = _load_class_map("bond_classifications.json", "bonds", _VALID_BOND_CLASS_TYPES)
    for b in bonds_list:
        if isinstance(b, dict) and b.get("name"): bonds_map.setdefault(str(b["name"]).strip(), [])
    return {"success": True, "valid_types": list(_VALID_BOND_CLASS_TYPES),
            "bonds": bonds_list, "classifications": bonds_map}
_route("/api/bond-classifications", "get_bond_classifications", get_bond_classifications)
async def save_bond_classifications(request: Request):
    return await _save_classifications(request, "bond_classifications.json", "bonds", _VALID_BOND_CLASS_TYPES,
                                       "Bond", ("bonds", "classifications"), "{'bonds': {...}}")
_route("/api/bond-classifications", "save_bond_classifications", save_bond_classifications, "POST", csrf=True)
async def scorer_get_all():
    root_override = _project_root_override_value
    def _list(name: str, key: str) -> Any:
        raw = studio_io._read_json(studio_io.resolve_read_file(name, root_override), [])
        return raw.get(key, []) if isinstance(raw, dict) else raw
    def _dict(name: str) -> dict:
        raw = studio_io._read_json(studio_io.resolve_read_file(name, root_override), {})
        return raw if isinstance(raw, dict) else {}
    return {"success": True, "characters": _list("characters.json", "characters"),
            "bonds": _list("bonds.json", "bonds"), "equipment": _list("equipment.json", "equipment"),
            "equipment_weights": _dict("equipment_weights.json"), "strategies": _dict("investment_strategy_weights.json"),
            "environments": _dict("investment_environment_weights.json"),
            "halos": studio_io.load_module_config("halos", project_root=root_override)}
_route("/api/scorer/all", "scorer_get_all", scorer_get_all)
async def studio_bootstrap():
    return {"success": True, **studio_io.get_bootstrap_data(project_root=_project_root_override_value)}
_route("/api/studio/bootstrap", "studio_bootstrap", studio_bootstrap)
@router.get("/api/studio/config/{module}")
async def studio_get_config(module: str):
    try:
        return {"success": True, "module": module,
                "data": studio_io.load_module_config(module, project_root=_project_root_override_value)}
    except ValueError as ve: return _bad(str(ve))
    except Exception as e: return _resp({"success": False, "error": str(e)}, 500)
@router.post("/api/studio/config/{module}")
async def studio_save_config(module: str, request: Request):
    if (csrf_error := check_csrf(request)): return csrf_error
    payload = await _read_json(request)
    if not isinstance(payload, dict): return _bad("Invalid JSON format: Root must be an object")
    try:
        with file_write_lock: res = studio_io.save_module_config(module, payload,
                                                                project_root=_project_root_override_value)
        if _project_root_override_value is None: _sync_in_memory_caches()
        _publish_studio_updated(request, module, count=res.get("count"))
        return {"success": True, "module": module, **res}
    except ValueError as ve: return _bad(str(ve))
    except Exception as e: return _resp({"success": False, "error": str(e)}, 500)
async def studio_export_zip(request: Request):
    return Response(content=studio_io.build_export_zip_bytes(project_root=_project_root_override_value),
                    media_type="application/zip",
                    headers={"Content-Disposition": "attachment; filename=currency_war_config_"
                                                    f"{time.strftime('%Y%m%d_%H%M%S')}.zip"})
_route("/api/studio/export_zip", "studio_export_zip", studio_export_zip)
async def _save_investment_weights(request: Request, filename: str, key: str, tier_checks: bool):
    try: header_len = int(request.headers.get("Content-Length", 0))
    except (ValueError, TypeError): header_len = 0
    if max(_content_length(request) or 0, header_len) > MAX_PAYLOAD_SIZE:
        return _bad("Payload too large: exceeds 10MB limit", 413)
    data = await _read_json(request)
    if not isinstance(data, dict): return _bad("Invalid JSON schema: Root must be an object")
    if key in data and not isinstance(data[key], (list, dict)): return _bad(f"Invalid schema: '{key}' must be a list or object")
    if tier_checks:
        for fld in ("by_title", "tier_summary"):
            if fld in data and not isinstance(data[fld], dict): return _bad(f"Invalid schema: '{fld}' must be an object")
    item_count = max(len(data[key]) if isinstance(data.get(key), (list, dict)) else 0,
                     len(data["by_title"]) if isinstance(data.get("by_title"), dict) else 0)
    if item_count == 0 and not data.get("allow_empty", False):
        return _bad("Refusing to overwrite database with empty data. Pass 'allow_empty': true if intentional.")
    _atomic_save(filename, data)
    _publish_studio_updated(request, key, count=item_count)
    return {"success": True, "path": os.path.join(project_root, "data", filename), "count": item_count}
async def save_strategy_weights(request: Request):
    return await _save_investment_weights(request, "investment_strategy_weights.json", "strategies", True)
async def save_environment_weights(request: Request):
    return await _save_investment_weights(request, "investment_environment_weights.json", "environments", False)
_route("/api/save_strategy_weights", "save_strategy_weights", save_strategy_weights, "POST", csrf=True)
_route("/api/save_environment_weights", "save_environment_weights", save_environment_weights, "POST", csrf=True)
def _raw_and_weights(raw_name: str, list_key: str, weights_name: str):
    raw = _load_json(raw_name)
    if isinstance(raw, list): items = raw
    elif isinstance(raw, dict) and isinstance(raw.get(list_key), list): items = raw[list_key]
    else: items = []
    weights = _load_json(weights_name, {})
    return items, (weights if isinstance(weights, dict) else {})
async def get_environments():
    raw_environments, weights = _raw_and_weights(
        "sr_wiki_investment_environments.json", "environments", "investment_environment_weights.json")
    return {"success": True, "raw_environments": raw_environments, "weights": weights}
async def get_strategies():
    raw_strategies, weights = _raw_and_weights(
        "sr_wiki_investment_strategies.json", "strategies", "investment_strategy_weights.json")
    return {"success": True, "raw_strategies": raw_strategies, "weights": weights}
_route("/api/environments", "get_environments", get_environments)
_route("/api/strategies", "get_strategies", get_strategies)
def _candidate_main_bonds() -> list:
    try:
        from core.season.manager import get_season_manager
        if (sm := get_season_manager()) is not None and hasattr(sm, "get_candidate_main_bonds"):
            if (found := [str(b) for b in sm.get_candidate_main_bonds() if str(b).strip()]): return found
    except Exception: pass
    try:
        from core.settings import GLOBAL_SETTINGS
        return [str(b) for b in getattr(GLOBAL_SETTINGS.bench, "candidate_main_bonds", ()) if str(b).strip()]
    except Exception: return []
async def get_weights():
    return {"success": True, "characters": _read_entity_list("characters.json", "characters"),
            "bonds": _read_entity_list("bonds.json", "bonds"), "candidate_main_bonds": _candidate_main_bonds()}
_route("/api/weights", "get_weights", get_weights)
# 前端可原地更新的「数值权重」字段白名单：只按 name/id 匹配改这些数值，其余结构字段只读。
_CHARACTER_WEIGHT_MERGE_FIELDS = ("base_score", "weight", "score")
_BOND_WEIGHT_MERGE_FIELDS = ("base_weight", "weight", "score")
async def save_weights(request: Request):
    """按 name/id 原地合并角色基础分与羁绊权重（绝不整文件覆盖权威 SSOT）"""
    data = await _read_json(request)
    if not isinstance(data, dict): return _bad("Root must be an object")
    chars, bonds = data.get("characters"), data.get("bonds")
    if chars is None and bonds is None: return _bad("Missing characters/bonds")
    if chars is not None and not isinstance(chars, list): return _bad("characters must be a list")
    if bonds is not None and not isinstance(bonds, list): return _bad("bonds must be a list")
    merged = {"characters": 0, "bonds": 0}
    with file_write_lock:
        target_dirs = _get_target_data_dirs()
        writer = get_config_write_service(target_dirs[0])
        for key, fname, fields in (("characters", "characters.json", _CHARACTER_WEIGHT_MERGE_FIELDS), ("bonds", "bonds.json", _BOND_WEIGHT_MERGE_FIELDS)):
            if isinstance(rows := data.get(key), list) and rows:
                merged[key] = writer.merge_entity_numeric_weights(fname, rows, key_fields=("id", "name"),
                                                                  weight_fields=fields, mirror_dirs=target_dirs[1:]).updated
    _sync_in_memory_caches()
    _publish_studio_updated(request, "weights", merged=merged)
    return {"success": True, "mode": "merge_in_place",
            "message": "Weights merged into authoritative SSOT (no entries removed)", "merged": merged}
_route("/api/save_weights", "save_weights", save_weights, "POST", csrf=True, bad400=True)
async def get_equipment_data():
    return {"success": True, "character_equipment": _load_json("character_equipment.json", {}),
            "equipment": _load_json("equipment.json", []),
            "synthesis_tree": _load_json("equipment_synthesis_tree.json", {}),
            "characters": _read_entity_list("characters.json", "characters")}
_route("/api/equipment", "get_equipment_data", get_equipment_data)
async def save_character_equipment(request: Request):
    data = await _read_json(request)
    if not isinstance(data, dict): return _bad("Root must be an object")
    if not data and not request.query_params.get("allow_empty"):
        return _bad("Refusing to overwrite with empty data")
    with file_write_lock:
        for d_path in _get_target_data_dirs():
            get_config_write_service(d_path).write_json("character_equipment.json", data)
    _sync_in_memory_caches()
    _publish_studio_updated(request, "character_equipment", count=len(data))
    return {"success": True, "message": "Character equipment saved successfully", "count": len(data)}
_route("/api/save_character_equipment", "save_character_equipment", save_character_equipment, "POST", csrf=True)
async def save_equipment_weights(request: Request):
    """保存基础装备与进阶装备权重（合并写 equipment.json / equipment_weights.json）"""
    data = await _read_json(request)
    if not isinstance(data, dict): return _bad("Root must be an object of item_name -> weight")
    weights_dict = data.get("weights") if "weights" in data and isinstance(data["weights"], dict) else data
    numeric_weights = {}
    for k, v in weights_dict.items():
        try: numeric_weights[str(k)] = float(v)
        except (ValueError, TypeError): continue
    with file_write_lock:
        target_dirs = _get_target_data_dirs()
        incoming = [{"name": k, "weight": v} for k, v in numeric_weights.items()]
        if incoming:  # equipment.json 为 SSOT 静态实体：只允许原地合并 weight 数值字段
            get_config_write_service(target_dirs[0]).merge_entity_numeric_weights(
                "equipment.json", incoming, key_fields=("name",), weight_fields=("weight",), mirror_dirs=target_dirs[1:])
        for d_path in target_dirs:  # equipment_weights.json 为用户可编辑权重表：合并后原子落盘
            cur_w = dict(studio_io._read_json(os.path.join(d_path, "equipment_weights.json"), {}))
            cur_w.update(numeric_weights)
            get_config_write_service(d_path).write_json("equipment_weights.json", cur_w)
    _sync_in_memory_caches()
    _publish_studio_updated(request, "equipment_weights", count=len(weights_dict))
    return {"success": True, "message": "Equipment weights saved successfully", "count": len(weights_dict)}
_route("/api/save_equipment_weights", "save_equipment_weights", save_equipment_weights, "POST", csrf=True)
async def get_status():
    with sync_lock: board, shop, capture_state = list(board_characters), list(shop_characters), is_capture_active
    with recommender_lock: rec_results = recommender_inst.get_recommendations(board, shop)
    return {"board": board, "shop": shop, "is_capture_active": capture_state, "recommendations": rec_results}
_route("/api/status", "get_status", get_status)
def _board_name(request: Request, data: Any):
    if not isinstance(data, dict):
        return None, _resp({"success": False, "error": "Invalid JSON schema: Root must be an object"}, 400)
    if not isinstance(data.get("name"), str):
        return None, _resp({"success": False, "error": "Invalid schema: 'name' must be a string"}, 400)
    return data["name"].strip(), None
async def add_to_board(request: Request):
    name, err = _board_name(request, await _read_json(request))
    if err: return err
    with recommender_lock: known_chars = recommender_inst.characters
    if not name or name not in known_chars: return _resp({"success": False, "error": "Invalid character name"}, 400)
    with sync_lock:
        if name not in board_characters: board_characters.append(name)
    return {"success": True, "board": board_characters}
async def remove_from_board(request: Request):
    name, err = _board_name(request, await _read_json(request))
    if err: return err
    with sync_lock:
        if name in board_characters: board_characters.remove(name)
    return {"success": True, "board": board_characters}
async def clear_board():
    global board_characters
    with sync_lock: board_characters = []
    return {"success": True, "board": board_characters}
async def update_shop(request: Request):
    global shop_characters
    data = await _read_json(request)
    if not isinstance(data, dict):
        return _resp({"success": False, "error": "Invalid JSON schema: Root must be an object"}, 400)
    new_shop = data.get("shop")
    if not isinstance(new_shop, list):
        return _resp({"success": False, "error": "Invalid schema: 'shop' must be a list"}, 400)
    if len(new_shop) != 5:
        return _resp({"success": False, "error": "Shop must contain exactly 5 elements"}, 400)
    if not all(isinstance(x, str) for x in new_shop):  # 严格类型校验，杜绝 int/None 触发 .strip() 500
        return _resp({"success": False, "error": "Invalid schema: all shop slots must be strings"}, 400)
    with sync_lock: shop_characters = [x.strip() for x in new_shop]
    return {"success": True, "shop": shop_characters}
async def learn_slot(request: Request):
    """学习指定商店槽位的头像模板并即时回填识别缓存"""
    global shop_characters
    data = await _read_json(request)
    name, err = _board_name(request, data)
    if err: return err
    slot_idx = data.get("slot_index", None)
    with recommender_lock: known_chars = recommender_inst.characters
    if not name or name not in known_chars: return _resp({"success": False, "error": "Invalid character name."}, 400)
    if isinstance(slot_idx, bool) or not isinstance(slot_idx, int):  # bool 是 int 子类需排除
        return _bad("Invalid schema: 'slot_index' must be an integer")
    if not 0 <= slot_idx < 5: return _resp({"success": False, "error": "Invalid slot index (0-4)."}, 400)
    if not perception_inst.learn_shop_slot(name, slot_idx):
        return _resp({"success": False, "error": "Failed to crop template. Make sure capture is active and the window is visible."}, 500)
    with sync_lock: shop_characters[slot_idx] = name
    return {"success": True, "message": f"Successfully learned '{name}' portrait template."}
_route("/api/board/add", "add_to_board", add_to_board, "POST")
_route("/api/board/remove", "remove_from_board", remove_from_board, "POST")
_route("/api/board/clear", "clear_board", clear_board, "POST")
_route("/api/shop/update", "update_shop", update_shop, "POST")
_route("/api/perception/learn", "learn_slot", learn_slot, "POST")
async def toggle_capture(request: Request):
    """开启/关闭共享底座捕获与后台识别同步线程"""
    global is_capture_active, sync_thread, sync_stop
    raw = await _read_body_limited(request, MAX_PAYLOAD_SIZE)
    data: Any = {}
    if raw and raw.strip():  # 允许无请求体；一旦携带（含 chunked）则必须是合法 JSON 对象
        try: data = json.loads(raw.decode("utf-8"))
        except Exception: return _bad("Invalid JSON")
        if not isinstance(data, dict): return _bad("Invalid JSON schema: Root must be an object")
    enable = data.get("enable", not is_capture_active)
    if not isinstance(enable, bool): return _bad("Invalid schema: 'enable' must be a boolean")
    if not enable:
        with sync_lock:  # 关闭捕获：幂等安全退出
            if not is_capture_active and (sync_thread is None or not sync_thread.is_alive()):
                return {"success": True, "is_capture_active": False, "message": "GPU Capture deactivated."}
            is_capture_active = False
            if sync_stop: sync_stop.set()
            th = sync_thread
        try: perception_inst.stop()
        except Exception as e: logger.warning(f"Error stopping perception instance: {e}")
        if th and th.is_alive(): th.join(timeout=2.0)
        return {"success": True, "is_capture_active": False, "message": "GPU Capture deactivated."}
    with sync_lock:
        if is_capture_active and sync_thread and sync_thread.is_alive():
            return {"success": True, "is_capture_active": True, "message": "GPU Capture is already active."}
        old_th = sync_thread if sync_thread and sync_thread.is_alive() else None
        if old_th: sync_stop.set()  # 已有旧线程：先通知退出，稍后 join
    if old_th is not None: old_th.join(timeout=2.0)
    with sync_lock:
        if is_capture_active and sync_thread and sync_thread.is_alive():  # 再次确认未被并发开启
            return {"success": True, "is_capture_active": True, "message": "GPU Capture is already active."}
        if not perception_inst.start():
            return _resp({"success": False, "is_capture_active": False, "error": "Game window not found. Make sure Honkai: Star Rail is running in background/windowed."}, 400)
        is_capture_active = True
        sync_stop = threading.Event()
        sync_thread = threading.Thread(target=bg_perception_sync, args=(sync_stop,), daemon=True)
        sync_thread.start()
        return {"success": True, "is_capture_active": True, "message": "GPU Capture active."}
_route("/api/capture/toggle", "toggle_capture", toggle_capture, "POST")
async def get_db():
    """返回 SSOT 中的角色/羁绊/装备清单（失败回退推荐器内存缓存）"""
    try:
        from core.season.repository import get_data_repository
        repo = get_data_repository()
        raw_chars, raw_bonds = repo.get_json("characters.json", default=[]), repo.get_json("bonds.json", default=[])
        raw_equip = repo.get_json("equipment.json", default=[])
        if isinstance(raw_chars, list) and isinstance(raw_bonds, list) and isinstance(raw_equip, list) and raw_chars:
            return {"characters": raw_chars, "bonds": raw_bonds, "equipment": raw_equip}
    except Exception:
        pass
    with recommender_lock:
        return {"characters": list(recommender_inst.characters.values()), "bonds": list(recommender_inst.bonds.values()),
                "equipment": list(recommender_inst.equipment.values())}
_route("/api/db", "get_db", get_db)
_lineup_model_lock = threading.Lock()
_lineup_policy_engine = None
def _get_lineup_policy_engine():
    global _lineup_policy_engine
    es = getattr(perception_inst, "_engine_service", None)
    if es is not None and hasattr(es, "get_readonly_policy_engine"):
        return es.get_readonly_policy_engine()
    if _lineup_policy_engine is None:
        with _lineup_model_lock:
            if _lineup_policy_engine is None:
                from core.decision.currency_war_policy import CurrencyWarPolicyEngine
                _lineup_policy_engine = CurrencyWarPolicyEngine()
    return _lineup_policy_engine
def _fallback_boss_plan() -> dict:
    return {"active_count": 0, "alerts": [], "avoid_bonds": [], "counter_bonds": [],
            "match_bosses": [None, None, None], "need_cleanse": False, "need_healer": False}
def _lineup_status() -> dict:
    """返回统一阵容推理模型（ONNX + 官方攻略库）的实时状态、攻略摘要与 3 专怪 Boss 克制状态"""
    try:
        pe = _get_lineup_policy_engine()
        scorer = getattr(pe, "lineup_model_scorer", None)
        meta = dict(getattr(scorer, "_meta", None) or {}) if scorer is not None else {}
        try:
            from core.decision.boss_counter import evaluate_match_boss_plan
            boss_plan = evaluate_match_boss_plan(current_plane=0).to_summary_dict()
        except Exception as boss_err:
            logger.warning("Boss counter evaluation degraded: %s", boss_err)
            boss_plan = _fallback_boss_plan()
        return {"success": True, "degraded": False, "boss_counter_plan": boss_plan,
                "available": bool(scorer is not None and getattr(scorer, "is_available", False)),
                "guides_count": len(getattr(scorer, "_guides", None) or ()) if scorer is not None else 0,
                "model_type": meta.get("model_type", ""), "exported_at": meta.get("exported_at", ""),
                "val_metrics": meta.get("val_metrics", {}), "main_bond": getattr(pe, "main_bond", ""),
                "support_bond": getattr(pe, "support_bond", ""),
                "support_bonds": list(pe.get_active_support_bonds()) if hasattr(pe, "get_active_support_bonds") else [],
                "active_guide_summary": dict(getattr(pe, "active_guide_summary", None) or {}),
                "lineup_commitment": dict(pe.get_lineup_commitment_snapshot()) if hasattr(pe, "get_lineup_commitment_snapshot") else {}}
    except Exception as e:
        logger.warning("Lineup model status degraded: %s", e)
        return {"success": True, "degraded": True, "error": str(e), "available": False, "guides_count": 0,
                "model_type": "", "exported_at": "", "val_metrics": {}, "main_bond": "", "support_bond": "",
                "support_bonds": [], "active_guide_summary": {}, "lineup_commitment": {}, "boss_counter_plan": _fallback_boss_plan()}
async def api_lineup_model_status():
    return _lineup_status()
async def api_lineup_model_status_legacy():
    return _lineup_status()
_route("/api/lineup-model-status", "api_lineup_model_status", api_lineup_model_status)
_route("/api/lineup_model_status", "api_lineup_model_status_legacy", api_lineup_model_status_legacy)
