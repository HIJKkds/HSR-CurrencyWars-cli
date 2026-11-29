import os
import sys
import json
import threading
import time
import shutil
import urllib.parse
import logging

logger = logging.getLogger("WebServer")

# 确保路径解析与模块加载安全
base_dir = os.path.dirname(os.path.abspath(__file__))
if base_dir not in sys.path:
    sys.path.append(base_dir)

project_root = os.path.dirname(base_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from flask import Flask, request, jsonify, send_file, Response

try:
    from web.perception import Perception
    from web import studio_io
except ImportError:
    from perception import Perception
    import studio_io

from core.season.recommender import Recommender

app = Flask(__name__)
MAX_PAYLOAD_SIZE = 10 * 1024 * 1024  # 10MB 最大请求体大小限制，防止 DoS
app.config['MAX_CONTENT_LENGTH'] = MAX_PAYLOAD_SIZE

# Global state
board_characters = []
shop_characters = ["-"] * 5
is_capture_active = False
perception_inst = Perception()
recommender_inst = Recommender()

# Background thread to sync WGC capture with state
sync_thread = None
sync_lock = threading.Lock()
sync_stop = threading.Event()
file_write_lock = threading.RLock()
recommender_lock = threading.RLock()


def _get_target_data_dirs() -> list:
    """动态解析全局 data/ 与当前激活赛季的数据目录（去重保序）"""
    dirs = []
    default_data = os.path.join(project_root, 'data')
    if os.path.exists(default_data):
        dirs.append(default_data)
    season_data = None
    try:
        from core.season.manager import get_season_manager
        sm = get_season_manager()
        if sm is not None and getattr(sm, "season_dir", None):
            cand = os.path.join(str(sm.season_dir), 'data')
            if os.path.exists(cand):
                season_data = cand
    except Exception:
        season_data = None
    if season_data and os.path.abspath(season_data) not in {os.path.abspath(d) for d in dirs}:
        dirs.append(season_data)
    return dirs or [default_data]


def _resolve_read_data_file(filename: str) -> str:
    """优先从全局 data/ 或当前激活赛季 data/ 解析待读取配置文件路径"""
    for d_path in _get_target_data_dirs():
        cand = os.path.join(d_path, filename)
        if os.path.exists(cand):
            return cand
    return os.path.join(project_root, 'data', filename)

def bg_perception_sync(stop_ev: threading.Event):
    global shop_characters, is_capture_active
    logger.info("Background perception capture thread started.")
    while not stop_ev.is_set():
        with sync_lock:
            if not is_capture_active:
                break
        
        try:
            # Query recognized shop slots from GPU WGC capture
            recognized = perception_inst.recognize_shop()
            
            # Update the global state
            with sync_lock:
                for idx, name in enumerate(recognized):
                    if name is not None:
                        shop_characters[idx] = name
                    # If None (unrecognized), we leave it or write '-' depending on preference
                    # We can keep it if recognized is not empty
        except Exception as e:
            logger.exception(f"Perception sync error: {e}")
            
        stop_ev.wait(1.0)  # 可被立即唤醒，替代 time.sleep(1.0)

@app.route('/')
def index():
    # Simple HTML template server - we will output the index page
    try:
        tmpl_path = os.path.join(base_dir, 'templates', 'index.html')
        return send_file(tmpl_path, mimetype="text/html")
    except Exception as e:
        return f"<h3>Index template missing. Error: {str(e)}</h3>"

@app.route('/strategies')
def strategies():
    """投资策略权重与 T 度分级工作台"""
    try:
        tmpl_path = os.path.join(base_dir, 'templates', 'investment_strategy_tuner.html')
        return send_file(tmpl_path, mimetype="text/html")
    except Exception as e:
        return f"<h3>Strategy tuner template missing. Error: {str(e)}</h3>"

@app.route('/environments')
def environments():
    """投资环境权重与 T 度分级工作台"""
    try:
        tmpl_path = os.path.join(base_dir, 'templates', 'investment_environment_tuner.html')
        return send_file(tmpl_path, mimetype="text/html")
    except Exception as e:
        return f"<h3>Environment tuner template missing. Error: {str(e)}</h3>"

@app.route('/weights')
def weight_editor():
    """角色与羁绊决策权重可视化调优工作台"""
    try:
        tmpl_path = os.path.join(base_dir, 'templates', 'weight_editor.html')
        return send_file(tmpl_path, mimetype="text/html")
    except Exception as e:
        return f"<h3>Weight editor template missing. Error: {str(e)}</h3>"

@app.route('/equipment')
def equipment_customizer():
    """角色最优进阶装备定制与装备权重调优工作台"""
    try:
        tmpl_path = os.path.join(base_dir, 'templates', 'equipment_customizer.html')
        return send_file(tmpl_path, mimetype="text/html")
    except Exception as e:
        return f"<h3>Equipment customizer template missing. Error: {str(e)}</h3>"


@app.route('/studio')
def data_studio():
    """Season 2 动态数据配置与模板别名工作台（兼测试台）"""
    try:
        tmpl_path = os.path.join(base_dir, 'templates', 'studio.html')
        return send_file(tmpl_path, mimetype="text/html")
    except Exception as e:
        return f"<h3>Studio template missing. Error: {str(e)}</h3>"


@app.route('/scorer')
def interactive_scorer():
    """统一可交互打分面板：角色 / 装备 / 投资环境 / 投资策略 / 主角光环"""
    try:
        tmpl_path = os.path.join(base_dir, 'templates', 'scorer.html')
        return send_file(tmpl_path, mimetype="text/html")
    except Exception as e:
        return f"<h3>Scorer template missing. Error: {str(e)}</h3>"


@app.route('/role-classifier')
def role_classifier_page():
    """角色职责分类工作台（主c / 辅助 / 生存，不互斥）"""
    try:
        tmpl_path = os.path.join(base_dir, 'templates', 'role_classifier.html')
        return send_file(tmpl_path, mimetype="text/html")
    except Exception as e:
        return f"<h3>Role classifier template missing. Error: {str(e)}</h3>"


@app.route('/bond-classifier')
def bond_classifier_page():
    """羁绊定位分类工作台（主攻 / 辅助 / 陷阱，不互斥）"""
    try:
        tmpl_path = os.path.join(base_dir, 'templates', 'bond_classifier.html')
        return send_file(tmpl_path, mimetype="text/html")
    except Exception as e:
        return f"<h3>Bond classifier template missing. Error: {str(e)}</h3>"


@app.route('/special-rules')
def special_rules_page():
    """特殊规则自然语言工作台（主角光环 / 投资环境 / 投资策略 / 奇遇伙伴 / 自由规则）"""
    try:
        tmpl_path = os.path.join(base_dir, 'templates', 'special_rules.html')
        return send_file(tmpl_path, mimetype="text/html")
    except Exception as e:
        return f"<h3>Special rules template missing. Error: {str(e)}</h3>"


_VALID_NOTE_STATUS = ("pending", "applied", "ignored")
_VALID_NOTE_PRIORITY = ("high", "medium", "low")


def _format_rule_summary_yaml(rule: dict) -> str:
    """将单条 YAML 系统规则精简格式化为可读摘要，便于网页对照检查。"""
    import yaml as _yaml

    compact = {}
    for k in (
        "target_constraints",
        "runtime_effects",
        "override_patch",
        "bond_biases",
        "cost_tier_bonuses",
        "behavior_flags",
        "active_planes",
        "roll_weight_mult",
        "item_weight_bonuses",
        "undroppable_items",
    ):
        val = rule.get(k)
        if val:
            compact[k] = val
    if not compact:
        return ""
    try:
        return _yaml.safe_dump(compact, allow_unicode=True, sort_keys=False).strip()
    except Exception:
        return json.dumps(compact, ensure_ascii=False, indent=2)


def _build_special_rules_catalog() -> dict:
    """聚合本地主角光环、投资环境、投资策略、奇遇伙伴的官方描述与当前生效 YAML 规则。"""
    import yaml as _yaml

    def _load_json_safe(fname: str, default):
        fpath = _resolve_read_data_file(fname)
        if not os.path.exists(fpath):
            return default
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return default

    def _load_yaml_safe(fname: str, default):
        fpath = _resolve_read_data_file(fname)
        if not os.path.exists(fpath):
            return default
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                loaded = _yaml.safe_load(f)
                return loaded if loaded is not None else default
        except Exception:
            return default

    # 1. 主角光环
    halo_weights = _load_json_safe('protagonist_halo_weights.json', {})
    halo_yaml = _load_yaml_safe('protagonist_halo_rules.yaml', {})
    halo_rule_by_id = {}
    halo_rule_by_title = {}
    for r in (halo_yaml.get("rules") or []):
        if isinstance(r, dict):
            if r.get("halo_id"):
                halo_rule_by_id[str(r["halo_id"]).strip()] = r
            if r.get("title"):
                halo_rule_by_title[str(r["title"]).strip()] = r

    halo_items = []
    for title, info in sorted((halo_weights.get("by_title") or {}).items(), key=lambda kv: str((kv[1] or {}).get("halo_id", kv[0]))):
        if not isinstance(info, dict):
            continue
        hid = str(info.get("halo_id") or title).strip()
        srule = halo_rule_by_id.get(hid) or halo_rule_by_title.get(title)
        halo_items.append({
            "category": "halo",
            "item_id": hid,
            "title": str(title).strip(),
            "tier": str(info.get("tier") or "").strip(),
            "rarity": "",
            "planes": "",
            "official_description": str(info.get("description") or "").strip(),
            "has_system_rule": srule is not None,
            "impact_level": str((srule or {}).get("impact_level") or ""),
            "system_notes": str((srule or {}).get("decision_notes") or ""),
            "system_summary": _format_rule_summary_yaml(srule) if srule else "",
        })

    # 2 & 3. 投资环境 & 投资策略
    inv_yaml = _load_yaml_safe('high_impact_investment_rules.yaml', {})
    env_rule_by_cid = {}
    strat_rule_by_cid = {}
    for r in (inv_yaml.get("rules") or []):
        if not isinstance(r, dict):
            continue
        stype = str(r.get("source_type") or "").strip().lower()
        try:
            cid = int(r.get("content_id") or 0)
        except (TypeError, ValueError):
            cid = 0
        if cid <= 0:
            continue
        if stype == "environment":
            env_rule_by_cid[cid] = r
        elif stype == "strategy":
            strat_rule_by_cid[cid] = r

    raw_envs = _load_json_safe('sr_wiki_investment_environments.json', [])
    if isinstance(raw_envs, dict):
        raw_envs = raw_envs.get("environments") or raw_envs.get("items") or []
    env_items = []
    for e in sorted(raw_envs, key=lambda x: int(x.get("content_id") or 0)):
        if not isinstance(e, dict):
            continue
        cid = int(e.get("content_id") or 0)
        bi = e.get("basic_info") or {}
        srule = env_rule_by_cid.get(cid)
        env_items.append({
            "category": "environment",
            "item_id": str(cid),
            "title": str(e.get("title") or "").strip(),
            "tier": "",
            "rarity": "",
            "planes": "",
            "official_description": str(bi.get("介绍") or "").strip(),
            "has_system_rule": srule is not None,
            "impact_level": str((srule or {}).get("impact_level") or ""),
            "system_notes": str((srule or {}).get("decision_notes") or ""),
            "system_summary": _format_rule_summary_yaml(srule) if srule else "",
        })

    raw_strats = _load_json_safe('sr_wiki_investment_strategies.json', [])
    if isinstance(raw_strats, dict):
        raw_strats = raw_strats.get("strategies") or raw_strats.get("items") or []
    strat_items = []
    for s in sorted(raw_strats, key=lambda x: int(x.get("content_id") or 0)):
        if not isinstance(s, dict):
            continue
        cid = int(s.get("content_id") or 0)
        bi = s.get("basic_info") or {}
        srule = strat_rule_by_cid.get(cid)
        strat_items.append({
            "category": "strategy",
            "item_id": str(cid),
            "title": str(s.get("title") or "").strip(),
            "tier": "",
            "rarity": str(bi.get("稀有度") or "").strip(),
            "planes": str(bi.get("来源") or "").strip(),
            "official_description": str(bi.get("介绍") or "").strip(),
            "has_system_rule": srule is not None,
            "impact_level": str((srule or {}).get("impact_level") or ""),
            "system_notes": str((srule or {}).get("decision_notes") or ""),
            "system_summary": _format_rule_summary_yaml(srule) if srule else "",
        })

    # 4. 奇遇伙伴
    partner_variants = _load_json_safe('partner_variants.json', {})
    partner_yaml = _load_yaml_safe('partner_rules.yaml', {})
    partner_rule_by_vid = {}
    for r in (partner_yaml.get("rules") or []):
        if isinstance(r, dict) and r.get("variant_id"):
            partner_rule_by_vid[str(r["variant_id"]).strip()] = r

    partner_items = []
    for vid, info in sorted((partner_variants.get("by_variant_id") or {}).items()):
        if not isinstance(info, dict):
            continue
        srule = partner_rule_by_vid.get(vid)
        kws = [str(k) for k in (info.get("effect_keywords") or []) if str(k).strip()]
        desc_parts = []
        if info.get("notes"):
            desc_parts.append(str(info["notes"]).strip())
        if kws:
            desc_parts.append("关键词：" + " / ".join(kws))
        partner_items.append({
            "category": "partner",
            "item_id": str(vid).strip(),
            "title": str(info.get("display_label") or info.get("partner_name") or vid).strip(),
            "tier": str(info.get("decision_profile") or "").strip(),
            "rarity": "",
            "planes": "",
            "official_description": "\n".join(desc_parts),
            "has_system_rule": srule is not None,
            "impact_level": str((srule or {}).get("impact_level") or ""),
            "system_notes": str((srule or {}).get("decision_notes") or ""),
            "system_summary": _format_rule_summary_yaml(srule) if srule else "",
        })

    return {
        "halo": halo_items,
        "environment": env_items,
        "strategy": strat_items,
        "partner": partner_items,
    }


def _load_user_special_rule_notes() -> dict:
    fpath = _resolve_read_data_file('user_special_rule_notes.json')
    if os.path.exists(fpath):
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    return {
                        "items": loaded.get("items") if isinstance(loaded.get("items"), dict) else {},
                        "custom_rules": loaded.get("custom_rules") if isinstance(loaded.get("custom_rules"), list) else [],
                    }
        except Exception:
            pass
    return {"items": {}, "custom_rules": []}


@app.route('/api/special-rule-notes', methods=['GET'])
def get_special_rule_notes():
    """读取全部 4 大类官方图鉴、现行 YAML 规则摘要，以及用户编写的自然语言特殊规则。"""
    try:
        catalog = _build_special_rules_catalog()
        saved = _load_user_special_rule_notes()
        return jsonify({
            "success": True,
            "catalog": catalog,
            "notes": saved["items"],
            "custom_rules": saved["custom_rules"],
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/special-rule-notes', methods=['POST'])
def save_special_rule_notes():
    """原子保存用户用自然语言编写的特殊规则至 data/user_special_rule_notes.json。"""
    csrf_error = check_csrf(request)
    if csrf_error:
        return csrf_error

    data = request.get_json(force=False, silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Invalid JSON schema: expected object"}), 400

    raw_items = data.get("items")
    raw_custom = data.get("custom_rules")
    if raw_items is not None and not isinstance(raw_items, dict):
        return jsonify({"success": False, "error": "'items' must be a dict"}), 400
    if raw_custom is not None and not isinstance(raw_custom, list):
        return jsonify({"success": False, "error": "'custom_rules' must be a list"}), 400

    cleaned_items = {}
    pending_count = 0
    for key, val in (raw_items or {}).items():
        if not isinstance(val, dict):
            continue
        nl = str(val.get("natural_rule") or "").strip()
        st = str(val.get("status") or "pending").strip().lower()
        if st not in _VALID_NOTE_STATUS:
            st = "pending"
        prio = str(val.get("priority") or "medium").strip().lower()
        if prio not in _VALID_NOTE_PRIORITY:
            prio = "medium"
        if not nl and st == "pending":
            continue
        cleaned_items[str(key).strip()] = {
            "category": str(val.get("category") or "").strip(),
            "item_id": str(val.get("item_id") or "").strip(),
            "title": str(val.get("title") or "").strip(),
            "natural_rule": nl,
            "status": st,
            "priority": prio,
            "updated_at": str(val.get("updated_at") or time.strftime("%Y-%m-%dT%H:%M:%S")),
        }
        if nl and st == "pending":
            pending_count += 1

    cleaned_custom = []
    for cr in (raw_custom or []):
        if not isinstance(cr, dict):
            continue
        nl = str(cr.get("natural_rule") or "").strip()
        title = str(cr.get("title") or "").strip()
        if not nl and not title:
            continue
        st = str(cr.get("status") or "pending").strip().lower()
        if st not in _VALID_NOTE_STATUS:
            st = "pending"
        prio = str(cr.get("priority") or "medium").strip().lower()
        if prio not in _VALID_NOTE_PRIORITY:
            prio = "medium"
        cleaned_custom.append({
            "id": str(cr.get("id") or f"custom_{int(time.time()*1000)}").strip(),
            "scope": str(cr.get("scope") or "全局运营").strip(),
            "title": title,
            "natural_rule": nl,
            "status": st,
            "priority": prio,
            "updated_at": str(cr.get("updated_at") or time.strftime("%Y-%m-%dT%H:%M:%S")),
        })
        if nl and st == "pending":
            pending_count += 1

    payload = {
        "schema_version": "1.0",
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "items": cleaned_items,
        "custom_rules": cleaned_custom,
    }
    try:
        with file_write_lock:
            for d_path in _get_target_data_dirs():
                atomic_save_json(os.path.join(d_path, 'user_special_rule_notes.json'), payload)
        return jsonify({
            "success": True,
            "saved_count": len(cleaned_items) + len(cleaned_custom),
            "pending_count": pending_count,
            "items": cleaned_items,
            "custom_rules": cleaned_custom,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/special-rule-notes/export-md', methods=['GET'])
def export_special_rule_notes_md():
    """导出用户填写的待同步自然语言规则为清晰 Markdown，可直接复制给 AI 或留档。"""
    try:
        catalog = _build_special_rules_catalog()
        saved = _load_user_special_rule_notes()
        cat_labels = {
            "halo": "主角光环",
            "environment": "投资环境",
            "strategy": "投资策略",
            "partner": "奇遇伙伴",
        }
        cat_lookup = {}
        for cname, items in catalog.items():
            for it in items:
                cat_lookup[f"{cname}::{it['item_id']}"] = it

        lines = ["# 待同步特殊规则清单（自然语言描述）", ""]
        prio_order = {"high": 0, "medium": 1, "low": 2}
        prio_cn = {"high": "高", "medium": "中", "low": "低"}

        pending_entries = [
            (k, v) for k, v in saved["items"].items()
            if (v.get("natural_rule") or "").strip() and v.get("status", "pending") == "pending"
        ]
        pending_entries.sort(key=lambda kv: (prio_order.get(kv[1].get("priority", "medium"), 1), kv[0]))

        for cname in ("halo", "environment", "strategy", "partner"):
            group = [(k, v) for k, v in pending_entries if v.get("category") == cname]
            if not group:
                continue
            lines.append(f"## {cat_labels[cname]}（{len(group)} 条）")
            for k, v in group:
                meta = cat_lookup.get(k) or {}
                lines.append(f"### [{prio_cn.get(v.get('priority','medium'),'中')}] {v.get('title')} (`{v.get('item_id')}`)")
                if meta.get("official_description"):
                    lines.append(f"- **官方描述**：{meta['official_description']}")
                if meta.get("system_notes"):
                    lines.append(f"- **当前系统规则**：{meta['system_notes']}")
                lines.append(f"- **用户要求**：{v['natural_rule']}")
                lines.append("")

        pending_custom = [
            cr for cr in saved["custom_rules"]
            if (cr.get("natural_rule") or "").strip() and cr.get("status", "pending") == "pending"
        ]
        if pending_custom:
            lines.append(f"## 自由补充规则（{len(pending_custom)} 条）")
            for cr in pending_custom:
                lines.append(f"### [{prio_cn.get(cr.get('priority','medium'),'中')}][{cr.get('scope','全局')}] {cr.get('title')}")
                lines.append(f"- **用户要求**：{cr['natural_rule']}")
                lines.append("")

        if len(lines) <= 2:
            md = "当前没有状态为「待 AI 同步」的自然语言规则。\n（在任意卡片输入框中填写规则后会自动标记为待同步并保存。）"
        else:
            md = "\n".join(lines).strip() + "\n"
        return jsonify({"success": True, "markdown": md})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


_VALID_ROLE_CLASS_TYPES = ("主c", "辅助", "生存")
_VALID_BOND_CLASS_TYPES = ("主攻", "辅助", "陷阱")


@app.route('/api/role-classifications', methods=['GET'])
def get_role_classifications():
    """读取全部在役角色与职责分类配置（主c / 辅助 / 生存，不互斥）"""
    try:
        char_file = _resolve_read_data_file('characters.json')
        cls_file = _resolve_read_data_file('role_classifications.json')
        chars = []
        if os.path.exists(char_file):
            with open(char_file, 'r', encoding='utf-8') as f:
                raw = json.load(f)
                chars = raw.get("characters", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])

        active_chars = [
            c for c in chars
            if isinstance(c, dict)
            and c.get("name")
            and c.get("status") != "deprecated"
            and (not c.get("season") or "S2" in c.get("season"))
        ]

        roles_map = {}
        if os.path.exists(cls_file):
            with open(cls_file, 'r', encoding='utf-8') as f:
                loaded = json.load(f)
                if isinstance(loaded, dict) and isinstance(loaded.get("roles"), dict):
                    for k, v in loaded["roles"].items():
                        if isinstance(v, list):
                            roles_map[str(k).strip()] = [
                                str(t).strip() for t in v if str(t).strip() in _VALID_ROLE_CLASS_TYPES
                            ]

        # 缺省角色按 tags 补齐默认值（仅展示，不强写磁盘）
        for c in active_chars:
            cname = str(c["name"]).strip()
            if cname not in roles_map:
                tags = set(str(t).strip() for t in (c.get("tags") or []))
                inferred = []
                if "输出" in tags:
                    inferred.append("主c")
                if "辅助" in tags:
                    inferred.append("辅助")
                if "治疗" in tags or "护盾" in tags:
                    inferred.append("生存")
                roles_map[cname] = inferred

        return jsonify({
            "success": True,
            "valid_types": list(_VALID_ROLE_CLASS_TYPES),
            "characters": active_chars,
            "roles": roles_map,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/role-classifications', methods=['POST'])
def save_role_classifications():
    """校验并原子保存角色职责分类（主c / 辅助 / 生存，不互斥）"""
    csrf_error = check_csrf(request)
    if csrf_error:
        return csrf_error

    data = request.get_json(force=False, silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("roles"), dict):
        return jsonify({"success": False, "error": "Invalid JSON schema: expected {'roles': {...}}"}), 400

    cleaned_roles = {}
    for k, v in data["roles"].items():
        rname = str(k or "").strip()
        if not rname:
            continue
        if not isinstance(v, list):
            return jsonify({"success": False, "error": f"Role '{rname}' value must be a list"}), 400
        cleaned = []
        for t in v:
            ts = str(t or "").strip()
            if ts not in _VALID_ROLE_CLASS_TYPES:
                return jsonify({"success": False, "error": f"Invalid role type '{ts}' for '{rname}'"}), 400
            if ts not in cleaned:
                cleaned.append(ts)
        cleaned_roles[rname] = cleaned

    payload = {
        "schema_version": "1.0",
        "valid_types": list(_VALID_ROLE_CLASS_TYPES),
        "roles": cleaned_roles,
    }
    try:
        with file_write_lock:
            for d_path in _get_target_data_dirs():
                atomic_save_json(os.path.join(d_path, 'role_classifications.json'), payload)
        _sync_in_memory_caches()
        return jsonify({"success": True, "count": len(cleaned_roles), "roles": cleaned_roles})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/bond-classifications', methods=['GET'])
def get_bond_classifications():
    """读取全部羁绊、成员与定位分类配置（主攻 / 辅助 / 陷阱，不互斥）"""
    try:
        bond_file = _resolve_read_data_file('bonds.json')
        cls_file = _resolve_read_data_file('bond_classifications.json')
        bonds_list = []
        if os.path.exists(bond_file):
            with open(bond_file, 'r', encoding='utf-8') as f:
                raw = json.load(f)
                bonds_list = raw.get("bonds", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])

        bonds_map = {}
        if os.path.exists(cls_file):
            with open(cls_file, 'r', encoding='utf-8') as f:
                loaded = json.load(f)
                if isinstance(loaded, dict) and isinstance(loaded.get("bonds"), dict):
                    for k, v in loaded["bonds"].items():
                        if isinstance(v, list):
                            bonds_map[str(k).strip()] = [
                                str(t).strip() for t in v if str(t).strip() in _VALID_BOND_CLASS_TYPES
                            ]

        for b in bonds_list:
            if isinstance(b, dict) and b.get("name"):
                bname = str(b["name"]).strip()
                bonds_map.setdefault(bname, [])

        return jsonify({
            "success": True,
            "valid_types": list(_VALID_BOND_CLASS_TYPES),
            "bonds": bonds_list,
            "classifications": bonds_map,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/bond-classifications', methods=['POST'])
def save_bond_classifications():
    """校验并原子保存羁绊定位分类（主攻 / 辅助 / 陷阱，不互斥）"""
    csrf_error = check_csrf(request)
    if csrf_error:
        return csrf_error

    data = request.get_json(force=False, silent=True)
    raw_bonds = data.get("bonds") if isinstance(data, dict) else None
    if raw_bonds is None and isinstance(data, dict):
        raw_bonds = data.get("classifications")
    if not isinstance(raw_bonds, dict):
        return jsonify({"success": False, "error": "Invalid JSON schema: expected {'bonds': {...}}"}), 400

    cleaned_bonds = {}
    for k, v in raw_bonds.items():
        bname = str(k or "").strip()
        if not bname:
            continue
        if not isinstance(v, list):
            return jsonify({"success": False, "error": f"Bond '{bname}' value must be a list"}), 400
        cleaned = []
        for t in v:
            ts = str(t or "").strip()
            if ts not in _VALID_BOND_CLASS_TYPES:
                return jsonify({"success": False, "error": f"Invalid bond type '{ts}' for '{bname}'"}), 400
            if ts not in cleaned:
                cleaned.append(ts)
        cleaned_bonds[bname] = cleaned

    payload = {
        "schema_version": "1.0",
        "valid_types": list(_VALID_BOND_CLASS_TYPES),
        "bonds": cleaned_bonds,
    }
    try:
        with file_write_lock:
            for d_path in _get_target_data_dirs():
                atomic_save_json(os.path.join(d_path, 'bond_classifications.json'), payload)
        _sync_in_memory_caches()
        return jsonify({"success": True, "count": len(cleaned_bonds), "bonds": cleaned_bonds})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/scorer/all', methods=['GET'])
def scorer_get_all():
    """实时聚合数据库中的角色、装备、环境、策略、主角光环及其当前分数"""
    try:
        root_override = app.config.get("STUDIO_PROJECT_ROOT")
        chars_raw = studio_io._read_json(studio_io.resolve_read_file("characters.json", root_override), [])
        if isinstance(chars_raw, dict):
            chars_raw = chars_raw.get("characters", [])
        bonds_raw = studio_io._read_json(studio_io.resolve_read_file("bonds.json", root_override), [])
        if isinstance(bonds_raw, dict):
            bonds_raw = bonds_raw.get("bonds", [])
        eq_raw = studio_io._read_json(studio_io.resolve_read_file("equipment.json", root_override), [])
        if isinstance(eq_raw, dict):
            eq_raw = eq_raw.get("equipment", [])
        eq_weights = studio_io._read_json(studio_io.resolve_read_file("equipment_weights.json", root_override), {})
        if not isinstance(eq_weights, dict):
            eq_weights = {}

        env_weights = studio_io._read_json(
            studio_io.resolve_read_file("investment_environment_weights.json", root_override), {}
        )
        strat_weights = studio_io._read_json(
            studio_io.resolve_read_file("investment_strategy_weights.json", root_override), {}
        )
        halos = studio_io.load_module_config("halos", project_root=root_override)

        return jsonify({
            "success": True,
            "characters": chars_raw,
            "bonds": bonds_raw,
            "equipment": eq_raw,
            "equipment_weights": eq_weights,
            "environments": env_weights,
            "strategies": strat_weights,
            "halos": halos,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/studio/bootstrap', methods=['GET'])
def studio_bootstrap():
    """实时读取数据库基础元数据（角色/羁绊/装备/环境/策略/模板库文件）与各模块进度"""
    try:
        root_override = app.config.get("STUDIO_PROJECT_ROOT")
        data = studio_io.get_bootstrap_data(project_root=root_override)
        return jsonify({"success": True, **data})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/studio/config/<module>', methods=['GET'])
def studio_get_config(module: str):
    """读取指定配置模块的真实磁盘数据"""
    try:
        root_override = app.config.get("STUDIO_PROJECT_ROOT")
        cfg = studio_io.load_module_config(module, project_root=root_override)
        return jsonify({"success": True, "module": module, "data": cfg})
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/studio/config/<module>', methods=['POST'])
def studio_save_config(module: str):
    """校验并原子保存指定配置模块（同步双目录、.bak 备份、重载内存缓存）"""
    csrf_error = check_csrf(request)
    if csrf_error:
        return csrf_error

    payload = request.get_json(force=False, silent=True)
    if not isinstance(payload, dict):
        return jsonify({"success": False, "error": "Invalid JSON format: Root must be an object"}), 400

    try:
        root_override = app.config.get("STUDIO_PROJECT_ROOT")
        with file_write_lock:
            res = studio_io.save_module_config(module, payload, project_root=root_override)
        if root_override is None:
            _sync_in_memory_caches()
        return jsonify({"success": True, "module": module, **res})
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/studio/export_zip', methods=['GET'])
def studio_export_zip():
    """导出当前所有用户配置文件的 ZIP 备份"""
    try:
        root_override = app.config.get("STUDIO_PROJECT_ROOT")
        zip_bytes = studio_io.build_export_zip_bytes(project_root=root_override)
        ts = time.strftime("%Y%m%d_%H%M%S")
        return Response(
            zip_bytes,
            mimetype="application/zip",
            headers={"Content-Disposition": f"attachment; filename=currency_war_config_{ts}.zip"},
        )
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

# =====================================================================
# 安全加固工具函数 (CSRF 防御、Payload 大小限制、原子文件写入与备份)
# =====================================================================

def is_safe_origin(origin_or_referer: str) -> bool:
    """检验请求来源是否属于本地合法回环地址或局域网私有地址 (CSRF 防御)"""
    if not origin_or_referer:
        return True
    try:
        parsed = urllib.parse.urlparse(origin_or_referer)
        host = parsed.hostname or ""
        if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
            return True
        # 放行私有局域网 IP (192.168.x.x, 10.x.x.x, 172.16-31.x.x)
        if host.startswith("192.168.") or host.startswith("10.") or any(host.startswith(f"172.{i}.") for i in range(16, 32)):
            return True
        return False
    except Exception:
        return False

def check_csrf(req):
    """跨站请求伪造 (CSRF) 拦截校验，阻断跨域非本地恶意提交"""
    sec_fetch_site = req.headers.get("Sec-Fetch-Site", "").lower()
    if sec_fetch_site == "cross-site":
        return jsonify({"success": False, "error": "CSRF Forbidden: cross-site request blocked"}), 403

    origin = req.headers.get("Origin")
    if origin and not is_safe_origin(origin):
        return jsonify({"success": False, "error": f"CSRF Forbidden: untrusted origin '{origin}'"}), 403

    referer = req.headers.get("Referer")
    if referer and not is_safe_origin(referer):
        return jsonify({"success": False, "error": f"CSRF Forbidden: untrusted referer '{referer}'"}), 403

    return None

@app.before_request
def global_csrf_and_security_guard():
    """全局安全拦截中间件：对所有变更方法 (POST, PUT, DELETE, PATCH) 强制实施 CSRF 来源校验"""
    if request.method in ("POST", "PUT", "DELETE", "PATCH"):
        csrf_err = check_csrf(request)
        if csrf_err:
            logger.warning(f"阻断非法跨域 CSRF 请求: Path={request.path}, Method={request.method}, Origin={request.headers.get('Origin')}")
            return csrf_err

def atomic_save_json(file_path: str, data: any, indent: int = 2) -> None:
    """
    采用临时文件写入 + replace 原子写入机制 (Atomic Write)，并在覆写前自动保留 .bak 备份文件
    """
    with file_write_lock:
        target_dir = os.path.dirname(os.path.abspath(file_path))
        os.makedirs(target_dir, exist_ok=True)

        # 1. 自动保留 .bak 备份文件
        if os.path.exists(file_path):
            bak_path = file_path + ".bak"
            try:
                shutil.copy2(file_path, bak_path)
            except Exception as e:
                logger.warning(f"Failed to create backup for {file_path}: {e}")

        # 2. 写入临时文件 (处于同一目录分区，保障 os.replace 原子性)
        tmp_path = file_path + f".tmp_{os.getpid()}_{int(time.time() * 1000)}"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=indent)
                f.flush()
                os.fsync(f.fileno())

            # 3. 原子重命名覆盖目标文件
            os.replace(tmp_path, file_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass


def _sync_in_memory_caches() -> None:
    """安全通知并同步重载常驻内存单例 (DataRepository / SeasonAssetManager / Recommender)"""
    try:
        from core.season.repository import get_data_repository
        get_data_repository().invalidate()
    except Exception as e_repo:
        logger.warning(f"DataRepository 缓存失效同步异常: {e_repo}")

    try:
        with recommender_lock:
            if recommender_inst is not None and hasattr(recommender_inst, "load_data"):
                recommender_inst.load_data()
    except Exception as e_rec:
        logger.warning(f"Recommender 内存同步异常: {e_rec}")

    try:
        from core.season.manager import get_season_manager
        sm = get_season_manager()
        if sm is not None and hasattr(sm, "load"):
            sm.load()
    except Exception as e_sm:
        logger.warning(f"SeasonAssetManager 内存同步异常: {e_sm}")


@app.route('/api/save_strategy_weights', methods=['POST'])
def save_strategy_weights():
    """接收前端保存的权重 JSON 并同步持久化至 data/ 与当前激活赛季 data/ 目录的 investment_strategy_weights.json"""
    # 1. CSRF 跨站拦截校验
    csrf_error = check_csrf(request)
    if csrf_error:
        return csrf_error

    # 2. 请求体大小限制校验
    content_len = request.content_length
    try:
        header_len = int(request.headers.get("Content-Length", 0))
    except (ValueError, TypeError):
        header_len = 0
    effective_len = max(content_len or 0, header_len)
    if effective_len > MAX_PAYLOAD_SIZE:
        return jsonify({"success": False, "error": "Payload too large: exceeds 10MB limit"}), 413

    # 3. JSON Schema 结构类型校验
    try:
        data = request.get_json(force=False, silent=True)
    except Exception:
        return jsonify({"success": False, "error": "Invalid JSON format"}), 400

    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Invalid JSON schema: Root must be an object"}), 400

    if "strategies" in data and not isinstance(data["strategies"], (list, dict)):
        return jsonify({"success": False, "error": "Invalid schema: 'strategies' must be a list or object"}), 400
    if "by_title" in data and not isinstance(data["by_title"], dict):
        return jsonify({"success": False, "error": "Invalid schema: 'by_title' must be an object"}), 400
    if "tier_summary" in data and not isinstance(data["tier_summary"], dict):
        return jsonify({"success": False, "error": "Invalid schema: 'tier_summary' must be an object"}), 400

    strat_cnt = len(data.get("strategies", [])) if isinstance(data.get("strategies"), (list, dict)) else 0
    title_cnt = len(data.get("by_title", {})) if isinstance(data.get("by_title"), dict) else 0
    item_count = max(strat_cnt, title_cnt)
    if item_count == 0 and not data.get("allow_empty", False):
        return jsonify({"success": False, "error": "Refusing to overwrite database with empty data. Pass 'allow_empty': true if intentional."}), 400

    # 4. 原子安全落盘与 .bak 备份
    try:
        save_path = os.path.join(project_root, 'data', 'investment_strategy_weights.json')
        with file_write_lock:
            for d_path in _get_target_data_dirs():
                target_file = os.path.join(d_path, 'investment_strategy_weights.json')
                atomic_save_json(target_file, data)
        _sync_in_memory_caches()
        return jsonify({"success": True, "path": save_path, "count": item_count})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/save_environment_weights', methods=['POST'])
def save_environment_weights():
    """接收前端保存的环境权重 JSON 并同步持久化至 data/ 与当前激活赛季 data/ 目录"""
    # 1. CSRF 跨站拦截校验
    csrf_error = check_csrf(request)
    if csrf_error:
        return csrf_error

    # 2. 请求体大小限制校验
    content_len = request.content_length
    try:
        header_len = int(request.headers.get("Content-Length", 0))
    except (ValueError, TypeError):
        header_len = 0
    effective_len = max(content_len or 0, header_len)
    if effective_len > MAX_PAYLOAD_SIZE:
        return jsonify({"success": False, "error": "Payload too large: exceeds 10MB limit"}), 413

    # 3. JSON Schema 结构类型校验
    try:
        data = request.get_json(force=False, silent=True)
    except Exception:
        return jsonify({"success": False, "error": "Invalid JSON format"}), 400

    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Invalid JSON schema: Root must be an object"}), 400

    if "environments" in data and not isinstance(data["environments"], (list, dict)):
        return jsonify({"success": False, "error": "Invalid schema: 'environments' must be a list or object"}), 400

    env_cnt = len(data.get("environments", [])) if isinstance(data.get("environments"), (list, dict)) else 0
    title_cnt = len(data.get("by_title", {})) if isinstance(data.get("by_title"), dict) else 0
    item_count = max(env_cnt, title_cnt)
    if item_count == 0 and not data.get("allow_empty", False):
        return jsonify({"success": False, "error": "Refusing to overwrite database with empty data. Pass 'allow_empty': true if intentional."}), 400

    # 4. 原子安全落盘与 .bak 备份
    try:
        save_path = os.path.join(project_root, 'data', 'investment_environment_weights.json')
        with file_write_lock:
            for d_path in _get_target_data_dirs():
                target_file = os.path.join(d_path, 'investment_environment_weights.json')
                atomic_save_json(target_file, data)
        _sync_in_memory_caches()
        return jsonify({"success": True, "path": save_path, "count": item_count})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/environments', methods=['GET'])
def get_environments():
    """获取当前激活赛季的投资环境原始条目与已保存权重"""
    try:
        raw_file = _resolve_read_data_file('sr_wiki_investment_environments.json')
        weights_file = _resolve_read_data_file('investment_environment_weights.json')
        raw_environments = []
        weights = {}
        if os.path.exists(raw_file):
            with open(raw_file, 'r', encoding='utf-8') as f:
                loaded = json.load(f)
                if isinstance(loaded, list):
                    raw_environments = loaded
                elif isinstance(loaded, dict) and isinstance(loaded.get("environments"), list):
                    raw_environments = loaded["environments"]
        if os.path.exists(weights_file):
            with open(weights_file, 'r', encoding='utf-8') as f:
                loaded_w = json.load(f)
                if isinstance(loaded_w, dict):
                    weights = loaded_w
        return jsonify({
            "success": True,
            "raw_environments": raw_environments,
            "weights": weights,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/strategies', methods=['GET'])
def get_strategies():
    """获取当前激活赛季的投资策略原始条目与已保存权重"""
    try:
        raw_file = _resolve_read_data_file('sr_wiki_investment_strategies.json')
        weights_file = _resolve_read_data_file('investment_strategy_weights.json')
        raw_strategies = []
        weights = {}
        if os.path.exists(raw_file):
            with open(raw_file, 'r', encoding='utf-8') as f:
                loaded = json.load(f)
                if isinstance(loaded, list):
                    raw_strategies = loaded
                elif isinstance(loaded, dict) and isinstance(loaded.get("strategies"), list):
                    raw_strategies = loaded["strategies"]
        if os.path.exists(weights_file):
            with open(weights_file, 'r', encoding='utf-8') as f:
                loaded_w = json.load(f)
                if isinstance(loaded_w, dict):
                    weights = loaded_w
        return jsonify({
            "success": True,
            "raw_strategies": raw_strategies,
            "weights": weights,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/weights', methods=['GET'])
def get_weights():
    """获取全量角色基础分、羁绊权重与候选主羁绊配置"""
    try:
        char_file = _resolve_read_data_file('characters.json')
        bond_file = _resolve_read_data_file('bonds.json')
        chars = []
        bonds = []
        if os.path.exists(char_file):
            with open(char_file, 'r', encoding='utf-8') as f:
                raw_chars = json.load(f)
                if isinstance(raw_chars, dict) and "characters" in raw_chars:
                    chars = raw_chars["characters"]
                elif isinstance(raw_chars, list):
                    chars = raw_chars
        if os.path.exists(bond_file):
            with open(bond_file, 'r', encoding='utf-8') as f:
                raw_bonds = json.load(f)
                if isinstance(raw_bonds, dict) and "bonds" in raw_bonds:
                    bonds = raw_bonds["bonds"]
                elif isinstance(raw_bonds, list):
                    bonds = raw_bonds

        candidate_main_bonds = []
        try:
            from core.season.manager import get_season_manager
            sm = get_season_manager()
            if sm is not None and hasattr(sm, "get_candidate_main_bonds"):
                candidate_main_bonds = [str(b) for b in sm.get_candidate_main_bonds() if str(b).strip()]
        except Exception:
            candidate_main_bonds = []
        if not candidate_main_bonds:
            try:
                from core.settings import GLOBAL_SETTINGS
                candidate_main_bonds = [
                    str(b) for b in getattr(GLOBAL_SETTINGS.bench, "candidate_main_bonds", ()) if str(b).strip()
                ]
            except Exception:
                candidate_main_bonds = []

        return jsonify({
            "success": True,
            "characters": chars,
            "bonds": bonds,
            "candidate_main_bonds": candidate_main_bonds,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/save_weights', methods=['POST'])
def save_weights():
    """接收前端更新的角色基础分与羁绊权重并原子持久化"""
    csrf_error = check_csrf(request)
    if csrf_error:
        return csrf_error

    try:
        data = request.get_json(force=False, silent=True)
    except Exception:
        return jsonify({"success": False, "error": "Invalid JSON format"}), 400

    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Root must be an object"}), 400

    chars = data.get("characters")
    bonds = data.get("bonds")

    try:
        with file_write_lock:
            target_dirs = _get_target_data_dirs()
            if isinstance(chars, list) and chars:
                for d_path in target_dirs:
                    atomic_save_json(os.path.join(d_path, 'characters.json'), chars)

            if isinstance(bonds, list) and bonds:
                for d_path in target_dirs:
                    atomic_save_json(os.path.join(d_path, 'bonds.json'), bonds)

        _sync_in_memory_caches()
        return jsonify({"success": True, "message": "Weights updated successfully"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/equipment', methods=['GET'])
def get_equipment_data():
    """获取全量装备数据：角色装备偏好、装备权重、合成树与角色列表"""
    try:
        char_eq_file = _resolve_read_data_file('character_equipment.json')
        eq_file = _resolve_read_data_file('equipment.json')
        tree_file = _resolve_read_data_file('equipment_synthesis_tree.json')
        char_file = _resolve_read_data_file('characters.json')

        character_equipment = {}
        equipment_list = []
        synthesis_tree = {}
        characters = []

        if os.path.exists(char_eq_file):
            with open(char_eq_file, 'r', encoding='utf-8') as f:
                character_equipment = json.load(f)

        if os.path.exists(eq_file):
            with open(eq_file, 'r', encoding='utf-8') as f:
                equipment_list = json.load(f)

        if os.path.exists(tree_file):
            with open(tree_file, 'r', encoding='utf-8') as f:
                synthesis_tree = json.load(f)

        if os.path.exists(char_file):
            with open(char_file, 'r', encoding='utf-8') as f:
                raw_c = json.load(f)
                if isinstance(raw_c, dict) and "characters" in raw_c:
                    characters = raw_c["characters"]
                elif isinstance(raw_c, list):
                    characters = raw_c

        return jsonify({
            "success": True,
            "character_equipment": character_equipment,
            "equipment": equipment_list,
            "synthesis_tree": synthesis_tree,
            "characters": characters,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/save_character_equipment', methods=['POST'])
def save_character_equipment():
    """保存角色最优进阶装备 (Top 6) 用户配置"""
    csrf_error = check_csrf(request)
    if csrf_error:
        return csrf_error

    try:
        data = request.get_json(force=False, silent=True)
    except Exception:
        return jsonify({"success": False, "error": "Invalid JSON format"}), 400

    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Root must be an object"}), 400

    if not data and not request.args.get("allow_empty"):
        return jsonify({"success": False, "error": "Refusing to overwrite with empty data"}), 400

    try:
        with file_write_lock:
            for d_path in _get_target_data_dirs():
                target_file = os.path.join(d_path, 'character_equipment.json')
                atomic_save_json(target_file, data)

        _sync_in_memory_caches()
        return jsonify({"success": True, "message": "Character equipment saved successfully", "count": len(data)})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/save_equipment_weights', methods=['POST'])
def save_equipment_weights():
    """保存基础装备与进阶装备权重到 equipment.json"""
    csrf_error = check_csrf(request)
    if csrf_error:
        return csrf_error

    try:
        data = request.get_json(force=False, silent=True)
    except Exception:
        return jsonify({"success": False, "error": "Invalid JSON format"}), 400

    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Root must be an object of item_name -> weight"}), 400

    weights_dict = data.get("weights") if "weights" in data and isinstance(data["weights"], dict) else data

    try:
        with file_write_lock:
            for d_path in _get_target_data_dirs():
                eq_path = os.path.join(d_path, 'equipment.json')
                if os.path.exists(eq_path):
                    with open(eq_path, 'r', encoding='utf-8') as f:
                        eq_list = json.load(f)
                    for item in eq_list:
                        iname = item.get("name")
                        if iname in weights_dict:
                            try:
                                item["weight"] = float(weights_dict[iname])
                            except (ValueError, TypeError):
                                pass
                    atomic_save_json(eq_path, eq_list)

                # 同步持久化至 equipment_weights.json
                eq_w_path = os.path.join(d_path, 'equipment_weights.json')
                cur_w = {}
                if os.path.exists(eq_w_path):
                    try:
                        with open(eq_w_path, 'r', encoding='utf-8') as f:
                            cur_w = json.load(f)
                    except Exception:
                        cur_w = {}
                if not isinstance(cur_w, dict):
                    cur_w = {}
                for k, v in weights_dict.items():
                    try:
                        cur_w[k] = float(v)
                    except (ValueError, TypeError):
                        pass
                atomic_save_json(eq_w_path, cur_w)

        _sync_in_memory_caches()
        return jsonify({"success": True, "message": "Equipment weights saved successfully", "count": len(weights_dict)})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/status', methods=['GET'])
def get_status():
    global board_characters, shop_characters, is_capture_active
    
    with sync_lock:
        board = list(board_characters)
        shop = list(shop_characters)
        capture_state = is_capture_active
        
    # Get recommendations from engine
    with recommender_lock:
        rec_results = recommender_inst.get_recommendations(board, shop)
    
    return jsonify({
        "board": board,
        "shop": shop,
        "is_capture_active": capture_state,
        "recommendations": rec_results
    })

def _reject_invalid_json(req, error: str):
    """统一返回 400 JSON 拒绝响应 (非法输入绝不落到 500 内部错误)"""
    return jsonify({"success": False, "error": error}), 400

@app.route('/api/board/add', methods=['POST'])
def add_to_board():
    global board_characters
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return _reject_invalid_json(request, "Invalid JSON schema: Root must be an object")
    name = data.get('name')
    if not isinstance(name, str):
        return _reject_invalid_json(request, "Invalid schema: 'name' must be a string")
    name = name.strip()
    with recommender_lock:
        known_chars = recommender_inst.characters
    if name and name in known_chars:
        with sync_lock:
            if name not in board_characters:
                board_characters.append(name)
        return jsonify({"success": True, "board": board_characters})
    return jsonify({"success": False, "error": "Invalid character name"}), 400

@app.route('/api/board/remove', methods=['POST'])
def remove_from_board():
    global board_characters
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return _reject_invalid_json(request, "Invalid JSON schema: Root must be an object")
    name = data.get('name')
    if not isinstance(name, str):
        return _reject_invalid_json(request, "Invalid schema: 'name' must be a string")
    name = name.strip()
    with sync_lock:
        if name in board_characters:
            board_characters.remove(name)
    return jsonify({"success": True, "board": board_characters})

@app.route('/api/board/clear', methods=['POST'])
def clear_board():
    global board_characters
    with sync_lock:
        board_characters = []
    return jsonify({"success": True, "board": board_characters})

@app.route('/api/shop/update', methods=['POST'])
def update_shop():
    global shop_characters
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return _reject_invalid_json(request, "Invalid JSON schema: Root must be an object")
    new_shop = data.get('shop')
    if not isinstance(new_shop, list):
        return _reject_invalid_json(request, "Invalid schema: 'shop' must be a list")
    if len(new_shop) != 5:
        return jsonify({"success": False, "error": "Shop must contain exactly 5 elements"}), 400
    # 严格类型校验：5 个槽位必须全部为字符串，杜绝 int/None 触发 .strip() 500 异常
    if not all(isinstance(x, str) for x in new_shop):
        return _reject_invalid_json(request, "Invalid schema: all shop slots must be strings")
    with sync_lock:
        shop_characters = [x.strip() for x in new_shop]
    return jsonify({"success": True, "shop": shop_characters})

@app.route('/api/capture/toggle', methods=['POST'])
def toggle_capture():
    global is_capture_active, sync_thread, sync_stop
    # 允许无请求体（默认翻转当前状态）；一旦携带请求体则必须是合法 JSON 对象
    if request.content_length not in (None, 0):
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _reject_invalid_json(request, "Invalid JSON schema: Root must be an object")
    else:
        data = {}
    enable = data.get('enable', not is_capture_active)
    if not isinstance(enable, bool):
        return _reject_invalid_json(request, "Invalid schema: 'enable' must be a boolean")

    if enable:
        with sync_lock:
            if is_capture_active and sync_thread and sync_thread.is_alive():
                return jsonify({"success": True, "is_capture_active": True, "message": "GPU Capture is already active."})
            
            # 若已有正在运行的旧线程，先通知退出并等待结束
            if sync_thread and sync_thread.is_alive():
                sync_stop.set()
                old_th = sync_thread
            else:
                old_th = None

        if old_th is not None:
            old_th.join(timeout=2.0)

        with sync_lock:
            # 再次确认未被并发开启
            if is_capture_active and sync_thread and sync_thread.is_alive():
                return jsonify({"success": True, "is_capture_active": True, "message": "GPU Capture is already active."})

            # 启动底座捕获器
            success = perception_inst.start()
            if success:
                is_capture_active = True
                # 创建并启动新的感知同步线程 (单测强契约: second is not first)
                sync_stop = threading.Event()
                sync_thread = threading.Thread(target=bg_perception_sync, args=(sync_stop,), daemon=True)
                sync_thread.start()
                return jsonify({"success": True, "is_capture_active": True, "message": "GPU Capture active."})
            else:
                return jsonify({"success": False, "is_capture_active": False, "error": "Game window not found. Make sure Honkai: Star Rail is running in background/windowed."}), 400
    else:
        # 关闭捕获：幂等安全退出
        with sync_lock:
            if not is_capture_active and (sync_thread is None or not sync_thread.is_alive()):
                return jsonify({"success": True, "is_capture_active": False, "message": "GPU Capture deactivated."})
            is_capture_active = False
            ev, th = sync_stop, sync_thread
            if ev:
                ev.set()

        try:
            perception_inst.stop()
        except Exception as e:
            logger.warning(f"Error stopping perception instance: {e}")

        if th and th.is_alive():
            th.join(timeout=2.0)
        return jsonify({"success": True, "is_capture_active": False, "message": "GPU Capture deactivated."})

@app.route('/api/perception/learn', methods=['POST'])
def learn_slot():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return _reject_invalid_json(request, "Invalid JSON schema: Root must be an object")
    name = data.get('name')
    if not isinstance(name, str):
        return _reject_invalid_json(request, "Invalid schema: 'name' must be a string")
    name = name.strip()
    slot_idx = data.get('slot_index', None)

    with recommender_lock:
        known_chars = recommender_inst.characters
    if not name or name not in known_chars:
        return jsonify({"success": False, "error": "Invalid character name."}), 400
    # 严格类型校验：slot_index 必须为 int (bool 是 int 子类需排除)，且范围 0..4
    if isinstance(slot_idx, bool) or not isinstance(slot_idx, int):
        return _reject_invalid_json(request, "Invalid schema: 'slot_index' must be an integer")
    if not (0 <= slot_idx < 5):
        return jsonify({"success": False, "error": "Invalid slot index (0-4)."}), 400
        
    success = perception_inst.learn_shop_slot(name, slot_idx)
    if success:
        # Instantly update recognized name in state
        global shop_characters
        with sync_lock:
            shop_characters[slot_idx] = name
        return jsonify({"success": True, "message": f"Successfully learned '{name}' portrait template."})
    else:
        return jsonify({"success": False, "error": "Failed to crop template. Make sure capture is active and the window is visible."}), 500

_lineup_model_lock = threading.Lock()
_lineup_policy_engine = None


def _get_lineup_policy_engine():
    global _lineup_policy_engine
    if _lineup_policy_engine is None:
        with _lineup_model_lock:
            if _lineup_policy_engine is None:
                from core.decision.currency_war_policy import CurrencyWarPolicyEngine
                _lineup_policy_engine = CurrencyWarPolicyEngine()
    return _lineup_policy_engine


@app.route('/api/lineup-model-status', methods=['GET'])
@app.route('/api/lineup_model_status', methods=['GET'])
def api_lineup_model_status():
    """返回统一阵容推理模型（ONNX + 官方攻略库）的实时状态、激活攻略摘要与 3 专怪 Boss 克制状态。"""
    fallback_boss_plan = {
        "active_count": 0,
        "alerts": [],
        "avoid_bonds": [],
        "counter_bonds": [],
        "match_bosses": [None, None, None],
        "need_cleanse": False,
        "need_healer": False,
    }
    try:
        pe = _get_lineup_policy_engine()
        scorer = getattr(pe, "lineup_model_scorer", None)
        available = bool(scorer is not None and getattr(scorer, "is_available", False))
        meta = dict(getattr(scorer, "_meta", None) or {}) if scorer is not None else {}
        guides_count = len(getattr(scorer, "_guides", None) or ()) if scorer is not None else 0
        try:
            from core.decision.boss_counter import evaluate_match_boss_plan
            boss_plan_dict = evaluate_match_boss_plan(current_plane=0).to_summary_dict()
        except Exception as boss_err:
            logger.warning("Boss counter evaluation degraded: %s", boss_err)
            boss_plan_dict = fallback_boss_plan

        return jsonify({
            "success": True,
            "degraded": False,
            "available": available,
            "guides_count": guides_count,
            "model_type": meta.get("model_type", ""),
            "exported_at": meta.get("exported_at", ""),
            "val_metrics": meta.get("val_metrics", {}),
            "main_bond": getattr(pe, "main_bond", ""),
            "support_bond": getattr(pe, "support_bond", ""),
            "support_bonds": list(pe.get_active_support_bonds()) if hasattr(pe, "get_active_support_bonds") else [],
            "active_guide_summary": dict(getattr(pe, "active_guide_summary", None) or {}),
            "lineup_commitment": (
                dict(pe.get_lineup_commitment_snapshot())
                if hasattr(pe, "get_lineup_commitment_snapshot")
                else {}
            ),
            "boss_counter_plan": boss_plan_dict,
        })
    except Exception as e:
        logger.warning("Lineup model status degraded: %s", e)
        return jsonify({
            "success": True,
            "degraded": True,
            "error": str(e),
            "available": False,
            "guides_count": 0,
            "model_type": "",
            "exported_at": "",
            "val_metrics": {},
            "main_bond": "",
            "support_bond": "",
            "support_bonds": [],
            "active_guide_summary": {},
            "lineup_commitment": {},
            "boss_counter_plan": fallback_boss_plan,
        }), 200


@app.route('/api/db', methods=['GET'])
def get_db():
    # Return lists of all available characters, bonds, and equipment from SSOT DataRepository / SeasonAssetManager
    try:
        from core.season.repository import get_data_repository
        repo = get_data_repository()
        raw_chars = repo.get_json("characters.json", default=[])
        raw_bonds = repo.get_json("bonds.json", default=[])
        raw_equip = repo.get_json("equipment.json", default=[])
        if isinstance(raw_chars, list) and isinstance(raw_bonds, list) and isinstance(raw_equip, list) and raw_chars:
            return jsonify({
                "characters": raw_chars,
                "bonds": raw_bonds,
                "equipment": raw_equip,
            })
    except Exception:
        pass
    with recommender_lock:
        return jsonify({
            "characters": list(recommender_inst.characters.values()),
            "bonds": list(recommender_inst.bonds.values()),
            "equipment": list(recommender_inst.equipment.values())
        })

def main():
    logger.info("==================================================")
    logger.info(" 🚀 崩坏：星穹铁道 货币战争 助手服务端正在启动")
    logger.info("     - Web 助手面板: http://localhost:5000")
    logger.info("==================================================")
    
    # Run server (default 127.0.0.1 for local security, configurable via HOST env)
    host = os.environ.get("HOST", "127.0.0.1")
    app.run(host=host, port=5000, debug=False)

if __name__ == '__main__':
    main()
