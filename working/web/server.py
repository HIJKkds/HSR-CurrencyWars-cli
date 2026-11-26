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
