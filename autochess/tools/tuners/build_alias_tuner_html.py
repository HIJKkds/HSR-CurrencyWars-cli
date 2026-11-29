# -*- coding: utf-8 -*-
"""
build_alias_tuner_html.py - 编译生成缩写中文名在线标注工作台 HTML 页面

功能：
1. 扫描 A:\YOLO\deep_metric\gallery 中的 characters, characters_low, items
2. 将每个缩写对应的切片图像转换为高清轻量 Base64 缩略图并内联，确保 HTML 双击即开、完全脱机可用
3. 读取 characters.json 与 equipment.json 中的官方名词作为智能自动补全提示
4. 生成具备暗色电竞风格、支持 localStorage 自动保存、双向 JSON 导入导出与 HTTP API 联动的全功能 Web 页面
"""

import os
import io
import sys
import json
import base64
from pathlib import Path
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
from core.infra.config import get_gallery_dir

GALLERY_DIR = get_gallery_dir()
DOCS_DIR = ROOT_DIR / "docs"
TEMPLATES_DIR = ROOT_DIR / "web" / "templates"
DATA_DIR = ROOT_DIR / "data"

CHARS_DIR = GALLERY_DIR / "characters"
LOW_DIR = GALLERY_DIR / "characters_low"
ITEMS_DIR = GALLERY_DIR / "items"


def img_to_b64(path: Path, max_size: int = 140, quality: int = 85) -> str:
    """将图像转换为高质量轻量级 Base64 JPEG Data URL"""
    if not path or not path.exists():
        return ""
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception as e:
        print(f"[警告] 无法转换图片 {path}: {e}")
        return ""


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("[开始] 收集图库缩写素材...")
    char_stems = {f.stem: f for f in CHARS_DIR.glob("*.png")}
    low_stems = {f.stem: f for f in LOW_DIR.glob("*.png")}
    item_stems = {f.stem: f for f in ITEMS_DIR.glob("*.png")}

    all_char_keys = sorted(list(set(char_stems.keys()) | set(low_stems.keys())))
    all_item_keys = sorted(list(item_stems.keys()))

    print(f"检出角色缩写: {len(all_char_keys)} 个")
    print(f"检出装备缩写: {len(all_item_keys)} 个")

    # 读取官方名称候选
    char_suggestions = []
    chars_json_file = DATA_DIR / "characters.json"
    if chars_json_file.exists():
        try:
            with open(chars_json_file, "r", encoding="utf-8") as f:
                c_data = json.load(f)
                char_suggestions = sorted(list(set(c["name"] for c in c_data if "name" in c)))
        except Exception as e:
            print(f"[警告] 读取 characters.json 失败: {e}")

    item_suggestions = []
    eq_json_file = DATA_DIR / "equipment.json"
    if eq_json_file.exists():
        try:
            with open(eq_json_file, "r", encoding="utf-8") as f:
                e_data = json.load(f)
                item_suggestions = sorted(list(set(e["name"] for e in e_data if "name" in e)))
        except Exception as e:
            print(f"[警告] 读取 equipment.json 失败: {e}")

    # 检查是否有现存的别名字典
    existing_alias = {}
    alias_json_file = GALLERY_DIR / "character_alias.json"
    if alias_json_file.exists():
        try:
            with open(alias_json_file, "r", encoding="utf-8") as f:
                existing_alias = json.load(f)
        except Exception:
            pass

    entries = []
    seq_id = 1

    # 1. 构建角色条目
    print("正在编码角色缩略图...")
    for k in all_char_keys:
        hp = char_stems.get(k)
        lp = low_stems.get(k)
        hb64 = img_to_b64(hp)
        lb64 = img_to_b64(lp)
        entries.append({
            "id": seq_id,
            "key": k,
            "category": "characters",
            "category_cn": "角色",
            "has_high": hp is not None,
            "has_low": lp is not None,
            "thumb_high": hb64,
            "thumb_low": lb64,
            "high_file": hp.name if hp else "",
            "low_file": lp.name if lp else "",
            "cn_name": existing_alias.get(k, "")
        })
        seq_id += 1

    # 2. 构建装备条目
    print("正在编码装备缩略图...")
    for k in all_item_keys:
        ip = item_stems.get(k)
        ib64 = img_to_b64(ip)
        entries.append({
            "id": seq_id,
            "key": k,
            "category": "items",
            "category_cn": "装备物品",
            "has_high": True,
            "has_low": False,
            "thumb_high": ib64,
            "thumb_low": "",
            "high_file": ip.name if ip else "",
            "low_file": "",
            "cn_name": existing_alias.get(k, "")
        })
        seq_id += 1

    print(f"条目总装配就绪: {len(entries)} 个。正在渲染 HTML 模板...")

    entries_json = json.dumps(entries, ensure_ascii=False)
    char_sugg_json = json.dumps(char_suggestions, ensure_ascii=False)
    item_sugg_json = json.dumps(item_suggestions, ensure_ascii=False)

    html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>星穹铁道 · 缩写图库中文名标注工作台</title>
  <style>
    :root {{
      --bg: #0b0d13;
      --panel: #131722;
      --card: #181d2a;
      --card-hover: #1f2637;
      --border: #262c3d;
      --border-focus: #38bdf8;
      --text: #f1f5f9;
      --text-muted: #94a3b8;
      --text-dim: #64748b;
      --primary: #38bdf8;
      --primary-glow: rgba(56, 189, 248, 0.25);
      --accent: #a855f7;
      --success: #22c55e;
      --success-glow: rgba(34, 197, 94, 0.25);
      --warning: #f59e0b;
      --danger: #ef4444;
      --char-badge: #10b981;
      --item-badge: #a855f7;
    }}

    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Microsoft YaHei", sans-serif;
      background-color: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 20px;
      min-height: 100vh;
    }}

    .container {{ max-width: 1720px; margin: 0 auto; }}

    /* 顶部导航控制台 */
    header {{
      background: linear-gradient(135deg, #181d2a 0%, #0f131c 100%);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px 24px;
      margin-bottom: 20px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }}

    .header-left h1 {{
      font-size: 22px;
      font-weight: 700;
      color: #fff;
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .header-left p {{
      font-size: 13px;
      color: var(--text-muted);
      margin-top: 4px;
    }}

    .header-stats {{
      display: flex;
      align-items: center;
      gap: 20px;
      background: rgba(11, 13, 19, 0.6);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 18px;
    }}
    .stat-item {{
      display: flex;
      flex-direction: column;
      align-items: center;
    }}
    .stat-label {{ font-size: 11px; color: var(--text-dim); text-transform: uppercase; letter-spacing: 0.5px; }}
    .stat-value {{ font-size: 18px; font-weight: 700; color: var(--primary); font-family: monospace; }}
    .stat-value.done {{ color: var(--success); }}
    .stat-value.pending {{ color: var(--warning); }}

    .progress-box {{
      width: 130px;
      display: flex;
      flex-direction: column;
      gap: 5px;
    }}
    .progress-bar {{
      width: 100%;
      height: 7px;
      background: #202636;
      border-radius: 4px;
      overflow: hidden;
    }}
    .progress-fill {{
      height: 100%;
      background: linear-gradient(90deg, #38bdf8, #22c55e);
      width: 0%;
      transition: width 0.3s ease;
    }}

    .header-actions {{
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }}

    /* 按钮规范 */
    .btn {{
      padding: 8px 15px;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      border: 1px solid transparent;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: all 0.2s;
    }}
    .btn:hover {{ transform: translateY(-1px); }}
    .btn:active {{ transform: translateY(0); }}

    .btn-primary {{
      background: #0284c7;
      color: #fff;
      border-color: #38bdf8;
      box-shadow: 0 2px 10px var(--primary-glow);
    }}
    .btn-primary:hover {{ background: #0369a1; }}

    .btn-success {{
      background: #16a34a;
      color: #fff;
      border-color: #4ade80;
      box-shadow: 0 2px 10px var(--success-glow);
    }}
    .btn-success:hover {{ background: #15803d; }}

    .btn-secondary {{
      background: #1e293b;
      color: var(--text);
      border-color: var(--border);
    }}
    .btn-secondary:hover {{ background: #334155; }}

    .btn-danger {{
      background: rgba(239, 68, 68, 0.15);
      color: #fca5a5;
      border-color: rgba(239, 68, 68, 0.4);
    }}
    .btn-danger:hover {{ background: rgba(239, 68, 68, 0.3); }}

    .autosave-badge {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 12px;
      padding: 6px 12px;
      background: rgba(34, 197, 94, 0.12);
      border: 1px solid rgba(34, 197, 94, 0.3);
      border-radius: 20px;
      color: #4ade80;
    }}
    .dot-pulse {{
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #4ade80;
      box-shadow: 0 0 8px #4ade80;
      animation: pulse 2s infinite;
    }}
    @keyframes pulse {{
      0% {{ opacity: 0.4; transform: scale(0.9); }}
      50% {{ opacity: 1; transform: scale(1.15); }}
      100% {{ opacity: 0.4; transform: scale(0.9); }}
    }}

    /* 筛选与搜索工具条 */
    .toolbar {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 20px;
      margin-bottom: 20px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }}

    .filter-tabs {{
      display: flex;
      align-items: center;
      gap: 6px;
      background: #0f121a;
      padding: 4px;
      border-radius: 8px;
      border: 1px solid var(--border);
    }}
    .tab-btn {{
      padding: 6px 14px;
      border-radius: 6px;
      font-size: 13px;
      font-weight: 500;
      background: transparent;
      border: none;
      color: var(--text-muted);
      cursor: pointer;
      transition: all 0.2s;
    }}
    .tab-btn:hover {{ color: var(--text); }}
    .tab-btn.active {{
      background: #1e293b;
      color: #fff;
      font-weight: 600;
      box-shadow: 0 2px 6px rgba(0,0,0,0.3);
    }}

    .search-box {{
      position: relative;
      flex: 1;
      max-width: 380px;
    }}
    .search-input {{
      width: 100%;
      background: #0f121a;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 14px 8px 34px;
      color: #fff;
      font-size: 13px;
      outline: none;
      transition: border-color 0.2s;
    }}
    .search-input:focus {{ border-color: var(--primary); box-shadow: 0 0 10px var(--primary-glow); }}
    .search-icon {{
      position: absolute;
      left: 11px;
      top: 50%;
      transform: translateY(-50%);
      color: var(--text-dim);
      font-size: 14px;
    }}

    /* 卡片网格布局 */
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
      gap: 16px;
    }}

    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
      transition: all 0.2s ease;
      position: relative;
    }}
    .card:hover {{
      background: var(--card-hover);
      border-color: #3b4256;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
    }}
    .card.is-filled {{
      border-left: 3px solid var(--success);
    }}
    .card.is-empty {{
      border-left: 3px solid var(--warning);
    }}

    /* 卡片头部 */
    .card-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .card-title-box {{
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .badge-index {{
      font-size: 11px;
      color: var(--text-dim);
      font-family: monospace;
    }}
    .key-badge {{
      font-size: 16px;
      font-weight: 700;
      color: #fff;
      font-family: 'Consolas', 'Fira Code', monospace;
      background: #0f121a;
      border: 1px solid var(--border);
      padding: 2px 8px;
      border-radius: 6px;
      letter-spacing: 0.5px;
    }}
    .btn-copy {{
      background: transparent;
      border: none;
      color: var(--text-dim);
      cursor: pointer;
      font-size: 12px;
      padding: 2px 4px;
      border-radius: 4px;
      transition: color 0.2s;
    }}
    .btn-copy:hover {{ color: var(--primary); }}

    .badge-cat {{
      font-size: 11px;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 12px;
    }}
    .badge-cat.characters {{
      background: rgba(16, 185, 129, 0.15);
      color: #34d399;
      border: 1px solid rgba(16, 185, 129, 0.3);
    }}
    .badge-cat.items {{
      background: rgba(168, 85, 247, 0.15);
      color: #c084fc;
      border: 1px solid rgba(168, 85, 247, 0.3);
    }}

    /* 图片预览双区 */
    .image-preview-area {{
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 14px;
      background: #0f121a;
      border: 1px solid rgba(255, 255, 255, 0.04);
      border-radius: 8px;
      padding: 12px;
      min-height: 120px;
    }}
    .img-box {{
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 6px;
      cursor: pointer;
      transition: transform 0.2s;
    }}
    .img-box:hover {{ transform: scale(1.05); }}
    .thumb-img {{
      width: 88px;
      height: 88px;
      object-fit: contain;
      border-radius: 6px;
      background: #000;
      border: 1px solid #232836;
      box-shadow: 0 4px 12px rgba(0,0,0,0.5);
    }}
    .thumb-caption {{
      font-size: 11px;
      color: var(--text-dim);
    }}

    /* 中文名输入区 */
    .input-row {{
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .name-input {{
      flex: 1;
      background: #0f121a;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 9px 12px;
      color: #fff;
      font-size: 14px;
      font-weight: 500;
      outline: none;
      transition: all 0.2s;
    }}
    .name-input:focus {{
      border-color: var(--border-focus);
      background: #141824;
      box-shadow: 0 0 10px var(--primary-glow);
    }}
    .name-input.filled {{
      border-color: rgba(34, 197, 94, 0.5);
    }}
    .status-icon {{
      font-size: 16px;
      width: 22px;
      text-align: center;
    }}

    /* 快捷清除与导航 */
    .btn-clear {{
      background: transparent;
      border: none;
      color: var(--text-dim);
      cursor: pointer;
      font-size: 13px;
      padding: 4px;
      border-radius: 4px;
      transition: color 0.2s;
    }}
    .btn-clear:hover {{ color: var(--danger); }}

    /* Modal 对话框规范 */
    .modal-backdrop {{
      position: fixed;
      top: 0; left: 0; right: 0; bottom: 0;
      background: rgba(0, 0, 0, 0.75);
      backdrop-filter: blur(4px);
      display: none;
      justify-content: center;
      align-items: center;
      z-index: 1000;
    }}
    .modal-card {{
      background: #181d2a;
      border: 1px solid var(--border);
      border-radius: 14px;
      width: 90%;
      max-width: 720px;
      max-height: 85vh;
      overflow-y: auto;
      padding: 24px;
      box-shadow: 0 16px 40px rgba(0, 0, 0, 0.7);
      display: flex;
      flex-direction: column;
      gap: 16px;
    }}
    .modal-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--border);
      padding-bottom: 12px;
    }}
    .modal-title {{ font-size: 18px; font-weight: 700; color: #fff; }}
    .btn-close {{
      background: transparent;
      border: none;
      color: var(--text-dim);
      font-size: 20px;
      cursor: pointer;
    }}
    .btn-close:hover {{ color: #fff; }}
    .json-textarea {{
      width: 100%;
      height: 380px;
      background: #0f121a;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      color: #38bdf8;
      font-family: monospace;
      font-size: 13px;
      outline: none;
      resize: vertical;
    }}

    /* Toast 浮层提示 */
    .toast {{
      position: fixed;
      bottom: 28px;
      right: 28px;
      background: #1e293b;
      border: 1px solid var(--primary);
      box-shadow: 0 10px 30px rgba(0,0,0,0.6);
      color: #fff;
      padding: 12px 20px;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 500;
      display: flex;
      align-items: center;
      gap: 10px;
      z-index: 2000;
      opacity: 0;
      transform: translateY(20px);
      transition: all 0.3s;
      pointer-events: none;
    }}
    .toast.show {{
      opacity: 1;
      transform: translateY(0);
      pointer-events: auto;
    }}

    /* 大图 Lightbox Modal */
    .lightbox-modal {{
      position: fixed;
      top: 0; left: 0; right: 0; bottom: 0;
      background: rgba(0, 0, 0, 0.85);
      display: none;
      justify-content: center;
      align-items: center;
      flex-direction: column;
      gap: 14px;
      z-index: 1500;
      cursor: zoom-out;
    }}
    .lightbox-img {{
      max-width: 80vw;
      max-height: 80vh;
      border-radius: 8px;
      border: 2px solid var(--border);
      box-shadow: 0 10px 40px rgba(0,0,0,0.8);
      background: #000;
    }}
    .lightbox-desc {{
      color: #fff;
      font-size: 14px;
      font-weight: 600;
      background: rgba(0,0,0,0.6);
      padding: 6px 16px;
      border-radius: 20px;
    }}
  </style>
</head>
<body>

  <!-- 智能官方名称自动完成候选池 -->
  <datalist id="characters-suggestions">
  </datalist>
  <datalist id="items-suggestions">
  </datalist>

  <div class="container">
    <!-- 头部监控面板 -->
    <header>
      <div class="header-left">
        <h1>
          <span>🏷️</span>
          <span>星穹铁道 · 图库缩写中文名标注工作台</span>
        </h1>
        <p>查看图库角色与装备的缩写切片，输入对应的中文实名，支持本地实时自动存盘、热键跳转与一键导出</p>
      </div>

      <div class="header-stats">
        <div class="stat-item">
          <span class="stat-label">总缩写条目</span>
          <span class="stat-value" id="stat-total">0</span>
        </div>
        <div class="stat-item">
          <span class="stat-label">已标注完成</span>
          <span class="stat-value done" id="stat-done">0</span>
        </div>
        <div class="stat-item">
          <span class="stat-label">待填写剩余</span>
          <span class="stat-value pending" id="stat-pending">0</span>
        </div>
        <div class="progress-box">
          <div style="display:flex; justify-content:space-between; font-size:11px; color:var(--text-dim);">
            <span>标注进度</span>
            <span id="stat-pct">0%</span>
          </div>
          <div class="progress-bar">
            <div class="progress-fill" id="progress-fill"></div>
          </div>
        </div>
      </div>

      <div class="header-actions">
        <div class="autosave-badge" id="autosave-status">
          <div class="dot-pulse"></div>
          <span>本地自动保存正常</span>
        </div>
        <button class="btn btn-primary" onclick="saveToProject()">
          <span>💾</span>
          <span>保存到项目</span>
        </button>
        <button class="btn btn-success" onclick="exportJsonFile()">
          <span>📥</span>
          <span>导出 JSON</span>
        </button>
        <button class="btn btn-secondary" onclick="openImportModal()">
          <span>📤</span>
          <span>导入 JSON</span>
        </button>
        <button class="btn btn-secondary" onclick="openJsonModal()">
          <span>📋</span>
          <span>查看代码</span>
        </button>
      </div>
    </header>

    <!-- 工具与筛选条 -->
    <div class="toolbar">
      <div class="filter-tabs">
        <button class="tab-btn active" data-cat="all" onclick="setCategoryFilter('all', this)">全部类别 (181)</button>
        <button class="tab-btn" data-cat="characters" onclick="setCategoryFilter('characters', this)">角色 (89)</button>
        <button class="tab-btn" data-cat="items" onclick="setCategoryFilter('items', this)">装备物品 (92)</button>
      </div>

      <div class="filter-tabs">
        <button class="tab-btn active" data-status="all" onclick="setStatusFilter('all', this)">全部状态</button>
        <button class="tab-btn" data-status="empty" onclick="setStatusFilter('empty', this)">仅看未填写</button>
        <button class="tab-btn" data-status="filled" onclick="setStatusFilter('filled', this)">仅看已完成</button>
      </div>

      <div class="search-box">
        <span class="search-icon">🔍</span>
        <input type="text" class="search-input" id="search-input" placeholder="实时过滤缩写 (如 agly) 或已填中文名..." oninput="handleSearch()">
      </div>
    </div>

    <!-- 卡片主体网格 -->
    <div class="grid" id="cards-grid">
      <!-- 动态生成卡片 -->
    </div>
  </div>

  <!-- JSON 查看与复制模态框 -->
  <div class="modal-backdrop" id="json-modal">
    <div class="modal-card">
      <div class="modal-header">
        <div class="modal-title">别名字典 JSON 导出与预览</div>
        <button class="btn-close" onclick="closeJsonModal()">×</button>
      </div>
      <p style="font-size:12px; color:var(--text-muted);">
        当前生成映射格式: <code>{{ "缩写": "中文名" }}</code>，可直接用于项目 <code>character_alias.json</code>。
      </p>
      <textarea class="json-textarea" id="json-textarea" readonly></textarea>
      <div style="display:flex; justify-content:flex-end; gap:10px;">
        <button class="btn btn-secondary" onclick="copyJsonText()">📋 复制到剪贴板</button>
        <button class="btn btn-success" onclick="exportJsonFile()">📥 下载为 JSON 文件</button>
      </div>
    </div>
  </div>

  <!-- JSON 导入模态框 -->
  <div class="modal-backdrop" id="import-modal">
    <div class="modal-card" style="max-width:550px;">
      <div class="modal-header">
        <div class="modal-title">导入已有别名 JSON 映射文件</div>
        <button class="btn-close" onclick="closeImportModal()">×</button>
      </div>
      <p style="font-size:13px; color:var(--text-muted);">
        选择或粘贴已有映射 JSON 文件，将自动匹配填入对应的缩写输入框，不会清空已有的其它内容。
      </p>
      <input type="file" id="file-input" accept=".json" style="margin:10px 0; color:#fff;" onchange="handleFileImport(event)">
      <textarea class="json-textarea" id="import-textarea" placeholder="或者直接在此处粘贴 JSON 内容: {{ &quot;agly&quot;: &quot;阿格莱雅&quot; }}..." style="height:160px;"></textarea>
      <div style="display:flex; justify-content:flex-end; gap:10px;">
        <button class="btn btn-secondary" onclick="closeImportModal()">取消</button>
        <button class="btn btn-primary" onclick="confirmImportJson()">确认合并导入</button>
      </div>
    </div>
  </div>

  <!-- 图片 Lightbox 放大模态框 -->
  <div class="lightbox-modal" id="lightbox-modal" onclick="closeLightbox()">
    <img src="" class="lightbox-img" id="lightbox-img" alt="放大预览">
    <div class="lightbox-desc" id="lightbox-desc"></div>
  </div>

  <!-- Toast 消息浮层 -->
  <div class="toast" id="toast">
    <span id="toast-icon">✅</span>
    <span id="toast-msg">已成功保存</span>
  </div>

  <script>
    // 原始静态数据
    const RAW_ENTRIES = {entries_json};
    const CHAR_SUGGESTIONS = {char_sugg_json};
    const ITEM_SUGGESTIONS = {item_sugg_json};

    const STORAGE_KEY = "SR_CURRENCY_WAR_ALIASES_V1";
    let entries = JSON.parse(JSON.stringify(RAW_ENTRIES));
    let currentCategory = "all";
    let currentStatus = "all";
    let searchQuery = "";
    let autoSaveTimer = null;

    // 页面初始化
    window.addEventListener("DOMContentLoaded", () => {{
      initDataLists();
      loadFromStorage();
      renderGrid();
      updateStats();

      // 若处于 HTTP 协议下，尝试从本地后端同步最新数据
      if (window.location.protocol.startsWith("http")) {{
        fetchLatestFromBackend();
      }}
    }});

    // 初始化自动补全候选池
    function initDataLists() {{
      const charDl = document.getElementById("characters-suggestions");
      CHAR_SUGGESTIONS.forEach(name => {{
        const opt = document.createElement("option");
        opt.value = name;
        charDl.appendChild(opt);
      }});

      const itemDl = document.getElementById("items-suggestions");
      ITEM_SUGGESTIONS.forEach(name => {{
        const opt = document.createElement("option");
        opt.value = name;
        itemDl.appendChild(opt);
      }});
    }}

    // 从 localStorage 加载用户之前输入的内容
    function loadFromStorage() {{
      try {{
        const saved = localStorage.getItem(STORAGE_KEY);
        if (saved) {{
          const map = JSON.parse(saved);
          entries.forEach(e => {{
            if (map[e.key] !== undefined && map[e.key] !== "") {{
              e.cn_name = map[e.key].trim();
            }}
          }});
        }}
      }} catch (err) {{
        console.error("加载 localStorage 失败:", err);
      }}
    }}

    // 触发自动存盘
    function triggerAutoSave() {{
      const badge = document.getElementById("autosave-status");
      badge.innerHTML = `<span style="display:inline-block; width:7px; height:7px; border-radius:50%; background:#f59e0b;"></span> 正在保存...`;

      clearTimeout(autoSaveTimer);
      autoSaveTimer = setTimeout(() => {{
        const payload = generateExportMap();
        localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
        badge.innerHTML = `<div class="dot-pulse"></div><span>本地自动保存正常</span>`;
        updateStats();
      }}, 300);
    }}

    // 渲染卡片网格
    function renderGrid() {{
      const grid = document.getElementById("cards-grid");
      grid.innerHTML = "";

      const filtered = entries.filter(e => {{
        // 类别筛选
        if (currentCategory !== "all" && e.category !== currentCategory) return false;
        // 状态筛选
        const isFilled = Boolean(e.cn_name && e.cn_name.trim());
        if (currentStatus === "filled" && !isFilled) return false;
        if (currentStatus === "empty" && isFilled) return false;
        // 搜索筛选
        if (searchQuery) {{
          const q = searchQuery.toLowerCase();
          const matchKey = e.key.toLowerCase().includes(q);
          const matchCn = e.cn_name && e.cn_name.toLowerCase().includes(q);
          if (!matchKey && !matchCn) return false;
        }}
        return true;
      }});

      if (filtered.length === 0) {{
        grid.innerHTML = `<div style="grid-column: 1/-1; text-align:center; padding:60px; color:var(--text-dim);">
          <div style="font-size:36px; margin-bottom:10px;">🔍</div>
          <div>没有找到匹配的条目，请调整筛选条件或搜索关键字</div>
        </div>`;
        return;
      }}

      filtered.forEach((e) => {{
        const isFilled = Boolean(e.cn_name && e.cn_name.trim());
        const card = document.createElement("div");
        card.className = `card ${{isFilled ? 'is-filled' : 'is-empty'}}`;
        card.id = `card-${{e.key}}`;

        // 图像区构建
        let imagesHtml = '';
        if (e.category === 'characters') {{
          imagesHtml = `
            ${{e.thumb_high ? `
              <div class="img-box" onclick="openLightbox('${{e.thumb_high}}', '${{e.key}} - 高清立绘切片 (${{e.high_file}})')">
                <img src="${{e.thumb_high}}" class="thumb-img" alt="${{e.key}} 立绘" title="点击放大查看">
                <span class="thumb-caption">立绘切片</span>
              </div>
            ` : ''}}
            ${{e.thumb_low ? `
              <div class="img-box" onclick="openLightbox('${{e.thumb_low}}', '${{e.key}} - 实机低清卡面 (${{e.low_file}})')">
                <img src="${{e.thumb_low}}" class="thumb-img" alt="${{e.key}} 实机" title="点击放大查看">
                <span class="thumb-caption">实机卡面</span>
              </div>
            ` : ''}}
          `;
        }} else {{
          imagesHtml = `
            <div class="img-box" onclick="openLightbox('${{e.thumb_high}}', '${{e.key}} - 装备图标 (${{e.high_file}})')">
              <img src="${{e.thumb_high}}" class="thumb-img" alt="${{e.key}}" title="点击放大查看">
              <span class="thumb-caption">装备道具</span>
            </div>
          `;
        }}

        const listId = e.category === 'characters' ? 'characters-suggestions' : 'items-suggestions';

        card.innerHTML = `
          <div class="card-header">
            <div class="card-title-box">
              <span class="badge-index">#${{String(e.id).padStart(3, '0')}}</span>
              <span class="key-badge">${{e.key}}</span>
              <button class="btn-copy" onclick="copyText('${{e.key}}')" title="复制缩写">📋</button>
            </div>
            <span class="badge-cat ${{e.category}}">${{e.category_cn}}</span>
          </div>

          <div class="image-preview-area">
            ${{imagesHtml}}
          </div>

          <div class="input-row">
            <input type="text"
                   class="name-input ${{isFilled ? 'filled' : ''}}"
                   id="input-${{e.key}}"
                   data-key="${{e.key}}"
                   list="${{listId}}"
                   value="${{escapeHtml(e.cn_name)}}"
                   placeholder="填写中文名称..."
                   oninput="handleNameInput('${{e.key}}', this.value)"
                   onkeydown="handleInputKeydown(event, '${{e.key}}')">
            <span class="status-icon" id="status-${{e.key}}">${{isFilled ? '✅' : '⏳'}}</span>
            <button class="btn-clear" onclick="clearName('${{e.key}}')" title="清空此项">✕</button>
          </div>
        `;

        grid.appendChild(card);
      }});
    }}

    // 输入响应
    function handleNameInput(key, value) {{
      const entry = entries.find(e => e.key === key);
      if (entry) {{
        entry.cn_name = value.trim();
        const card = document.getElementById(`card-${{key}}`);
        const status = document.getElementById(`status-${{key}}`);
        const input = document.getElementById(`input-${{key}}`);
        const isFilled = Boolean(entry.cn_name);

        if (card) {{
          card.className = `card ${{isFilled ? 'is-filled' : 'is-empty'}}`;
        }}
        if (status) {{
          status.innerText = isFilled ? '✅' : '⏳';
        }}
        if (input) {{
          if (isFilled) input.classList.add("filled");
          else input.classList.remove("filled");
        }}

        triggerAutoSave();
      }}
    }}

    // 清除单项
    function clearName(key) {{
      const input = document.getElementById(`input-${{key}}`);
      if (input) {{
        input.value = "";
        handleNameInput(key, "");
        input.focus();
      }}
    }}

    // 回车聚焦下一张卡片输入框
    function handleInputKeydown(event, currentKey) {{
      if (event.key === "Enter") {{
        event.preventDefault();
        const inputs = Array.from(document.querySelectorAll(".name-input"));
        const currentIndex = inputs.findIndex(inp => inp.dataset.key === currentKey);
        if (currentIndex >= 0 && currentIndex < inputs.length - 1) {{
          inputs[currentIndex + 1].focus();
          inputs[currentIndex + 1].select();
        }}
      }}
    }}

    // 统计更新
    function updateStats() {{
      const total = entries.length;
      const done = entries.filter(e => e.cn_name && e.cn_name.trim()).length;
      const pending = total - done;
      const pct = total > 0 ? ((done / total) * 100).toFixed(1) : 0;

      document.getElementById("stat-total").innerText = total;
      document.getElementById("stat-done").innerText = done;
      document.getElementById("stat-pending").innerText = pending;
      document.getElementById("stat-pct").innerText = `${{pct}}%`;
      document.getElementById("progress-fill").style.width = `${{pct}}%`;
    }}

    // 类别切换
    function setCategoryFilter(cat, btn) {{
      currentCategory = cat;
      document.querySelectorAll(".filter-tabs button[data-cat]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderGrid();
    }}

    // 状态切换
    function setStatusFilter(status, btn) {{
      currentStatus = status;
      document.querySelectorAll(".filter-tabs button[data-status]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderGrid();
    }}

    // 搜索
    function handleSearch() {{
      searchQuery = document.getElementById("search-input").value.trim();
      renderGrid();
    }}

    // 生成纯净的映射字典 JSON: {{ "agly": "阿格莱雅", ... }}
    function generateExportMap() {{
      const map = {{}};
      entries.forEach(e => {{
        if (e.cn_name && e.cn_name.trim()) {{
          map[e.key] = e.cn_name.trim();
        }}
      }});
      return map;
    }}

    // 导出并下载 JSON 文件
    function exportJsonFile() {{
      const payload = generateExportMap();
      const jsonStr = JSON.stringify(payload, null, 2);
      const blob = new Blob([jsonStr], {{ type: "application/json;charset=utf-8" }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "character_alias.json";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      showToast("📥 别名映射文件 character_alias.json 已成功下载！");
    }}

    // 保存到本地项目 (优先尝试本地 HTTP API)
    async function saveToProject() {{
      const payload = generateExportMap();
      triggerAutoSave();

      if (window.location.protocol.startsWith("http")) {{
        try {{
          const res = await fetch("/api/save_aliases", {{
            method: "POST",
            headers: {{ "Content-Type": "application/json" }},
            body: JSON.stringify({{ aliases: payload }})
          }});
          const data = await res.json();
          if (data.status === "ok") {{
            showToast(`💾 成功同步 ${{Object.keys(payload).length}} 条别名映射至项目！`);
            return;
          }} else {{
            showToast(`⚠️ 保存反馈: ${{data.message || '未知错误'}}`, "warning");
          }}
        }} catch (err) {{
          console.warn("向后端 API 保存失败，降级为本地导出:", err);
        }}
      }}

      // 若为 file:// 协议，则提示下载文件覆盖项目
      exportJsonFile();
      showToast("💾 已自动保存至浏览器存储，并为您导出 JSON 文件！");
    }}

    // 从本地后端读取最新映射
    async function fetchLatestFromBackend() {{
      try {{
        const res = await fetch("/api/get_aliases");
        if (res.ok) {{
          const data = await res.json();
          if (data && typeof data === "object") {{
            let updated = 0;
            entries.forEach(e => {{
              if (data[e.key] && !e.cn_name) {{
                e.cn_name = data[e.key].trim();
                updated++;
              }}
            }});
            if (updated > 0) {{
              renderGrid();
              updateStats();
              showToast(`🔄 已从项目自动拉取 ${{updated}} 条已有别名！`);
            }}
          }}
        }}
      }} catch (err) {{
        console.log("未连接到专属本地后端服务，运行于脱机独立模式。");
      }}
    }}

    // 打开查看 JSON
    function openJsonModal() {{
      const payload = generateExportMap();
      document.getElementById("json-textarea").value = JSON.stringify(payload, null, 2);
      document.getElementById("json-modal").style.display = "flex";
    }}
    function closeJsonModal() {{
      document.getElementById("json-modal").style.display = "none";
    }}

    // 复制 JSON 文本
    function copyJsonText() {{
      const text = document.getElementById("json-textarea").value;
      navigator.clipboard.writeText(text).then(() => {{
        showToast("📋 已成功复制 JSON 内容到剪贴板！");
      }});
    }}

    // 导入 JSON
    function openImportModal() {{
      document.getElementById("import-modal").style.display = "flex";
      document.getElementById("import-textarea").value = "";
    }}
    function closeImportModal() {{
      document.getElementById("import-modal").style.display = "none";
    }}
    function handleFileImport(event) {{
      const file = event.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (e) => {{
        document.getElementById("import-textarea").value = e.target.result;
      }};
      reader.readAsText(file, "UTF-8");
    }}
    function confirmImportJson() {{
      const text = document.getElementById("import-textarea").value.trim();
      if (!text) {{
        alert("请输入或选择有效的 JSON 内容");
        return;
      }}
      try {{
        const map = JSON.parse(text);
        let count = 0;
        entries.forEach(e => {{
          if (map[e.key] !== undefined && map[e.key] !== "") {{
            e.cn_name = String(map[e.key]).trim();
            count++;
          }}
        }});
        closeImportModal();
        renderGrid();
        updateStats();
        triggerAutoSave();
        showToast(`✅ 成功合并导入 ${{count}} 个缩写中文名！`);
      }} catch (err) {{
        alert("解析 JSON 失败，请检查格式是否正确: " + err.message);
      }}
    }}

    // Lightbox 大图预览
    function openLightbox(src, desc) {{
      document.getElementById("lightbox-img").src = src;
      document.getElementById("lightbox-desc").innerText = desc;
      document.getElementById("lightbox-modal").style.display = "flex";
    }}
    function closeLightbox() {{
      document.getElementById("lightbox-modal").style.display = "none";
    }}

    // 复制文字
    function copyText(val) {{
      navigator.clipboard.writeText(val).then(() => {{
        showToast(`已复制: ${{val}}`);
      }});
    }}

    // Toast 浮动提示
    let toastTimer = null;
    function showToast(msg, type = "success") {{
      const toast = document.getElementById("toast");
      document.getElementById("toast-msg").innerText = msg;
      document.getElementById("toast-icon").innerText = type === "success" ? "✅" : "⚠️";
      toast.classList.add("show");
      clearTimeout(toastTimer);
      toastTimer = setTimeout(() => {{
        toast.classList.remove("show");
      }}, 2600);
    }}

    function escapeHtml(str) {{
      if (!str) return "";
      return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    }}
  </script>
</body>
</html>
"""

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = DOCS_DIR / "abbreviation_name_tuner.html"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"[完成] HTML 编译成功！文件大小: {out_file.stat().st_size / (1024*1024):.2f} MB")
    print(f"   路径: {out_file}")




if __name__ == "__main__":
    main()
