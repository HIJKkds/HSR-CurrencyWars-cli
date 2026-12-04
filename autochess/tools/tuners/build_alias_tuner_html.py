# -*- coding: utf-8 -*-
"""build_alias_tuner_html.py - 生成缩写中文名标注工作台单文件 HTML（图库切片 Base64 内联，支持离线双击打开）。"""
from __future__ import annotations
import base64, io, json, pathlib, sys
from PIL import Image
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import load_json
from core.infra.config import get_gallery_dir
ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
GALLERY_DIR = get_gallery_dir()
DOCS_DIR = ROOT_DIR / "docs"
TEMPLATES_DIR = ROOT_DIR / "web" / "templates"
DATA_DIR = ROOT_DIR / "data"
CHARS_DIR = GALLERY_DIR / "characters"
LOW_DIR = GALLERY_DIR / "characters_low"
ITEMS_DIR = GALLERY_DIR / "items"
def img_to_b64(path, max_size: int = 140, quality: int = 85) -> str:
    if not path or not path.exists(): return ""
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
HTML_TEMPLATE = (
    "<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<head>\n  <meta charset=\"UTF-8\">\n  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n  <title>星穹铁道 · 缩写图库中文名标注工作台</title>\n"
    "  <style>\n    :root {\n      --bg: #0b0d13;\n      --panel: #131722;\n      --card: #181d2a;\n      --card-hover: #1f2637;\n"
    "      --border: #262c3d;\n      --border-focus: #38bdf8;\n      --text: #f1f5f9;\n      --text-muted: #94a3b8;\n      --text-dim: #64748b;\n      --primary: #38bdf8;\n"
    "      --primary-glow: rgba(56, 189, 248, 0.25);\n      --accent: #a855f7;\n      --success: #22c55e;\n      --success-glow: rgba(34, 197, 94, 0.25);\n      --warning: #f59e0b;\n      --danger: #ef4444;\n"
    "      --char-badge: #10b981;\n      --item-badge: #a855f7;\n    }\n\n    * { box-sizing: border-box; margin: 0; padding: 0; }\n    body {\n"
    "      font-family: -apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, \"Microsoft YaHei\", sans-serif;\n      background-color: var(--bg);\n      color: var(--text);\n      line-height: 1.5;\n      padding: 20px;\n      min-height: 100vh;\n"
    "    }\n\n    .container { max-width: 1720px; margin: 0 auto; }\n\n    /* 顶部导航控制台 */\n    header {\n"
    "      background: linear-gradient(135deg, #181d2a 0%, #0f131c 100%);\n      border: 1px solid var(--border);\n      border-radius: 14px;\n      padding: 20px 24px;\n      margin-bottom: 20px;\n      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);\n"
    "      display: flex;\n      flex-wrap: wrap;\n      justify-content: space-between;\n      align-items: center;\n      gap: 16px;\n    }\n"
    "\n    .header-left h1 {\n      font-size: 22px;\n      font-weight: 700;\n      color: #fff;\n      display: flex;\n"
    "      align-items: center;\n      gap: 10px;\n    }\n    .header-left p {\n      font-size: 13px;\n      color: var(--text-muted);\n"
    "      margin-top: 4px;\n    }\n\n    .header-stats {\n      display: flex;\n      align-items: center;\n"
    "      gap: 20px;\n      background: rgba(11, 13, 19, 0.6);\n      border: 1px solid var(--border);\n      border-radius: 10px;\n      padding: 10px 18px;\n    }\n"
    "    .stat-item {\n      display: flex;\n      flex-direction: column;\n      align-items: center;\n    }\n    .stat-label { font-size: 11px; color: var(--text-dim); text-transform: uppercase; letter-spacing: 0.5px; }\n"
    "    .stat-value { font-size: 18px; font-weight: 700; color: var(--primary); font-family: monospace; }\n    .stat-value.done { color: var(--success); }\n    .stat-value.pending { color: var(--warning); }\n\n    .progress-box {\n      width: 130px;\n"
    "      display: flex;\n      flex-direction: column;\n      gap: 5px;\n    }\n    .progress-bar {\n      width: 100%;\n"
    "      height: 7px;\n      background: #202636;\n      border-radius: 4px;\n      overflow: hidden;\n    }\n    .progress-fill {\n"
    "      height: 100%;\n      background: linear-gradient(90deg, #38bdf8, #22c55e);\n      width: 0%;\n      transition: width 0.3s ease;\n    }\n\n"
    "    .header-actions {\n      display: flex;\n      align-items: center;\n      gap: 10px;\n      flex-wrap: wrap;\n    }\n"
    "\n    /* 按钮规范 */\n    .btn {\n      padding: 8px 15px;\n      border-radius: 8px;\n      font-size: 13px;\n"
    "      font-weight: 600;\n      cursor: pointer;\n      border: 1px solid transparent;\n      display: inline-flex;\n      align-items: center;\n      gap: 6px;\n"
    "      transition: all 0.2s;\n    }\n    .btn:hover { transform: translateY(-1px); }\n    .btn:active { transform: translateY(0); }\n\n    .btn-primary {\n"
    "      background: #0284c7;\n      color: #fff;\n      border-color: #38bdf8;\n      box-shadow: 0 2px 10px var(--primary-glow);\n    }\n    .btn-primary:hover { background: #0369a1; }\n"
    "\n    .btn-success {\n      background: #16a34a;\n      color: #fff;\n      border-color: #4ade80;\n      box-shadow: 0 2px 10px var(--success-glow);\n"
    "    }\n    .btn-success:hover { background: #15803d; }\n\n    .btn-secondary {\n      background: #1e293b;\n      color: var(--text);\n"
    "      border-color: var(--border);\n    }\n    .btn-secondary:hover { background: #334155; }\n\n    .btn-danger {\n      background: rgba(239, 68, 68, 0.15);\n"
    "      color: #fca5a5;\n      border-color: rgba(239, 68, 68, 0.4);\n    }\n    .btn-danger:hover { background: rgba(239, 68, 68, 0.3); }\n\n    .autosave-badge {\n"
    "      display: inline-flex;\n      align-items: center;\n      gap: 6px;\n      font-size: 12px;\n      padding: 6px 12px;\n      background: rgba(34, 197, 94, 0.12);\n"
    "      border: 1px solid rgba(34, 197, 94, 0.3);\n      border-radius: 20px;\n      color: #4ade80;\n    }\n    .dot-pulse {\n      width: 7px;\n"
    "      height: 7px;\n      border-radius: 50%;\n      background: #4ade80;\n      box-shadow: 0 0 8px #4ade80;\n      animation: pulse 2s infinite;\n    }\n"
    "    @keyframes pulse {\n      0% { opacity: 0.4; transform: scale(0.9); }\n      50% { opacity: 1; transform: scale(1.15); }\n      100% { opacity: 0.4; transform: scale(0.9); }\n    }\n\n"
    "    /* 筛选与搜索工具条 */\n    .toolbar {\n      background: var(--panel);\n      border: 1px solid var(--border);\n      border-radius: 12px;\n      padding: 14px 20px;\n"
    "      margin-bottom: 20px;\n      display: flex;\n      flex-wrap: wrap;\n      justify-content: space-between;\n      align-items: center;\n      gap: 16px;\n"
    "    }\n\n    .filter-tabs {\n      display: flex;\n      align-items: center;\n      gap: 6px;\n"
    "      background: #0f121a;\n      padding: 4px;\n      border-radius: 8px;\n      border: 1px solid var(--border);\n    }\n    .tab-btn {\n"
    "      padding: 6px 14px;\n      border-radius: 6px;\n      font-size: 13px;\n      font-weight: 500;\n      background: transparent;\n      border: none;\n"
    "      color: var(--text-muted);\n      cursor: pointer;\n      transition: all 0.2s;\n    }\n    .tab-btn:hover { color: var(--text); }\n    .tab-btn.active {\n"
    "      background: #1e293b;\n      color: #fff;\n      font-weight: 600;\n      box-shadow: 0 2px 6px rgba(0,0,0,0.3);\n    }\n\n"
    "    .search-box {\n      position: relative;\n      flex: 1;\n      max-width: 380px;\n    }\n    .search-input {\n"
    "      width: 100%;\n      background: #0f121a;\n      border: 1px solid var(--border);\n      border-radius: 8px;\n      padding: 8px 14px 8px 34px;\n      color: #fff;\n"
    "      font-size: 13px;\n      outline: none;\n      transition: border-color 0.2s;\n    }\n    .search-input:focus { border-color: var(--primary); box-shadow: 0 0 10px var(--primary-glow); }\n    .search-icon {\n"
    "      position: absolute;\n      left: 11px;\n      top: 50%;\n      transform: translateY(-50%);\n      color: var(--text-dim);\n      font-size: 14px;\n"
    "    }\n\n    /* 卡片网格布局 */\n    .grid {\n      display: grid;\n      grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));\n"
    "      gap: 16px;\n    }\n\n    .card {\n      background: var(--card);\n      border: 1px solid var(--border);\n"
    "      border-radius: 12px;\n      padding: 16px;\n      display: flex;\n      flex-direction: column;\n      gap: 12px;\n      transition: all 0.2s ease;\n"
    "      position: relative;\n    }\n    .card:hover {\n      background: var(--card-hover);\n      border-color: #3b4256;\n      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);\n"
    "    }\n    .card.is-filled {\n      border-left: 3px solid var(--success);\n    }\n    .card.is-empty {\n      border-left: 3px solid var(--warning);\n"
    "    }\n\n    /* 卡片头部 */\n    .card-header {\n      display: flex;\n      justify-content: space-between;\n"
    "      align-items: center;\n    }\n    .card-title-box {\n      display: flex;\n      align-items: center;\n      gap: 8px;\n"
    "    }\n    .badge-index {\n      font-size: 11px;\n      color: var(--text-dim);\n      font-family: monospace;\n    }\n"
    "    .key-badge {\n      font-size: 16px;\n      font-weight: 700;\n      color: #fff;\n      font-family: 'Consolas', 'Fira Code', monospace;\n      background: #0f121a;\n"
    "      border: 1px solid var(--border);\n      padding: 2px 8px;\n      border-radius: 6px;\n      letter-spacing: 0.5px;\n    }\n    .btn-copy {\n"
    "      background: transparent;\n      border: none;\n      color: var(--text-dim);\n      cursor: pointer;\n      font-size: 12px;\n      padding: 2px 4px;\n"
    "      border-radius: 4px;\n      transition: color 0.2s;\n    }\n    .btn-copy:hover { color: var(--primary); }\n\n    .badge-cat {\n"
    "      font-size: 11px;\n      font-weight: 600;\n      padding: 2px 8px;\n      border-radius: 12px;\n    }\n    .badge-cat.characters {\n"
    "      background: rgba(16, 185, 129, 0.15);\n      color: #34d399;\n      border: 1px solid rgba(16, 185, 129, 0.3);\n    }\n    .badge-cat.items {\n      background: rgba(168, 85, 247, 0.15);\n"
    "      color: #c084fc;\n      border: 1px solid rgba(168, 85, 247, 0.3);\n    }\n\n    /* 图片预览双区 */\n    .image-preview-area {\n"
    "      display: flex;\n      align-items: center;\n      justify-content: center;\n      gap: 14px;\n      background: #0f121a;\n      border: 1px solid rgba(255, 255, 255, 0.04);\n"
    "      border-radius: 8px;\n      padding: 12px;\n      min-height: 120px;\n    }\n    .img-box {\n      display: flex;\n"
    "      flex-direction: column;\n      align-items: center;\n      gap: 6px;\n      cursor: pointer;\n      transition: transform 0.2s;\n    }\n"
    "    .img-box:hover { transform: scale(1.05); }\n    .thumb-img {\n      width: 88px;\n      height: 88px;\n      object-fit: contain;\n      border-radius: 6px;\n"
    "      background: #000;\n      border: 1px solid #232836;\n      box-shadow: 0 4px 12px rgba(0,0,0,0.5);\n    }\n    .thumb-caption {\n      font-size: 11px;\n"
    "      color: var(--text-dim);\n    }\n\n    /* 中文名输入区 */\n    .input-row {\n      display: flex;\n"
    "      align-items: center;\n      gap: 8px;\n    }\n    .name-input {\n      flex: 1;\n      background: #0f121a;\n"
    "      border: 1px solid var(--border);\n      border-radius: 8px;\n      padding: 9px 12px;\n      color: #fff;\n      font-size: 14px;\n      font-weight: 500;\n"
    "      outline: none;\n      transition: all 0.2s;\n    }\n    .name-input:focus {\n      border-color: var(--border-focus);\n      background: #141824;\n"
    "      box-shadow: 0 0 10px var(--primary-glow);\n    }\n    .name-input.filled {\n      border-color: rgba(34, 197, 94, 0.5);\n    }\n    .status-icon {\n"
    "      font-size: 16px;\n      width: 22px;\n      text-align: center;\n    }\n\n    /* 快捷清除与导航 */\n"
    "    .btn-clear {\n      background: transparent;\n      border: none;\n      color: var(--text-dim);\n      cursor: pointer;\n      font-size: 13px;\n"
    "      padding: 4px;\n      border-radius: 4px;\n      transition: color 0.2s;\n    }\n    .btn-clear:hover { color: var(--danger); }\n\n"
    "    /* Modal 对话框规范 */\n    .modal-backdrop {\n      position: fixed;\n      top: 0; left: 0; right: 0; bottom: 0;\n      background: rgba(0, 0, 0, 0.75);\n      backdrop-filter: blur(4px);\n"
    "      display: none;\n      justify-content: center;\n      align-items: center;\n      z-index: 1000;\n    }\n    .modal-card {\n"
    "      background: #181d2a;\n      border: 1px solid var(--border);\n      border-radius: 14px;\n      width: 90%;\n      max-width: 720px;\n      max-height: 85vh;\n"
    "      overflow-y: auto;\n      padding: 24px;\n      box-shadow: 0 16px 40px rgba(0, 0, 0, 0.7);\n      display: flex;\n      flex-direction: column;\n      gap: 16px;\n"
    "    }\n    .modal-header {\n      display: flex;\n      justify-content: space-between;\n      align-items: center;\n      border-bottom: 1px solid var(--border);\n"
    "      padding-bottom: 12px;\n    }\n    .modal-title { font-size: 18px; font-weight: 700; color: #fff; }\n    .btn-close {\n      background: transparent;\n      border: none;\n"
    "      color: var(--text-dim);\n      font-size: 20px;\n      cursor: pointer;\n    }\n    .btn-close:hover { color: #fff; }\n    .json-textarea {\n"
    "      width: 100%;\n      height: 380px;\n      background: #0f121a;\n      border: 1px solid var(--border);\n      border-radius: 8px;\n      padding: 12px;\n"
    "      color: #38bdf8;\n      font-family: monospace;\n      font-size: 13px;\n      outline: none;\n      resize: vertical;\n    }\n"
    "\n    /* Toast 浮层提示 */\n    .toast {\n      position: fixed;\n      bottom: 28px;\n      right: 28px;\n"
    "      background: #1e293b;\n      border: 1px solid var(--primary);\n      box-shadow: 0 10px 30px rgba(0,0,0,0.6);\n      color: #fff;\n      padding: 12px 20px;\n      border-radius: 8px;\n"
    "      font-size: 13px;\n      font-weight: 500;\n      display: flex;\n      align-items: center;\n      gap: 10px;\n      z-index: 2000;\n"
    "      opacity: 0;\n      transform: translateY(20px);\n      transition: all 0.3s;\n      pointer-events: none;\n    }\n    .toast.show {\n"
    "      opacity: 1;\n      transform: translateY(0);\n      pointer-events: auto;\n    }\n\n    /* 大图 Lightbox Modal */\n"
    "    .lightbox-modal {\n      position: fixed;\n      top: 0; left: 0; right: 0; bottom: 0;\n      background: rgba(0, 0, 0, 0.85);\n      display: none;\n      justify-content: center;\n"
    "      align-items: center;\n      flex-direction: column;\n      gap: 14px;\n      z-index: 1500;\n      cursor: zoom-out;\n    }\n"
    "    .lightbox-img {\n      max-width: 80vw;\n      max-height: 80vh;\n      border-radius: 8px;\n      border: 2px solid var(--border);\n      box-shadow: 0 10px 40px rgba(0,0,0,0.8);\n"
    "      background: #000;\n    }\n    .lightbox-desc {\n      color: #fff;\n      font-size: 14px;\n      font-weight: 600;\n"
    "      background: rgba(0,0,0,0.6);\n      padding: 6px 16px;\n      border-radius: 20px;\n    }\n  </style>\n</head>\n"
    "<body>\n\n  <!-- 智能官方名称自动完成候选池 -->\n  <datalist id=\"characters-suggestions\">\n  </datalist>\n  <datalist id=\"items-suggestions\">\n"
    "  </datalist>\n\n  <div class=\"container\">\n    <!-- 头部监控面板 -->\n    <header>\n      <div class=\"header-left\">\n"
    "        <h1>\n          <span>🏷️</span>\n          <span>星穹铁道 · 图库缩写中文名标注工作台</span>\n        </h1>\n        <p>查看图库角色与装备的缩写切片，输入对应的中文实名，支持本地实时自动存盘、热键跳转与一键导出</p>\n      </div>\n"
    "\n      <div class=\"header-stats\">\n        <div class=\"stat-item\">\n          <span class=\"stat-label\">总缩写条目</span>\n          <span class=\"stat-value\" id=\"stat-total\">0</span>\n        </div>\n"
    "        <div class=\"stat-item\">\n          <span class=\"stat-label\">已标注完成</span>\n          <span class=\"stat-value done\" id=\"stat-done\">0</span>\n        </div>\n        <div class=\"stat-item\">\n          <span class=\"stat-label\">待填写剩余</span>\n"
    "          <span class=\"stat-value pending\" id=\"stat-pending\">0</span>\n        </div>\n        <div class=\"progress-box\">\n          <div style=\"display:flex; justify-content:space-between; font-size:11px; color:var(--text-dim);\">\n            <span>标注进度</span>\n            <span id=\"stat-pct\">0%</span>\n"
    "          </div>\n          <div class=\"progress-bar\">\n            <div class=\"progress-fill\" id=\"progress-fill\"></div>\n          </div>\n        </div>\n      </div>\n"
    "\n      <div class=\"header-actions\">\n        <div class=\"autosave-badge\" id=\"autosave-status\">\n          <div class=\"dot-pulse\"></div>\n          <span>本地自动保存正常</span>\n        </div>\n"
    "        <button class=\"btn btn-primary\" onclick=\"saveToProject()\">\n          <span>💾</span>\n          <span>保存到项目</span>\n        </button>\n        <button class=\"btn btn-success\" onclick=\"exportJsonFile()\">\n          <span>📥</span>\n"
    "          <span>导出 JSON</span>\n        </button>\n        <button class=\"btn btn-secondary\" onclick=\"openImportModal()\">\n          <span>📤</span>\n          <span>导入 JSON</span>\n        </button>\n"
    "        <button class=\"btn btn-secondary\" onclick=\"openJsonModal()\">\n          <span>📋</span>\n          <span>查看代码</span>\n        </button>\n      </div>\n    </header>\n"
    "\n    <!-- 工具与筛选条 -->\n    <div class=\"toolbar\">\n      <div class=\"filter-tabs\">\n        <button class=\"tab-btn active\" data-cat=\"all\" onclick=\"setCategoryFilter('all', this)\">全部类别 (181)</button>\n        <button class=\"tab-btn\" data-cat=\"characters\" onclick=\"setCategoryFilter('characters', this)\">角色 (89)</button>\n"
    "        <button class=\"tab-btn\" data-cat=\"items\" onclick=\"setCategoryFilter('items', this)\">装备物品 (92)</button>\n      </div>\n\n      <div class=\"filter-tabs\">\n        <button class=\"tab-btn active\" data-status=\"all\" onclick=\"setStatusFilter('all', this)\">全部状态</button>\n        <button class=\"tab-btn\" data-status=\"empty\" onclick=\"setStatusFilter('empty', this)\">仅看未填写</button>\n"
    "        <button class=\"tab-btn\" data-status=\"filled\" onclick=\"setStatusFilter('filled', this)\">仅看已完成</button>\n      </div>\n\n      <div class=\"search-box\">\n        <span class=\"search-icon\">🔍</span>\n        <input type=\"text\" class=\"search-input\" id=\"search-input\" placeholder=\"实时过滤缩写 (如 agly) 或已填中文名...\" oninput=\"handleSearch()\">\n"
    "      </div>\n    </div>\n\n    <!-- 卡片主体网格 -->\n    <div class=\"grid\" id=\"cards-grid\">\n      <!-- 动态生成卡片 -->\n"
    "    </div>\n  </div>\n\n  <!-- JSON 查看与复制模态框 -->\n  <div class=\"modal-backdrop\" id=\"json-modal\">\n    <div class=\"modal-card\">\n"
    "      <div class=\"modal-header\">\n        <div class=\"modal-title\">别名字典 JSON 导出与预览</div>\n        <button class=\"btn-close\" onclick=\"closeJsonModal()\">×</button>\n      </div>\n      <p style=\"font-size:12px; color:var(--text-muted);\">\n        当前生成映射格式: <code>{ \"缩写\": \"中文名\" }</code>，可直接用于项目 <code>character_alias.json</code>。\n"
    "      </p>\n      <textarea class=\"json-textarea\" id=\"json-textarea\" readonly></textarea>\n      <div style=\"display:flex; justify-content:flex-end; gap:10px;\">\n        <button class=\"btn btn-secondary\" onclick=\"copyJsonText()\">📋 复制到剪贴板</button>\n        <button class=\"btn btn-success\" onclick=\"exportJsonFile()\">📥 下载为 JSON 文件</button>\n      </div>\n"
    "    </div>\n  </div>\n\n  <!-- JSON 导入模态框 -->\n  <div class=\"modal-backdrop\" id=\"import-modal\">\n    <div class=\"modal-card\" style=\"max-width:550px;\">\n"
    "      <div class=\"modal-header\">\n        <div class=\"modal-title\">导入已有别名 JSON 映射文件</div>\n        <button class=\"btn-close\" onclick=\"closeImportModal()\">×</button>\n      </div>\n      <p style=\"font-size:13px; color:var(--text-muted);\">\n        选择或粘贴已有映射 JSON 文件，将自动匹配填入对应的缩写输入框，不会清空已有的其它内容。\n"
    "      </p>\n      <input type=\"file\" id=\"file-input\" accept=\".json\" style=\"margin:10px 0; color:#fff;\" onchange=\"handleFileImport(event)\">\n      <textarea class=\"json-textarea\" id=\"import-textarea\" placeholder=\"或者直接在此处粘贴 JSON 内容: { &quot;agly&quot;: &quot;阿格莱雅&quot; }...\" style=\"height:160px;\"></textarea>\n      <div style=\"display:flex; justify-content:flex-end; gap:10px;\">\n        <button class=\"btn btn-secondary\" onclick=\"closeImportModal()\">取消</button>\n        <button class=\"btn btn-primary\" onclick=\"confirmImportJson()\">确认合并导入</button>\n"
    "      </div>\n    </div>\n  </div>\n\n  <!-- 图片 Lightbox 放大模态框 -->\n  <div class=\"lightbox-modal\" id=\"lightbox-modal\" onclick=\"closeLightbox()\">\n"
    "    <img src=\"\" class=\"lightbox-img\" id=\"lightbox-img\" alt=\"放大预览\">\n    <div class=\"lightbox-desc\" id=\"lightbox-desc\"></div>\n  </div>\n\n  <!-- Toast 消息浮层 -->\n  <div class=\"toast\" id=\"toast\">\n"
    "    <span id=\"toast-icon\">✅</span>\n    <span id=\"toast-msg\">已成功保存</span>\n  </div>\n\n  <script>\n    // 原始静态数据\n"
    "    const RAW_ENTRIES = __ENTRIES_JSON__;\n    const CHAR_SUGGESTIONS = __CHAR_SUGGESTIONS_JSON__;\n    const ITEM_SUGGESTIONS = __ITEM_SUGGESTIONS_JSON__;\n\n    const STORAGE_KEY = \"SR_CURRENCY_WAR_ALIASES_V1\";\n    let entries = JSON.parse(JSON.stringify(RAW_ENTRIES));\n"
    "    let currentCategory = \"all\";\n    let currentStatus = \"all\";\n    let searchQuery = \"\";\n    let autoSaveTimer = null;\n\n    // 页面初始化\n"
    "    window.addEventListener(\"DOMContentLoaded\", () => {\n      initDataLists();\n      loadFromStorage();\n      renderGrid();\n      updateStats();\n\n"
    "      // 若处于 HTTP 协议下，尝试从本地后端同步最新数据\n      if (window.location.protocol.startsWith(\"http\")) {\n        fetchLatestFromBackend();\n      }\n    });\n\n"
    "    // 初始化自动补全候选池\n    function initDataLists() {\n      const charDl = document.getElementById(\"characters-suggestions\");\n      CHAR_SUGGESTIONS.forEach(name => {\n        const opt = document.createElement(\"option\");\n        opt.value = name;\n"
    "        charDl.appendChild(opt);\n      });\n\n      const itemDl = document.getElementById(\"items-suggestions\");\n      ITEM_SUGGESTIONS.forEach(name => {\n        const opt = document.createElement(\"option\");\n"
    "        opt.value = name;\n        itemDl.appendChild(opt);\n      });\n    }\n\n    // 从 localStorage 加载用户之前输入的内容\n"
    "    function loadFromStorage() {\n      try {\n        const saved = localStorage.getItem(STORAGE_KEY);\n        if (saved) {\n          const map = JSON.parse(saved);\n          entries.forEach(e => {\n"
    "            if (map[e.key] !== undefined && map[e.key] !== \"\") {\n              e.cn_name = map[e.key].trim();\n            }\n          });\n        }\n      } catch (err) {\n"
    "        console.error(\"加载 localStorage 失败:\", err);\n      }\n    }\n\n    // 触发自动存盘\n    function triggerAutoSave() {\n"
    "      const badge = document.getElementById(\"autosave-status\");\n      badge.innerHTML = `<span style=\"display:inline-block; width:7px; height:7px; border-radius:50%; background:#f59e0b;\"></span> 正在保存...`;\n\n      clearTimeout(autoSaveTimer);\n      autoSaveTimer = setTimeout(() => {\n        const payload = generateExportMap();\n"
    "        localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));\n        badge.innerHTML = `<div class=\"dot-pulse\"></div><span>本地自动保存正常</span>`;\n        updateStats();\n      }, 300);\n    }\n\n"
    "    // 渲染卡片网格\n    function renderGrid() {\n      const grid = document.getElementById(\"cards-grid\");\n      grid.innerHTML = \"\";\n\n      const filtered = entries.filter(e => {\n"
    "        // 类别筛选\n        if (currentCategory !== \"all\" && e.category !== currentCategory) return false;\n        // 状态筛选\n        const isFilled = Boolean(e.cn_name && e.cn_name.trim());\n        if (currentStatus === \"filled\" && !isFilled) return false;\n        if (currentStatus === \"empty\" && isFilled) return false;\n"
    "        // 搜索筛选\n        if (searchQuery) {\n          const q = searchQuery.toLowerCase();\n          const matchKey = e.key.toLowerCase().includes(q);\n          const matchCn = e.cn_name && e.cn_name.toLowerCase().includes(q);\n          if (!matchKey && !matchCn) return false;\n"
    "        }\n        return true;\n      });\n\n      if (filtered.length === 0) {\n        grid.innerHTML = `<div style=\"grid-column: 1/-1; text-align:center; padding:60px; color:var(--text-dim);\">\n"
    "          <div style=\"font-size:36px; margin-bottom:10px;\">🔍</div>\n          <div>没有找到匹配的条目，请调整筛选条件或搜索关键字</div>\n        </div>`;\n        return;\n      }\n\n"
    "      filtered.forEach((e) => {\n        const isFilled = Boolean(e.cn_name && e.cn_name.trim());\n        const card = document.createElement(\"div\");\n        card.className = `card ${isFilled ? 'is-filled' : 'is-empty'}`;\n        card.id = `card-${e.key}`;\n\n"
    "        // 图像区构建\n        let imagesHtml = '';\n        if (e.category === 'characters') {\n          imagesHtml = `\n            ${e.thumb_high ? `\n              <div class=\"img-box\" onclick=\"openLightbox('${e.thumb_high}', '${e.key} - 高清立绘切片 (${e.high_file})')\">\n"
    "                <img src=\"${e.thumb_high}\" class=\"thumb-img\" alt=\"${e.key} 立绘\" title=\"点击放大查看\">\n                <span class=\"thumb-caption\">立绘切片</span>\n              </div>\n            ` : ''}\n            ${e.thumb_low ? `\n              <div class=\"img-box\" onclick=\"openLightbox('${e.thumb_low}', '${e.key} - 实机低清卡面 (${e.low_file})')\">\n"
    "                <img src=\"${e.thumb_low}\" class=\"thumb-img\" alt=\"${e.key} 实机\" title=\"点击放大查看\">\n                <span class=\"thumb-caption\">实机卡面</span>\n              </div>\n            ` : ''}\n          `;\n        } else {\n"
    "          imagesHtml = `\n            <div class=\"img-box\" onclick=\"openLightbox('${e.thumb_high}', '${e.key} - 装备图标 (${e.high_file})')\">\n              <img src=\"${e.thumb_high}\" class=\"thumb-img\" alt=\"${e.key}\" title=\"点击放大查看\">\n              <span class=\"thumb-caption\">装备道具</span>\n            </div>\n          `;\n"
    "        }\n\n        const listId = e.category === 'characters' ? 'characters-suggestions' : 'items-suggestions';\n\n        card.innerHTML = `\n          <div class=\"card-header\">\n"
    "            <div class=\"card-title-box\">\n              <span class=\"badge-index\">#${String(e.id).padStart(3, '0')}</span>\n              <span class=\"key-badge\">${e.key}</span>\n              <button class=\"btn-copy\" onclick=\"copyText('${e.key}')\" title=\"复制缩写\">📋</button>\n            </div>\n            <span class=\"badge-cat ${e.category}\">${e.category_cn}</span>\n"
    "          </div>\n\n          <div class=\"image-preview-area\">\n            ${imagesHtml}\n          </div>\n\n"
    "          <div class=\"input-row\">\n            <input type=\"text\"\n                   class=\"name-input ${isFilled ? 'filled' : ''}\"\n                   id=\"input-${e.key}\"\n                   data-key=\"${e.key}\"\n                   list=\"${listId}\"\n"
    "                   value=\"${escapeHtml(e.cn_name)}\"\n                   placeholder=\"填写中文名称...\"\n                   oninput=\"handleNameInput('${e.key}', this.value)\"\n                   onkeydown=\"handleInputKeydown(event, '${e.key}')\">\n            <span class=\"status-icon\" id=\"status-${e.key}\">${isFilled ? '✅' : '⏳'}</span>\n            <button class=\"btn-clear\" onclick=\"clearName('${e.key}')\" title=\"清空此项\">✕</button>\n"
    "          </div>\n        `;\n\n        grid.appendChild(card);\n      });\n    }\n"
    "\n    // 输入响应\n    function handleNameInput(key, value) {\n      const entry = entries.find(e => e.key === key);\n      if (entry) {\n        entry.cn_name = value.trim();\n"
    "        const card = document.getElementById(`card-${key}`);\n        const status = document.getElementById(`status-${key}`);\n        const input = document.getElementById(`input-${key}`);\n        const isFilled = Boolean(entry.cn_name);\n\n        if (card) {\n"
    "          card.className = `card ${isFilled ? 'is-filled' : 'is-empty'}`;\n        }\n        if (status) {\n          status.innerText = isFilled ? '✅' : '⏳';\n        }\n        if (input) {\n"
    "          if (isFilled) input.classList.add(\"filled\");\n          else input.classList.remove(\"filled\");\n        }\n\n        triggerAutoSave();\n      }\n"
    "    }\n\n    // 清除单项\n    function clearName(key) {\n      const input = document.getElementById(`input-${key}`);\n      if (input) {\n"
    "        input.value = \"\";\n        handleNameInput(key, \"\");\n        input.focus();\n      }\n    }\n\n"
    "    // 回车聚焦下一张卡片输入框\n    function handleInputKeydown(event, currentKey) {\n      if (event.key === \"Enter\") {\n        event.preventDefault();\n        const inputs = Array.from(document.querySelectorAll(\".name-input\"));\n        const currentIndex = inputs.findIndex(inp => inp.dataset.key === currentKey);\n"
    "        if (currentIndex >= 0 && currentIndex < inputs.length - 1) {\n          inputs[currentIndex + 1].focus();\n          inputs[currentIndex + 1].select();\n        }\n      }\n    }\n"
    "\n    // 统计更新\n    function updateStats() {\n      const total = entries.length;\n      const done = entries.filter(e => e.cn_name && e.cn_name.trim()).length;\n      const pending = total - done;\n"
    "      const pct = total > 0 ? ((done / total) * 100).toFixed(1) : 0;\n\n      document.getElementById(\"stat-total\").innerText = total;\n      document.getElementById(\"stat-done\").innerText = done;\n      document.getElementById(\"stat-pending\").innerText = pending;\n      document.getElementById(\"stat-pct\").innerText = `${pct}%`;\n"
    "      document.getElementById(\"progress-fill\").style.width = `${pct}%`;\n    }\n\n    // 类别切换\n    function setCategoryFilter(cat, btn) {\n      currentCategory = cat;\n"
    "      document.querySelectorAll(\".filter-tabs button[data-cat]\").forEach(b => b.classList.remove(\"active\"));\n      btn.classList.add(\"active\");\n      renderGrid();\n    }\n\n    // 状态切换\n"
    "    function setStatusFilter(status, btn) {\n      currentStatus = status;\n      document.querySelectorAll(\".filter-tabs button[data-status]\").forEach(b => b.classList.remove(\"active\"));\n      btn.classList.add(\"active\");\n      renderGrid();\n    }\n"
    "\n    // 搜索\n    function handleSearch() {\n      searchQuery = document.getElementById(\"search-input\").value.trim();\n      renderGrid();\n    }\n"
    "\n    // 生成纯净的映射字典 JSON: { \"agly\": \"阿格莱雅\", ... }\n    function generateExportMap() {\n      const map = {};\n      entries.forEach(e => {\n        if (e.cn_name && e.cn_name.trim()) {\n"
    "          map[e.key] = e.cn_name.trim();\n        }\n      });\n      return map;\n    }\n\n"
    "    // 导出并下载 JSON 文件\n    function exportJsonFile() {\n      const payload = generateExportMap();\n      const jsonStr = JSON.stringify(payload, null, 2);\n      const blob = new Blob([jsonStr], { type: \"application/json;charset=utf-8\" });\n      const url = URL.createObjectURL(blob);\n"
    "      const a = document.createElement(\"a\");\n      a.href = url;\n      a.download = \"character_alias.json\";\n      document.body.appendChild(a);\n      a.click();\n      document.body.removeChild(a);\n"
    "      URL.revokeObjectURL(url);\n      showToast(\"📥 别名映射文件 character_alias.json 已成功下载！\");\n    }\n\n    // 保存到本地项目 (优先尝试本地 HTTP API)\n    async function saveToProject() {\n"
    "      const payload = generateExportMap();\n      triggerAutoSave();\n\n      if (window.location.protocol.startsWith(\"http\")) {\n        try {\n          const res = await fetch(\"/api/save_aliases\", {\n"
    "            method: \"POST\",\n            headers: { \"Content-Type\": \"application/json\" },\n            body: JSON.stringify({ aliases: payload })\n          });\n          const data = await res.json();\n          if (data.status === \"ok\") {\n"
    "            showToast(`💾 成功同步 ${Object.keys(payload).length} 条别名映射至项目！`);\n            return;\n          } else {\n            showToast(`⚠️ 保存反馈: ${data.message || '未知错误'}`, \"warning\");\n          }\n        } catch (err) {\n"
    "          console.warn(\"向后端 API 保存失败，降级为本地导出:\", err);\n        }\n      }\n\n      // 若为 file:// 协议，则提示下载文件覆盖项目\n      exportJsonFile();\n"
    "      showToast(\"💾 已自动保存至浏览器存储，并为您导出 JSON 文件！\");\n    }\n\n    // 从本地后端读取最新映射\n    async function fetchLatestFromBackend() {\n      try {\n"
    "        const res = await fetch(\"/api/get_aliases\");\n        if (res.ok) {\n          const data = await res.json();\n          if (data && typeof data === \"object\") {\n            let updated = 0;\n            entries.forEach(e => {\n"
    "              if (data[e.key] && !e.cn_name) {\n                e.cn_name = data[e.key].trim();\n                updated++;\n              }\n            });\n            if (updated > 0) {\n"
    "              renderGrid();\n              updateStats();\n              showToast(`🔄 已从项目自动拉取 ${updated} 条已有别名！`);\n            }\n          }\n        }\n"
    "      } catch (err) {\n        console.log(\"未连接到专属本地后端服务，运行于脱机独立模式。\");\n      }\n    }\n\n    // 打开查看 JSON\n"
    "    function openJsonModal() {\n      const payload = generateExportMap();\n      document.getElementById(\"json-textarea\").value = JSON.stringify(payload, null, 2);\n      document.getElementById(\"json-modal\").style.display = \"flex\";\n    }\n    function closeJsonModal() {\n"
    "      document.getElementById(\"json-modal\").style.display = \"none\";\n    }\n\n    // 复制 JSON 文本\n    function copyJsonText() {\n      const text = document.getElementById(\"json-textarea\").value;\n"
    "      navigator.clipboard.writeText(text).then(() => {\n        showToast(\"📋 已成功复制 JSON 内容到剪贴板！\");\n      });\n    }\n\n    // 导入 JSON\n"
    "    function openImportModal() {\n      document.getElementById(\"import-modal\").style.display = \"flex\";\n      document.getElementById(\"import-textarea\").value = \"\";\n    }\n    function closeImportModal() {\n      document.getElementById(\"import-modal\").style.display = \"none\";\n"
    "    }\n    function handleFileImport(event) {\n      const file = event.target.files[0];\n      if (!file) return;\n      const reader = new FileReader();\n      reader.onload = (e) => {\n"
    "        document.getElementById(\"import-textarea\").value = e.target.result;\n      };\n      reader.readAsText(file, \"UTF-8\");\n    }\n    function confirmImportJson() {\n      const text = document.getElementById(\"import-textarea\").value.trim();\n"
    "      if (!text) {\n        alert(\"请输入或选择有效的 JSON 内容\");\n        return;\n      }\n      try {\n        const map = JSON.parse(text);\n"
    "        let count = 0;\n        entries.forEach(e => {\n          if (map[e.key] !== undefined && map[e.key] !== \"\") {\n            e.cn_name = String(map[e.key]).trim();\n            count++;\n          }\n"
    "        });\n        closeImportModal();\n        renderGrid();\n        updateStats();\n        triggerAutoSave();\n        showToast(`✅ 成功合并导入 ${count} 个缩写中文名！`);\n"
    "      } catch (err) {\n        alert(\"解析 JSON 失败，请检查格式是否正确: \" + err.message);\n      }\n    }\n\n    // Lightbox 大图预览\n"
    "    function openLightbox(src, desc) {\n      document.getElementById(\"lightbox-img\").src = src;\n      document.getElementById(\"lightbox-desc\").innerText = desc;\n      document.getElementById(\"lightbox-modal\").style.display = \"flex\";\n    }\n    function closeLightbox() {\n"
    "      document.getElementById(\"lightbox-modal\").style.display = \"none\";\n    }\n\n    // 复制文字\n    function copyText(val) {\n      navigator.clipboard.writeText(val).then(() => {\n"
    "        showToast(`已复制: ${val}`);\n      });\n    }\n\n    // Toast 浮动提示\n    let toastTimer = null;\n"
    "    function showToast(msg, type = \"success\") {\n      const toast = document.getElementById(\"toast\");\n      document.getElementById(\"toast-msg\").innerText = msg;\n      document.getElementById(\"toast-icon\").innerText = type === \"success\" ? \"✅\" : \"⚠️\";\n      toast.classList.add(\"show\");\n      clearTimeout(toastTimer);\n"
    "      toastTimer = setTimeout(() => {\n        toast.classList.remove(\"show\");\n      }, 2600);\n    }\n\n    function escapeHtml(str) {\n"
    "      if (!str) return \"\";\n      return str.replace(/&/g, \"&amp;\").replace(/</g, \"&lt;\").replace(/>/g, \"&gt;\").replace(/\"/g, \"&quot;\");\n    }\n  </script>\n</body>\n</html>\n"
)
def main():
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    print("[开始] 收集图库缩写素材...")
    char_stems = {f.stem: f for f in CHARS_DIR.glob("*.png")}
    low_stems = {f.stem: f for f in LOW_DIR.glob("*.png")}
    item_stems = {f.stem: f for f in ITEMS_DIR.glob("*.png")}
    all_char_keys = sorted(list(set(char_stems.keys()) | set(low_stems.keys())))
    all_item_keys = sorted(list(item_stems.keys()))
    print(f"检出角色缩写: {len(all_char_keys)} 个")
    print(f"检出装备缩写: {len(all_item_keys)} 个")
    char_suggestions = []
    chars_json_file = DATA_DIR / "characters.json"
    if chars_json_file.exists():
        try:
            char_suggestions = sorted(list(set(c["name"] for c in load_json(chars_json_file) if "name" in c)))
        except Exception as e:
            print(f"[警告] 读取 characters.json 失败: {e}")
    item_suggestions = []
    eq_json_file = DATA_DIR / "equipment.json"
    if eq_json_file.exists():
        try:
            item_suggestions = sorted(list(set(e["name"] for e in load_json(eq_json_file) if "name" in e)))
        except Exception as e:
            print(f"[警告] 读取 equipment.json 失败: {e}")
    existing_alias = {}
    alias_json_file = GALLERY_DIR / "character_alias.json"
    if alias_json_file.exists():
        try:
            existing_alias = load_json(alias_json_file)
        except Exception:
            pass
    entries, seq_id = [], 1
    print("正在编码角色缩略图...")
    for k in all_char_keys:
        hp, lp = char_stems.get(k), low_stems.get(k)
        entries.append({"id": seq_id, "key": k, "category": "characters", "category_cn": "角色", "has_high": hp is not None, "has_low": lp is not None, "thumb_high": img_to_b64(hp), "thumb_low": img_to_b64(lp), "high_file": hp.name if hp else "", "low_file": lp.name if lp else "", "cn_name": existing_alias.get(k, "")})
        seq_id += 1
    print("正在编码装备缩略图...")
    for k in all_item_keys:
        ip = item_stems.get(k)
        entries.append({"id": seq_id, "key": k, "category": "items", "category_cn": "装备物品", "has_high": True, "has_low": False, "thumb_high": img_to_b64(ip), "thumb_low": "", "high_file": ip.name if ip else "", "low_file": "", "cn_name": existing_alias.get(k, "")})
        seq_id += 1
    print(f"条目总装配就绪: {len(entries)} 个。正在渲染 HTML 模板...")
    entries_json = json.dumps(entries, ensure_ascii=False)
    char_sugg_json = json.dumps(char_suggestions, ensure_ascii=False)
    item_sugg_json = json.dumps(item_suggestions, ensure_ascii=False)
    html_content = HTML_TEMPLATE.replace("__ENTRIES_JSON__", entries_json).replace("__CHAR_SUGGESTIONS_JSON__", char_sugg_json).replace("__ITEM_SUGGESTIONS_JSON__", item_sugg_json)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = DOCS_DIR / "abbreviation_name_tuner.html"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"[完成] HTML 编译成功！文件大小: {out_file.stat().st_size / (1024*1024):.2f} MB")
    print(f"   路径: {out_file}")
if __name__ == "__main__":
    main()
