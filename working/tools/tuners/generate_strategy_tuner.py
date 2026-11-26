# -*- coding: utf-8 -*-
"""
generate_strategy_tuner.py - 投资策略权重可视化配置看板生成器

读取 data/sr_wiki_investment_strategies.json，生成包含：
1. 属性卡牌交互框 (棱彩/黄金/白银专属流光背景)
2. 可编辑权重赋值表格与 T 度分级
3. T 度看板视图 (Tier Board)
4. 自动保存 (localStorage) 与手动导出通用 JSON 文件的单文件交互式 HTML 网页。
"""

import os
import sys
import json
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT_DIR / "data" / "sr_wiki_investment_strategies.json"
OUTPUT_HTML = ROOT_DIR / "docs" / "investment_strategy_tuner.html"
WEB_TEMPLATE_HTML = ROOT_DIR / "web" / "templates" / "investment_strategy_tuner.html"
_artifact_env = os.environ.get("ANTIGRAVITY_ARTIFACT_DIR")
ARTIFACT_DIR = Path(_artifact_env) if _artifact_env and Path(_artifact_env).exists() else None
ARTIFACT_HTML = (ARTIFACT_DIR / "investment_strategy_tuner.html") if ARTIFACT_DIR else None

def load_and_clean_strategies():
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    cleaned = []
    for item in raw_data:
        cid = item.get("content_id", 0)
        title = item.get("title", "").strip()
        info = item.get("basic_info", {})
        raw_rarity = info.get("稀有度", "").strip()
        
        # 归一化稀有度
        if raw_rarity in ["金色", "黄金"]:
            rarity = "黄金"
        elif raw_rarity in ["银色", "白银"]:
            rarity = "白银"
        elif raw_rarity == "棱彩":
            rarity = "棱彩"
        else:
            rarity = "白银"

        icon = info.get("图标", "")
        desc = info.get("介绍", "").strip()
        source = info.get("来源", "").strip() or "全位面"

        # 初始默认 T 度与权重规划 (默认基线：棱彩T1/80, 黄金T2/60, 白银T3/40，未分级可自由设)
        cleaned.append({
            "id": cid,
            "title": title,
            "rarity": rarity,
            "raw_rarity": raw_rarity,
            "icon": icon,
            "desc": desc,
            "source": source,
            "tier": "未评级",     # T0, T1, T2, T3, T4, 未评级
            "weight": 50,       # 0 ~ 100
            "notes": ""
        })

    return cleaned

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>星穹铁道《货币战争》投资策略权重与 T 度分级工作台</title>
  <style>
    :root {
      --bg: #0b0d13;
      --panel: #131722;
      --card-base: #181d2a;
      --border: #262c3d;
      --text: #e2e8f0;
      --text-muted: #8e9bb0;
      --primary: #38bdf8;
      --accent: #a855f7;
      --success: #22c55e;
      --warning: #f59e0b;
      --danger: #ef4444;

      /* 稀有度色彩系统 */
      --prismatic-glow: rgba(168, 85, 247, 0.4);
      --prismatic-border: rgba(192, 132, 252, 0.55);
      --gold-glow: rgba(245, 158, 11, 0.35);
      --gold-border: rgba(251, 191, 36, 0.55);
      --silver-glow: rgba(148, 163, 184, 0.25);
      --silver-border: rgba(203, 213, 225, 0.45);
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Microsoft YaHei", sans-serif;
      background-color: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 24px;
      min-height: 100vh;
    }

    .container { max-width: 1680px; margin: 0 auto; }

    /* 顶部导航与操作栏 */
    header {
      background: linear-gradient(135deg, #181d2a 0%, #0f131c 100%);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px 24px;
      margin-bottom: 20px;
      box-shadow: 0 8px 30px rgba(0, 0, 0, 0.45);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }

    .header-title-box h1 {
      font-size: 22px;
      font-weight: 700;
      color: #fff;
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .header-title-box p {
      font-size: 13px;
      color: var(--text-muted);
      margin-top: 4px;
    }

    .header-actions {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }

    .btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 8px 14px;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      border: 1px solid transparent;
      transition: all 0.2s;
    }
    .btn-primary { background: #0284c7; color: #fff; border-color: #38bdf8; }
    .btn-primary:hover { background: #0369a1; box-shadow: 0 0 12px rgba(56, 189, 248, 0.4); }
    .btn-success { background: #15803d; color: #fff; border-color: #4ade80; }
    .btn-success:hover { background: #166534; box-shadow: 0 0 12px rgba(74, 222, 128, 0.4); }
    .btn-secondary { background: #1e293b; color: var(--text); border-color: #334155; }
    .btn-secondary:hover { background: #334155; }
    .btn-warning { background: #b45309; color: #fff; border-color: #f59e0b; }
    .btn-warning:hover { background: #92400e; }

    .autosave-pill {
      font-size: 12px;
      padding: 4px 10px;
      border-radius: 20px;
      background: rgba(34, 197, 94, 0.15);
      color: #4ade80;
      border: 1px solid rgba(34, 197, 94, 0.35);
      display: flex;
      align-items: center;
      gap: 6px;
    }

    /* 统计指示条 */
    .stats-bar {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }
    .stat-card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      text-align: center;
      cursor: pointer;
      transition: transform 0.15s, border-color 0.15s;
    }
    .stat-card:hover { transform: translateY(-2px); border-color: var(--primary); }
    .stat-num { font-size: 22px; font-weight: 700; margin-top: 2px; }
    .stat-lbl { font-size: 11.5px; color: var(--text-muted); }

    /* 控制与筛选工具栏 */
    .toolbar {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 18px;
      margin-bottom: 20px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
    }

    .filter-group {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
    }

    .search-box {
      position: relative;
      min-width: 260px;
    }
    .search-box input {
      width: 100%;
      background: #0d1017;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 12px 8px 32px;
      color: #fff;
      font-size: 13px;
      outline: none;
      transition: border-color 0.2s;
    }
    .search-box input:focus { border-color: var(--primary); }
    .search-icon {
      position: absolute;
      left: 10px;
      top: 50%;
      transform: translateY(-50%);
      color: var(--text-muted);
      font-size: 14px;
      pointer-events: none;
    }

    .filter-btn-group {
      display: flex;
      background: #0d1017;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 3px;
      gap: 2px;
    }
    .filter-btn {
      background: transparent;
      border: none;
      color: var(--text-muted);
      padding: 5px 12px;
      border-radius: 6px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s;
    }
    .filter-btn:hover { color: #fff; }
    .filter-btn.active {
      background: #252e42;
      color: #fff;
      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.3);
    }
    .filter-btn.active.prismatic { background: linear-gradient(135deg, #7e22ce, #0284c7); color: #fff; }
    .filter-btn.active.gold { background: linear-gradient(135deg, #d97706, #b45309); color: #fff; }
    .filter-btn.active.silver { background: linear-gradient(135deg, #475569, #334155); color: #fff; }

    .view-switch {
      display: flex;
      background: #0d1017;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 3px;
    }
    .view-btn {
      background: transparent;
      border: none;
      color: var(--text-muted);
      padding: 6px 14px;
      border-radius: 6px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 6px;
      transition: all 0.15s;
    }
    .view-btn.active {
      background: #38bdf8;
      color: #0b0d13;
      font-weight: 700;
    }

    /* ================================================================= */
    /* 视图 1：卡牌网格视图 (Card Grid View)                            */
    /* ================================================================= */
    .card-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
      gap: 16px;
    }

    .strategy-card {
      border-radius: 12px;
      padding: 16px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      position: relative;
      transition: transform 0.2s, box-shadow 0.2s, border-color 0.2s;
    }
    .strategy-card:hover {
      transform: translateY(-3px);
    }

    /* 棱彩品质背景与光效 */
    .card-prismatic {
      background: linear-gradient(135deg, rgba(88, 28, 135, 0.45) 0%, rgba(126, 34, 206, 0.35) 50%, rgba(6, 182, 212, 0.3) 100%);
      border: 1px solid var(--prismatic-border);
      box-shadow: 0 4px 18px -2px rgba(168, 85, 247, 0.15);
    }
    .card-prismatic:hover {
      border-color: rgba(216, 180, 254, 0.85);
      box-shadow: 0 8px 30px -2px rgba(168, 85, 247, 0.35);
    }

    /* 黄金品质背景与光效 */
    .card-gold {
      background: linear-gradient(135deg, rgba(120, 53, 15, 0.45) 0%, rgba(180, 83, 9, 0.35) 50%, rgba(245, 158, 11, 0.22) 100%);
      border: 1px solid var(--gold-border);
      box-shadow: 0 4px 18px -2px rgba(245, 158, 11, 0.15);
    }
    .card-gold:hover {
      border-color: rgba(252, 211, 77, 0.85);
      box-shadow: 0 8px 30px -2px rgba(245, 158, 11, 0.35);
    }

    /* 白银品质背景与光效 */
    .card-silver {
      background: linear-gradient(135deg, rgba(30, 41, 59, 0.55) 0%, rgba(51, 65, 100, 0.45) 50%, rgba(100, 116, 139, 0.25) 100%);
      border: 1px solid var(--silver-border);
      box-shadow: 0 4px 18px -2px rgba(148, 163, 184, 0.12);
    }
    .card-silver:hover {
      border-color: rgba(226, 232, 240, 0.85);
      box-shadow: 0 8px 30px -2px rgba(148, 163, 184, 0.3);
    }

    .card-header {
      display: flex;
      align-items: flex-start;
      gap: 12px;
      margin-bottom: 10px;
    }
    .card-icon-box {
      width: 52px;
      height: 52px;
      min-width: 52px;
      border-radius: 8px;
      background: #0f1118;
      border: 1px solid rgba(255, 255, 255, 0.15);
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
      box-shadow: 0 2px 8px rgba(0, 0, 0, 0.5);
    }
    .card-icon {
      width: 100%;
      height: 100%;
      object-fit: cover;
    }
    .card-icon-fallback {
      font-size: 20px;
      display: none;
    }

    .card-title-meta {
      flex: 1;
      min-width: 0;
    }
    .card-title-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .card-title {
      font-size: 16px;
      font-weight: 700;
      color: #fff;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .card-meta-row {
      display: flex;
      align-items: center;
      gap: 6px;
      margin-top: 4px;
      flex-wrap: wrap;
    }

    .badge-rarity {
      font-size: 11px;
      font-weight: 700;
      padding: 1px 7px;
      border-radius: 4px;
    }
    .badge-prismatic { background: rgba(168, 85, 247, 0.25); color: #c084fc; border: 1px solid #c084fc; }
    .badge-gold { background: rgba(245, 158, 11, 0.25); color: #fde047; border: 1px solid #facc15; }
    .badge-silver { background: rgba(148, 163, 184, 0.25); color: #cbd5e1; border: 1px solid #94a3b8; }
    .badge-plane {
      background: rgba(0, 0, 0, 0.35);
      color: var(--text-muted);
      border: 1px solid rgba(255, 255, 255, 0.1);
      font-size: 11px;
      padding: 1px 6px;
      border-radius: 4px;
    }

    .card-body {
      font-size: 13px;
      color: #cbd5e1;
      line-height: 1.55;
      margin-bottom: 14px;
      background: rgba(10, 14, 22, 0.4);
      padding: 10px 12px;
      border-radius: 8px;
      border: 1px solid rgba(255, 255, 255, 0.05);
      flex: 1;
      word-break: break-word;
    }

    /* 卡片底部操作与 T 度按钮 */
    .card-footer {
      background: rgba(10, 14, 22, 0.65);
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 8px;
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .tier-button-group {
      display: flex;
      gap: 4px;
      align-items: center;
    }
    .tier-btn {
      flex: 1;
      padding: 5px 0;
      text-align: center;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 700;
      cursor: pointer;
      border: 1px solid #334155;
      background: #1e293b;
      color: #94a3b8;
      transition: all 0.15s;
    }
    .tier-btn:hover { border-color: #64748b; color: #fff; }
    
    .tier-btn.active.t0 { background: #ef4444; color: #fff; border-color: #f87171; box-shadow: 0 0 8px rgba(239, 68, 68, 0.5); }
    .tier-btn.active.t1 { background: #f97316; color: #fff; border-color: #fb923c; box-shadow: 0 0 8px rgba(249, 115, 22, 0.5); }
    .tier-btn.active.t2 { background: #a855f7; color: #fff; border-color: #c084fc; box-shadow: 0 0 8px rgba(168, 85, 247, 0.5); }
    .tier-btn.active.t3 { background: #0ea5e9; color: #fff; border-color: #38bdf8; box-shadow: 0 0 8px rgba(14, 165, 233, 0.5); }
    .tier-btn.active.t4 { background: #64748b; color: #fff; border-color: #94a3b8; }
    .tier-btn.active.tun { background: #334155; color: #cbd5e1; border-color: #64748b; }

    .weight-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    .weight-label {
      font-size: 12px;
      color: var(--text-muted);
      font-weight: 600;
    }
    .weight-control {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .weight-input {
      width: 64px;
      background: #090c12;
      border: 1px solid #334155;
      border-radius: 6px;
      padding: 4px 6px;
      text-align: center;
      color: #38bdf8;
      font-size: 13px;
      font-weight: 700;
      outline: none;
    }
    .weight-input:focus { border-color: #38bdf8; }
    .weight-stepper {
      background: #1e293b;
      border: 1px solid #334155;
      color: #cbd5e1;
      border-radius: 4px;
      width: 24px;
      height: 24px;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      font-weight: bold;
    }
    .weight-stepper:hover { background: #334155; color: #fff; }

    /* ================================================================= */
    /* 视图 2：可编辑权重赋值表格 (Table View)                          */
    /* ================================================================= */
    .table-container {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow-x: auto;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      text-align: left;
    }
    th, td {
      padding: 10px 14px;
      border-bottom: 1px solid var(--border);
      vertical-align: middle;
    }
    th {
      background: #0d1017;
      color: var(--text-muted);
      font-weight: 600;
      font-size: 12px;
      text-transform: uppercase;
      position: sticky;
      top: 0;
      z-index: 10;
    }
    tr:hover { background-color: rgba(255, 255, 255, 0.03); }

    .tbl-prismatic { background: rgba(168, 85, 247, 0.05); }
    .tbl-gold { background: rgba(245, 158, 11, 0.05); }
    .tbl-silver { background: rgba(148, 163, 184, 0.03); }

    .tbl-thumb {
      width: 40px;
      height: 40px;
      border-radius: 6px;
      background: #090c12;
      border: 1px solid rgba(255, 255, 255, 0.1);
      object-fit: cover;
    }
    .tbl-title { font-weight: 700; color: #fff; font-size: 14px; }
    .tbl-desc { color: #94a3b8; font-size: 12.5px; max-width: 480px; line-height: 1.45; }

    .tbl-select-tier {
      background: #0d1017;
      border: 1px solid #334155;
      color: #fff;
      padding: 5px 8px;
      border-radius: 6px;
      font-size: 12.5px;
      font-weight: 700;
      outline: none;
    }
    .tbl-notes-input {
      background: #0d1017;
      border: 1px solid #334155;
      color: #cbd5e1;
      padding: 4px 8px;
      border-radius: 6px;
      font-size: 12px;
      width: 100%;
      min-width: 140px;
    }

    /* ================================================================= */
    /* 视图 3：T 度看板视图 (Tier Board View)                           */
    /* ================================================================= */
    .tier-board {
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .tier-row {
      display: flex;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      min-height: 110px;
    }
    .tier-header {
      width: 110px;
      min-width: 110px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      font-weight: 800;
      font-size: 26px;
      padding: 10px;
      text-align: center;
      border-right: 1px solid var(--border);
    }
    .tier-desc-lbl { font-size: 11px; font-weight: 600; opacity: 0.85; margin-top: 2px; }

    .tier-t0-hdr { background: linear-gradient(135deg, #ef4444, #991b1b); color: #fff; }
    .tier-t1-hdr { background: linear-gradient(135deg, #f97316, #c2410c); color: #fff; }
    .tier-t2-hdr { background: linear-gradient(135deg, #a855f7, #6b21a8); color: #fff; }
    .tier-t3-hdr { background: linear-gradient(135deg, #0ea5e9, #0369a1); color: #fff; }
    .tier-t4-hdr { background: linear-gradient(135deg, #64748b, #334155); color: #fff; }
    .tier-tun-hdr { background: linear-gradient(135deg, #1e293b, #0f172a); color: #94a3b8; }

    .tier-cards-container {
      flex: 1;
      padding: 10px 14px;
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      background: #0d1017;
    }
    .tier-chip {
      display: flex;
      align-items: center;
      gap: 6px;
      padding: 5px 10px;
      border-radius: 8px;
      border: 1px solid #334155;
      background: #181d2a;
      cursor: pointer;
      transition: all 0.15s;
    }
    .tier-chip:hover { transform: scale(1.04); border-color: var(--primary); }
    .tier-chip-thumb { width: 24px; height: 24px; border-radius: 4px; object-fit: cover; }
    .tier-chip-title { font-size: 12.5px; font-weight: 600; color: #fff; }
    .tier-chip-weight { font-size: 11px; color: #38bdf8; font-weight: 700; background: rgba(56, 189, 248, 0.15); padding: 1px 4px; border-radius: 4px; }

    /* 浮动提示 Toast */
    #toast {
      position: fixed;
      bottom: 24px;
      right: 24px;
      background: #0f172a;
      border: 1px solid #38bdf8;
      color: #fff;
      padding: 12px 20px;
      border-radius: 10px;
      font-size: 13.5px;
      font-weight: 600;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.6);
      display: none;
      z-index: 1000;
      animation: fadeIn 0.2s ease-out;
    }
    @keyframes fadeIn {
      from { opacity: 0; transform: translateY(10px); }
      to { opacity: 1; transform: translateY(0); }
    }

    /* 模态弹窗 */
    .modal-overlay {
      position: fixed;
      top: 0; left: 0; right: 0; bottom: 0;
      background: rgba(0, 0, 0, 0.75);
      backdrop-filter: blur(4px);
      display: none;
      align-items: center;
      justify-content: center;
      z-index: 999;
      padding: 20px;
    }
    .modal-content {
      background: #131722;
      border: 1px solid var(--border);
      border-radius: 14px;
      width: 100%;
      max-width: 800px;
      max-height: 85vh;
      display: flex;
      flex-direction: column;
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.7);
    }
    .modal-header {
      padding: 16px 20px;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .modal-body {
      padding: 16px 20px;
      overflow-y: auto;
      flex: 1;
    }
    .modal-footer {
      padding: 14px 20px;
      border-top: 1px solid var(--border);
      display: flex;
      justify-content: flex-end;
      gap: 10px;
    }
    textarea.json-preview {
      width: 100%;
      height: 380px;
      background: #090c12;
      border: 1px solid var(--border);
      border-radius: 8px;
      color: #38bdf8;
      font-family: Consolas, Monaco, monospace;
      font-size: 12px;
      padding: 12px;
      outline: none;
      resize: vertical;
    }
  </style>
</head>
<body>
  <div class="container">
    <!-- 头部区域 -->
    <header>
      <div class="header-title-box">
        <h1>🎯 星穹铁道《货币战争》投资策略权重与 T 度分级工作台</h1>
        <p id="header-subtitle">收录全部 <span id="header-total-count">-</span> 项投资策略 · 属性流光框 · 实时 T 度赋予 · 自动与手动保存 JSON</p>
      </div>
      <div class="header-actions">
        <div class="autosave-pill" id="autosave-status">
          <span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:#4ade80;"></span>
          自动保存就绪
        </div>
        <button class="btn btn-primary" onclick="exportJsonFile()">
          💾 导出保存 JSON
        </button>
        <button class="btn btn-secondary" onclick="openJsonModal()">
          👁️ 预览/复制 JSON
        </button>
        <button class="btn btn-secondary" onclick="document.getElementById('import-file-input').click()">
          📥 导入配置 JSON
        </button>
        <input type="file" id="import-file-input" style="display:none;" accept=".json" onchange="importJsonFile(event)">
        <button class="btn btn-secondary" onclick="applyPresetRarityWeights()" title="根据品质快速设置基准权重">
          ⚡ 品质基准预设
        </button>
        <button class="btn btn-warning" onclick="resetAllWeights()">
          ♻️ 重置
        </button>
      </div>
    </header>

    <!-- 统计指示条 -->
    <div class="stats-bar" id="stats-bar">
      <!-- 动态渲染 -->
    </div>

    <!-- 工具与筛选栏 -->
    <div class="toolbar">
      <div class="filter-group">
        <div class="search-box">
          <span class="search-icon">🔍</span>
          <input type="text" id="search-input" placeholder="搜索策略名称、效果关键词 (如 大黑塔/镜流/金币)..." oninput="onFilterChange()">
        </div>

        <!-- 品质筛选 -->
        <div class="filter-btn-group" id="rarity-filters">
          <button class="filter-btn active" onclick="setRarityFilter('ALL')">全部品质</button>
          <button class="filter-btn prismatic" onclick="setRarityFilter('棱彩')">💎 棱彩</button>
          <button class="filter-btn gold" onclick="setRarityFilter('黄金')">👑 黄金</button>
          <button class="filter-btn silver" onclick="setRarityFilter('白银')">🪙 白银</button>
        </div>

        <!-- T 度筛选 -->
        <div class="filter-btn-group" id="tier-filters">
          <button class="filter-btn active" onclick="setTierFilter('ALL')">全部 T 度</button>
          <button class="filter-btn" onclick="setTierFilter('T0')">T0</button>
          <button class="filter-btn" onclick="setTierFilter('T1')">T1</button>
          <button class="filter-btn" onclick="setTierFilter('T2')">T2</button>
          <button class="filter-btn" onclick="setTierFilter('T3')">T3</button>
          <button class="filter-btn" onclick="setTierFilter('T4')">T4</button>
          <button class="filter-btn" onclick="setTierFilter('未评级')">未评级</button>
        </div>
      </div>

      <!-- 视图切换 -->
      <div class="view-switch">
        <button class="view-btn active" id="btn-view-cards" onclick="switchView('cards')">
          🃏 卡牌视图
        </button>
        <button class="view-btn" id="btn-view-table" onclick="switchView('table')">
          📊 表格视图
        </button>
        <button class="view-btn" id="btn-view-tierboard" onclick="switchView('tierboard')">
          🏆 T度看板
        </button>
      </div>
    </div>

    <!-- 视图容器 -->
    <main>
      <!-- 1. 卡牌视图 -->
      <div id="view-cards-container" class="card-grid"></div>

      <!-- 2. 表格视图 -->
      <div id="view-table-container" class="table-container" style="display:none;"></div>

      <!-- 3. T度看板视图 -->
      <div id="view-tierboard-container" class="tier-board" style="display:none;"></div>
    </main>
  </div>

  <!-- Toast 提示条 -->
  <div id="toast"></div>

  <!-- JSON 预览与复制模态弹窗 -->
  <div class="modal-overlay" id="json-modal">
    <div class="modal-content">
      <div class="modal-header">
        <h3 style="color:#fff; font-size:16px;">📋 投资策略通用权重 JSON 预览</h3>
        <button onclick="closeJsonModal()" style="background:transparent; border:none; color:#94a3b8; font-size:20px; cursor:pointer;">&times;</button>
      </div>
      <div class="modal-body">
        <p style="font-size:12.5px; color:var(--text-muted); margin-bottom:10px;">
          此 JSON 结构包含 <code>by_title</code> 快速索引字典与 <code>strategies</code> 完整详情数组，可直接用于状态机决策或策略评估：
        </p>
        <textarea id="json-textarea" class="json-preview" readonly></textarea>
      </div>
      <div class="modal-footer">
        <button class="btn btn-secondary" onclick="closeJsonModal()">关闭</button>
        <button class="btn btn-primary" onclick="copyJsonText()">复制到剪贴板</button>
        <button class="btn btn-success" onclick="exportJsonFile()">下载文件</button>
      </div>
    </div>
  </div>

  <!-- 嵌入原始数据 -->
  <script id="raw-strategy-data" type="application/json">
    __STRATEGY_DATA_JSON__
  </script>

  <script>
    // =================================================================
    // 状态管理与初始化
    // =================================================================
    const STORAGE_KEY = "sr_investment_strategies_weights_v1";
    let strategies = [];
    let currentFilter = {
      search: "",
      rarity: "ALL",
      tier: "ALL",
      plane: "ALL",
      viewMode: "cards"
    };
    let autoSaveTimer = null;

    function normalizeRarity(raw) {
      const r = (raw || "").trim();
      if (r === "金色" || r === "黄金") return "黄金";
      if (r === "银色" || r === "白银") return "白银";
      if (r === "棱彩") return "棱彩";
      return "白银";
    }

    function normalizeRawStrategies(rawList, weightsObj) {
      const byTitle = (weightsObj && weightsObj.by_title) ? weightsObj.by_title : {};
      return rawList.map(item => {
        const title = (item.title || "").trim();
        const info = item.basic_info || {};
        const rawRarity = (item.raw_rarity || info["稀有度"] || item.rarity || "").trim();
        const rarity = item.rarity ? normalizeRarity(item.rarity) : normalizeRarity(rawRarity);
        const wEntry = byTitle[title] || {};
        return {
          id: item.content_id !== undefined ? item.content_id : (item.id || 0),
          title,
          rarity: wEntry.rarity ? normalizeRarity(wEntry.rarity) : rarity,
          raw_rarity: rawRarity,
          icon: wEntry.icon || item.icon || info["图标"] || "",
          desc: wEntry.description || item.desc || (info["介绍"] || "").trim(),
          source: wEntry.source || item.source || (info["来源"] || "").trim() || "全位面",
          tier: wEntry.tier || item.tier || "未评级",
          weight: (wEntry.weight !== undefined) ? wEntry.weight : (item.weight !== undefined ? item.weight : 50),
          notes: wEntry.notes !== undefined ? wEntry.notes : (item.notes || "")
        };
      });
    }

    // 初始化载入（优先从服务端 /api/strategies 拉取，失败时降级使用内嵌 S2 常量）
    async function initData() {
      let initialList = null;
      let loadedFromServer = false;
      try {
        if (window.location.protocol.startsWith("http")) {
          const resp = await fetch("/api/strategies", { cache: "no-store" });
          if (resp.ok) {
            const data = await resp.json();
            if (data && data.success && Array.isArray(data.raw_strategies) && data.raw_strategies.length > 0) {
              initialList = normalizeRawStrategies(data.raw_strategies, data.weights || null);
              loadedFromServer = true;
            }
          }
        }
      } catch (e) {
        console.warn("拉取 /api/strategies 失败，降级使用内嵌数据:", e);
      }

      if (!initialList) {
        const rawText = document.getElementById("raw-strategy-data").textContent;
        initialList = JSON.parse(rawText);
      }

      // 尝试从 localStorage 恢复用户之前的编辑
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        try {
          const savedData = JSON.parse(saved);
          const savedMap = {};
          if (savedData.strategies && Array.isArray(savedData.strategies)) {
            savedData.strategies.forEach(s => { savedMap[s.title] = s; });
          } else if (savedData.by_title) {
            Object.keys(savedData.by_title).forEach(t => { savedMap[t] = savedData.by_title[t]; });
          }

          initialList.forEach(item => {
            if (savedMap[item.title]) {
              const sm = savedMap[item.title];
              item.tier = sm.tier || item.tier;
              item.weight = (sm.weight !== undefined) ? sm.weight : item.weight;
              item.notes = sm.notes !== undefined ? sm.notes : item.notes;
            }
          });
          showToast(loadedFromServer ? "🌐 已同步服务端最新策略并恢复本地缓存！" : "已自动从本地缓存恢复上次的权重配置！");
        } catch (e) {
          console.error("恢复缓存失败:", e);
        }
      } else if (loadedFromServer) {
        showToast(`🌐 已从服务端加载 ${initialList.length} 项最新投资策略`);
      }

      strategies = initialList;
      renderStats();
      renderCurrentView();
    }

    // =================================================================
    // 自动保存与手动导出机制
    // =================================================================
    function triggerAutoSave() {
      const pill = document.getElementById("autosave-status");
      pill.innerHTML = `<span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:#f59e0b;"></span> 正在保存...`;

      clearTimeout(autoSaveTimer);
      autoSaveTimer = setTimeout(() => {
        const payload = generateExportPayload();
        localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
        const now = new Date();
        const timeStr = now.toTimeString().split(" ")[0];
        pill.innerHTML = `<span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:#4ade80;"></span> 已自动保存 (${timeStr})`;
        renderStats();
      }, 300);
    }

    function generateExportPayload() {
      const byTitle = {};
      const tierCounts = { T0: 0, T1: 0, T2: 0, T3: 0, T4: 0, 未评级: 0 };

      strategies.forEach(s => {
        byTitle[s.title] = {
          content_id: s.id,
          tier: s.tier,
          weight: parseInt(s.weight) || 0,
          rarity: s.rarity,
          source: s.source,
          description: s.desc,
          icon: s.icon,
          notes: s.notes || ""
        };
        if (tierCounts[s.tier] !== undefined) {
          tierCounts[s.tier]++;
        } else {
          tierCounts["未评级"]++;
        }
      });

      return {
        schema_version: "1.0",
        export_time: new Date().toISOString(),
        total_count: strategies.length,
        tier_summary: tierCounts,
        by_title: byTitle,
        strategies: strategies.map(s => ({
          content_id: s.id,
          title: s.title,
          rarity: s.rarity,
          tier: s.tier,
          weight: parseInt(s.weight) || 0,
          source: s.source,
          icon: s.icon,
          description: s.desc,
          notes: s.notes || ""
        }))
      };
    }

    function exportJsonFile() {
      const payload = generateExportPayload();

      // 若处于 Web 服务环境，优先尝试直接持久化保存至服务端 data/ 目录
      if (window.location.protocol.startsWith("http")) {
        fetch("/api/save_strategy_weights", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        }).then(res => res.json()).then(data => {
          if (data && data.success) {
            showToast("💾 已直接同步持久化保存至 data/ 目录！");
          }
        }).catch(() => {});
      }

      // 同时触发浏览器本地下载
      const jsonStr = JSON.stringify(payload, null, 2);
      const blob = new Blob([jsonStr], { type: "application/json;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "investment_strategy_weights.json";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      showToast("🎉 已成功导出 investment_strategy_weights.json！");
    }

    function openJsonModal() {
      const payload = generateExportPayload();
      document.getElementById("json-textarea").value = JSON.stringify(payload, null, 2);
      document.getElementById("json-modal").style.display = "flex";
    }

    function closeJsonModal() {
      document.getElementById("json-modal").style.display = "none";
    }

    function copyJsonText() {
      const textarea = document.getElementById("json-textarea");
      textarea.select();
      navigator.clipboard.writeText(textarea.value).then(() => {
        showToast("📋 JSON 文本已复制到剪贴板！");
      });
    }

    function importJsonFile(event) {
      const file = event.target.files[0];
      if (!file) return;

      const reader = new FileReader();
      reader.onload = function(e) {
        try {
          const imported = JSON.parse(e.target.result);
          const map = {};
          if (imported.strategies && Array.isArray(imported.strategies)) {
            imported.strategies.forEach(s => { map[s.title] = s; });
          } else if (imported.by_title) {
            Object.keys(imported.by_title).forEach(t => { map[t] = imported.by_title[t]; });
          }

          let matched = 0;
          strategies.forEach(s => {
            if (map[s.title]) {
              s.tier = map[s.title].tier || s.tier;
              s.weight = (map[s.title].weight !== undefined) ? map[s.title].weight : s.weight;
              s.notes = map[s.title].notes || "";
              matched++;
            }
          });

          triggerAutoSave();
          renderStats();
          renderCurrentView();
          showToast(`成功导入并更新了 ${matched} 项投资策略配置！`);
        } catch (err) {
          alert("导入失败：JSON 格式不合法！" + err);
        }
      };
      reader.readAsText(file);
      event.target.value = "";
    }

    function applyPresetRarityWeights() {
      if (!confirm("是否将全部策略根据品质一键填充基准分级？\n- 棱彩: T1 (80分)\n- 黄金: T2 (60分)\n- 白银: T3 (40分)")) return;
      strategies.forEach(s => {
        if (s.rarity === "棱彩") { s.tier = "T1"; s.weight = 80; }
        else if (s.rarity === "黄金") { s.tier = "T2"; s.weight = 60; }
        else if (s.rarity === "白银") { s.tier = "T3"; s.weight = 40; }
      });
      triggerAutoSave();
      renderStats();
      renderCurrentView();
      showToast("已应用品质基准预设权重！");
    }

    function resetAllWeights() {
      if (!confirm("确定要重置所有投资策略的权重与 T 度为初始未评级状态吗？")) return;
      strategies.forEach(s => {
        s.tier = "未评级";
        s.weight = 50;
        s.notes = "";
      });
      triggerAutoSave();
      renderStats();
      renderCurrentView();
      showToast("所有配置已重置为默认值。");
    }

    // =================================================================
    // 渲染逻辑：统计条
    // =================================================================
    function renderStats() {
      const statsBox = document.getElementById("stats-bar");
      const total = strategies.length;
      const prismaticCount = strategies.filter(s => s.rarity === "棱彩").length;
      const goldCount = strategies.filter(s => s.rarity === "黄金").length;
      const silverCount = strategies.filter(s => s.rarity === "白银").length;
      const t0Count = strategies.filter(s => s.tier === "T0").length;
      const t1Count = strategies.filter(s => s.tier === "T1").length;
      const t2Count = strategies.filter(s => s.tier === "T2").length;
      const t3Count = strategies.filter(s => s.tier === "T3").length;
      const t4Count = strategies.filter(s => s.tier === "T4").length;
      const unranked = strategies.filter(s => s.tier === "未评级").length;
      const ranked = total - unranked;
      const pct = total > 0 ? Math.round((ranked / total) * 100) : 0;

      const headerTotal = document.getElementById("header-total-count");
      if (headerTotal) headerTotal.textContent = String(total);

      const rarityBtns = document.querySelectorAll("#rarity-filters .filter-btn");
      if (rarityBtns.length >= 4) {
        rarityBtns[0].textContent = `全部品质 (${total})`;
        rarityBtns[1].textContent = `💎 棱彩 (${prismaticCount})`;
        rarityBtns[2].textContent = `👑 黄金 (${goldCount})`;
        rarityBtns[3].textContent = `🪙 白银 (${silverCount})`;
      }

      statsBox.innerHTML = `
        <div class="stat-card" onclick="setTierFilter('ALL')">
          <div class="stat-lbl">全部策略</div>
          <div class="stat-num" style="color:var(--primary);">${total}</div>
        </div>
        <div class="stat-card" onclick="setRarityFilter('棱彩')">
          <div class="stat-lbl">💎 棱彩策略</div>
          <div class="stat-num" style="color:#c084fc;">${prismaticCount}</div>
        </div>
        <div class="stat-card" onclick="setRarityFilter('黄金')">
          <div class="stat-lbl">👑 黄金策略</div>
          <div class="stat-num" style="color:#fbbf24;">${goldCount}</div>
        </div>
        <div class="stat-card" onclick="setRarityFilter('白银')">
          <div class="stat-lbl">🪙 白银策略</div>
          <div class="stat-num" style="color:#cbd5e1;">${silverCount}</div>
        </div>
        <div class="stat-card" onclick="setTierFilter('T0')">
          <div class="stat-lbl">🔥 T0 (极高优)</div>
          <div class="stat-num" style="color:#ef4444;">${t0Count}</div>
        </div>
        <div class="stat-card" onclick="setTierFilter('T1')">
          <div class="stat-lbl">⭐ T1 (强势)</div>
          <div class="stat-num" style="color:#f97316;">${t1Count}</div>
        </div>
        <div class="stat-card" onclick="setTierFilter('T2')">
          <div class="stat-lbl">✨ T2 (常规)</div>
          <div class="stat-num" style="color:#a855f7;">${t2Count}</div>
        </div>
        <div class="stat-card" onclick="setTierFilter('T3')">
          <div class="stat-lbl">⚡ T3 (过渡)</div>
          <div class="stat-num" style="color:#0ea5e9;">${t3Count}</div>
        </div>
        <div class="stat-card" onclick="setTierFilter('T4')">
          <div class="stat-lbl">🚫 T4 (禁用)</div>
          <div class="stat-num" style="color:#64748b;">${t4Count}</div>
        </div>
        <div class="stat-card" onclick="setTierFilter('未评级')">
          <div class="stat-lbl">待定 / 进度</div>
          <div class="stat-num" style="color:#38bdf8;">${pct}%</div>
        </div>
      `;
    }

    // =================================================================
    // 渲染逻辑：视图切换与过滤
    // =================================================================
    function getFilteredStrategies() {
      return strategies.filter(item => {
        // 搜索关键词
        if (currentFilter.search) {
          const q = currentFilter.search.toLowerCase();
          const matchTitle = item.title.toLowerCase().includes(q);
          const matchDesc = item.desc.toLowerCase().includes(q);
          if (!matchTitle && !matchDesc) return false;
        }
        // 品质
        if (currentFilter.rarity !== "ALL" && item.rarity !== currentFilter.rarity) {
          return false;
        }
        // T度
        if (currentFilter.tier !== "ALL" && item.tier !== currentFilter.tier) {
          return false;
        }
        return true;
      });
    }

    function switchView(mode) {
      currentFilter.viewMode = mode;
      document.getElementById("btn-view-cards").classList.toggle("active", mode === "cards");
      document.getElementById("btn-view-table").classList.toggle("active", mode === "table");
      document.getElementById("btn-view-tierboard").classList.toggle("active", mode === "tierboard");

      document.getElementById("view-cards-container").style.display = mode === "cards" ? "grid" : "none";
      document.getElementById("view-table-container").style.display = mode === "table" ? "block" : "none";
      document.getElementById("view-tierboard-container").style.display = mode === "tierboard" ? "flex" : "none";

      renderCurrentView();
    }

    function renderCurrentView() {
      if (currentFilter.viewMode === "cards") renderCards();
      else if (currentFilter.viewMode === "table") renderTable();
      else if (currentFilter.viewMode === "tierboard") renderTierBoard();
    }

    function onFilterChange() {
      currentFilter.search = document.getElementById("search-input").value.trim();
      renderCurrentView();
    }

    function setRarityFilter(r) {
      currentFilter.rarity = r;
      const btns = document.querySelectorAll("#rarity-filters .filter-btn");
      btns.forEach(b => b.classList.remove("active"));
      if (r === "ALL") btns[0].classList.add("active");
      else if (r === "棱彩") btns[1].classList.add("active");
      else if (r === "黄金") btns[2].classList.add("active");
      else if (r === "白银") btns[3].classList.add("active");
      renderCurrentView();
    }

    function setTierFilter(t) {
      currentFilter.tier = t;
      const btns = document.querySelectorAll("#tier-filters .filter-btn");
      btns.forEach(b => {
        b.classList.toggle("active", b.innerText.includes(t) || (t === "ALL" && b.innerText.includes("全部")));
      });
      renderCurrentView();
    }

    // =================================================================
    // 视图 1：卡牌渲染 (Card View)
    // =================================================================
    function renderCards() {
      const container = document.getElementById("view-cards-container");
      const list = getFilteredStrategies();

      if (list.length === 0) {
        container.innerHTML = `<div style="grid-column:1/-1; padding:50px; text-align:center; color:var(--text-muted); font-size:16px;">
          🔍 没有找到符合当前筛选条件的投资策略
        </div>`;
        return;
      }

      container.innerHTML = list.map((item, idx) => {
        const rarityClass = item.rarity === "棱彩" ? "card-prismatic" : (item.rarity === "黄金" ? "card-gold" : "card-silver");
        const rarityBadgeClass = item.rarity === "棱彩" ? "badge-prismatic" : (item.rarity === "黄金" ? "badge-gold" : "badge-silver");

        return `
          <div class="strategy-card ${rarityClass}" id="card-${item.id}">
            <div>
              <div class="card-header">
                <div class="card-icon-box">
                  <img src="${item.icon}" class="card-icon" loading="lazy" 
                       onerror="this.style.display='none'; this.nextElementSibling.style.display='flex';">
                  <div class="card-icon-fallback">${item.rarity === '棱彩' ? '💎' : (item.rarity === '黄金' ? '👑' : '🪙')}</div>
                </div>
                <div class="card-title-meta">
                  <div class="card-title-row">
                    <span class="card-title" title="${item.title}">${item.title}</span>
                  </div>
                  <div class="card-meta-row">
                    <span class="badge-rarity ${rarityBadgeClass}">${item.rarity}</span>
                    <span class="badge-plane">${item.source}</span>
                  </div>
                </div>
              </div>

              <div class="card-body">
                ${item.desc}
              </div>
            </div>

            <div class="card-footer">
              <div class="tier-button-group">
                <button class="tier-btn t0 ${item.tier === 'T0' ? 'active' : ''}" onclick="setCardTier(${item.id}, 'T0')">T0</button>
                <button class="tier-btn t1 ${item.tier === 'T1' ? 'active' : ''}" onclick="setCardTier(${item.id}, 'T1')">T1</button>
                <button class="tier-btn t2 ${item.tier === 'T2' ? 'active' : ''}" onclick="setCardTier(${item.id}, 'T2')">T2</button>
                <button class="tier-btn t3 ${item.tier === 'T3' ? 'active' : ''}" onclick="setCardTier(${item.id}, 'T3')">T3</button>
                <button class="tier-btn t4 ${item.tier === 'T4' ? 'active' : ''}" onclick="setCardTier(${item.id}, 'T4')">T4</button>
                <button class="tier-btn tun ${item.tier === '未评级' ? 'active' : ''}" onclick="setCardTier(${item.id}, '未评级')">未定</button>
              </div>

              <div class="weight-row">
                <span class="weight-label">决策权重分 (0~100):</span>
                <div class="weight-control">
                  <button class="weight-stepper" onclick="stepCardWeight(${item.id}, -5)">-</button>
                  <input type="number" class="weight-input" min="0" max="100" value="${item.weight}" 
                         onchange="onCardWeightChange(${item.id}, this.value)">
                  <button class="weight-stepper" onclick="stepCardWeight(${item.id}, 5)">+</button>
                </div>
              </div>
            </div>
          </div>
        `;
      }).join("");
    }

    // =================================================================
    // 视图 2：表格渲染 (Table View)
    // =================================================================
    function renderTable() {
      const container = document.getElementById("view-table-container");
      const list = getFilteredStrategies();

      if (list.length === 0) {
        container.innerHTML = `<div style="padding:40px; text-align:center; color:var(--text-muted);">
          🔍 没有匹配的记录
        </div>`;
        return;
      }

      const rows = list.map((item, idx) => {
        const trClass = item.rarity === "棱彩" ? "tbl-prismatic" : (item.rarity === "黄金" ? "tbl-gold" : "tbl-silver");
        const rarityBadgeClass = item.rarity === "棱彩" ? "badge-prismatic" : (item.rarity === "黄金" ? "badge-gold" : "badge-silver");

        return `
          <tr class="${trClass}">
            <td style="color:var(--text-muted); font-size:12px;">#${idx + 1}</td>
            <td>
              <img src="${item.icon}" class="tbl-thumb" loading="lazy" onerror="this.src='';">
            </td>
            <td>
              <div class="tbl-title">${item.title}</div>
              <div style="font-size:11px; color:var(--text-muted);">ID: ${item.id}</div>
            </td>
            <td><span class="badge-rarity ${rarityBadgeClass}">${item.rarity}</span></td>
            <td><span class="badge-plane">${item.source}</span></td>
            <td>
              <select class="tbl-select-tier" onchange="setCardTier(${item.id}, this.value)">
                <option value="T0" ${item.tier === 'T0' ? 'selected' : ''}>T0 (极高)</option>
                <option value="T1" ${item.tier === 'T1' ? 'selected' : ''}>T1 (强势)</option>
                <option value="T2" ${item.tier === 'T2' ? 'selected' : ''}>T2 (常规)</option>
                <option value="T3" ${item.tier === 'T3' ? 'selected' : ''}>T3 (过渡)</option>
                <option value="T4" ${item.tier === 'T4' ? 'selected' : ''}>T4 (禁用)</option>
                <option value="未评级" ${item.tier === '未评级' ? 'selected' : ''}>未评级</option>
              </select>
            </td>
            <td>
              <div class="weight-control">
                <button class="weight-stepper" onclick="stepCardWeight(${item.id}, -5)">-</button>
                <input type="number" class="weight-input" min="0" max="100" value="${item.weight}" 
                       onchange="onCardWeightChange(${item.id}, this.value)">
                <button class="weight-stepper" onclick="stepCardWeight(${item.id}, 5)">+</button>
              </div>
            </td>
            <td><div class="tbl-desc">${item.desc}</div></td>
            <td>
              <input type="text" class="tbl-notes-input" placeholder="输入适用羁绊/备注..." value="${item.notes || ''}" 
                     onchange="onCardNotesChange(${item.id}, this.value)">
            </td>
          </tr>
        `;
      }).join("");

      container.innerHTML = `
        <table>
          <thead>
            <tr>
              <th style="width:50px;">序号</th>
              <th style="width:56px;">图标</th>
              <th style="width:160px;">决策名称</th>
              <th style="width:80px;">品质</th>
              <th style="width:90px;">来源位面</th>
              <th style="width:120px;">T度等级</th>
              <th style="width:140px;">权重数值 (0~100)</th>
              <th>效果文字内容</th>
              <th style="width:180px;">自定标签/备注</th>
            </tr>
          </thead>
          <tbody>
            ${rows}
          </tbody>
        </table>
      `;
    }

    // =================================================================
    // 视图 3：T 度看板渲染 (Tier Board View)
    // =================================================================
    function renderTierBoard() {
      const container = document.getElementById("view-tierboard-container");
      const list = getFilteredStrategies();

      const tiers = [
        { key: "T0", title: "T0", sub: "版本神级", hdrClass: "tier-t0-hdr" },
        { key: "T1", title: "T1", sub: "强势优选", hdrClass: "tier-t1-hdr" },
        { key: "T2", title: "T2", sub: "稳定过渡", hdrClass: "tier-t2-hdr" },
        { key: "T3", title: "T3", sub: "备选拼图", hdrClass: "tier-t3-hdr" },
        { key: "T4", title: "T4", sub: "陷阱避开", hdrClass: "tier-t4-hdr" },
        { key: "未评级", title: "未评级", sub: "待评策略", hdrClass: "tier-tun-hdr" },
      ];

      container.innerHTML = tiers.map(t => {
        const cardsInTier = list.filter(s => s.tier === t.key);
        const chipsHtml = cardsInTier.map(c => {
          const rarityBorder = c.rarity === '棱彩' ? '#c084fc' : (c.rarity === '黄金' ? '#f59e0b' : '#94a3b8');
          return `
            <div class="tier-chip" style="border-left: 3px solid ${rarityBorder};" 
                 onclick="promptEditCard(${c.id})" title="${c.title} (${c.rarity})&#10;${c.desc}">
              <img src="${c.icon}" class="tier-chip-thumb" onerror="this.style.display='none';">
              <span class="tier-chip-title">${c.title}</span>
              <span class="tier-chip-weight">${c.weight}分</span>
            </div>
          `;
        }).join("");

        return `
          <div class="tier-row">
            <div class="tier-header ${t.hdrClass}">
              <div>${t.title}</div>
              <div class="tier-desc-lbl">${t.sub} (${cardsInTier.length})</div>
            </div>
            <div class="tier-cards-container">
              ${chipsHtml.length > 0 ? chipsHtml : '<span style="color:#475569; font-size:12px;">(本梯队暂无卡牌)</span>'}
            </div>
          </div>
        `;
      }).join("");
    }

    // =================================================================
    // 交互操作处理器
    // =================================================================
    function setCardTier(id, newTier) {
      const item = strategies.find(s => s.id === id);
      if (!item) return;

      item.tier = newTier;

      // 联动设置建议初始权重
      if (newTier === "T0" && item.weight < 90) item.weight = 100;
      else if (newTier === "T1" && (item.weight < 70 || item.weight > 89)) item.weight = 80;
      else if (newTier === "T2" && (item.weight < 50 || item.weight > 69)) item.weight = 60;
      else if (newTier === "T3" && (item.weight < 30 || item.weight > 49)) item.weight = 40;
      else if (newTier === "T4" && item.weight > 29) item.weight = 10;
      else if (newTier === "未评级") item.weight = 50;

      triggerAutoSave();
      renderStats();
      renderCurrentView();
    }

    function onCardWeightChange(id, val) {
      const item = strategies.find(s => s.id === id);
      if (!item) return;
      let w = parseInt(val) || 0;
      w = Math.max(0, Math.min(100, w));
      item.weight = w;
      triggerAutoSave();
      renderCurrentView();
    }

    function stepCardWeight(id, delta) {
      const item = strategies.find(s => s.id === id);
      if (!item) return;
      let w = (parseInt(item.weight) || 0) + delta;
      w = Math.max(0, Math.min(100, w));
      item.weight = w;
      triggerAutoSave();
      renderCurrentView();
    }

    function onCardNotesChange(id, val) {
      const item = strategies.find(s => s.id === id);
      if (!item) return;
      item.notes = val.trim();
      triggerAutoSave();
    }

    function promptEditCard(id) {
      const item = strategies.find(s => s.id === id);
      if (!item) return;
      const newTier = prompt(`【${item.title}】(${item.rarity})\n当前T度: ${item.tier} | 权重: ${item.weight}\n请输入新的T度 (T0/T1/T2/T3/T4/未评级):`, item.tier);
      if (newTier && ["T0","T1","T2","T3","T4","未评级"].includes(newTier.trim().toUpperCase())) {
        setCardTier(id, newTier.trim().toUpperCase());
      }
    }

    function showToast(msg) {
      const t = document.getElementById("toast");
      t.innerText = msg;
      t.style.display = "block";
      setTimeout(() => { t.style.display = "none"; }, 2500);
    }

    // 页面加载完成后启动
    window.addEventListener("DOMContentLoaded", initData);
  </script>
</body>
</html>
"""

def main():
    print(f"正在读取投资策略源数据: {DATA_FILE}...")
    strategies = load_and_clean_strategies()
    print(f"成功解析 {len(strategies)} 项策略。")

    strategies_json_str = json.dumps(strategies, ensure_ascii=False)
    html_content = HTML_TEMPLATE.replace("__STRATEGY_DATA_JSON__", strategies_json_str)

    # 1. 写入 docs/ 目录
    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"✅ 已生成文档看板: {OUTPUT_HTML} ({len(html_content)} 字节)")

    # 2. 写入 web/templates/ 目录 (供本地服务使用)
    WEB_TEMPLATE_HTML.parent.mkdir(parents=True, exist_ok=True)
    with open(WEB_TEMPLATE_HTML, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"✅ 已同步至 Web 看板模板: {WEB_TEMPLATE_HTML}")

    # 3. 写入 Artifact 目录 (若已配置且可用)
    if ARTIFACT_DIR and ARTIFACT_HTML:
        try:
            ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
            with open(ARTIFACT_HTML, "w", encoding="utf-8") as f:
                f.write(html_content)
            print(f"✅ 已同步至 Artifact 目录: {ARTIFACT_HTML}")
        except Exception as e:
            print(f"⚠️ 同步至 Artifact 目录失败: {e}")

if __name__ == "__main__":
    main()
