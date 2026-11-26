# -*- coding: utf-8 -*-
"""
generate_environment_tuner.py - 投资环境权重与 T 度分级工作台生成器

读取 data/sr_wiki_investment_environments.json，生成包含：
1. 属性卡牌交互框 (棱彩/黄金/白银专属流光背景，可随时切换品质属性)
2. 可编辑权重赋值表格与 T 度分级 (T0~T4、未评级)
3. T 度看板视图 (Tier Board) 与分类快捷筛选 (星徽邀请/概念股/阵营契约/特邀顾问/经济时代/机制特权)
4. 自动保存 (localStorage) 与手动导出通用 JSON 文件的单文件交互式 HTML 网页。
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT_DIR / "data" / "sr_wiki_investment_environments.json"
OUTPUT_HTML = ROOT_DIR / "docs" / "investment_environment_tuner.html"
WEB_TEMPLATE_HTML = ROOT_DIR / "web" / "templates" / "investment_environment_tuner.html"
_artifact_env = os.environ.get("ANTIGRAVITY_ARTIFACT_DIR")
ARTIFACT_DIR = Path(_artifact_env) if _artifact_env and Path(_artifact_env).exists() else None
ARTIFACT_HTML = (ARTIFACT_DIR / "investment_environment_tuner.html") if ARTIFACT_DIR else None

OUTPUT_DOCS_JSON = ROOT_DIR / "docs" / "investment_environment_weights.json"
OUTPUT_DATA_JSON = ROOT_DIR / "data" / "investment_environment_weights.json"


def categorize_and_rate(item):
    """根据投资环境的名称与介绍智能判定分类、初始品质与基准权重"""
    title = item.get("title", "").strip()
    desc = item.get("basic_info", {}).get("介绍", "").strip()

    # 1. 业务分类
    if "邀请" in title:
        category = "星徽邀请"
    elif "契约" in title:
        category = "阵营契约"
    elif "概念股" in title:
        category = "概念股"
    elif "特邀专家" in title or "顾问" in desc:
        category = "特邀顾问"
    elif any(k in title for k in ["时代", "贵族", "过热", "利好", "金融", "红利", "通胀", "紧缩", "保险", "信用", "消费"]):
        category = "经济与时代"
    else:
        category = "机制与特权"

    # 2. 基准品质属性（棱彩/黄金/白银）
    # 规则：契约类极其强力带有核心专属体系 -> 棱彩
    # 彩虹时代、红钻/蓝钻贵族、顶级特权（进化算法、策略大师、英雄登场、尾彩、头彩、深井角斗场）-> 棱彩
    # 星徽邀请、特邀顾问、黄金时代、核心特权 -> 黄金
    # 概念股（开局赠送角色/装备/刷新概率）、白银时代、基础特权 -> 白银
    prismatic_titles = {
        "欢愉契约", "星核猎手契约", "持续伤害契约",
        "彩虹时代", "红钻贵族", "蓝钻贵族", "进化算法", "策略大师", "英雄登场", "尾彩", "头彩", "深井角斗场"
    }
    gold_titles = {
        "黄金时代", "经济过热", "经济严重过热", "长线利好", "增发货币", "战力飙升", "人才储备", "专家研讨会",
        "特权阶级", "劳务派遣合同", "人才引进", "联席决策", "火药味"
    }

    if title in prismatic_titles or category == "阵营契约":
        rarity = "棱彩"
        tier = "T1"
        weight = 85
    elif title in gold_titles or category in ["星徽邀请", "特邀顾问"]:
        rarity = "黄金"
        tier = "T2"
        weight = 65
    else:
        rarity = "白银"
        tier = "T3"
        weight = 45

    # 针对几个著名的顶级质变环境初始评为 T0
    if title in ["进化算法", "彩虹时代"]:
        tier = "T0"
        weight = 100

    return category, rarity, tier, weight


def load_and_clean_environments():
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    dedup_by_title = {}
    order = []
    for item in raw_data:
        title = item.get("title", "").strip()
        if not title:
            continue
        desc_len = len(str((item.get("basic_info") or {}).get("介绍") or ""))
        if title not in dedup_by_title:
            dedup_by_title[title] = item
            order.append(title)
        else:
            prev_len = len(str((dedup_by_title[title].get("basic_info") or {}).get("介绍") or ""))
            if desc_len > prev_len:
                dedup_by_title[title] = item

    cleaned = []
    for title in order:
        item = dedup_by_title[title]
        cid = item.get("content_id", 0)
        info = item.get("basic_info", {})
        icon = info.get("图标", "")
        desc = info.get("介绍", "").strip()

        category, rarity, tier, weight = categorize_and_rate(item)

        cleaned.append({
            "id": cid,
            "title": title,
            "category": category,
            "rarity": rarity,
            "icon": icon,
            "desc": desc,
            "tier": tier,
            "weight": weight,
            "notes": ""
        })

    return cleaned


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>星穹铁道《货币战争》投资环境权重与 T 度分级工作台</title>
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

      /* 稀有度专属流光色彩系统 */
      --prismatic-glow: rgba(168, 85, 247, 0.45);
      --prismatic-border: rgba(192, 132, 252, 0.55);
      --gold-glow: rgba(245, 158, 11, 0.4);
      --gold-border: rgba(251, 191, 36, 0.55);
      --silver-glow: rgba(148, 163, 184, 0.28);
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
      flex-direction: column;
      gap: 12px;
    }

    .toolbar-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }

    .filter-group {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
    }

    .search-box {
      position: relative;
      min-width: 280px;
      flex: 1;
      max-width: 420px;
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
      flex-wrap: wrap;
    }
    .filter-btn {
      background: transparent;
      border: none;
      color: var(--text-muted);
      padding: 5px 11px;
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

    .environment-card {
      border-radius: 12px;
      padding: 16px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      position: relative;
      transition: transform 0.2s, box-shadow 0.2s, border-color 0.2s;
    }
    .environment-card:hover {
      transform: translateY(-3px);
    }

    /* 棱彩品质背景与流光效果 */
    .card-prismatic {
      background: linear-gradient(135deg, rgba(88, 28, 135, 0.45) 0%, rgba(126, 34, 206, 0.35) 50%, rgba(6, 182, 212, 0.3) 100%);
      border: 1px solid var(--prismatic-border);
      box-shadow: 0 4px 18px -2px rgba(168, 85, 247, 0.18);
    }
    .card-prismatic:hover {
      border-color: rgba(216, 180, 254, 0.85);
      box-shadow: 0 8px 30px -2px rgba(168, 85, 247, 0.4);
    }

    /* 黄金品质背景与流光效果 */
    .card-gold {
      background: linear-gradient(135deg, rgba(120, 53, 15, 0.45) 0%, rgba(180, 83, 9, 0.35) 50%, rgba(245, 158, 11, 0.25) 100%);
      border: 1px solid var(--gold-border);
      box-shadow: 0 4px 18px -2px rgba(245, 158, 11, 0.18);
    }
    .card-gold:hover {
      border-color: rgba(252, 211, 77, 0.85);
      box-shadow: 0 8px 30px -2px rgba(245, 158, 11, 0.4);
    }

    /* 白银品质背景与流光效果 */
    .card-silver {
      background: linear-gradient(135deg, rgba(30, 41, 59, 0.55) 0%, rgba(51, 65, 100, 0.45) 50%, rgba(100, 116, 139, 0.25) 100%);
      border: 1px solid var(--silver-border);
      box-shadow: 0 4px 18px -2px rgba(148, 163, 184, 0.15);
    }
    .card-silver:hover {
      border-color: rgba(226, 232, 240, 0.85);
      box-shadow: 0 8px 30px -2px rgba(148, 163, 184, 0.35);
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
      font-size: 22px;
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

    .badge-category {
      font-size: 11px;
      font-weight: 600;
      padding: 1px 6px;
      border-radius: 4px;
      background: rgba(14, 165, 233, 0.2);
      color: #38bdf8;
      border: 1px solid rgba(56, 189, 248, 0.35);
    }

    /* 属性切换选择器 (棱彩/黄金/白银) */
    .rarity-pill-group {
      display: inline-flex;
      background: rgba(0, 0, 0, 0.4);
      border: 1px solid rgba(255, 255, 255, 0.15);
      border-radius: 6px;
      padding: 1px;
      gap: 1px;
    }
    .rarity-pill {
      font-size: 11px;
      font-weight: 700;
      padding: 1px 6px;
      border-radius: 4px;
      cursor: pointer;
      color: var(--text-muted);
      border: none;
      background: transparent;
      transition: all 0.15s;
    }
    .rarity-pill:hover { color: #fff; }
    .rarity-pill.active.prismatic { background: #9333ea; color: #fff; }
    .rarity-pill.active.gold { background: #d97706; color: #fff; }
    .rarity-pill.active.silver { background: #64748b; color: #fff; }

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

    .tbl-select-tier, .tbl-select-rarity {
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
    .tier-chip-rarity { font-size: 10px; padding: 1px 4px; border-radius: 3px; font-weight: 700; }
    .tier-chip-rarity.prismatic { background: rgba(168, 85, 247, 0.25); color: #c084fc; border: 1px solid #c084fc; }
    .tier-chip-rarity.gold { background: rgba(245, 158, 11, 0.25); color: #fde047; border: 1px solid #facc15; }
    .tier-chip-rarity.silver { background: rgba(148, 163, 184, 0.25); color: #cbd5e1; border: 1px solid #94a3b8; }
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
        <h1>🌐 星穹铁道《货币战争》投资环境权重与 T 度分级工作台</h1>
        <p id="header-subtitle">收录全部 <span id="header-total-count">-</span> 项投资环境 · 属性流光框 · 实时 T 度赋予 · 自动与手动保存 JSON</p>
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
      <div class="toolbar-row">
        <!-- 搜索框 -->
        <div class="search-box">
          <span class="search-icon">🔍</span>
          <input type="text" id="search-input" placeholder="搜索环境名称、效果关键词 (如 邀请/概念股/佩佩/扑满)..." oninput="onFilterChange()">
        </div>

        <!-- 视图切换 -->
        <div class="view-switch">
          <button class="view-btn active" id="btn-view-cards" onclick="switchView('cards')">
            🎴 卡牌视图
          </button>
          <button class="view-btn" id="btn-view-table" onclick="switchView('table')">
            📊 表格视图
          </button>
          <button class="view-btn" id="btn-view-tierboard" onclick="switchView('tierboard')">
            🏆 T度看板
          </button>
        </div>
      </div>

      <div class="toolbar-row">
        <!-- 分类筛选 -->
        <div class="filter-group">
          <span style="font-size:12px; color:var(--text-muted); font-weight:600;">分类:</span>
          <div class="filter-btn-group" id="category-filters">
            <button class="filter-btn active" onclick="setCategoryFilter('ALL')">全部分类</button>
          </div>
        </div>

        <!-- 属性筛选 (棱彩/黄金/白银) -->
        <div class="filter-group">
          <span style="font-size:12px; color:var(--text-muted); font-weight:600;">属性:</span>
          <div class="filter-btn-group" id="rarity-filters">
            <button class="filter-btn active" onclick="setRarityFilter('ALL')">全部属性</button>
            <button class="filter-btn prismatic" onclick="setRarityFilter('棱彩')">💎 棱彩</button>
            <button class="filter-btn gold" onclick="setRarityFilter('黄金')">👑 黄金</button>
            <button class="filter-btn silver" onclick="setRarityFilter('白银')">🪙 白银</button>
          </div>
        </div>

        <!-- T 度筛选 -->
        <div class="filter-group">
          <span style="font-size:12px; color:var(--text-muted); font-weight:600;">T度:</span>
          <div class="filter-btn-group" id="tier-filters">
            <button class="filter-btn active" onclick="setTierFilter('ALL')">全部</button>
            <button class="filter-btn" onclick="setTierFilter('T0')">T0</button>
            <button class="filter-btn" onclick="setTierFilter('T1')">T1</button>
            <button class="filter-btn" onclick="setTierFilter('T2')">T2</button>
            <button class="filter-btn" onclick="setTierFilter('T3')">T3</button>
            <button class="filter-btn" onclick="setTierFilter('T4')">T4</button>
            <button class="filter-btn" onclick="setTierFilter('未评级')">未评级</button>
          </div>
        </div>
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
        <h3 style="color:#fff; font-size:16px;">📋 投资环境通用权重 JSON 预览</h3>
        <button onclick="closeJsonModal()" style="background:transparent; border:none; color:#94a3b8; font-size:20px; cursor:pointer;">&times;</button>
      </div>
      <div class="modal-body">
        <p style="font-size:12.5px; color:var(--text-muted); margin-bottom:10px;">
          此 JSON 结构包含 <code>by_title</code> 快速索引字典与 <code>environments</code> 完整详情数组，可直接用于开局三选一智能推荐与自动化决策：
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
  <script>
    const INITIAL_ENVIRONMENTS = __ENVIRONMENT_DATA_JSON__;
    const STORAGE_KEY = "sr_currency_war_environment_weights_v1";

    let baseEnvironments = [];
    let environments = [];
    let currentView = "cards"; // 'cards' | 'table' | 'tierboard'
    let currentCategoryFilter = "ALL";
    let currentRarityFilter = "ALL";
    let currentTierFilter = "ALL";
    let autoSaveTimer = null;

    function categorizeAndRate(item) {
      const title = (item.title || "").trim();
      const info = item.basic_info || {};
      const desc = (item.desc || info["介绍"] || "").trim();

      let category = "机制与特权";
      if (title.includes("邀请")) category = "星徽邀请";
      else if (title.includes("契约")) category = "阵营契约";
      else if (title.includes("概念股")) category = "概念股";
      else if (title.includes("特邀专家") || desc.includes("顾问")) category = "特邀顾问";
      else if (["时代", "贵族", "过热", "利好", "金融", "红利", "通胀", "紧缩", "保险", "信用", "消费"].some(k => title.includes(k))) {
        category = "经济与时代";
      }

      const prismaticTitles = new Set([
        "欢愉契约", "星核猎手契约", "持续伤害契约",
        "彩虹时代", "红钻贵族", "蓝钻贵族", "进化算法", "策略大师", "英雄登场", "尾彩", "头彩", "深井角斗场"
      ]);
      const goldTitles = new Set([
        "黄金时代", "经济过热", "经济严重过热", "长线利好", "增发货币", "战力飙升", "人才储备", "专家研讨会",
        "特权阶级", "劳务派遣合同", "人才引进", "联席决策", "火药味"
      ]);

      let rarity = "白银";
      let tier = "T3";
      let weight = 45;
      if (prismaticTitles.has(title) || category === "阵营契约") {
        rarity = "棱彩";
        tier = "T1";
        weight = 85;
      } else if (goldTitles.has(title) || category === "星徽邀请" || category === "特邀顾问") {
        rarity = "黄金";
        tier = "T2";
        weight = 65;
      }

      if (title === "进化算法" || title === "彩虹时代") {
        tier = "T0";
        weight = 100;
      }
      return { category, rarity, tier, weight };
    }

    function normalizeRawEnvironments(rawList, weightsObj) {
      const dedup = new Map();
      rawList.forEach(item => {
        const title = (item.title || "").trim();
        if (!title) return;
        const info = item.basic_info || {};
        const desc = (item.desc !== undefined ? item.desc : (info["介绍"] || "")).trim();
        const prev = dedup.get(title);
        if (!prev || desc.length > prev._descLen) {
          dedup.set(title, { item, desc, _descLen: desc.length });
        }
      });

      const byTitle = (weightsObj && weightsObj.by_title) ? weightsObj.by_title : {};
      const result = [];
      dedup.forEach(({ item, desc }) => {
        const title = (item.title || "").trim();
        const info = item.basic_info || {};
        const defaults = categorizeAndRate(item);
        const wEntry = byTitle[title] || {};
        result.push({
          id: item.content_id !== undefined ? item.content_id : (item.id || 0),
          title,
          category: wEntry.category || item.category || defaults.category,
          rarity: wEntry.rarity || item.rarity || defaults.rarity,
          icon: wEntry.icon || item.icon || info["图标"] || "",
          desc: wEntry.description || desc,
          tier: wEntry.tier || item.tier || defaults.tier,
          weight: (wEntry.weight !== undefined) ? wEntry.weight : (item.weight !== undefined ? item.weight : defaults.weight),
          notes: wEntry.notes !== undefined ? wEntry.notes : (item.notes || "")
        });
      });
      return result;
    }

    // 初始化数据（优先从服务端 /api/environments 拉取，失败时降级使用内嵌 S2 常量）
    async function initData() {
      let loadedFromServer = false;
      try {
        if (window.location.protocol.startsWith("http")) {
          const resp = await fetch("/api/environments", { cache: "no-store" });
          if (resp.ok) {
            const data = await resp.json();
            if (data && data.success && Array.isArray(data.raw_environments) && data.raw_environments.length > 0) {
              baseEnvironments = normalizeRawEnvironments(data.raw_environments, data.weights || null);
              loadedFromServer = true;
            }
          }
        }
      } catch (e) {
        console.warn("拉取 /api/environments 失败，降级使用内嵌数据:", e);
      }

      if (!loadedFromServer) {
        baseEnvironments = JSON.parse(JSON.stringify(INITIAL_ENVIRONMENTS));
      }

      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        try {
          const parsed = JSON.parse(saved);
          if (Array.isArray(parsed) && parsed.length > 0) {
            const byId = {};
            const byTitle = {};
            parsed.forEach(item => {
              if (item.id !== undefined) byId[item.id] = item;
              if (item.title) byTitle[item.title] = item;
            });
            environments = baseEnvironments.map(base => {
              const ov = byId[base.id] || byTitle[base.title];
              return ov ? {
                ...base,
                tier: ov.tier || base.tier,
                weight: ov.weight !== undefined ? ov.weight : base.weight,
                rarity: ov.rarity || base.rarity,
                category: ov.category || base.category,
                notes: ov.notes !== undefined ? ov.notes : base.notes
              } : { ...base };
            });
            showToast(loadedFromServer ? "🌐 已同步服务端最新环境并恢复本地缓存" : "📦 已从本地缓存恢复上次的评级与权重配置");
          } else {
            environments = JSON.parse(JSON.stringify(baseEnvironments));
          }
        } catch (e) {
          console.error("Failed to parse saved config:", e);
          environments = JSON.parse(JSON.stringify(baseEnvironments));
        }
      } else {
        environments = JSON.parse(JSON.stringify(baseEnvironments));
        if (loadedFromServer) {
          showToast(`🌐 已从服务端加载 ${environments.length} 项最新投资环境`);
        }
      }

      renderCategoryFilters();
      renderStats();
      renderCurrentView();
    }

    // 触发自动保存
    function triggerAutoSave() {
      const pill = document.getElementById("autosave-status");
      pill.innerHTML = `<span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:#f59e0b;"></span> 正在保存...`;
      clearTimeout(autoSaveTimer);
      autoSaveTimer = setTimeout(() => {
        try {
          localStorage.setItem(STORAGE_KEY, JSON.stringify(environments));
          pill.innerHTML = `<span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:#4ade80;"></span> 自动保存已同步`;
        } catch (e) {
          pill.innerHTML = `<span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:#ef4444;"></span> 保存异常`;
        }
      }, 300);
    }

    // 视图切换
    function switchView(viewName) {
      currentView = viewName;
      document.querySelectorAll(".view-btn").forEach(b => b.classList.remove("active"));
      document.getElementById("btn-view-" + viewName).classList.add("active");

      document.getElementById("view-cards-container").style.display = (viewName === "cards") ? "grid" : "none";
      document.getElementById("view-table-container").style.display = (viewName === "table") ? "block" : "none";
      document.getElementById("view-tierboard-container").style.display = (viewName === "tierboard") ? "flex" : "none";

      renderCurrentView();
    }

    function renderCategoryFilters() {
      const container = document.getElementById("category-filters");
      if (!container) return;
      const catCounts = {};
      environments.forEach(item => {
        const c = item.category || "其他";
        catCounts[c] = (catCounts[c] || 0) + 1;
      });

      if (currentCategoryFilter !== "ALL" && !catCounts[currentCategoryFilter]) {
        currentCategoryFilter = "ALL";
      }

      const iconMap = {
        "星徽邀请": "🌟",
        "阵营契约": "📜",
        "概念股": "📈",
        "特邀顾问": "🤝",
        "经济与时代": "💎",
        "机制与特权": "⚙️"
      };
      const preferredOrder = ["星徽邀请", "阵营契约", "概念股", "特邀顾问", "经济与时代", "机制与特权"];
      const categories = [
        ...preferredOrder.filter(c => catCounts[c] > 0),
        ...Object.keys(catCounts).filter(c => !preferredOrder.includes(c) && catCounts[c] > 0)
      ];

      let html = `<button class="filter-btn ${currentCategoryFilter === 'ALL' ? 'active' : ''}" onclick="setCategoryFilter('ALL')">全部分类 (${environments.length})</button>`;
      categories.forEach(cat => {
        const ico = iconMap[cat] ? (iconMap[cat] + " ") : "";
        const active = currentCategoryFilter === cat ? "active" : "";
        html += `<button class="filter-btn ${active}" onclick="setCategoryFilter('${cat}')">${ico}${cat} (${catCounts[cat]})</button>`;
      });
      container.innerHTML = html;
    }

    // 筛选逻辑
    function setCategoryFilter(cat) {
      currentCategoryFilter = cat;
      renderCategoryFilters();
      renderCurrentView();
    }

    function setRarityFilter(r) {
      currentRarityFilter = r;
      document.querySelectorAll("#rarity-filters .filter-btn").forEach(b => {
        b.classList.remove("active");
        if (b.innerText.includes(r) || (r === "ALL" && b.innerText.includes("全部"))) {
          b.classList.add("active");
        }
      });
      renderCurrentView();
    }

    function setTierFilter(t) {
      currentTierFilter = t;
      document.querySelectorAll("#tier-filters .filter-btn").forEach(b => {
        b.classList.remove("active");
        if (b.innerText.trim() === t || (t === "ALL" && b.innerText.includes("全部"))) {
          b.classList.add("active");
        }
      });
      renderCurrentView();
    }

    function onFilterChange() {
      renderCurrentView();
    }

    function getFilteredList() {
      const kw = document.getElementById("search-input").value.trim().toLowerCase();
      return environments.filter(item => {
        if (currentCategoryFilter !== "ALL" && item.category !== currentCategoryFilter) return false;
        if (currentRarityFilter !== "ALL" && item.rarity !== currentRarityFilter) return false;
        if (currentTierFilter !== "ALL" && item.tier !== currentTierFilter) return false;
        if (kw) {
          const matchTitle = item.title.toLowerCase().includes(kw);
          const matchDesc = item.desc.toLowerCase().includes(kw);
          const matchCat = item.category.toLowerCase().includes(kw);
          if (!matchTitle && !matchDesc && !matchCat) return false;
        }
        return true;
      });
    }

    // 统计面板更新
    function renderStats() {
      const headerTotal = document.getElementById("header-total-count");
      if (headerTotal) headerTotal.textContent = String(environments.length);

      const statsBar = document.getElementById("stats-bar");
      const counts = { T0: 0, T1: 0, T2: 0, T3: 0, T4: 0, "未评级": 0 };
      const rarities = { "棱彩": 0, "黄金": 0, "白银": 0 };

      environments.forEach(item => {
        if (counts[item.tier] !== undefined) counts[item.tier]++;
        if (rarities[item.rarity] !== undefined) rarities[item.rarity]++;
      });

      statsBar.innerHTML = `
        <div class="stat-card" onclick="setTierFilter('ALL')">
          <div class="stat-num" style="color:#38bdf8;">${environments.length}</div>
          <div class="stat-lbl">全部环境</div>
        </div>
        <div class="stat-card" onclick="setTierFilter('T0')">
          <div class="stat-num" style="color:#ef4444;">${counts.T0}</div>
          <div class="stat-lbl">T0 终极核心</div>
        </div>
        <div class="stat-card" onclick="setTierFilter('T1')">
          <div class="stat-num" style="color:#f97316;">${counts.T1}</div>
          <div class="stat-lbl">T1 强力首选</div>
        </div>
        <div class="stat-card" onclick="setTierFilter('T2')">
          <div class="stat-num" style="color:#a855f7;">${counts.T2}</div>
          <div class="stat-lbl">T2 优质常规</div>
        </div>
        <div class="stat-card" onclick="setTierFilter('T3')">
          <div class="stat-num" style="color:#0ea5e9;">${counts.T3}</div>
          <div class="stat-lbl">T3 过渡可选</div>
        </div>
        <div class="stat-card" onclick="setTierFilter('T4')">
          <div class="stat-num" style="color:#64748b;">${counts.T4}</div>
          <div class="stat-lbl">T4 规避弱势</div>
        </div>
        <div class="stat-card" onclick="setRarityFilter('棱彩')">
          <div class="stat-num" style="color:#c084fc;">${rarities['棱彩']}</div>
          <div class="stat-lbl">💎 棱彩属性</div>
        </div>
        <div class="stat-card" onclick="setRarityFilter('黄金')">
          <div class="stat-num" style="color:#fde047;">${rarities['黄金']}</div>
          <div class="stat-lbl">👑 黄金属性</div>
        </div>
        <div class="stat-card" onclick="setRarityFilter('白银')">
          <div class="stat-num" style="color:#cbd5e1;">${rarities['白银']}</div>
          <div class="stat-lbl">🪙 白银属性</div>
        </div>
      `;
    }

    // 渲染当前视图
    function renderCurrentView() {
      const list = getFilteredList();
      if (currentView === "cards") renderCardsView(list);
      else if (currentView === "table") renderTableView(list);
      else if (currentView === "tierboard") renderTierBoardView(list);
    }

    // -------------------------------------------------------------
    // 1. 卡牌视图渲染
    // -------------------------------------------------------------
    function renderCardsView(list) {
      const container = document.getElementById("view-cards-container");
      if (list.length === 0) {
        container.innerHTML = `<div style="grid-column:1/-1; text-align:center; padding:60px; color:var(--text-muted); font-size:14px;">没有匹配的投资环境</div>`;
        return;
      }

      container.innerHTML = list.map(item => {
        let rarityClass = "card-silver";
        if (item.rarity === "棱彩") rarityClass = "card-prismatic";
        else if (item.rarity === "黄金") rarityClass = "card-gold";

        const tiers = ["T0", "T1", "T2", "T3", "T4", "未评级"];
        const tierButtons = tiers.map(t => {
          const isActive = item.tier === t;
          let activeClass = "";
          if (isActive) {
            if (t === "T0") activeClass = "active t0";
            else if (t === "T1") activeClass = "active t1";
            else if (t === "T2") activeClass = "active t2";
            else if (t === "T3") activeClass = "active t3";
            else if (t === "T4") activeClass = "active t4";
            else activeClass = "active tun";
          }
          return `<button class="tier-btn ${activeClass}" onclick="setCardTier(${item.id}, '${t}')">${t}</button>`;
        }).join("");

        return `
          <div class="environment-card ${rarityClass}" id="env-card-${item.id}">
            <div class="card-header">
              <div class="card-icon-box">
                <img class="card-icon" src="${item.icon}" alt="${item.title}" onerror="this.style.display='none'; this.nextElementSibling.style.display='block';">
                <div class="card-icon-fallback">🌐</div>
              </div>
              <div class="card-title-meta">
                <div class="card-title-row">
                  <span class="card-title" title="${item.title}">${item.title}</span>
                  <div class="rarity-pill-group">
                    <button class="rarity-pill ${item.rarity==='棱彩'?'active prismatic':''}" onclick="setCardRarity(${item.id}, '棱彩')">棱彩</button>
                    <button class="rarity-pill ${item.rarity==='黄金'?'active gold':''}" onclick="setCardRarity(${item.id}, '黄金')">黄金</button>
                    <button class="rarity-pill ${item.rarity==='白银'?'active silver':''}" onclick="setCardRarity(${item.id}, '白银')">白银</button>
                  </div>
                </div>
                <div class="card-meta-row">
                  <span class="badge-category">${item.category}</span>
                  <span style="font-size:11px; color:var(--text-muted);">#${item.id}</span>
                </div>
              </div>
            </div>

            <div class="card-body">
              ${item.desc || "暂无效果描述"}
            </div>

            <div class="card-footer">
              <div class="tier-button-group">
                ${tierButtons}
              </div>
              <div class="weight-row">
                <div class="weight-label">决策权值 (0-100):</div>
                <div class="weight-control">
                  <button class="weight-stepper" onclick="stepCardWeight(${item.id}, -5)">-</button>
                  <input class="weight-input" type="number" min="0" max="100" value="${item.weight}" onchange="onCardWeightChange(${item.id}, this.value)">
                  <button class="weight-stepper" onclick="stepCardWeight(${item.id}, 5)">+</button>
                </div>
              </div>
            </div>
          </div>
        `;
      }).join("");
    }

    // -------------------------------------------------------------
    // 2. 表格视图渲染
    // -------------------------------------------------------------
    function renderTableView(list) {
      const container = document.getElementById("view-table-container");
      if (list.length === 0) {
        container.innerHTML = `<div style="text-align:center; padding:60px; color:var(--text-muted); font-size:14px;">没有匹配的投资环境</div>`;
        return;
      }

      const rows = list.map(item => {
        let rowClass = "tbl-silver";
        if (item.rarity === "棱彩") rowClass = "tbl-prismatic";
        else if (item.rarity === "黄金") rowClass = "tbl-gold";

        return `
          <tr class="${rowClass}" id="tbl-row-${item.id}">
            <td style="color:var(--text-muted); font-size:11.5px;">#${item.id}</td>
            <td>
              <img class="tbl-thumb" src="${item.icon}" onerror="this.src=''; this.alt='🌐';">
            </td>
            <td>
              <div class="tbl-title">${item.title}</div>
            </td>
            <td>
              <span class="badge-category">${item.category}</span>
            </td>
            <td>
              <select class="tbl-select-rarity" onchange="setCardRarity(${item.id}, this.value)">
                <option value="棱彩" ${item.rarity==='棱彩'?'selected':''}>💎 棱彩</option>
                <option value="黄金" ${item.rarity==='黄金'?'selected':''}>👑 黄金</option>
                <option value="白银" ${item.rarity==='白银'?'selected':''}>🪙 白银</option>
              </select>
            </td>
            <td>
              <div class="tbl-desc">${item.desc}</div>
            </td>
            <td>
              <select class="tbl-select-tier" onchange="setCardTier(${item.id}, this.value)">
                <option value="T0" ${item.tier==='T0'?'selected':''}>T0 (核心必选)</option>
                <option value="T1" ${item.tier==='T1'?'selected':''}>T1 (强力首选)</option>
                <option value="T2" ${item.tier==='T2'?'selected':''}>T2 (优质常规)</option>
                <option value="T3" ${item.tier==='T3'?'selected':''}>T3 (过渡可选)</option>
                <option value="T4" ${item.tier==='T4'?'selected':''}>T4 (规避弱势)</option>
                <option value="未评级" ${item.tier==='未评级'?'selected':''}>未评级</option>
              </select>
            </td>
            <td>
              <div style="display:flex; align-items:center; gap:4px;">
                <button class="weight-stepper" onclick="stepCardWeight(${item.id}, -5)">-</button>
                <input class="weight-input" type="number" min="0" max="100" value="${item.weight}" onchange="onCardWeightChange(${item.id}, this.value)">
                <button class="weight-stepper" onclick="stepCardWeight(${item.id}, 5)">+</button>
              </div>
            </td>
            <td>
              <input class="tbl-notes-input" type="text" placeholder="添加备注..." value="${item.notes || ''}" onchange="onCardNotesChange(${item.id}, this.value)">
            </td>
          </tr>
        `;
      }).join("");

      container.innerHTML = `
        <table>
          <thead>
            <tr>
              <th style="width:60px;">ID</th>
              <th style="width:50px;">图标</th>
              <th style="width:170px;">环境名称</th>
              <th style="width:110px;">分类</th>
              <th style="width:110px;">属性品质</th>
              <th>效果介绍</th>
              <th style="width:130px;">T度评级</th>
              <th style="width:140px;">权重数值</th>
              <th style="width:160px;">备注备忘</th>
            </tr>
          </thead>
          <tbody>
            ${rows}
          </tbody>
        </table>
      `;
    }

    // -------------------------------------------------------------
    // 3. T 度看板视图渲染
    // -------------------------------------------------------------
    function renderTierBoardView(list) {
      const container = document.getElementById("view-tierboard-container");
      const tiersConfig = [
        { key: "T0", title: "T0", desc: "终极核心 / 必选", hdrClass: "tier-t0-hdr" },
        { key: "T1", title: "T1", desc: "强力首选 / 优先", hdrClass: "tier-t1-hdr" },
        { key: "T2", title: "T2", desc: "优质常规", hdrClass: "tier-t2-hdr" },
        { key: "T3", title: "T3", desc: "过渡可选", hdrClass: "tier-t3-hdr" },
        { key: "T4", title: "T4", desc: "规避弱势", hdrClass: "tier-t4-hdr" },
        { key: "未评级", title: "待定", desc: "未评级项", hdrClass: "tier-tun-hdr" }
      ];

      container.innerHTML = tiersConfig.map(tc => {
        const items = list.filter(item => item.tier === tc.key);
        // 按权重降序排列
        items.sort((a, b) => b.weight - a.weight);

        const chips = items.map(item => {
          let rarityBadgeClass = "silver";
          if (item.rarity === "棱彩") rarityBadgeClass = "prismatic";
          else if (item.rarity === "黄金") rarityBadgeClass = "gold";

          return `
            <div class="tier-chip" onclick="promptEditCard(${item.id})" title="${item.title} (${item.rarity} · ${item.category})\n${item.desc}">
              <img class="tier-chip-thumb" src="${item.icon}" onerror="this.style.display='none'">
              <span class="tier-chip-title">${item.title}</span>
              <span class="tier-chip-rarity ${rarityBadgeClass}">${item.rarity}</span>
              <span class="tier-chip-weight">${item.weight}</span>
            </div>
          `;
        }).join("");

        return `
          <div class="tier-row">
            <div class="tier-header ${tc.hdrClass}">
              <div>${tc.title}</div>
              <div class="tier-desc-lbl">${tc.desc}</div>
              <div style="font-size:12px; font-weight:normal; margin-top:4px; opacity:0.8;">(${items.length})</div>
            </div>
            <div class="tier-cards-container">
              ${chips || '<div style="color:var(--text-muted); font-size:13px; font-style:italic;">暂无环境卡牌</div>'}
            </div>
          </div>
        `;
      }).join("");
    }

    // -------------------------------------------------------------
    // 数据更新与交互函数
    // -------------------------------------------------------------
    function setCardTier(id, newTier) {
      const item = environments.find(e => e.id === id);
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

    function setCardRarity(id, newRarity) {
      const item = environments.find(e => e.id === id);
      if (!item) return;

      item.rarity = newRarity;
      triggerAutoSave();
      renderStats();
      renderCurrentView();
    }

    function onCardWeightChange(id, val) {
      const item = environments.find(e => e.id === id);
      if (!item) return;
      let w = parseInt(val) || 0;
      w = Math.max(0, Math.min(100, w));
      item.weight = w;
      triggerAutoSave();
      renderCurrentView();
    }

    function stepCardWeight(id, delta) {
      const item = environments.find(e => e.id === id);
      if (!item) return;
      let w = (parseInt(item.weight) || 0) + delta;
      w = Math.max(0, Math.min(100, w));
      item.weight = w;
      triggerAutoSave();
      renderCurrentView();
    }

    function onCardNotesChange(id, val) {
      const item = environments.find(e => e.id === id);
      if (!item) return;
      item.notes = val.trim();
      triggerAutoSave();
    }

    function promptEditCard(id) {
      const item = environments.find(e => e.id === id);
      if (!item) return;
      const newTier = prompt(`【${item.title}】(${item.rarity} · ${item.category})\n当前T度: ${item.tier} | 权重: ${item.weight}\n请输入新的T度 (T0/T1/T2/T3/T4/未评级):`, item.tier);
      if (newTier && ["T0","T1","T2","T3","T4","未评级"].includes(newTier.trim().toUpperCase())) {
        setCardTier(id, newTier.trim().toUpperCase());
      }
    }

    // 一键重置
    function resetAllWeights() {
      if (confirm(`确定要重置全部 ${environments.length} 项环境的评级与权重到初始基准吗？这会清除本地保存的调整！`)) {
        localStorage.removeItem(STORAGE_KEY);
        const fallbackSource = (baseEnvironments && baseEnvironments.length > 0) ? baseEnvironments : INITIAL_ENVIRONMENTS;
        environments = JSON.parse(JSON.stringify(fallbackSource));
        triggerAutoSave();
        renderCategoryFilters();
        renderStats();
        renderCurrentView();
        showToast("♻️ 已重置为初始基准配置");
      }
    }

    // 根据品质快速设置基准权重
    function applyPresetRarityWeights() {
      if (confirm("是否根据品质属性（棱彩 85 / 黄金 65 / 白银 45）批量重算所有环境权值？已自定义的特殊权值将被覆盖。")) {
        environments.forEach(item => {
          if (item.rarity === "棱彩") {
            if (item.tier === "未评级") item.tier = "T1";
            item.weight = item.tier === "T0" ? 100 : 85;
          } else if (item.rarity === "黄金") {
            if (item.tier === "未评级") item.tier = "T2";
            item.weight = 65;
          } else {
            if (item.tier === "未评级") item.tier = "T3";
            item.weight = 45;
          }
        });
        triggerAutoSave();
        renderStats();
        renderCurrentView();
        showToast("⚡ 已成功应用品质基准预设权重！");
      }
    }

    // 导出标准 JSON 文件
    function generateExportData() {
      const tierSummary = { T0: 0, T1: 0, T2: 0, T3: 0, T4: 0, "未评级": 0 };
      const raritySummary = { "棱彩": 0, "黄金": 0, "白银": 0 };
      const categorySummary = {};
      const byTitle = {};

      environments.forEach(item => {
        if (tierSummary[item.tier] !== undefined) tierSummary[item.tier]++;
        if (raritySummary[item.rarity] !== undefined) raritySummary[item.rarity]++;
        categorySummary[item.category] = (categorySummary[item.category] || 0) + 1;

        byTitle[item.title] = {
          content_id: item.id,
          tier: item.tier,
          weight: item.weight,
          rarity: item.rarity,
          category: item.category,
          description: item.desc,
          icon: item.icon,
          notes: item.notes || ""
        };
      });

      return {
        schema_version: "1.0",
        export_time: new Date().toISOString(),
        type: "investment_environments",
        total_count: environments.length,
        tier_summary: tierSummary,
        rarity_summary: raritySummary,
        category_summary: categorySummary,
        by_title: byTitle,
        environments: environments
      };
    }

    function exportJsonFile() {
      const data = generateExportData();
      const str = JSON.stringify(data, null, 2);
      const blob = new Blob([str], { type: "application/json;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "investment_environment_weights.json";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      showToast("🎉 已成功导出 investment_environment_weights.json！");
    }

    function openJsonModal() {
      const data = generateExportData();
      document.getElementById("json-textarea").value = JSON.stringify(data, null, 2);
      document.getElementById("json-modal").style.display = "flex";
    }

    function closeJsonModal() {
      document.getElementById("json-modal").style.display = "none";
    }

    function copyJsonText() {
      const area = document.getElementById("json-textarea");
      area.select();
      navigator.clipboard.writeText(area.value).then(() => {
        showToast("📋 JSON 文本已复制到剪贴板！");
      }).catch(() => {
        document.execCommand("copy");
        showToast("📋 JSON 文本已复制！");
      });
    }

    function importJsonFile(evt) {
      const file = evt.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = function(e) {
        try {
          const raw = JSON.parse(e.target.result);
          let loadedList = [];
          if (Array.isArray(raw)) {
            loadedList = raw;
          } else if (raw && Array.isArray(raw.environments)) {
            loadedList = raw.environments;
          } else if (raw && raw.by_title) {
            loadedList = Object.entries(raw.by_title).map(([t, val]) => ({
              id: val.content_id,
              title: t,
              tier: val.tier,
              weight: val.weight,
              rarity: val.rarity,
              category: val.category,
              notes: val.notes || ""
            }));
          }

          if (loadedList.length === 0) {
            alert("未能解析出有效的环境权重数组，请确认文件格式。");
            return;
          }

          const map = {};
          loadedList.forEach(item => {
            if (item.id) map[item.id] = item;
            if (item.title) map[item.title] = item;
          });

          environments = environments.map(base => {
            const match = map[base.id] || map[base.title];
            if (match) {
              return {
                ...base,
                tier: match.tier || base.tier,
                weight: match.weight !== undefined ? match.weight : base.weight,
                rarity: match.rarity || base.rarity,
                category: match.category || base.category,
                notes: match.notes !== undefined ? match.notes : base.notes
              };
            }
            return base;
          });

          triggerAutoSave();
          renderStats();
          renderCurrentView();
          showToast(`📥 成功导入 ${loadedList.length} 项环境权重配置！`);
        } catch (err) {
          alert("导入失败，JSON 解析错误: " + err.message);
        }
      };
      reader.readAsText(file, "UTF-8");
      evt.target.value = "";
    }

    function showToast(msg) {
      const t = document.getElementById("toast");
      t.innerText = msg;
      t.style.display = "block";
      setTimeout(() => { t.style.display = "none"; }, 2500);
    }

    window.addEventListener("DOMContentLoaded", initData);
  </script>
</body>
</html>
"""


def build_default_weights_json(environments):
    """构建与投资策略完全一致的标准 JSON 结构"""
    tier_summary = {"T0": 0, "T1": 0, "T2": 0, "T3": 0, "T4": 0, "未评级": 0}
    rarity_summary = {"棱彩": 0, "黄金": 0, "白银": 0}
    category_summary = {}
    by_title = {}

    for item in environments:
        t = item["tier"]
        r = item["rarity"]
        c = item["category"]
        if t in tier_summary:
            tier_summary[t] += 1
        if r in rarity_summary:
            rarity_summary[r] += 1
        category_summary[c] = category_summary.get(c, 0) + 1

        by_title[item["title"]] = {
            "content_id": item["id"],
            "tier": item["tier"],
            "weight": item["weight"],
            "rarity": item["rarity"],
            "category": item["category"],
            "description": item["desc"],
            "icon": item["icon"],
            "notes": item["notes"]
        }

    return {
        "schema_version": "1.0",
        "season": "season_2",
        "export_time": datetime.utcnow().isoformat() + "Z",
        "type": "investment_environments",
        "total_count": len(environments),
        "tier_summary": tier_summary,
        "rarity_summary": rarity_summary,
        "category_summary": category_summary,
        "by_title": by_title,
        "environments": environments
    }


def main():
    print(f"正在读取投资环境源数据: {DATA_FILE}...")
    environments = load_and_clean_environments()
    print(f"成功解析 {len(environments)} 项投资环境。")

    env_json_str = json.dumps(environments, ensure_ascii=False)
    html_content = HTML_TEMPLATE.replace("__ENVIRONMENT_DATA_JSON__", env_json_str)

    # 1. 写入 docs/ 目录
    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"✅ 已生成文档看板: {OUTPUT_HTML} ({len(html_content)} 字节)")

    # 2. 写入 web/templates/ 目录 (供本地 Web 服务直接挂载)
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

    # 4. 生成默认标准投资环境权重 JSON 库
    default_json_data = build_default_weights_json(environments)
    for out_json_path in [OUTPUT_DOCS_JSON, OUTPUT_DATA_JSON]:
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(default_json_data, f, ensure_ascii=False, indent=2)
        print(f"✅ 已生成默认权重库: {out_json_path}")


if __name__ == "__main__":
    main()
