# -*- coding: utf-8 -*-
"""_tuner_generator_base.py - 调参看板生成器共享基座（页面骨架 / 公共 CSS / 通用 JS / 落盘 / CLI 入口）。"""
from __future__ import annotations
import argparse, os, pathlib, sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import save_json, write_text
AUTOCHESS_DIR = pathlib.Path(__file__).resolve().parents[2]
COMMON_CSS = (
    "    :root {\n      --bg: #0b0d13;\n      --panel: #131722;\n      --card-base: #181d2a;\n      --border: #262c3d;\n      --text: #e2e8f0;\n"
    "      --text-muted: #8e9bb0;\n      --primary: #38bdf8;\n      --accent: #a855f7;\n      --success: #22c55e;\n      --warning: #f59e0b;\n      --danger: #ef4444;\n"
    "\n      /* 稀有度专属流光色彩系统 */\n      --prismatic-glow: rgba(168, 85, 247, 0.45);\n      --prismatic-border: rgba(192, 132, 252, 0.55);\n      --gold-glow: rgba(245, 158, 11, 0.4);\n      --gold-border: rgba(251, 191, 36, 0.55);\n"
    "      --silver-glow: rgba(148, 163, 184, 0.28);\n      --silver-border: rgba(203, 213, 225, 0.45);\n    }\n\n    * { box-sizing: border-box; margin: 0; padding: 0; }\n    body {\n"
    "      font-family: -apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, \"Microsoft YaHei\", sans-serif;\n      background-color: var(--bg);\n      color: var(--text);\n      line-height: 1.5;\n      padding: 24px;\n      min-height: 100vh;\n"
    "    }\n\n    .container { max-width: 1680px; margin: 0 auto; }\n\n    /* 顶部导航与操作栏 */\n    header {\n"
    "      background: linear-gradient(135deg, #181d2a 0%, #0f131c 100%);\n      border: 1px solid var(--border);\n      border-radius: 14px;\n      padding: 20px 24px;\n      margin-bottom: 20px;\n      box-shadow: 0 8px 30px rgba(0, 0, 0, 0.45);\n"
    "      display: flex;\n      flex-wrap: wrap;\n      justify-content: space-between;\n      align-items: center;\n      gap: 16px;\n    }\n"
    "\n    .header-title-box h1 {\n      font-size: 22px;\n      font-weight: 700;\n      color: #fff;\n      display: flex;\n"
    "      align-items: center;\n      gap: 10px;\n    }\n    .header-title-box p {\n      font-size: 13px;\n      color: var(--text-muted);\n"
    "      margin-top: 4px;\n    }\n\n    .header-actions {\n      display: flex;\n      align-items: center;\n"
    "      gap: 10px;\n      flex-wrap: wrap;\n    }\n\n    .btn {\n      display: inline-flex;\n"
    "      align-items: center;\n      gap: 6px;\n      padding: 8px 14px;\n      border-radius: 8px;\n      font-size: 13px;\n      font-weight: 600;\n"
    "      cursor: pointer;\n      border: 1px solid transparent;\n      transition: all 0.2s;\n    }\n    .btn-primary { background: #0284c7; color: #fff; border-color: #38bdf8; }\n    .btn-primary:hover { background: #0369a1; box-shadow: 0 0 12px rgba(56, 189, 248, 0.4); }\n"
    "    .btn-success { background: #15803d; color: #fff; border-color: #4ade80; }\n    .btn-success:hover { background: #166534; box-shadow: 0 0 12px rgba(74, 222, 128, 0.4); }\n    .btn-secondary { background: #1e293b; color: var(--text); border-color: #334155; }\n    .btn-secondary:hover { background: #334155; }\n    .btn-warning { background: #b45309; color: #fff; border-color: #f59e0b; }\n    .btn-warning:hover { background: #92400e; }\n"
    "\n    .autosave-pill {\n      font-size: 12px;\n      padding: 4px 10px;\n      border-radius: 20px;\n      background: rgba(34, 197, 94, 0.15);\n"
    "      color: #4ade80;\n      border: 1px solid rgba(34, 197, 94, 0.35);\n      display: flex;\n      align-items: center;\n      gap: 6px;\n    }\n"
    "\n    /* 统计指示条 */\n    .stats-bar {\n      display: grid;\n      grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));\n      gap: 12px;\n"
    "      margin-bottom: 20px;\n    }\n    .stat-card {\n      background: var(--panel);\n      border: 1px solid var(--border);\n      border-radius: 10px;\n"
    "      padding: 12px 14px;\n      text-align: center;\n      cursor: pointer;\n      transition: transform 0.15s, border-color 0.15s;\n    }\n    .stat-card:hover { transform: translateY(-2px); border-color: var(--primary); }\n"
    "    .stat-num { font-size: 22px; font-weight: 700; margin-top: 2px; }\n    .stat-lbl { font-size: 11.5px; color: var(--text-muted); }\n\n    /* 控制与筛选工具栏 */\n    .toolbar {\n      background: var(--panel);\n"
    "      border: 1px solid var(--border);\n      border-radius: 12px;\n      padding: 14px 18px;\n      margin-bottom: 20px;\n      display: flex;\n      flex-direction: column;\n"
    "      gap: 12px;\n    }\n\n    .toolbar-row {\n      display: flex;\n      flex-wrap: wrap;\n"
    "      align-items: center;\n      justify-content: space-between;\n      gap: 12px;\n    }\n\n    .filter-group {\n"
    "      display: flex;\n      align-items: center;\n      flex-wrap: wrap;\n      gap: 10px;\n    }\n\n"
    "    .search-box {\n      position: relative;\n      min-width: 280px;\n      flex: 1;\n      max-width: 420px;\n    }\n"
    "    .search-box input {\n      width: 100%;\n      background: #0d1017;\n      border: 1px solid var(--border);\n      border-radius: 8px;\n      padding: 8px 12px 8px 32px;\n"
    "      color: #fff;\n      font-size: 13px;\n      outline: none;\n      transition: border-color 0.2s;\n    }\n    .search-box input:focus { border-color: var(--primary); }\n"
    "    .search-icon {\n      position: absolute;\n      left: 10px;\n      top: 50%;\n      transform: translateY(-50%);\n      color: var(--text-muted);\n"
    "      font-size: 14px;\n      pointer-events: none;\n    }\n\n    .filter-btn-group {\n      display: flex;\n"
    "      background: #0d1017;\n      border: 1px solid var(--border);\n      border-radius: 8px;\n      padding: 3px;\n      gap: 2px;\n      flex-wrap: wrap;\n"
    "    }\n    .filter-btn {\n      background: transparent;\n      border: none;\n      color: var(--text-muted);\n      padding: 5px 11px;\n"
    "      border-radius: 6px;\n      font-size: 12.5px;\n      font-weight: 600;\n      cursor: pointer;\n      transition: all 0.15s;\n    }\n"
    "    .filter-btn:hover { color: #fff; }\n    .filter-btn.active {\n      background: #252e42;\n      color: #fff;\n      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.3);\n    }\n"
    "    .filter-btn.active.prismatic { background: linear-gradient(135deg, #7e22ce, #0284c7); color: #fff; }\n    .filter-btn.active.gold { background: linear-gradient(135deg, #d97706, #b45309); color: #fff; }\n    .filter-btn.active.silver { background: linear-gradient(135deg, #475569, #334155); color: #fff; }\n\n    .view-switch {\n      display: flex;\n"
    "      background: #0d1017;\n      border: 1px solid var(--border);\n      border-radius: 8px;\n      padding: 3px;\n    }\n    .view-btn {\n"
    "      background: transparent;\n      border: none;\n      color: var(--text-muted);\n      padding: 6px 14px;\n      border-radius: 6px;\n      font-size: 13px;\n"
    "      font-weight: 600;\n      cursor: pointer;\n      display: flex;\n      align-items: center;\n      gap: 6px;\n      transition: all 0.15s;\n"
    "    }\n    .view-btn.active {\n      background: #38bdf8;\n      color: #0b0d13;\n      font-weight: 700;\n    }\n"
    "\n    /* ================================================================= */\n    /* 视图 1：卡牌网格视图 (Card Grid View)                            */\n    /* ================================================================= */\n    .card-grid {\n      display: grid;\n"
    "      grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));\n      gap: 16px;\n    }\n\n    .environment-card {\n      border-radius: 12px;\n"
    "      padding: 16px;\n      display: flex;\n      flex-direction: column;\n      justify-content: space-between;\n      position: relative;\n      transition: transform 0.2s, box-shadow 0.2s, border-color 0.2s;\n"
    "    }\n    .environment-card:hover {\n      transform: translateY(-3px);\n    }\n\n    /* 棱彩品质背景与流光效果 */\n"
    "    .card-prismatic {\n      background: linear-gradient(135deg, rgba(88, 28, 135, 0.45) 0%, rgba(126, 34, 206, 0.35) 50%, rgba(6, 182, 212, 0.3) 100%);\n      border: 1px solid var(--prismatic-border);\n      box-shadow: 0 4px 18px -2px rgba(168, 85, 247, 0.18);\n    }\n    .card-prismatic:hover {\n"
    "      border-color: rgba(216, 180, 254, 0.85);\n      box-shadow: 0 8px 30px -2px rgba(168, 85, 247, 0.4);\n    }\n\n    /* 黄金品质背景与流光效果 */\n    .card-gold {\n"
    "      background: linear-gradient(135deg, rgba(120, 53, 15, 0.45) 0%, rgba(180, 83, 9, 0.35) 50%, rgba(245, 158, 11, 0.25) 100%);\n      border: 1px solid var(--gold-border);\n      box-shadow: 0 4px 18px -2px rgba(245, 158, 11, 0.18);\n    }\n    .card-gold:hover {\n      border-color: rgba(252, 211, 77, 0.85);\n"
    "      box-shadow: 0 8px 30px -2px rgba(245, 158, 11, 0.4);\n    }\n\n    /* 白银品质背景与流光效果 */\n    .card-silver {\n      background: linear-gradient(135deg, rgba(30, 41, 59, 0.55) 0%, rgba(51, 65, 100, 0.45) 50%, rgba(100, 116, 139, 0.25) 100%);\n"
    "      border: 1px solid var(--silver-border);\n      box-shadow: 0 4px 18px -2px rgba(148, 163, 184, 0.15);\n    }\n    .card-silver:hover {\n      border-color: rgba(226, 232, 240, 0.85);\n      box-shadow: 0 8px 30px -2px rgba(148, 163, 184, 0.35);\n"
    "    }\n\n    .card-header {\n      display: flex;\n      align-items: flex-start;\n      gap: 12px;\n"
    "      margin-bottom: 10px;\n    }\n    .card-icon-box {\n      width: 52px;\n      height: 52px;\n      min-width: 52px;\n"
    "      border-radius: 8px;\n      background: #0f1118;\n      border: 1px solid rgba(255, 255, 255, 0.15);\n      display: flex;\n      align-items: center;\n      justify-content: center;\n"
    "      overflow: hidden;\n      box-shadow: 0 2px 8px rgba(0, 0, 0, 0.5);\n    }\n    .card-icon {\n      width: 100%;\n      height: 100%;\n"
    "      object-fit: cover;\n    }\n    .card-icon-fallback {\n      font-size: 22px;\n      display: none;\n    }\n"
    "\n    .card-title-meta {\n      flex: 1;\n      min-width: 0;\n    }\n    .card-title-row {\n"
    "      display: flex;\n      align-items: center;\n      justify-content: space-between;\n      gap: 8px;\n    }\n    .card-title {\n"
    "      font-size: 16px;\n      font-weight: 700;\n      color: #fff;\n      white-space: nowrap;\n      overflow: hidden;\n      text-overflow: ellipsis;\n"
    "    }\n    .card-meta-row {\n      display: flex;\n      align-items: center;\n      gap: 6px;\n      margin-top: 4px;\n"
    "      flex-wrap: wrap;\n    }\n\n    .badge-category {\n      font-size: 11px;\n      font-weight: 600;\n"
    "      padding: 1px 6px;\n      border-radius: 4px;\n      background: rgba(14, 165, 233, 0.2);\n      color: #38bdf8;\n      border: 1px solid rgba(56, 189, 248, 0.35);\n    }\n"
    "\n    /* 属性切换选择器 (棱彩/黄金/白银) */\n    .rarity-pill-group {\n      display: inline-flex;\n      background: rgba(0, 0, 0, 0.4);\n      border: 1px solid rgba(255, 255, 255, 0.15);\n"
    "      border-radius: 6px;\n      padding: 1px;\n      gap: 1px;\n    }\n    .rarity-pill {\n      font-size: 11px;\n"
    "      font-weight: 700;\n      padding: 1px 6px;\n      border-radius: 4px;\n      cursor: pointer;\n      color: var(--text-muted);\n      border: none;\n"
    "      background: transparent;\n      transition: all 0.15s;\n    }\n    .rarity-pill:hover { color: #fff; }\n    .rarity-pill.active.prismatic { background: #9333ea; color: #fff; }\n    .rarity-pill.active.gold { background: #d97706; color: #fff; }\n"
    "    .rarity-pill.active.silver { background: #64748b; color: #fff; }\n\n    .card-body {\n      font-size: 13px;\n      color: #cbd5e1;\n      line-height: 1.55;\n"
    "      margin-bottom: 14px;\n      background: rgba(10, 14, 22, 0.4);\n      padding: 10px 12px;\n      border-radius: 8px;\n      border: 1px solid rgba(255, 255, 255, 0.05);\n      flex: 1;\n"
    "      word-break: break-word;\n    }\n\n    /* 卡片底部操作与 T 度按钮 */\n    .card-footer {\n      background: rgba(10, 14, 22, 0.65);\n"
    "      border: 1px solid rgba(255, 255, 255, 0.08);\n      border-radius: 8px;\n      padding: 10px 12px;\n      display: flex;\n      flex-direction: column;\n      gap: 8px;\n"
    "    }\n\n    .tier-button-group {\n      display: flex;\n      gap: 4px;\n      align-items: center;\n"
    "    }\n    .tier-btn {\n      flex: 1;\n      padding: 5px 0;\n      text-align: center;\n      border-radius: 6px;\n"
    "      font-size: 12px;\n      font-weight: 700;\n      cursor: pointer;\n      border: 1px solid #334155;\n      background: #1e293b;\n      color: #94a3b8;\n"
    "      transition: all 0.15s;\n    }\n    .tier-btn:hover { border-color: #64748b; color: #fff; }\n\n    .tier-btn.active.t0 { background: #ef4444; color: #fff; border-color: #f87171; box-shadow: 0 0 8px rgba(239, 68, 68, 0.5); }\n    .tier-btn.active.t1 { background: #f97316; color: #fff; border-color: #fb923c; box-shadow: 0 0 8px rgba(249, 115, 22, 0.5); }\n"
    "    .tier-btn.active.t2 { background: #a855f7; color: #fff; border-color: #c084fc; box-shadow: 0 0 8px rgba(168, 85, 247, 0.5); }\n    .tier-btn.active.t3 { background: #0ea5e9; color: #fff; border-color: #38bdf8; box-shadow: 0 0 8px rgba(14, 165, 233, 0.5); }\n    .tier-btn.active.t4 { background: #64748b; color: #fff; border-color: #94a3b8; }\n    .tier-btn.active.tun { background: #334155; color: #cbd5e1; border-color: #64748b; }\n\n    .weight-row {\n"
    "      display: flex;\n      align-items: center;\n      justify-content: space-between;\n      gap: 10px;\n    }\n    .weight-label {\n"
    "      font-size: 12px;\n      color: var(--text-muted);\n      font-weight: 600;\n    }\n    .weight-control {\n      display: flex;\n"
    "      align-items: center;\n      gap: 6px;\n    }\n    .weight-input {\n      width: 64px;\n      background: #090c12;\n"
    "      border: 1px solid #334155;\n      border-radius: 6px;\n      padding: 4px 6px;\n      text-align: center;\n      color: #38bdf8;\n      font-size: 13px;\n"
    "      font-weight: 700;\n      outline: none;\n    }\n    .weight-input:focus { border-color: #38bdf8; }\n    .weight-stepper {\n      background: #1e293b;\n"
    "      border: 1px solid #334155;\n      color: #cbd5e1;\n      border-radius: 4px;\n      width: 24px;\n      height: 24px;\n      display: flex;\n"
    "      align-items: center;\n      justify-content: center;\n      cursor: pointer;\n      font-weight: bold;\n    }\n    .weight-stepper:hover { background: #334155; color: #fff; }\n"
    "\n    /* ================================================================= */\n    /* 视图 2：可编辑权重赋值表格 (Table View)                          */\n    /* ================================================================= */\n    .table-container {\n      background: var(--panel);\n"
    "      border: 1px solid var(--border);\n      border-radius: 12px;\n      overflow-x: auto;\n    }\n    table {\n      width: 100%;\n"
    "      border-collapse: collapse;\n      font-size: 13px;\n      text-align: left;\n    }\n    th, td {\n      padding: 10px 14px;\n"
    "      border-bottom: 1px solid var(--border);\n      vertical-align: middle;\n    }\n    th {\n      background: #0d1017;\n      color: var(--text-muted);\n"
    "      font-weight: 600;\n      font-size: 12px;\n      text-transform: uppercase;\n      position: sticky;\n      top: 0;\n      z-index: 10;\n"
    "    }\n    tr:hover { background-color: rgba(255, 255, 255, 0.03); }\n\n    .tbl-prismatic { background: rgba(168, 85, 247, 0.05); }\n    .tbl-gold { background: rgba(245, 158, 11, 0.05); }\n    .tbl-silver { background: rgba(148, 163, 184, 0.03); }\n"
    "\n    .tbl-thumb {\n      width: 40px;\n      height: 40px;\n      border-radius: 6px;\n      background: #090c12;\n"
    "      border: 1px solid rgba(255, 255, 255, 0.1);\n      object-fit: cover;\n    }\n    .tbl-title { font-weight: 700; color: #fff; font-size: 14px; }\n    .tbl-desc { color: #94a3b8; font-size: 12.5px; max-width: 480px; line-height: 1.45; }\n\n"
    "    .tbl-select-tier, .tbl-select-rarity {\n      background: #0d1017;\n      border: 1px solid #334155;\n      color: #fff;\n      padding: 5px 8px;\n      border-radius: 6px;\n"
    "      font-size: 12.5px;\n      font-weight: 700;\n      outline: none;\n    }\n    .tbl-notes-input {\n      background: #0d1017;\n"
    "      border: 1px solid #334155;\n      color: #cbd5e1;\n      padding: 4px 8px;\n      border-radius: 6px;\n      font-size: 12px;\n      width: 100%;\n"
    "      min-width: 140px;\n    }\n\n    /* ================================================================= */\n    /* 视图 3：T 度看板视图 (Tier Board View)                           */\n    /* ================================================================= */\n"
    "    .tier-board {\n      display: flex;\n      flex-direction: column;\n      gap: 12px;\n    }\n    .tier-row {\n"
    "      display: flex;\n      background: var(--panel);\n      border: 1px solid var(--border);\n      border-radius: 10px;\n      overflow: hidden;\n      min-height: 110px;\n"
    "    }\n    .tier-header {\n      width: 110px;\n      min-width: 110px;\n      display: flex;\n      flex-direction: column;\n"
    "      align-items: center;\n      justify-content: center;\n      font-weight: 800;\n      font-size: 26px;\n      padding: 10px;\n      text-align: center;\n"
    "      border-right: 1px solid var(--border);\n    }\n    .tier-desc-lbl { font-size: 11px; font-weight: 600; opacity: 0.85; margin-top: 2px; }\n\n    .tier-t0-hdr { background: linear-gradient(135deg, #ef4444, #991b1b); color: #fff; }\n    .tier-t1-hdr { background: linear-gradient(135deg, #f97316, #c2410c); color: #fff; }\n"
    "    .tier-t2-hdr { background: linear-gradient(135deg, #a855f7, #6b21a8); color: #fff; }\n    .tier-t3-hdr { background: linear-gradient(135deg, #0ea5e9, #0369a1); color: #fff; }\n    .tier-t4-hdr { background: linear-gradient(135deg, #64748b, #334155); color: #fff; }\n    .tier-tun-hdr { background: linear-gradient(135deg, #1e293b, #0f172a); color: #94a3b8; }\n\n    .tier-cards-container {\n"
    "      flex: 1;\n      padding: 10px 14px;\n      display: flex;\n      flex-wrap: wrap;\n      gap: 8px;\n      align-items: center;\n"
    "      background: #0d1017;\n    }\n    .tier-chip {\n      display: flex;\n      align-items: center;\n      gap: 6px;\n"
    "      padding: 5px 10px;\n      border-radius: 8px;\n      border: 1px solid #334155;\n      background: #181d2a;\n      cursor: pointer;\n      transition: all 0.15s;\n"
    "    }\n    .tier-chip:hover { transform: scale(1.04); border-color: var(--primary); }\n    .tier-chip-thumb { width: 24px; height: 24px; border-radius: 4px; object-fit: cover; }\n    .tier-chip-title { font-size: 12.5px; font-weight: 600; color: #fff; }\n    .tier-chip-rarity { font-size: 10px; padding: 1px 4px; border-radius: 3px; font-weight: 700; }\n    .tier-chip-rarity.prismatic { background: rgba(168, 85, 247, 0.25); color: #c084fc; border: 1px solid #c084fc; }\n"
    "    .tier-chip-rarity.gold { background: rgba(245, 158, 11, 0.25); color: #fde047; border: 1px solid #facc15; }\n    .tier-chip-rarity.silver { background: rgba(148, 163, 184, 0.25); color: #cbd5e1; border: 1px solid #94a3b8; }\n    .tier-chip-weight { font-size: 11px; color: #38bdf8; font-weight: 700; background: rgba(56, 189, 248, 0.15); padding: 1px 4px; border-radius: 4px; }\n\n    /* 浮动提示 Toast */\n    #toast {\n"
    "      position: fixed;\n      bottom: 24px;\n      right: 24px;\n      background: #0f172a;\n      border: 1px solid #38bdf8;\n      color: #fff;\n"
    "      padding: 12px 20px;\n      border-radius: 10px;\n      font-size: 13.5px;\n      font-weight: 600;\n      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.6);\n      display: none;\n"
    "      z-index: 1000;\n      animation: fadeIn 0.2s ease-out;\n    }\n    @keyframes fadeIn {\n      from { opacity: 0; transform: translateY(10px); }\n      to { opacity: 1; transform: translateY(0); }\n"
    "    }\n\n    /* 模态弹窗 */\n    .modal-overlay {\n      position: fixed;\n      top: 0; left: 0; right: 0; bottom: 0;\n"
    "      background: rgba(0, 0, 0, 0.75);\n      backdrop-filter: blur(4px);\n      display: none;\n      align-items: center;\n      justify-content: center;\n      z-index: 999;\n"
    "      padding: 20px;\n    }\n    .modal-content {\n      background: #131722;\n      border: 1px solid var(--border);\n      border-radius: 14px;\n"
    "      width: 100%;\n      max-width: 800px;\n      max-height: 85vh;\n      display: flex;\n      flex-direction: column;\n      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.7);\n"
    "    }\n    .modal-header {\n      padding: 16px 20px;\n      border-bottom: 1px solid var(--border);\n      display: flex;\n      justify-content: space-between;\n"
    "      align-items: center;\n    }\n    .modal-body {\n      padding: 16px 20px;\n      overflow-y: auto;\n      flex: 1;\n"
    "    }\n    .modal-footer {\n      padding: 14px 20px;\n      border-top: 1px solid var(--border);\n      display: flex;\n      justify-content: flex-end;\n"
    "      gap: 10px;\n    }\n    textarea.json-preview {\n      width: 100%;\n      height: 380px;\n      background: #090c12;\n"
    "      border: 1px solid var(--border);\n      border-radius: 8px;\n      color: #38bdf8;\n      font-family: Consolas, Monaco, monospace;\n      font-size: 12px;\n      padding: 12px;\n"
    "      outline: none;\n      resize: vertical;\n    }"
)
DOCUMENT_TEMPLATE = (
    "<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<head>\n  <meta charset=\"UTF-8\">\n  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n  <title>__TITLE__</title>\n"
    "  <style>\n__CSS__\n  </style>\n</head>\n<body>\n  <div class=\"container\">\n"
    "__CONTAINER__\n  </div>\n\n  <!-- Toast 提示条 -->\n  <div id=\"toast\"></div>\n\n"
    "__MODAL__\n\n__DATA_SCRIPT__</body>\n</html>\n"
)
HEADER_TEMPLATE = (
    "    <!-- 头部区域 -->\n    <header>\n      <div class=\"header-title-box\">\n        __TITLE__\n        __SUBTITLE__\n      </div>\n"
    "      <div class=\"header-actions\">\n        <div class=\"autosave-pill\" id=\"autosave-status\">\n          <span style=\"display:inline-block; width:8px; height:8px; border-radius:50%; background:#4ade80;\"></span>\n          自动保存就绪\n        </div>\n        <button class=\"btn btn-primary\" onclick=\"exportJsonFile()\">\n"
    "          💾 导出保存 JSON\n        </button>\n        <button class=\"btn btn-secondary\" onclick=\"openJsonModal()\">\n          👁️ 预览/复制 JSON\n        </button>\n        <button class=\"btn btn-secondary\" onclick=\"document.getElementById('import-file-input').click()\">\n"
    "          📥 导入配置 JSON\n        </button>\n        <input type=\"file\" id=\"import-file-input\" style=\"display:none;\" accept=\".json\" onchange=\"importJsonFile(event)\">\n        <button class=\"btn btn-secondary\" onclick=\"applyPresetRarityWeights()\" title=\"根据品质快速设置基准权重\">\n          ⚡ 品质基准预设\n        </button>\n"
    "        <button class=\"btn btn-warning\" onclick=\"resetAllWeights()\">\n          ♻️ 重置\n        </button>\n      </div>\n    </header>"
)
STATS_BAR = "    <!-- 统计指示条 -->\n    <div class=\"stats-bar\" id=\"stats-bar\">\n      <!-- 动态渲染 -->\n    </div>"
VIEW_CONTAINERS = (
    "    <!-- 视图容器 -->\n    <main>\n      <!-- 1. 卡牌视图 -->\n      <div id=\"view-cards-container\" class=\"card-grid\"></div>\n\n      <!-- 2. 表格视图 -->\n"
    "      <div id=\"view-table-container\" class=\"table-container\" style=\"display:none;\"></div>\n\n      <!-- 3. T度看板视图 -->\n      <div id=\"view-tierboard-container\" class=\"tier-board\" style=\"display:none;\"></div>\n    </main>"
)
JSON_MODAL_TEMPLATE = (
    "  <!-- JSON 预览与复制模态弹窗 -->\n  <div class=\"modal-overlay\" id=\"json-modal\">\n    <div class=\"modal-content\">\n      <div class=\"modal-header\">\n        <h3 style=\"color:#fff; font-size:16px;\">__MODAL_TITLE__</h3>\n        <button onclick=\"closeJsonModal()\" style=\"background:transparent; border:none; color:#94a3b8; font-size:20px; cursor:pointer;\">&times;</button>\n"
    "      </div>\n      <div class=\"modal-body\">\n        <p style=\"font-size:12.5px; color:var(--text-muted); margin-bottom:10px;\">\n          __MODAL_DESC__\n        </p>\n        <textarea id=\"json-textarea\" class=\"json-preview\" readonly></textarea>\n"
    "      </div>\n      <div class=\"modal-footer\">\n        <button class=\"btn btn-secondary\" onclick=\"closeJsonModal()\">关闭</button>\n        <button class=\"btn btn-primary\" onclick=\"copyJsonText()\">复制到剪贴板</button>\n        <button class=\"btn btn-success\" onclick=\"exportJsonFile()\">下载文件</button>\n      </div>\n"
    "    </div>\n  </div>"
)
TUNER_JS_KERNEL = (
    "    // =================================================================\n    // 共享运行时（由 autochess/tools/tuners/_tuner_generator_base.py 注入）\n    // 依赖本脚本声明的 TUNER 配置：items() / buildPayload() / meta(item)\n    // =================================================================\n    function findTunerItem(id) {\n      return TUNER.items().find((it) => it.id === id);\n"
    "    }\n\n    function showToast(msg) {\n      const t = document.getElementById(\"toast\");\n      t.innerText = msg;\n      t.style.display = \"block\";\n"
    "      setTimeout(() => { t.style.display = \"none\"; }, 2500);\n    }\n\n    function closeJsonModal() {\n      document.getElementById(\"json-modal\").style.display = \"none\";\n    }\n"
    "\n    function openJsonModal() {\n      const payload = TUNER.buildPayload();\n      document.getElementById(\"json-textarea\").value = JSON.stringify(payload, null, 2);\n      document.getElementById(\"json-modal\").style.display = \"flex\";\n    }\n"
    "\n    function copyJsonText() {\n      const area = document.getElementById(\"json-textarea\");\n      area.select();\n      navigator.clipboard.writeText(area.value).then(() => {\n        showToast(\"📋 JSON 文本已复制到剪贴板！\");\n"
    "      }).catch(() => {\n        document.execCommand(\"copy\");\n        showToast(\"📋 JSON 文本已复制！\");\n      });\n    }\n\n"
    "    // 字段编辑：T 度 / 权重 / 备注（卡片与表格视图共用）\n    function setCardTier(id, newTier) {\n      const item = findTunerItem(id);\n      if (!item) return;\n\n      item.tier = newTier;\n"
    "\n      // 联动设置建议初始权重\n      if (newTier === \"T0\" && item.weight < 90) item.weight = 100;\n      else if (newTier === \"T1\" && (item.weight < 70 || item.weight > 89)) item.weight = 80;\n      else if (newTier === \"T2\" && (item.weight < 50 || item.weight > 69)) item.weight = 60;\n      else if (newTier === \"T3\" && (item.weight < 30 || item.weight > 49)) item.weight = 40;\n"
    "      else if (newTier === \"T4\" && item.weight > 29) item.weight = 10;\n      else if (newTier === \"未评级\") item.weight = 50;\n\n      triggerAutoSave();\n      renderStats();\n      renderCurrentView();\n"
    "    }\n\n    function onCardWeightChange(id, val) {\n      const item = findTunerItem(id);\n      if (!item) return;\n      let w = parseInt(val) || 0;\n"
    "      w = Math.max(0, Math.min(100, w));\n      item.weight = w;\n      triggerAutoSave();\n      renderCurrentView();\n    }\n\n"
    "    function stepCardWeight(id, delta) {\n      const item = findTunerItem(id);\n      if (!item) return;\n      let w = (parseInt(item.weight) || 0) + delta;\n      w = Math.max(0, Math.min(100, w));\n      item.weight = w;\n"
    "      triggerAutoSave();\n      renderCurrentView();\n    }\n\n    function onCardNotesChange(id, val) {\n      const item = findTunerItem(id);\n"
    "      if (!item) return;\n      item.notes = val.trim();\n      triggerAutoSave();\n    }\n\n    function promptEditCard(id) {\n"
    "      const item = findTunerItem(id);\n      if (!item) return;\n      const newTier = prompt(`【${item.title}】(${TUNER.meta(item)})\\n当前T度: ${item.tier} | 权重: ${item.weight}\\n请输入新的T度 (T0/T1/T2/T3/T4/未评级):`, item.tier);\n      if (newTier && [\"T0\",\"T1\",\"T2\",\"T3\",\"T4\",\"未评级\"].includes(newTier.trim().toUpperCase())) {\n        setCardTier(id, newTier.trim().toUpperCase());\n      }\n"
    "    }"
)
def artifact_path(filename: str) -> Path | None:
    raw = os.environ.get("ANTIGRAVITY_ARTIFACT_DIR")
    if raw and Path(raw).exists(): return Path(raw) / filename
    return None
def render_header(*, title_html: str, subtitle_html: str) -> str:
    return HEADER_TEMPLATE.replace("__TITLE__", title_html).replace("__SUBTITLE__", subtitle_html)
def render_json_modal(*, title_html: str, desc_html: str) -> str:
    return JSON_MODAL_TEMPLATE.replace("__MODAL_TITLE__", title_html).replace("__MODAL_DESC__", desc_html)
def render_container(*, header_html: str, toolbar_html: str) -> str:
    return "\n\n".join([header_html, STATS_BAR, toolbar_html, VIEW_CONTAINERS])
def render_document(*, title: str, container_html: str, modal_html: str, script_js: str, css_extra: str = "", data_block: str = "") -> str:
    css = COMMON_CSS if not css_extra else f"{COMMON_CSS}\n{css_extra}"
    data_script = "  <!-- 嵌入原始数据 -->\n" + data_block + "  <script>\n" + script_js + "\n  </script>\n"
    return DOCUMENT_TEMPLATE.replace("__TITLE__", title).replace("__CSS__", css).replace("__CONTAINER__", container_html).replace("__MODAL__", modal_html).replace("__DATA_SCRIPT__", data_script)
def write_html(html: str, *, docs_path: Path, web_path: Path | None = None, artifact: Path | None = None) -> list[Path]:
    written: list[Path] = []
    write_text(docs_path, html)
    written.append(docs_path)
    print(f"✅ 已生成文档看板: {docs_path} ({len(html)} 字节)")
    if web_path is not None:
        write_text(web_path, html)
        written.append(web_path)
        print(f"✅ 已同步至 Web 看板模板: {web_path}")
    if artifact is not None:
        try:
            write_text(artifact, html)
            written.append(artifact)
            print(f"✅ 已同步至 Artifact 目录: {artifact}")
        except Exception as exc:  # 产物目录不可写不应中断主产物
            print(f"⚠️ 同步至 Artifact 目录失败: {exc}")
    return written
def write_json(payload: Mapping[str, Any], paths: Iterable[Path]) -> list[Path]:
    written: list[Path] = []
    for path in paths:
        save_json(path, payload, indent=2)
        written.append(path)
        print(f"✅ 已生成默认权重库: {path}")
    return written
def build_parser(*, description: str, prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="只构建 HTML 并打印体积摘要，不写入任何文件（默认写出 docs / web/templates 等产物）")
    return parser
def run_cli(*, description: str, program: str, build: Callable[[], Any], publish: Callable[[Any], Any], argv: Sequence[str] | None = None) -> int:
    parser = build_parser(description=description, prog=program)
    args = parser.parse_args(argv)
    result = build()
    if args.dry_run:
        html = result[0] if isinstance(result, tuple) else result
        size = len(html) if isinstance(html, str) else 0
        print(f"🧪 dry-run: 已构建 {size} 字节 HTML，未写入任何文件。")
        return 0
    publish(result)
    return 0
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=Path(__file__).name, description="调参看板共享基座（无独立产物）；两个入口见 generate_environment_tuner.py / generate_strategy_tuner.py")
    parser.add_argument("--summary", action="store_true", help="打印共享件的行数规模")
    args = parser.parse_args(argv)
    print("共享基座：_tuner_generator_base.py")
    print(f"  COMMON_CSS         {len(COMMON_CSS.splitlines())} 行（两站共用样式）")
    print(f"  DOCUMENT_TEMPLATE  {len(DOCUMENT_TEMPLATE.splitlines())} 行（页面骨架）")
    print(f"  TUNER_JS_KERNEL    {len(TUNER_JS_KERNEL.splitlines())} 行（通用交互）")
    print("  入口：generate_environment_tuner.py / generate_strategy_tuner.py")
    if args.summary: print("  write_html / write_json / run_cli / render_* 为共享 API")
    return 0
if __name__ == "__main__":
    sys.exit(main())
