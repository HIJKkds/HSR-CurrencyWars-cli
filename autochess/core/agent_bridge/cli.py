# -*- coding: utf-8 -*-
"""
core/agent_bridge/cli.py - 货币战争（Currency Wars）CLI 插件主入口

设计原则：
- stdout 严格仅输出 UTF-8 JSON（便于任何 Agent / 脚本直接解析）；所有诊断日志输出至 stderr。
- 支持常驻 daemon 模式（`cw daemon start` -> 后续 `cw observe` / `cw act` < 150ms 零冷启动）与 `--direct` 单次直连模式。
- Agent 只做决策，视觉识别、状态结构化与拟人键鼠操控全部由本 CLI 封装执行。
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.agent_bridge.daemon import (
    BridgeDaemonServer,
    BridgeHttpClient,
    get_overlay_status,
    read_daemon_state,
    spawn_daemon_background,
    spawn_overlay_background,
    stop_daemon_gracefully,
    stop_overlay_process,
)
from core.agent_bridge.overlay_feed import push_file_feed_fallback
from core.agent_bridge.protocol import DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT
from core.agent_bridge.runtime import CurrencyWarsBridge
from core.infra.action import ClickMode


def _configure_stderr_logging(verbose: bool = False, log_file: Optional[str] = None) -> None:
    level = logging.INFO if verbose else logging.WARNING
    handlers: List[logging.Handler] = []
    if log_file:
        lp = Path(log_file)
        lp.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(str(lp), mode="a", encoding="utf-8"))
        level = logging.INFO
    else:
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(
        level=level,
        handlers=handlers,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )


def _emit_json(payload: Dict[str, Any], *, pretty: bool = False) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    if pretty:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(payload, ensure_ascii=False))


def _resolve_endpoint(args: argparse.Namespace) -> tuple[str, int]:
    host = getattr(args, "host", None)
    port = getattr(args, "port", None)
    if host is None or port is None:
        st = read_daemon_state() or {}
        if host is None:
            host = str(st.get("host") or DEFAULT_DAEMON_HOST)
        if port is None:
            port = int(st.get("port") or DEFAULT_DAEMON_PORT)
    return str(host), int(port)


def _try_daemon_client(args: argparse.Namespace) -> Optional[BridgeHttpClient]:
    if getattr(args, "direct", False):
        return None
    host, port = _resolve_endpoint(args)
    client = BridgeHttpClient(host=host, port=port)
    if client.health(timeout_s=0.6) is not None:
        return client
    return None


class _CliUsageError(Exception):
    """CLI 参数解析错误，供主入口统一转换为纯 UTF-8 JSON 错误回执。"""


class _JsonArgumentParser(argparse.ArgumentParser):
    """覆盖默认 stderr 纯文本退出，抛出可控异常以便 stdout 严格保持 JSON 协议。"""

    def error(self, message: str) -> None:
        raise _CliUsageError(message)


def _add_daemon_start_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dry-run", action="store_true", help="以安全演练模式启动（不发送真实键鼠输入，默认不触发 UAC）")
    parser.add_argument("--no-foreground-guard", action="store_true", help="关闭前台窗口校验")
    parser.add_argument("--device", default=None, help="推理设备（auto / cuda / cpu）")
    parser.add_argument("--click-mode", default="physical", choices=["physical", "fast_restore", "background_msg"])
    parser.add_argument("--capture-mode", default="on_demand", choices=["on_demand", "stream"], help="CLI 截屏模式：on_demand=按需单帧低开销（默认），stream=低频常驻流")
    parser.add_argument("--capture-fps", type=float, default=2.0, help="低频流模式下的截屏帧率上限（默认 2.0 FPS）")
    parser.add_argument("--capture-interval", type=float, default=0.35, help="连续实时截屏最小间隔秒数（默认 0.35s，降低 DWM/GDI 占用）")
    parser.add_argument("--lazy-vision", action="store_true", help="延迟到首次 observe 时再加载视觉模型")
    parser.add_argument("--elevate", dest="elevated", action="store_true", default=None, help="强制通过 Windows UAC 以管理员权限启动守护进程")
    parser.add_argument("--no-elevate", dest="elevated", action="store_false", help="禁用 UAC 提权，以当前普通权限启动守护进程")
    parser.add_argument("--overlay", dest="overlay", action="store_true", default=True, help="随游戏自动维护置顶 Agent 思维悬浮窗（默认开启）")
    parser.add_argument("--no-overlay", dest="overlay", action="store_false", help="关闭自动悬浮窗跟随")
    parser.add_argument("--log-file", default=None, help="前台守护进程日志文件路径（内部使用）")
    parser.add_argument("--foreground", action="store_true", help="在前台阻塞运行（默认后台守护启动）")
    parser.add_argument("--wait-ready", type=float, default=40.0, help="后台启动等待就绪超时秒数")


def _build_parser() -> argparse.ArgumentParser:
    p = _JsonArgumentParser(
        prog="cw",
        description="崩坏：星穹铁道「货币战争」视觉感知与拟人操控 CLI 插件（Agent 决策层专用接口）",
    )
    p.add_argument("--host", default=None, help=f"守护进程地址（默认 {DEFAULT_DAEMON_HOST}）")
    p.add_argument("--port", type=int, default=None, help=f"守护进程端口（默认 {DEFAULT_DAEMON_PORT}）")
    p.add_argument("--direct", action="store_true", default=False, help="跳过常驻守护进程，直接在当前进程执行（适合离线单图测试）")
    p.add_argument("--pretty", action="store_true", default=False, help="格式化缩进输出 JSON")
    p.add_argument("--verbose", action="store_true", default=False, help="向 stderr 输出详细诊断日志")

    # 子命令共享父解析器（使用 SUPPRESS 避免覆盖前置参数，实现全局/动作参数前后置皆可）
    global_sub = _JsonArgumentParser(add_help=False)
    global_sub.add_argument("--host", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    global_sub.add_argument("--port", type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    global_sub.add_argument("--direct", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    global_sub.add_argument("--pretty", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    global_sub.add_argument("--verbose", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    act_sub_parent = _JsonArgumentParser(add_help=False)
    act_sub_parent.add_argument("--dry-run", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    act_sub_parent.add_argument("--observe-after", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    act_sub_parent.add_argument("--observe-delay", type=float, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    act_sub_parent.add_argument("--observe-with-hints", "--with-hints", dest="observe_with_hints", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    act_sub_parent.add_argument("--observe-compact", "--compact", dest="observe_compact", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    act_sub_parent.add_argument("--observe-full", dest="observe_compact", action="store_false", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    act_sub_parent.add_argument("--observe-fields", dest="observe_fields", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    act_sub_parent.add_argument("--thought", "--thinking", dest="thought", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    act_sub_parent.add_argument("--next-plan", "--plan", dest="next_plan", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    act_sub_parent.add_argument("--output", dest="output_text", default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    sub = p.add_subparsers(dest="command", required=True)

    # 1. daemon
    p_daemon = sub.add_parser("daemon", parents=[global_sub], help="管理常驻视觉+操控后台守护进程（避免每次冷启动加载模型）")
    sub_d = p_daemon.add_subparsers(dest="daemon_cmd", required=True)

    p_ds = sub_d.add_parser("start", parents=[global_sub], help="启动常驻守护进程（实机模式默认通过 Windows UAC 提权为管理员）")
    _add_daemon_start_args(p_ds)

    p_dr = sub_d.add_parser("restart", parents=[global_sub], help="优雅重启常驻守护进程（先停旧实例再按新参数启动）")
    _add_daemon_start_args(p_dr)

    sub_d.add_parser("status", parents=[global_sub], help="查看常驻守护进程状态")
    sub_d.add_parser("stop", parents=[global_sub], help="停止常驻守护进程")

    # 2. status / config
    p_st = sub.add_parser("status", parents=[global_sub], help="查询游戏窗口、捕获状态、视觉模型与权限状态")
    p_st.add_argument("--lite", action="store_true", help="精简状态输出（仅窗口存在/前台、管理员、演练与守护进程状态）")

    p_cfg = sub.add_parser("config", parents=[global_sub], help="动态修改运行中守护进程的安全/操控配置")
    p_cfg.add_argument("--dry-run", choices=["true", "false"], default=None)
    p_cfg.add_argument("--require-foreground", choices=["true", "false"], default=None)
    p_cfg.add_argument("--click-mode", choices=["physical", "fast_restore", "background_msg"], default=None)
    p_cfg.add_argument("--capture-mode", choices=["on_demand", "stream"], default=None)
    p_cfg.add_argument("--capture-fps", type=float, default=None)
    p_cfg.add_argument("--capture-interval", type=float, default=None)

    # 3. observe
    p_obs = sub.add_parser("observe", parents=[global_sub], help="捕获游戏画面（或读取离线图片）并返回结构化视觉感知 JSON")
    p_obs.add_argument("--image", default=None, help="离线图片路径（不传则实时捕获游戏窗口）")
    p_obs.add_argument("--no-ocr", action="store_true", help="跳过 OCR（提速，OCR 依赖的 HUD 字段置为 null 而非 0）")
    p_obs.add_argument("--with-hints", action="store_true", help="附加只读参考信息（仅建议备战期开启：羁绊统计、合成配方、利息与 ML 参考分）")
    p_obs.add_argument("--compact", dest="compact", action="store_true", default=True, help="紧凑模式（默认开启）：省略冗余像素坐标 (box/center)")
    p_obs.add_argument("--full", dest="compact", action="store_false", help="完整模式：显式保留像素坐标 box/center")
    p_obs.add_argument("--lite", action="store_true", help="超轻量轮询模式：仅返回 state + hud（≤300 字符），适合等待型轮询")
    p_obs.add_argument("--fields", default=None, help="自定义逗号分隔点路径投影，如 state.id,hud.gold,hud.in_action")
    p_obs.add_argument("--diagnostics", action="store_true", help="附带像素亮度/帧差/dHash 诊断（state=unknown 时自动附带）")
    p_obs.add_argument("--save-annotated", nargs="?", const="temp", default=None, help="保存带检测框标注图（仅排障兜底；不传值默认 temp）")
    p_obs.add_argument("--auto-daemon", action="store_true", help="若守护进程未运行则自动后台拉起")

    # 4. act
    p_act = sub.add_parser("act", parents=[global_sub], help="按语义句柄或坐标执行拟人模拟操作")
    p_act.add_argument("--dry-run", action="store_true", default=False, help="本次动作仅演练校验，不发送真实键鼠事件")
    p_act.add_argument("--observe-after", action="store_true", default=False, help="动作执行完毕后自动延迟并附带最新 observe 快照")
    p_act.add_argument("--observe-delay", type=float, default=0.28, help="--observe-after 的等待延迟秒数")
    p_act.add_argument("--observe-with-hints", "--with-hints", dest="observe_with_hints", action="store_true", default=False, help="--observe-after 时顺带附带 hints 参考信息")
    p_act.add_argument("--observe-compact", "--compact", dest="observe_compact", action="store_true", default=True, help="--observe-after 时返回紧凑模式快照（默认开启）")
    p_act.add_argument("--observe-full", dest="observe_compact", action="store_false", help="--observe-after 时返回包含 box/center 的完整快照")
    p_act.add_argument("--observe-fields", dest="observe_fields", default=None, help="--observe-after 时按逗号分隔点路径投影返回字段")
    p_act.add_argument("--thought", "--thinking", dest="thought", default=None, help="顺带推送到悬浮窗的简要思考链")
    p_act.add_argument("--next-plan", "--plan", dest="next_plan", default=None, help="顺带更新到悬浮窗的「接下来想做什么」思路")
    p_act.add_argument("--output", dest="output_text", default=None, help="顺带推送到悬浮窗的简短输出说明")
    sub_a = p_act.add_subparsers(dest="act_cmd", required=True)
    act_parents = [global_sub, act_sub_parent]

    a_buy = sub_a.add_parser("buy", parents=act_parents, help="购买商店槽位卡牌")
    a_buy.add_argument("--index", type=int, default=0, help="商店卡索引 0..4")
    a_buy.add_argument("--handle", "--target", dest="handle", default=None, help="显式句柄如 shop:2")

    a_ref = sub_a.add_parser("refresh", parents=act_parents, help="点击刷新按钮")
    a_ref.add_argument("--index", type=int, default=0, help="多刷新按钮场景索引（默认 0）")

    sub_a.add_parser("buy-exp", parents=act_parents, help="点击购买经验")
    sub_a.add_parser("toggle-shop", parents=act_parents, help="点击金币展开/收起商店")

    a_bat = sub_a.add_parser("battle", parents=act_parents, help="点击出战按钮")
    a_bat.add_argument("--force", action="store_true", help="忽略行动中保护强制点击（仅 --dry-run 演练模式生效；实机模式始终强制拦截）")

    sub_a.add_parser("confirm", parents=act_parents, help="点击弹窗确认按钮（确认选择/确认）")

    a_pick = sub_a.add_parser("pick-card", parents=act_parents, help="选择多选弹窗/三选一/奇美拉/补给/茶歇卡片")
    a_pick.add_argument("--index", type=int, default=0, help="卡片索引 0..N（从左到右）")
    a_pick.add_argument("--handle", "--target", dest="handle", default=None, help="显式句柄如 card:1")
    a_pick.add_argument("--confirm", action="store_true", help="选卡后自动点击确认按钮")
    a_pick.add_argument("--delay", type=float, default=0.22, help="选卡到确认之间的延迟秒数")

    a_dep = sub_a.add_parser("deploy", parents=act_parents, help="从备战席拖拽部署角色上场")
    a_dep.add_argument("--bench", type=int, default=0, help="备战席索引 0..8")
    a_dep.add_argument("--from", "--handle", dest="src_handle", default=None, help="显式源句柄如 bench:2")
    a_dep.add_argument("--to", default="front", help="目标槽位句柄（front / back / front:2 / back:1）")

    a_swap = sub_a.add_parser("swap", parents=act_parents, help="交换场上两个槽位站位")
    a_swap.add_argument("--a", required=True, help="槽位 A 句柄（如 front:0）")
    a_swap.add_argument("--b", required=True, help="槽位 B 句柄（如 front:3 / back:1）")

    a_sell = sub_a.add_parser("sell", parents=act_parents, help="拖拽角色至出售区卖出")
    a_sell.add_argument("--target", "--handle", "--from", dest="target", default=None, help="目标句柄（如 bench:4 或 front:1）")
    a_sell.add_argument("--bench", type=int, default=None, help="备战席索引简写")

    a_eq = sub_a.add_parser("equip", parents=act_parents, help="将右侧背包装备/消耗品拖拽给目标角色")
    a_eq.add_argument("--bag", type=int, default=0, help="背包索引 0..N")
    a_eq.add_argument("--from", "--handle", dest="src_handle", default=None, help="显式源句柄如 bag:0")
    a_eq.add_argument("--to", "--target", dest="to", required=True, help="目标角色句柄（如 front:0 / bench:2）")

    a_ci = sub_a.add_parser("click-item", parents=act_parents, help="点击开启武装箱/星徽盲袋/聘用书")
    a_ci.add_argument("--target", "--handle", "--from", dest="target", default=None, help="目标句柄（如 bench:8 或 bag:0）")
    a_ci.add_argument("--bench", type=int, default=None)
    a_ci.add_argument("--bag", type=int, default=None)

    a_min = sub_a.add_parser("pickup-mineral", parents=act_parents, help="拾取掉落晶矿")
    a_min.add_argument("--index", type=int, default=0)
    a_min.add_argument("--handle", "--target", dest="handle", default=None, help="显式晶矿句柄如 mineral:0")

    sub_a.add_parser("open-train-shop", parents=act_parents, help="点击左上角开拓力徽章打开列车商店")
    sub_a.add_parser("safe-exit", parents=act_parents, help="点击左下角安全空位退出特殊弹窗")

    a_clk = sub_a.add_parser("click", parents=act_parents, help="原始坐标点击（默认捕获帧像素坐标）")
    a_clk.add_argument("--x", type=float, required=True)
    a_clk.add_argument("--y", type=float, required=True)
    a_clk.add_argument("--normalized", action="store_true", help="按 0~1 归一化比例坐标解释")

    a_drg = sub_a.add_parser("drag", parents=act_parents, help="原始坐标拟人拖拽")
    a_drg.add_argument("--x1", type=float, required=True)
    a_drg.add_argument("--y1", type=float, required=True)
    a_drg.add_argument("--x2", type=float, required=True)
    a_drg.add_argument("--y2", type=float, required=True)
    a_drg.add_argument("--normalized", action="store_true", help="按 0~1 归一化比例坐标解释")

    a_key = sub_a.add_parser("key", parents=act_parents, help="硬件扫描码按键（v / esc / space / enter / f / d 等）")
    a_key.add_argument("--key", required=True)

    a_wait = sub_a.add_parser("wait", parents=act_parents, help="等待指定秒数")
    a_wait.add_argument("--seconds", type=float, default=0.35)

    a_wu = sub_a.add_parser("wait-until", parents=act_parents, help="由守护进程在本地低频轮询等待状态翻转（替代数十轮 LLM 空转轮询）")
    a_wu.add_argument("--until", default="ready", choices=["ready", "in_action_false", "combat_end", "modal", "state_change"])
    a_wu.add_argument("--timeout", type=float, default=45.0, help="最大等待秒数（默认 45s）")
    a_wu.add_argument("--interval", type=float, default=2.5, help="本地检测间隔秒数（默认 2.5s）")
    a_wu.add_argument("--lite", action="store_true", help="命中后仅返回 lite 精简快照")
    a_wu.add_argument("--fields", default=None, help="命中后按逗号分隔点路径投影返回字段")

    sub_a.add_parser("reset-match", parents=act_parents, help="新对局开始时清空台账与视觉时序锁")

    sub_a.add_parser("focus", parents=act_parents, help="显式聚焦《崩坏：星穹铁道》游戏窗口（ShowWindow SW_RESTORE + SetForegroundWindow 并回读前台状态）")

    a_batch = sub_a.add_parser("batch", parents=act_parents, help="单次 CLI 调用顺序执行多步动作（减少 Agent 往返延迟）")
    a_batch.add_argument("--json", dest="actions_json", default=None, help='JSON 动作数组（传 "-" 从 stdin 读取）')
    a_batch.add_argument("--file", dest="actions_file", default=None, help="从 JSON 文件读取动作数组（规避 PowerShell 引号转义）")
    a_batch.add_argument("--delay", type=float, default=0.22, help="步间延迟秒数")
    a_batch.add_argument("--continue-on-error", action="store_true", help="某步失败后继续执行后续步骤")

    # 5. query (read-only season SSOT knowledge)
    p_q = sub.add_parser("query", parents=[global_sub], help="只读查询赛季 SSOT 角色/羁绊/装备/合成配方/官方攻略")
    sub_q = p_q.add_subparsers(dest="query_cmd", required=True)

    sub_q.add_parser("summary", parents=[global_sub], help="赛季资产总览")

    q_role = sub_q.add_parser("role", parents=[global_sub], help="查询角色费用、羁绊、站位、定位与推荐装备（留空列出角色）")
    q_role.add_argument("name", nargs="?", default="", help="角色名或别名（留空列出全部/按羁绊过滤）")
    q_role.add_argument("--bond", default="", help="按羁绊过滤角色列表")
    q_role.add_argument("--limit", type=int, default=65)

    q_bond = sub_q.add_parser("bond", parents=[global_sub], help="查询羁绊档位、分类与成员名单（留空列出全部羁绊）")
    q_bond.add_argument("name", nargs="?", default="", help="羁绊名（留空列出全部羁绊）")

    q_item = sub_q.add_parser("item", parents=[global_sub], help="查询装备分类、权重、合成原料与推荐穿戴角色")
    q_item.add_argument("name", help="装备名或别名")

    q_rec = sub_q.add_parser("recipe", parents=[global_sub], help="查询成装配方或散件可合成成装列表")
    q_rec.add_argument("name", nargs="?", default="", help="成装名或散件名（留空列出配方）")
    q_rec.add_argument("--limit", type=int, default=12)

    q_g = sub_q.add_parser("guides", parents=[global_sub], help="查询非刷成就官方高权攻略阵容")
    q_g.add_argument("--bond", default="", help="按主羁绊/角色/关键词过滤")
    q_g.add_argument("--limit", type=int, default=5)

    q_kb = sub_q.add_parser("kb", parents=[global_sub], help="查询 S2 货币战争结构化核心机制知识库（铁律/防坑/读图指南）")
    q_kb.add_argument("name", nargs="?", default="", help="可选分节名（如 mechanics/equipment_three_bucket_law/guide_quality_warnings/multimodal_vision_reading_guide）")

    q_dos = sub_q.add_parser("dossier", parents=[global_sub], help="查询高难精选主 C 实战档案（过滤垃圾攻略后的可信配队/出装/风险）")
    q_dos.add_argument("name", nargs="?", default="", help="主 C 名或羁绊关键词（留空列出全部 14 套档案摘要）")

    sub_q.add_parser("blackbox-stats", parents=[global_sub], help="查询多局真实对局汇总的黑箱经验胜率表（按主C/词缀/首领/主C×词缀）")

    # 6. coach (Plan B+A: Multimodal LLM Monitor, Milestone VLM Capture & Live Guidance)
    p_c = sub.add_parser("coach", parents=[global_sub], help="多模态 LLM 监考与实时战略指导（读清洗日志 + 关键节点截图 + 下发指导 + 跨局黑箱统计）")
    sub_c = p_c.add_subparsers(dest="coach_cmd", required=True)

    c_poll = sub_c.add_parser("poll", parents=[global_sub], help="增量拉取清洗后的战略日志、最新里程碑截图路径、当前生效指导与黑箱概览")
    c_poll.add_argument("--match-id", dest="match_id", default="")
    c_poll.add_argument("--since-seq", dest="since_seq", type=int, default=0)
    c_poll.add_argument("--since-offset", dest="since_offset", type=int, default=0)
    c_poll.add_argument("--limit", type=int, default=60)
    c_poll.add_argument("--log-path", dest="log_path", default="")

    c_cap = sub_c.add_parser("capture-milestone", parents=[global_sub], help="主动抓拍一张清晰里程碑 JPEG（供多模态 LLM 读词缀/首领/选卡）")
    c_cap.add_argument("--tag", default="manual_vlm", help="节点标签（如 boss_preview / env_select / check_board）")
    c_cap.add_argument("--reason", default="", help="抓拍原因说明")
    c_cap.add_argument("--match-id", dest="match_id", default="")
    c_cap.add_argument("--stage", default="")
    c_cap.add_argument("--image", dest="image_path", default="", help="可选：直接对本地图片编码存为里程碑")

    c_g = sub_c.add_parser("guide", parents=[global_sub], help="下发结构化战略指导（运行中的 autochess 自动热加载生效）")
    c_g.add_argument("--json", dest="payload_json", default="", help="完整 JSON 指导对象（可选，可与下方快捷参数组合）")
    c_g.add_argument("--match-id", dest="match_id", default="")
    c_g.add_argument("--carry", "--primary-carry", dest="primary_carry", default="")
    c_g.add_argument("--main-bond", dest="main_bond", default="")
    c_g.add_argument("--support-bonds", dest="support_bonds", default="", help="逗号分隔副羁绊")
    c_g.add_argument("--prefer", "--preferred-roles", dest="preferred_roles", default="", help="逗号分隔优先抓取角色")
    c_g.add_argument("--forbid", "--forbidden-roles", dest="forbidden_roles", default="", help="逗号分隔禁用/防陷阱角色")
    c_g.add_argument("--priority-items", dest="priority_items", default="", help="逗号分隔优先装备")
    c_g.add_argument("--avoid-items", dest="avoid_items", default="", help="逗号分隔避坑装备")
    c_g.add_argument("--tempo", dest="tempo_mode", default="auto", choices=["auto", "fast_8", "reroll_low", "stabilize"])
    c_g.add_argument("--bosses", dest="bosses_observed", default="", help="逗号分隔 VLM 读到的首领名")
    c_g.add_argument("--affixes", dest="affixes_observed", default="", help="逗号分隔 VLM 读到的敌方词缀")
    c_g.add_argument("--reasoning", default="", help="简要战略依据（同步显示到悬浮窗）")

    sub_c.add_parser("clear-guidance", parents=[global_sub], help="清除当前生效的 LLM 战略指导")

    c_rec = sub_c.add_parser("record-match", parents=[global_sub], help="写入本局总结（含 VLM 读到的首领/词缀/主C/结果/教训）并重算黑箱经验概率表")
    c_rec.add_argument("--json", dest="payload_json", default="", help='JSON 对局记录（传 "-" 从 stdin 读取）')
    c_rec.add_argument("--file", dest="payload_file", default="", help="从 JSON 文件读取对局记录")

    sub_c.add_parser("stats", parents=[global_sub], help="查看多局黑箱经验概率统计表")

    # 7. overlay (standalone always-on-top Agent thinking/output HUD)
    p_ov = sub.add_parser("overlay", parents=[global_sub], help="管理独立置顶 Agent 思维链/输出悬浮窗（浮在游戏之上、不抢焦点、防截屏遮挡）")
    sub_ov = p_ov.add_subparsers(dest="overlay_cmd", required=True)

    ov_open = sub_ov.add_parser("open", parents=[global_sub], help="打开独立置顶悬浮窗（幂等，默认随游戏显隐与退出）")
    ov_open.add_argument("--width", type=int, default=390)
    ov_open.add_argument("--height", type=int, default=470)
    ov_open.add_argument("--opacity", type=float, default=0.92)
    ov_open.add_argument("--no-follow-game", dest="follow_game", action="store_false", default=True, help="禁用随游戏显隐，始终强制显示")

    sub_ov.add_parser("close", parents=[global_sub], help="关闭悬浮窗")
    sub_ov.add_parser("status", parents=[global_sub], help="查看悬浮窗运行状态")
    sub_ov.add_parser("clear", parents=[global_sub], help="清空悬浮窗内的历史思路记录")

    ov_say = sub_ov.add_parser("say", parents=[global_sub], help="向悬浮窗推送 Agent 当前思考链、下一步思路与输出")
    ov_say.add_argument("--thinking", "--thought", dest="thinking", default="", help="简短思考过程（1~3句思路即可）")
    ov_say.add_argument("--plan", "--next-plan", dest="next_plan", default="", help="接下来想做什么（固定高亮置顶）")
    ov_say.add_argument("--output", "--text", dest="output", default="", help="给玩家看的简短总结或结论输出")

    return p


def _parse_fields_arg(raw: Optional[str]) -> Optional[List[str]]:
    if not raw:
        return None
    parts = [s.strip() for s in str(raw).split(",") if s.strip()]
    return parts or None


def _act_args_to_payload(args: argparse.Namespace) -> tuple[str, Dict[str, Any]]:
    cmd = str(args.act_cmd).strip().lower().replace("-", "_")
    params: Dict[str, Any] = {}
    if cmd == "buy":
        params = {"index": args.index}
        if args.handle:
            params["handle"] = args.handle
    elif cmd == "refresh":
        params = {"index": args.index}
    elif cmd == "battle":
        params = {"force": bool(args.force)}
    elif cmd == "pick_card":
        params = {"index": args.index, "confirm": bool(args.confirm), "delay_s": float(args.delay)}
        if args.handle:
            params["handle"] = args.handle
    elif cmd == "deploy":
        params = {"bench": args.bench, "to": args.to}
        if args.src_handle:
            params["from"] = args.src_handle
    elif cmd == "swap":
        params = {"a": args.a, "b": args.b}
    elif cmd == "sell":
        if args.target:
            params["target"] = args.target
        elif args.bench is not None:
            params["bench"] = args.bench
    elif cmd == "equip":
        params = {"bag": args.bag, "to": args.to}
        if args.src_handle:
            params["from"] = args.src_handle
    elif cmd == "click_item":
        if args.target:
            params["target"] = args.target
        elif args.bench is not None:
            params["bench"] = args.bench
        elif args.bag is not None:
            params["bag"] = args.bag
    elif cmd == "pickup_mineral":
        params = {"index": args.index}
        if getattr(args, "handle", None):
            params["handle"] = args.handle
    elif cmd == "click":
        params = {"x": args.x, "y": args.y, "normalized": bool(args.normalized)}
    elif cmd == "drag":
        params = {
            "x1": args.x1,
            "y1": args.y1,
            "x2": args.x2,
            "y2": args.y2,
            "normalized": bool(args.normalized),
        }
    elif cmd == "key":
        params = {"key": args.key}
    elif cmd == "wait":
        params = {"seconds": float(args.seconds)}
    elif cmd == "wait_until":
        params = {
            "until": str(getattr(args, "until", "ready") or "ready"),
            "timeout_s": float(getattr(args, "timeout", 45.0)),
            "poll_interval_s": float(getattr(args, "interval", 2.5)),
            "compact": bool(getattr(args, "observe_compact", True)),
            "with_hints": bool(getattr(args, "observe_with_hints", False)),
            "lite": bool(getattr(args, "lite", False)),
        }
        f_list = _parse_fields_arg(getattr(args, "fields", None) or getattr(args, "observe_fields", None))
        if f_list:
            params["fields"] = f_list
    elif cmd == "batch":
        raw_json: Optional[str] = getattr(args, "actions_json", None)
        actions_file: Optional[str] = getattr(args, "actions_file", None)
        if actions_file:
            raw_json = Path(actions_file).expanduser().read_text(encoding="utf-8")
        elif raw_json == "-":
            raw_json = sys.stdin.read()
        if not raw_json or not str(raw_json).strip():
            raise ValueError("batch 需要提供 --json '<JSON数组>'（或 --json - 从 stdin 读取）或 --file <path>")
        actions = json.loads(raw_json)
        params = {
            "actions": actions,
            "delay_s": float(args.delay),
            "stop_on_error": not bool(args.continue_on_error),
        }
    return cmd, params


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except _CliUsageError as exc:
        _emit_json({"ok": False, "error": str(exc), "reason": "cli_usage_error"}, pretty=False)
        return 2
    _configure_stderr_logging(
        verbose=bool(args.verbose),
        log_file=getattr(args, "log_file", None),
    )
    pretty = bool(args.pretty)

    # 1. daemon lifecycle commands
    if args.command == "daemon":
        host, port = _resolve_endpoint(args)
        if args.daemon_cmd == "status":
            client = BridgeHttpClient(host=host, port=port)
            st = client.health(timeout_s=1.0)
            if st is not None:
                _emit_json({"ok": True, "running": True, "status": st}, pretty=pretty)
                return 0
            _emit_json({"ok": True, "running": False, "host": host, "port": port, "state_file": read_daemon_state()}, pretty=pretty)
            return 0

        if args.daemon_cmd == "stop":
            res = stop_daemon_gracefully(host=host, port=port)
            _emit_json(res, pretty=pretty)
            return 0 if res.get("ok") else 1

        if args.daemon_cmd in ("start", "restart"):
            stop_info: Optional[Dict[str, Any]] = None
            if args.daemon_cmd == "restart":
                stop_info = stop_daemon_gracefully(host=host, port=port)
            if args.foreground:
                cm = ClickMode(args.click_mode)
                bridge = CurrencyWarsBridge(
                    dry_run=bool(args.dry_run),
                    click_mode=cm,
                    require_foreground=not bool(args.no_foreground_guard),
                    device=args.device,
                    lazy_vision=bool(args.lazy_vision),
                    capture_mode=str(args.capture_mode),
                    capture_fps=float(args.capture_fps),
                    capture_min_interval_s=float(args.capture_interval),
                )
                srv = BridgeDaemonServer(
                    bridge,
                    host=host,
                    port=port,
                    write_state_file=True,
                    auto_overlay=bool(getattr(args, "overlay", True)),
                )
                srv.start(blocking=True)
                return 0
            res = spawn_daemon_background(
                host=host,
                port=port,
                dry_run=bool(args.dry_run),
                require_foreground=not bool(args.no_foreground_guard),
                click_mode=str(args.click_mode),
                capture_mode=str(args.capture_mode),
                capture_fps=float(args.capture_fps),
                capture_min_interval_s=float(args.capture_interval),
                device=args.device,
                eager_vision=not bool(args.lazy_vision),
                elevated=getattr(args, "elevated", None),
                auto_overlay=bool(getattr(args, "overlay", True)),
                wait_ready_s=float(args.wait_ready),
            )
            if stop_info is not None:
                res["restarted"] = True
                res["previous_stop"] = stop_info
            if res.get("ok") and bool(getattr(args, "overlay", True)):
                # 优先让（可能是管理员权限的）守护进程自己拉起悬浮窗，确保稳压在管理员游戏窗口之上
                ov_client = BridgeHttpClient(host=host, port=port)
                ov_res = ov_client.post("/overlay/ensure", {"force": False, "follow_game": True}, timeout_s=6.0)
                if ov_res and ov_res.get("ok"):
                    res["overlay"] = ov_res
            _emit_json(res, pretty=pretty)
            return 0 if res.get("ok") else 1

    # 2. status
    if args.command == "status":
        want_lite = bool(getattr(args, "lite", False))
        client = _try_daemon_client(args)
        if client is not None:
            st = client.health(timeout_s=2.0, lite=want_lite) or {"ok": False, "error": "health check failed"}
            _emit_json(st, pretty=pretty)
            return 0 if st.get("ok") else 1
        bridge = CurrencyWarsBridge(lazy_vision=True)
        st = bridge.status(lite=want_lite)
        st["daemon"] = {"running": False}
        _emit_json(st, pretty=pretty)
        return 0

    # 3. config
    if args.command == "config":
        client = _try_daemon_client(args)
        if client is None:
            _emit_json({"ok": False, "error": "未检测到运行中的守护进程，请先执行 `cw daemon start`"}, pretty=pretty)
            return 1
        payload: Dict[str, Any] = {}
        if args.dry_run is not None:
            payload["dry_run"] = args.dry_run == "true"
        if args.require_foreground is not None:
            payload["require_foreground"] = args.require_foreground == "true"
        if args.click_mode is not None:
            payload["click_mode"] = args.click_mode
        if args.capture_mode is not None:
            payload["capture_mode"] = args.capture_mode
        if args.capture_fps is not None:
            payload["capture_fps"] = float(args.capture_fps)
        if args.capture_interval is not None:
            payload["capture_min_interval_s"] = float(args.capture_interval)
        res = client.post("/config", payload)
        _emit_json(res, pretty=pretty)
        return 0 if res.get("ok") else 1

    # 4. observe
    if args.command == "observe":
        fields_list = _parse_fields_arg(getattr(args, "fields", None))
        client = _try_daemon_client(args)
        if client is None and args.auto_daemon and not args.direct:
            host, port = _resolve_endpoint(args)
            boot = spawn_daemon_background(host=host, port=port)
            if boot.get("ok"):
                client = BridgeHttpClient(host=host, port=port)
        if client is not None:
            res = client.post(
                "/observe",
                {
                    "image_path": args.image,
                    "run_ocr": not bool(args.no_ocr),
                    "save_annotated": args.save_annotated,
                    "with_hints": bool(args.with_hints),
                    "compact": bool(args.compact),
                    "lite": bool(getattr(args, "lite", False)),
                    "fields": fields_list,
                    "diagnostics": bool(getattr(args, "diagnostics", False)),
                },
                timeout_s=45.0,
            )
            _emit_json(res, pretty=pretty)
            return 0 if res.get("ok") else 1
        bridge = CurrencyWarsBridge(lazy_vision=True)
        try:
            res = bridge.observe(
                image_path=args.image,
                run_ocr=not bool(args.no_ocr),
                save_annotated=args.save_annotated,
                with_hints=bool(args.with_hints),
                compact=bool(args.compact),
                lite=bool(getattr(args, "lite", False)),
                fields=fields_list,
                diagnostics=bool(getattr(args, "diagnostics", False)),
            )
            _emit_json(res, pretty=pretty)
            return 0 if res.get("ok") else 1
        finally:
            bridge.close()

    # 5. act
    if args.command == "act":
        try:
            act_name, params = _act_args_to_payload(args)
        except Exception as exc:
            _emit_json({"ok": False, "error": f"动作参数解析失败: {exc}", "reason": "invalid_params"}, pretty=pretty)
            return 1
        obs_fields = _parse_fields_arg(getattr(args, "observe_fields", None))
        client = _try_daemon_client(args)
        if client is not None:
            payload = {
                "action": act_name,
                "params": params,
                "dry_run": True if args.dry_run else None,
                "observe_after": bool(args.observe_after),
                "observe_delay_s": float(args.observe_delay),
                "observe_with_hints": bool(getattr(args, "observe_with_hints", False)),
                "observe_compact": bool(getattr(args, "observe_compact", True)),
                "observe_fields": obs_fields,
            }
            if getattr(args, "thought", None):
                payload["thinking"] = str(args.thought)
            if getattr(args, "next_plan", None):
                payload["next_plan"] = str(args.next_plan)
            if getattr(args, "output_text", None):
                payload["output"] = str(args.output_text)
            act_timeout = 45.0
            if act_name == "wait_until":
                act_timeout = max(45.0, float(params.get("timeout_s", 45.0)) + 15.0)
            res = client.post("/act", payload, timeout_s=act_timeout)
            _emit_json(res, pretty=pretty)
            return 0 if res.get("ok") else 1
        # 直连模式（仅支持不依赖历史句柄的坐标/按键/等待/重置动作，或提示先起 daemon）
        if getattr(args, "thought", None) or getattr(args, "next_plan", None) or getattr(args, "output_text", None):
            push_file_feed_fallback(
                thinking=str(getattr(args, "thought", "") or ""),
                next_plan=str(getattr(args, "next_plan", "") or ""),
                output=str(getattr(args, "output_text", "") or ""),
                action=act_name,
            )
        bridge = CurrencyWarsBridge(dry_run=bool(args.dry_run), lazy_vision=True)
        try:
            res = bridge.execute(
                act_name,
                params,
                dry_run=True if args.dry_run else None,
                observe_after=bool(args.observe_after),
                observe_delay_s=float(args.observe_delay),
                observe_with_hints=bool(getattr(args, "observe_with_hints", False)),
                observe_compact=bool(getattr(args, "observe_compact", True)),
                observe_fields=obs_fields,
            )
            _emit_json(res, pretty=pretty)
            return 0 if res.get("ok") else 1
        finally:
            bridge.close()

    # 6. query
    if args.command == "query":
        q_kind = str(args.query_cmd).strip().lower()
        q_name = str(getattr(args, "name", "") or "")
        q_bond = str(getattr(args, "bond", "") or "")
        q_limit = int(getattr(args, "limit", 10) or 10)
        client = _try_daemon_client(args)
        if client is not None:
            res = client.post(
                "/query",
                {"kind": q_kind, "name": q_name, "bond": q_bond, "limit": q_limit},
                timeout_s=10.0,
            )
            _emit_json(res, pretty=pretty)
            return 0 if res.get("ok") else 1
        bridge = CurrencyWarsBridge(lazy_vision=True)
        res = bridge.query(q_kind, name=q_name, bond=q_bond, limit=q_limit)
        _emit_json(res, pretty=pretty)
        return 0 if res.get("ok") else 1

    # 6.5 coach
    if args.command == "coach":
        c_cmd = str(args.coach_cmd).strip().lower().replace("-", "_")
        c_params: Dict[str, Any] = {}
        try:
            if c_cmd == "poll":
                c_params = {
                    "match_id": str(getattr(args, "match_id", "") or ""),
                    "since_seq": int(getattr(args, "since_seq", 0) or 0),
                    "since_offset": int(getattr(args, "since_offset", 0) or 0),
                    "limit": int(getattr(args, "limit", 60) or 60),
                    "log_path": str(getattr(args, "log_path", "") or ""),
                }
            elif c_cmd == "capture_milestone":
                c_params = {
                    "tag": str(getattr(args, "tag", "manual_vlm") or "manual_vlm"),
                    "reason": str(getattr(args, "reason", "") or ""),
                    "match_id": str(getattr(args, "match_id", "") or ""),
                    "stage": str(getattr(args, "stage", "") or ""),
                    "image_path": str(getattr(args, "image_path", "") or ""),
                }
            elif c_cmd == "guide":
                raw_j = str(getattr(args, "payload_json", "") or "").strip()
                if raw_j:
                    parsed = json.loads(sys.stdin.read() if raw_j == "-" else raw_j)
                    if isinstance(parsed, dict):
                        c_params.update(parsed)
                if getattr(args, "match_id", ""):
                    c_params["match_id"] = str(args.match_id)
                if getattr(args, "primary_carry", ""):
                    c_params["primary_carry"] = str(args.primary_carry)
                if getattr(args, "main_bond", ""):
                    c_params["main_bond"] = str(args.main_bond)
                for csv_key in (
                    "support_bonds",
                    "preferred_roles",
                    "forbidden_roles",
                    "priority_items",
                    "avoid_items",
                    "bosses_observed",
                    "affixes_observed",
                ):
                    raw_csv = str(getattr(args, csv_key, "") or "").strip()
                    if raw_csv:
                        c_params[csv_key] = [x.strip() for x in raw_csv.split(",") if x.strip()]
                if getattr(args, "tempo_mode", "") and ("tempo_mode" not in c_params or args.tempo_mode != "auto"):
                    c_params["tempo_mode"] = str(args.tempo_mode)
                if getattr(args, "reasoning", ""):
                    c_params["reasoning"] = str(args.reasoning)
            elif c_cmd == "record_match":
                raw_j = str(getattr(args, "payload_json", "") or "").strip()
                p_file = str(getattr(args, "payload_file", "") or "").strip()
                if p_file:
                    raw_j = Path(p_file).expanduser().read_text(encoding="utf-8")
                elif raw_j == "-":
                    raw_j = sys.stdin.read()
                if not raw_j:
                    raise ValueError("record-match 需要 --json '<JSON>' 或 --file <path>")
                parsed = json.loads(raw_j)
                if not isinstance(parsed, dict):
                    raise ValueError("record-match JSON 必须是对象")
                c_params = parsed
        except Exception as exc:
            _emit_json({"ok": False, "error": f"coach 参数解析失败: {exc}", "reason": "invalid_params"}, pretty=pretty)
            return 1

        client = _try_daemon_client(args)
        if client is not None:
            res = client.post("/coach", {"command": c_cmd, "params": c_params}, timeout_s=20.0)
            _emit_json(res, pretty=pretty)
            return 0 if res.get("ok") else 1
        bridge = CurrencyWarsBridge(lazy_vision=True)
        try:
            res = bridge.coach(c_cmd, c_params)
            _emit_json(res, pretty=pretty)
            return 0 if res.get("ok") else 1
        finally:
            bridge.close()

    # 7. overlay
    if args.command == "overlay":
        host, port = _resolve_endpoint(args)
        if args.overlay_cmd == "status":
            st = get_overlay_status()
            _emit_json({"ok": True, **st}, pretty=pretty)
            return 0
        if args.overlay_cmd == "open":
            follow_game = bool(getattr(args, "follow_game", True))
            client = _try_daemon_client(args)
            if client is not None:
                res = client.post(
                    "/overlay/ensure",
                    {
                        "force": True,
                        "width": int(args.width),
                        "height": int(args.height),
                        "opacity": float(args.opacity),
                        "follow_game": follow_game,
                    },
                    timeout_s=8.0,
                )
            else:
                res = spawn_overlay_background(
                    host=host,
                    port=port,
                    width=int(args.width),
                    height=int(args.height),
                    opacity=float(args.opacity),
                    follow_game=follow_game,
                )
            _emit_json(res, pretty=pretty)
            return 0 if res.get("ok") else 1
        if args.overlay_cmd == "close":
            client = _try_daemon_client(args)
            if client is not None:
                res = client.post("/overlay/close", {}, timeout_s=5.0)
            else:
                res = stop_overlay_process()
            _emit_json(res, pretty=pretty)
            return 0 if res.get("ok") else 1
        if args.overlay_cmd == "clear":
            client = _try_daemon_client(args)
            if client is not None:
                res = client.post("/overlay/clear", {}, timeout_s=3.0)
            else:
                from core.agent_bridge.overlay_feed import get_overlay_feed_path
                from core.infra.atomic_io import atomic_write_json

                feed_p = get_overlay_feed_path()
                if feed_p.is_file():
                    atomic_write_json(feed_p, {"ok": True, "seq": 0, "latest_next_plan": "", "hud": {}, "entries": []})
                res = {"ok": True, "cleared": True, "file_cleared": True}
            _emit_json(res, pretty=pretty)
            return 0 if res.get("ok") else 1
        if args.overlay_cmd == "say":
            client = _try_daemon_client(args)
            payload = {
                "thinking": str(args.thinking or ""),
                "next_plan": str(args.next_plan or ""),
                "output": str(args.output or ""),
            }
            if client is not None:
                res = client.post("/overlay/push", payload, timeout_s=3.0)
            else:
                res = push_file_feed_fallback(**payload)
                res["overlay"] = get_overlay_status()
            _emit_json(res, pretty=pretty)
            return 0 if res.get("ok") else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
