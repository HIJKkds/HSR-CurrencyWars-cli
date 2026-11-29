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


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cw",
        description="崩坏：星穹铁道「货币战争」视觉感知与拟人操控 CLI 插件（Agent 决策层专用接口）",
    )
    p.add_argument("--host", default=None, help=f"守护进程地址（默认 {DEFAULT_DAEMON_HOST}）")
    p.add_argument("--port", type=int, default=None, help=f"守护进程端口（默认 {DEFAULT_DAEMON_PORT}）")
    p.add_argument("--direct", action="store_true", help="跳过常驻守护进程，直接在当前进程执行（适合离线单图测试）")
    p.add_argument("--pretty", action="store_true", help="格式化缩进输出 JSON")
    p.add_argument("--verbose", action="store_true", help="向 stderr 输出详细诊断日志")

    sub = p.add_subparsers(dest="command", required=True)

    # 1. daemon
    p_daemon = sub.add_parser("daemon", help="管理常驻视觉+操控后台守护进程（避免每次冷启动加载模型）")
    sub_d = p_daemon.add_subparsers(dest="daemon_cmd", required=True)

    p_ds = sub_d.add_parser("start", help="启动常驻守护进程（实机模式默认通过 Windows UAC 提权为管理员）")
    p_ds.add_argument("--dry-run", action="store_true", help="以安全演练模式启动（不发送真实键鼠输入，默认不触发 UAC）")
    p_ds.add_argument("--no-foreground-guard", action="store_true", help="关闭前台窗口校验")
    p_ds.add_argument("--device", default=None, help="推理设备（auto / cuda / cpu）")
    p_ds.add_argument("--click-mode", default="physical", choices=["physical", "fast_restore", "background_msg"])
    p_ds.add_argument("--lazy-vision", action="store_true", help="延迟到首次 observe 时再加载视觉模型")
    p_ds.add_argument("--elevate", dest="elevated", action="store_true", default=None, help="强制通过 Windows UAC 以管理员权限启动守护进程")
    p_ds.add_argument("--no-elevate", dest="elevated", action="store_false", help="禁用 UAC 提权，以当前普通权限启动守护进程")
    p_ds.add_argument("--overlay", action="store_true", help="守护进程就绪后同步打开置顶 Agent 思维悬浮窗")
    p_ds.add_argument("--log-file", default=None, help="前台守护进程日志文件路径（内部使用）")
    p_ds.add_argument("--foreground", action="store_true", help="在前台阻塞运行（默认后台守护启动）")
    p_ds.add_argument("--wait-ready", type=float, default=40.0, help="后台启动等待就绪超时秒数")

    sub_d.add_parser("status", help="查看常驻守护进程状态")
    sub_d.add_parser("stop", help="停止常驻守护进程")

    # 2. status / config
    sub.add_parser("status", help="查询游戏窗口、捕获状态、视觉模型与权限状态")

    p_cfg = sub.add_parser("config", help="动态修改运行中守护进程的安全/操控配置")
    p_cfg.add_argument("--dry-run", choices=["true", "false"], default=None)
    p_cfg.add_argument("--require-foreground", choices=["true", "false"], default=None)
    p_cfg.add_argument("--click-mode", choices=["physical", "fast_restore", "background_msg"], default=None)

    # 3. observe
    p_obs = sub.add_parser("observe", help="捕获游戏画面（或读取离线图片）并返回结构化视觉感知 JSON")
    p_obs.add_argument("--image", default=None, help="离线图片路径（不传则实时捕获游戏窗口）")
    p_obs.add_argument("--no-ocr", action="store_true", help="跳过 OCR（提速，仅保留 YOLO + 特征匹配）")
    p_obs.add_argument("--with-hints", action="store_true", help="附加只读参考信息（羁绊统计与 40 维 ML 评分参考，不执行动作）")
    p_obs.add_argument("--save-annotated", default=None, help="将带检测框标注图保存至指定路径")
    p_obs.add_argument("--auto-daemon", action="store_true", help="若守护进程未运行则自动后台拉起")

    # 4. act
    p_act = sub.add_parser("act", help="按语义句柄或坐标执行拟人模拟操作")
    p_act.add_argument("--dry-run", action="store_true", help="本次动作仅演练校验，不发送真实键鼠事件")
    p_act.add_argument("--observe-after", action="store_true", help="动作执行完毕后自动延迟并附带最新 observe 快照")
    p_act.add_argument("--observe-delay", type=float, default=0.28, help="--observe-after 的等待延迟秒数")
    p_act.add_argument("--thought", "--thinking", dest="thought", default=None, help="顺带推送到悬浮窗的简要思考链")
    p_act.add_argument("--next-plan", "--plan", dest="next_plan", default=None, help="顺带更新到悬浮窗的「接下来想做什么」思路")
    p_act.add_argument("--output", dest="output_text", default=None, help="顺带推送到悬浮窗的简短输出说明")
    sub_a = p_act.add_subparsers(dest="act_cmd", required=True)

    a_buy = sub_a.add_parser("buy", help="购买商店槽位卡牌")
    a_buy.add_argument("--index", type=int, default=0, help="商店卡索引 0..4")
    a_buy.add_argument("--handle", default=None, help="显式句柄如 shop:2")

    a_ref = sub_a.add_parser("refresh", help="点击刷新按钮")
    a_ref.add_argument("--index", type=int, default=0, help="多刷新按钮场景索引（默认 0）")

    sub_a.add_parser("buy-exp", help="点击购买经验")
    sub_a.add_parser("toggle-shop", help="点击金币展开/收起商店")

    a_bat = sub_a.add_parser("battle", help="点击出战按钮")
    a_bat.add_argument("--force", action="store_true", help="忽略行动中保护强制点击（仅 --dry-run 演练模式生效；实机模式始终强制拦截）")

    sub_a.add_parser("confirm", help="点击弹窗确认按钮（确认选择/确认）")

    a_pick = sub_a.add_parser("pick-card", help="选择多选弹窗/三选一/奇美拉/补给/茶歇卡片")
    a_pick.add_argument("--index", type=int, default=0, help="卡片索引 0..N（从左到右）")
    a_pick.add_argument("--handle", default=None, help="显式句柄如 card:1")
    a_pick.add_argument("--confirm", action="store_true", help="选卡后自动点击确认按钮")
    a_pick.add_argument("--delay", type=float, default=0.22, help="选卡到确认之间的延迟秒数")

    a_dep = sub_a.add_parser("deploy", help="从备战席拖拽部署角色上场")
    a_dep.add_argument("--bench", type=int, default=0, help="备战席索引 0..8")
    a_dep.add_argument("--from", dest="src_handle", default=None, help="显式源句柄如 bench:2")
    a_dep.add_argument("--to", default="front", help="目标槽位句柄（front / back / front:2 / back:1）")

    a_swap = sub_a.add_parser("swap", help="交换场上两个槽位站位")
    a_swap.add_argument("--a", required=True, help="槽位 A 句柄（如 front:0）")
    a_swap.add_argument("--b", required=True, help="槽位 B 句柄（如 front:3 / back:1）")

    a_sell = sub_a.add_parser("sell", help="拖拽角色至出售区卖出")
    a_sell.add_argument("--target", default=None, help="目标句柄（如 bench:4 或 front:1）")
    a_sell.add_argument("--bench", type=int, default=None, help="备战席索引简写")

    a_eq = sub_a.add_parser("equip", help="将右侧背包装备/消耗品拖拽给目标角色")
    a_eq.add_argument("--bag", type=int, default=0, help="背包索引 0..N")
    a_eq.add_argument("--from", dest="src_handle", default=None, help="显式源句柄如 bag:0")
    a_eq.add_argument("--to", required=True, help="目标角色句柄（如 front:0 / bench:2）")

    a_ci = sub_a.add_parser("click-item", help="点击开启武装箱/星徽盲袋/聘用书")
    a_ci.add_argument("--target", default=None, help="目标句柄（如 bench:8 或 bag:0）")
    a_ci.add_argument("--bench", type=int, default=None)
    a_ci.add_argument("--bag", type=int, default=None)

    a_min = sub_a.add_parser("pickup-mineral", help="拾取掉落晶矿")
    a_min.add_argument("--index", type=int, default=0)

    sub_a.add_parser("open-train-shop", help="点击左上角开拓力徽章打开列车商店")
    sub_a.add_parser("safe-exit", help="点击左下角安全空位退出特殊弹窗")

    a_clk = sub_a.add_parser("click", help="原始坐标点击（默认捕获帧像素坐标）")
    a_clk.add_argument("--x", type=float, required=True)
    a_clk.add_argument("--y", type=float, required=True)
    a_clk.add_argument("--normalized", action="store_true", help="按 0~1 归一化比例坐标解释")

    a_drg = sub_a.add_parser("drag", help="原始坐标拟人拖拽")
    a_drg.add_argument("--x1", type=float, required=True)
    a_drg.add_argument("--y1", type=float, required=True)
    a_drg.add_argument("--x2", type=float, required=True)
    a_drg.add_argument("--y2", type=float, required=True)
    a_drg.add_argument("--normalized", action="store_true", help="按 0~1 归一化比例坐标解释")

    a_key = sub_a.add_parser("key", help="硬件扫描码按键（v / esc / space / enter / f / d 等）")
    a_key.add_argument("--key", required=True)

    a_wait = sub_a.add_parser("wait", help="等待指定秒数")
    a_wait.add_argument("--seconds", type=float, default=0.35)

    sub_a.add_parser("reset-match", help="新对局开始时清空台账与视觉时序锁")

    sub_a.add_parser("focus", help="显式聚焦《崩坏：星穹铁道》游戏窗口（ShowWindow SW_RESTORE + SetForegroundWindow 并回读前台状态）")

    a_batch = sub_a.add_parser("batch", help="单次 CLI 调用顺序执行多步动作（减少 Agent 往返延迟）")
    a_batch.add_argument("--json", dest="actions_json", required=True, help='JSON 动作数组，如 \'[{"action":"buy","index":0},{"action":"refresh"}]\'')
    a_batch.add_argument("--delay", type=float, default=0.22, help="步间延迟秒数")
    a_batch.add_argument("--continue-on-error", action="store_true", help="某步失败后继续执行后续步骤")

    # 5. query (read-only season SSOT knowledge)
    p_q = sub.add_parser("query", help="只读查询赛季 SSOT 角色/羁绊/装备/合成配方/官方攻略")
    sub_q = p_q.add_subparsers(dest="query_cmd", required=True)

    sub_q.add_parser("summary", help="赛季资产总览")

    q_role = sub_q.add_parser("role", help="查询角色费用、羁绊、站位、定位与推荐装备")
    q_role.add_argument("name", help="角色名或别名")

    q_bond = sub_q.add_parser("bond", help="查询羁绊档位、分类与成员名单")
    q_bond.add_argument("name", help="羁绊名")

    q_item = sub_q.add_parser("item", help="查询装备分类、权重、合成原料与推荐穿戴角色")
    q_item.add_argument("name", help="装备名或别名")

    q_rec = sub_q.add_parser("recipe", help="查询成装配方或散件可合成成装列表")
    q_rec.add_argument("name", nargs="?", default="", help="成装名或散件名（留空列出配方）")
    q_rec.add_argument("--limit", type=int, default=12)

    q_g = sub_q.add_parser("guides", help="查询非刷成就官方高权攻略阵容")
    q_g.add_argument("--bond", default="", help="按主羁绊/角色/关键词过滤")
    q_g.add_argument("--limit", type=int, default=5)

    # 6. overlay (standalone always-on-top Agent thinking/output HUD)
    p_ov = sub.add_parser("overlay", help="管理独立置顶 Agent 思维链/输出悬浮窗（浮在游戏之上、不抢焦点、防截屏遮挡）")
    sub_ov = p_ov.add_subparsers(dest="overlay_cmd", required=True)

    ov_open = sub_ov.add_parser("open", help="打开独立置顶悬浮窗（幂等，已开则复用）")
    ov_open.add_argument("--width", type=int, default=390)
    ov_open.add_argument("--height", type=int, default=470)
    ov_open.add_argument("--opacity", type=float, default=0.92)

    sub_ov.add_parser("close", help="关闭悬浮窗")
    sub_ov.add_parser("status", help="查看悬浮窗运行状态")
    sub_ov.add_parser("clear", help="清空悬浮窗内的历史思路记录")

    ov_say = sub_ov.add_parser("say", help="向悬浮窗推送 Agent 当前思考链、下一步思路与输出")
    ov_say.add_argument("--thinking", "--thought", dest="thinking", default="", help="简短思考过程（1~3句思路即可）")
    ov_say.add_argument("--plan", "--next-plan", dest="next_plan", default="", help="接下来想做什么（固定高亮置顶）")
    ov_say.add_argument("--output", "--text", dest="output", default="", help="给玩家看的简短总结或结论输出")

    return p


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
    elif cmd == "batch":
        actions = json.loads(args.actions_json)
        params = {
            "actions": actions,
            "delay_s": float(args.delay),
            "stop_on_error": not bool(args.continue_on_error),
        }
    return cmd, params


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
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
            client = BridgeHttpClient(host=host, port=port)
            try:
                res = client.post("/shutdown", {}, timeout_s=3.0)
                _emit_json({"ok": True, "stopped": True, "detail": res}, pretty=pretty)
                return 0
            except Exception as exc:
                _emit_json({"ok": False, "stopped": False, "error": f"守护进程未运行或无法连接 ({host}:{port}): {exc}"}, pretty=pretty)
                return 1

        if args.daemon_cmd == "start":
            if args.foreground:
                cm = ClickMode(args.click_mode)
                bridge = CurrencyWarsBridge(
                    dry_run=bool(args.dry_run),
                    click_mode=cm,
                    require_foreground=not bool(args.no_foreground_guard),
                    device=args.device,
                    lazy_vision=bool(args.lazy_vision),
                )
                srv = BridgeDaemonServer(bridge, host=host, port=port, write_state_file=True)
                srv.start(blocking=True)
                return 0
            res = spawn_daemon_background(
                host=host,
                port=port,
                dry_run=bool(args.dry_run),
                require_foreground=not bool(args.no_foreground_guard),
                device=args.device,
                eager_vision=not bool(args.lazy_vision),
                elevated=getattr(args, "elevated", None),
                wait_ready_s=float(args.wait_ready),
            )
            if res.get("ok") and getattr(args, "overlay", False):
                res["overlay"] = spawn_overlay_background(host=host, port=port)
            _emit_json(res, pretty=pretty)
            return 0 if res.get("ok") else 1

    # 2. status
    if args.command == "status":
        client = _try_daemon_client(args)
        if client is not None:
            st = client.health(timeout_s=2.0) or {"ok": False, "error": "health check failed"}
            _emit_json(st, pretty=pretty)
            return 0 if st.get("ok") else 1
        bridge = CurrencyWarsBridge(lazy_vision=True)
        st = bridge.status()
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
        res = client.post("/config", payload)
        _emit_json(res, pretty=pretty)
        return 0 if res.get("ok") else 1

    # 4. observe
    if args.command == "observe":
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
            _emit_json({"ok": False, "error": f"动作参数解析失败: {exc}"}, pretty=pretty)
            return 1
        client = _try_daemon_client(args)
        if client is not None:
            payload = {
                "action": act_name,
                "params": params,
                "dry_run": True if args.dry_run else None,
                "observe_after": bool(args.observe_after),
                "observe_delay_s": float(args.observe_delay),
            }
            if getattr(args, "thought", None):
                payload["thinking"] = str(args.thought)
            if getattr(args, "next_plan", None):
                payload["next_plan"] = str(args.next_plan)
            if getattr(args, "output_text", None):
                payload["output"] = str(args.output_text)
            res = client.post("/act", payload, timeout_s=45.0)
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
        res = bridge.execute(
            act_name,
            params,
            dry_run=True if args.dry_run else None,
            observe_after=bool(args.observe_after),
            observe_delay_s=float(args.observe_delay),
        )
        _emit_json(res, pretty=pretty)
        return 0 if res.get("ok") else 1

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

    # 7. overlay
    if args.command == "overlay":
        host, port = _resolve_endpoint(args)
        if args.overlay_cmd == "status":
            st = get_overlay_status()
            _emit_json({"ok": True, **st}, pretty=pretty)
            return 0
        if args.overlay_cmd == "open":
            res = spawn_overlay_background(
                host=host,
                port=port,
                width=int(args.width),
                height=int(args.height),
                opacity=float(args.opacity),
            )
            _emit_json(res, pretty=pretty)
            return 0 if res.get("ok") else 1
        if args.overlay_cmd == "close":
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
