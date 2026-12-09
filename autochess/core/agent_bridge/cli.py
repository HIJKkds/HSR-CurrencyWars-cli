# -*- coding: utf-8 -*-
"""cli.py - 货币战争（Currency Wars）CLI 插件主入口。

stdout 严格仅输出 UTF-8 JSON；诊断日志走 stderr。子命令由紧凑表驱动（ACT_SPEC / QUERY_SPEC /
COACH_SPEC / OVERLAY_SPEC）生成，新增动作或查询 kind 只需追加一行表项。
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.agent_bridge.daemon import ( BridgeHttpClient, make_backend_client, probe_daemon_state, read_daemon_state, resolve_active_backend,
)
from core.agent_bridge.overlay_feed import push_file_feed_fallback, read_file_feed_snapshot
from core.agent_bridge.protocol import ( DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT, UNIFIED_AGENT_PREFIX, UNIFIED_API_HOST, UNIFIED_API_PORT,
)


def _load_bridge_cls() -> Any:
    """Lazy-import CurrencyWarsBridge only for --direct / offline calls so HTTP CLI avoids cv2/faiss startup."""
    from core.agent_bridge.runtime import CurrencyWarsBridge

    return CurrencyWarsBridge


def _decode_b64_text(raw: Optional[str]) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    return base64.b64decode(s.encode("ascii")).decode("utf-8")

#: Tauri 桌面端右上角悬浮窗承接 Agent 思考与输出的标准文案（overlay 子命令共用）
TAURI_HUD_MESSAGE = "Agent 思考与输出已直接推送到桌面端右上角 Tauri 悬浮窗（按 F9 显隐）"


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
    logging.basicConfig(level=level, handlers=handlers, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", force=True)


def _force_utf8_stdio() -> None:
    """三端统一强制 UTF-8：Windows 管道默认 cp936 会让中文 JSON 从 stdin 解码失败。"""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


def _emit_json(payload: Dict[str, Any], *, pretty: bool = False) -> None:
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print(json.dumps(payload, ensure_ascii=False, indent=2 if pretty else None))


def _resolve_endpoint(args: argparse.Namespace) -> tuple:
    """解析目标端点：显式 host/port 优先，否则按统一后端（18765）自动发现。"""
    host, port = getattr(args, "host", None), getattr(args, "port", None)
    if host is not None and port is not None:
        return str(host), int(port)
    backend = resolve_active_backend(host, port)
    if backend.get("mode") != "absent":
        return str(backend["host"]), int(backend["port"])
    if host is not None:
        return str(host), int(port if port is not None else UNIFIED_API_PORT)
    return str(backend.get("host") or UNIFIED_API_HOST), int(backend.get("port") or UNIFIED_API_PORT)


def _active_backend(args: argparse.Namespace) -> Dict[str, Any]:
    """解析当前 Agent Bridge 后端（桌面端统一 18765 优先，legacy 仅作兜底）。"""
    return resolve_active_backend(getattr(args, "host", None), getattr(args, "port", None))


def _backend_client(args: argparse.Namespace) -> Optional[BridgeHttpClient]:
    backend = _active_backend(args)
    if backend.get("mode") == "absent" or not bool(backend.get("reachable", True)):
        return None
    return make_backend_client(backend)


def _desktop_backend_hint() -> Dict[str, Any]:
    """统一后端离线时的标准引导回执（绝不偷偷拉起野生 18766 守护进程）。"""
    return { "ok": False, "reason": "desktop_backend_not_running", "mode": "absent",
        "unified_backend_port": UNIFIED_API_PORT, "error": (
            f"桌面端统一后端 ({UNIFIED_API_HOST}:{UNIFIED_API_PORT}) 未运行。"
            "请先打开货币战争桌面端（CurrencyWarDesktop），它会自动托管唯一后端与游戏右上角悬浮窗，"
            "避免进程叠加与错杀。"
        ), }


class DaemonBusyError(RuntimeError):
    """后端正在执行上一个动作（busy）：禁止静默降级为进程内真实注入。"""

    def __init__(self, host: str, port: int) -> None:
        self.host, self.port = str(host), int(port)
        super().__init__( f"本地后端 {self.host}:{self.port} 正在执行动作（busy），"
            "已拒绝降级为进程内真实注入；请稍后重试或显式传入 --direct")


def _try_daemon_client(args: argparse.Namespace, *, strict: bool = True) -> Optional[BridgeHttpClient]:
    """连接活跃后端：None=确实不存在（absent）；busy 时按需抛 DaemonBusyError。"""
    if getattr(args, "direct", False):
        return None
    client = _backend_client(args)
    if client is not None or not strict:
        return client
    host, port = _resolve_endpoint(args)
    if probe_daemon_state(host=host, port=port, health_timeout_s=0.3).get("status") == "busy":
        raise DaemonBusyError(host, port)
    return None


class _CliUsageError(Exception):
    """CLI 参数解析错误，供主入口统一转换为纯 UTF-8 JSON 错误回执。"""


class _CliHelpRequested(Exception):
    """帮助请求：帮助文本只走 stderr，stdout 仍然保持 JSON 契约。"""


class _JsonArgumentParser(argparse.ArgumentParser):
    """stdout 严格保持 JSON：help/usage 定向 stderr，错误转为可控异常。"""

    def error(self, message: str) -> None:
        raise _CliUsageError(message)

    def print_help(self, file: Any = None) -> None:  # type: ignore[override]
        super().print_help(sys.stderr if file is None else file)

    def print_usage(self, file: Any = None) -> None:  # type: ignore[override]
        super().print_usage(sys.stderr if file is None else file)

    def exit(self, status: int = 0, message: Optional[str] = None) -> None:  # type: ignore[override]
        if message:
            sys.stderr.write(str(message) if str(message).endswith("\n") else str(message) + "\n")
        try:
            sys.stderr.flush()
        except Exception:
            pass
        if int(status or 0) == 0:
            raise _CliHelpRequested()
        raise _CliUsageError(str(message or f"argparse exited with status {status}").strip())


def _parse_fields_arg(raw: Optional[str]) -> Optional[List[str]]:
    parts = [s.strip() for s in str(raw or "").split(",") if s.strip()]
    return parts or None


# ---------------------------------------------------------------------------
# 表驱动子命令定义：name -> (help, [add_argument 参数表])
# ---------------------------------------------------------------------------
_INDEX = [("--index", {"type": int, "default": 0})]
_HANDLE = [("--handle", "--target", {"dest": "handle", "default": None})]
_NAME = [("name", {"nargs": "?", "default": ""}), ("--name", "-n", {"dest": "name_opt", "default": ""})]
_PROTAGONIST_ARGS = [("--from", "--handle", "--unit", {"dest": "src_handle", "required": True}), ("--to", {"default": "protagonist:0"})]
_ROLL_BUY_ARGS = [
    ("--targets", "--units", {"dest": "targets", "required": True}),
    ("--max-rolls", "--rolls", {"dest": "max_rolls", "type": int, "default": 10}),
    ("--min-gold", "--stop-gold", {"dest": "min_gold", "type": int, "default": 0}),
    ("--max-buys", {"dest": "max_buys", "type": int, "default": 0}),
    ("--stop-on-hit", {"dest": "stop_on_hit", "action": "store_true"}),
    ("--no-hotkeys", {"dest": "use_hotkeys", "action": "store_false", "default": True}),
    ("--settle", {"type": float, "default": 0.32}),
    ("--buy-delay", {"dest": "buy_delay", "type": float, "default": 0.12}),
]

ACT_SPEC: Dict[str, tuple] = { "buy": ("购买商店槽位卡牌", _INDEX + _HANDLE + [("--use-hotkey", {"dest": "use_hotkey", "action": "store_true"})]),
    "refresh": ("点击刷新按钮", [("--index", {"type": int, "default": 0}), ("--use-hotkey", {"dest": "use_hotkey", "action": "store_true"})]),
    "buy-exp": ("点击购买经验（关店备战期自动走 F 快捷键）", [("--times", {"type": int, "default": 1}), ("--delay", {"type": float, "default": 0.14}), ("--use-hotkey", {"dest": "use_hotkey", "action": "store_true"})]),
    "toggle-shop": ("点击金币展开/收起商店", [("--settle", {"type": float, "default": 0.35})]),
    "battle": ("点击出战按钮", [("--force", {"action": "store_true"})]),
    "advance": ("结算翻页/继续推进别名（优先 confirm，否则 battle）", [("--force", {"action": "store_true"})]),
    "confirm": ("点击弹窗确认按钮（确认选择/确认）", []),
    "pick-card": ("选择多选弹窗/三选一/奇美拉/补给/茶歇卡片", _INDEX + _HANDLE + [("--confirm", {"action": "store_true"}), ("--delay", {"type": float, "default": 0.22})]),
    "deploy": ("从备战席拖拽部署角色上场", [("--bench", {"type": int, "default": 0}), ("--from", "--handle", "--unit", {"dest": "src_handle", "default": None}), ("--to", {"default": "front"})]),
    "swap": ("交换场上两个槽位站位", [("--a", {"required": True}), ("--b", {"required": True})]),
    "sell": ("拖拽角色至出售区卖出", [("--target", "--handle", "--unit", "--from", {"dest": "target", "default": None}), ("--bench", {"type": int, "default": None})]),
    "equip": ("将右侧背包装备/消耗品拖拽给目标角色", [("--bag", {"type": int, "default": 0}), ("--from", "--handle", "--item", {"dest": "src_handle", "default": None}), ("--to", "--target", {"dest": "to", "required": True})]),
    "click-item": ("点击开启武装箱/星徽盲袋/聘用书", [("--target", "--handle", "--item", "--from", {"dest": "target", "default": None}), ("--bench", {"type": int, "default": None}), ("--bag", {"type": int, "default": None})]),
    "pickup-mineral": ("拾取掉落晶矿", _INDEX + [("--handle", "--target", {"dest": "handle", "default": None}), ("--all", {"dest": "pickup_all", "action": "store_true"}), ("--rescan", {"action": "store_true"}), ("--delay", {"type": float, "default": 0.14})]),
    "pickup-all-minerals": ("Pick up all visible minerals in one call", [("--rescan", {"action": "store_true"}), ("--delay", {"type": float, "default": 0.14})]),
    "roll-and-buy": ("常规商店原子级批量 D 牌并购买目标棋子（快捷键 1-5 + D）", _ROLL_BUY_ARGS),
    "roll-until": ("roll-and-buy 的别名", _ROLL_BUY_ARGS),
    "open-train-shop": ("点击左上角开拓力徽章打开列车商店（常规商店展开时自动先收起防误买）", []),
    "safe-exit": ("点击左下角安全空位退出特殊弹窗", []),
    "click": ("原始坐标点击（默认捕获帧像素坐标）", [("--x", {"type": float, "required": True}), ("--y", {"type": float, "required": True}), ("--normalized", {"action": "store_true"})]),
    "drag": ("原始坐标拟人拖拽", [("--x1", {"type": float, "required": True}), ("--y1", {"type": float, "required": True}), ("--x2", {"type": float, "required": True}), ("--y2", {"type": float, "required": True}), ("--normalized", {"action": "store_true"})]),
    "key": ("硬件扫描码按键（1-5 / d / f / v / esc / space / enter 等）", [("--key", {"required": True})]),
    "wait": ("等待指定秒数", [("--seconds", {"type": float, "default": 0.35})]),
    "wait-until": ("由后端在本地低频轮询等待状态翻转（替代数十轮 LLM 空转轮询）", [("--until", {"default": "ready", "choices": ["ready", "in_action_false", "combat_end", "modal", "state_change"]}), ("--timeout", {"type": float, "default": 45.0}), ("--interval", {"type": float, "default": 2.5}), ("--confirm-frames", {"dest": "confirm_frames", "type": int, "default": 2}), ("--lite", {"action": "store_true"}), ("--fields", {"default": None})]),
    "retract": ("将场上单位拖回备战席（下场，不消耗出售区）", [("--from", "--handle", "--unit", {"dest": "src_handle", "required": True}), ("--to", {"default": None})]),
    "set-protagonist": ("把指定场上/迷你棋盘英雄拖入固定主角位 protagonist:0", _PROTAGONIST_ARGS), "set_protagonist": ("set-protagonist 的下划线别名", _PROTAGONIST_ARGS),
    "hover": ("移动鼠标到句柄/坐标并悬停（不点击）", [("--handle", "--target", {"dest": "handle", "default": None}), ("--x", {"type": float, "default": None}), ("--y", {"type": float, "default": None}), ("--normalized", {"action": "store_true"}), ("--hold", {"type": float, "default": 0.0})]),
    "scroll": ("在句柄/坐标处滚动滚轮", [("--handle", "--target", {"dest": "handle", "default": None}), ("--delta", {"type": int, "default": None}), ("--clicks", {"type": int, "default": 0}), ("--x", {"type": float, "default": None}), ("--y", {"type": float, "default": None}), ("--normalized", {"action": "store_true"})]),
    "reset-match": ("新对局开始时清空台账与视觉时序锁", []), "reset-abort": ("解除物理急停熔断锁存态（必须显式 --confirm）", [("--confirm", {"action": "store_true"})]),
    "reset_abort": ("reset-abort 的下划线别名", [("--confirm", {"action": "store_true"})]), "focus": ("显式聚焦《崩坏：星穹铁道》游戏窗口并回读前台状态", []),
    "batch": ("单次 CLI 调用顺序执行多步动作（减少 Agent 往返延迟）", [("--json", {"dest": "actions_json", "default": None}), ("--b64", {"dest": "actions_b64", "default": None}), ("--stdin", {"dest": "actions_stdin", "action": "store_true"}), ("--file", {"dest": "actions_file", "default": None}), ("--delay", {"type": float, "default": 0.22}), ("--continue-on-error", {"action": "store_true"}), ("--allow-shifting-handles", {"action": "store_true"})]),
}

_OFFSET = [("--offset", {"type": int, "default": 0})]
QUERY_SPEC: Dict[str, tuple] = { "summary": ("赛季资产总览", []),
    "playbook": ("主 C 一站式合订本（站位/搭档前后排限制/BIS散件配方/光环/红线/本局首领词缀对策，1次替代6~8次查询）", _NAME + [("--bond", {"default": ""})]),
    "role": ("查询角色费用、羁绊、站位、定位与推荐装备", _NAME + [("--bond", {"default": ""}), ("--limit", {"type": int, "default": 65})] + _OFFSET), "bond": ("查询羁绊档位、分类与成员名单", _NAME),
    "item": ("查询装备分类、权重、合成原料与推荐穿戴角色", _NAME + [("--limit", {"type": int, "default": 20})] + _OFFSET),
    "equipment": ("item 的装备查询别名", _NAME + [("--limit", {"type": int, "default": 20})] + _OFFSET),
    "recipe": ("查询成装配方或散件可合成成装列表", _NAME + [("--limit", {"type": int, "default": 12})] + _OFFSET),
    "guides": ("查询非刷成就官方高权攻略阵容", _NAME + [("--bond", {"default": ""}), ("--limit", {"type": int, "default": 5})] + _OFFSET), "kb": ("查询 S2 货币战争结构化核心机制知识库", _NAME),
    "dossier": ("查询高难精选主 C 实战档案", _NAME), "blackbox-stats": ("查询多局真实对局汇总的黑箱经验胜率表", []),
    "strategy": ("查询投资策略 SSOT（权重表 + 官方 wiki + 高影响规则）", _NAME + [("--limit", {"type": int, "default": 8})] + _OFFSET),
    "environment": ("查询投资环境 SSOT（权重表 + 官方 wiki）", _NAME + [("--limit", {"type": int, "default": 8})] + _OFFSET),
    "halo": ("查询主角光环 SSOT", _NAME + [("--limit", {"type": int, "default": 8})] + _OFFSET),
    "boss": ("查询位面首领 SSOT（bwiki 首领表 + 机制克制对策）", _NAME + [("--limit", {"type": int, "default": 10})] + _OFFSET),
    "affix": ("查询敌方词缀 SSOT", _NAME + [("--limit", {"type": int, "default": 20})] + _OFFSET),
    "partner": ("查询奇遇伙伴 SSOT", _NAME + [("--limit", {"type": int, "default": 10})] + _OFFSET),
    "special-rules": ("查询用户特殊规则备注 + 茶歇/奇美拉/梦境交织/特殊多选权重表", _NAME + [("--limit", {"type": int, "default": 10})] + _OFFSET),
    "lessons": ("查询跨局公共复盘经验记忆（默认严格限制 1500 字）", _NAME + [("--limit", {"type": int, "default": 15})]),
    "prior": ("Query distilled self-play and modal synergy priors", _NAME + [("--limit", {"type": int, "default": 20})] + _OFFSET),
}

COACH_SPEC: Dict[str, tuple] = {
    "poll": ("增量拉取清洗后的战略日志、里程碑截图路径、当前生效指导与黑箱概览", [("--match-id", {"dest": "match_id", "default": ""}), ("--since-seq", {"dest": "since_seq", "type": int, "default": 0}), ("--since-offset", {"dest": "since_offset", "type": int, "default": 0}), ("--limit", {"type": int, "default": 60}), ("--log-path", {"dest": "log_path", "default": ""})]),
    "capture-milestone": ("主动抓拍一张清晰里程碑 JPEG（供多模态 LLM 读词缀/首领/选卡）", [("--tag", {"default": "manual_vlm"}), ("--reason", {"default": ""}), ("--match-id", {"dest": "match_id", "default": ""}), ("--stage", {"default": ""}), ("--image", {"dest": "image_path", "default": ""})]),
    "guide": ("下发结构化战略指导（运行中的 autochess 自动热加载生效）", [("--json", {"dest": "payload_json", "default": ""}), ("--match-id", {"dest": "match_id", "default": ""}), ("--carry", "--primary-carry", {"dest": "primary_carry", "default": ""}), ("--main-bond", {"dest": "main_bond", "default": ""}), ("--support-bonds", {"dest": "support_bonds", "default": ""}), ("--prefer", "--preferred-roles", {"dest": "preferred_roles", "default": ""}), ("--forbid", "--forbidden-roles", {"dest": "forbidden_roles", "default": ""}), ("--priority-items", {"dest": "priority_items", "default": ""}), ("--avoid-items", {"dest": "avoid_items", "default": ""}), ("--tempo", {"dest": "tempo_mode", "default": "auto", "choices": ["auto", "fast_8", "reroll_low", "stabilize"]}), ("--bosses", {"dest": "bosses_observed", "default": ""}), ("--affixes", {"dest": "affixes_observed", "default": ""}), ("--reasoning", {"default": ""})]),
    "clear-guidance": ("清除当前生效的 LLM 战略指导", []),
    "record-match": ("写入本局总结并重算黑箱经验概率表", [("--json", {"dest": "payload_json", "default": ""}), ("--file", {"dest": "payload_file", "default": ""})]),
    "stats": ("查看多局黑箱经验概率统计表", []),
    "lessons": ("读取跨局公共复盘经验记忆（默认最近 15 条）", [("--query", "--name", {"dest": "query", "default": ""}), ("--limit", {"type": int, "default": 15}), ("--max-chars", {"dest": "max_chars", "type": int, "default": 1500})]),
    "record-lesson": ("写入/更新一条对局经验教训（跨局公共记忆）", [("--lesson", {"default": ""}), ("--carry", "--primary-carry", {"dest": "primary_carry", "default": ""}), ("--bond", "--main-bond", {"dest": "main_bond", "default": ""}), ("--outcome", {"default": ""}), ("--grade", "--rank-grade", {"dest": "rank_grade", "default": ""}), ("--match-id", {"dest": "match_id", "default": ""}), ("--pinned", {"action": "store_true"})]),
    "prune-lessons": ("裁剪旧教训（默认保留最近 10 条，置顶条目受保护）", [("--keep", {"type": int, "default": 10}), ("--match-id", {"dest": "match_id", "default": ""}), ("--clear-non-pinned", {"dest": "clear_non_pinned", "action": "store_true"})]),
}

OVERLAY_SPEC: Dict[str, tuple] = {
    "open": ("确认/打开桌面端 Tauri 悬浮窗", [("--width", {"type": int, "default": 390}), ("--height", {"type": int, "default": 470}), ("--opacity", {"type": float, "default": 0.92}), ("--no-follow-game", {"dest": "follow_game", "action": "store_false", "default": True})]),
    "close": ("关闭悬浮窗推流", []), "status": ("查看悬浮窗运行状态与当前 feed", []),
    "clear": ("清空悬浮窗内的历史思路记录", []),
    "say": ("向悬浮窗推送 Agent 当前思考链、下一步思路与输出（支持直接位置参数文本）", [("text_pos", {"nargs": "?", "default": ""}), ("--thinking", "--thought", {"dest": "thinking", "default": ""}), ("--plan", "--next-plan", {"dest": "next_plan", "default": ""}), ("--output", "--text", {"dest": "output", "default": ""}), ("--thinking-b64", "--thought-b64", {"dest": "thinking_b64", "default": ""}), ("--plan-b64", {"dest": "plan_b64", "default": ""}), ("--output-b64", {"dest": "output_b64", "default": ""}), ("--stdin", {"action": "store_true"})]),
}

#: 旧 daemon start/restart 参数（桌面端托管后仅作兼容保留，绝不自行拉起进程）
DAEMON_START_ARGS = [ ("--dry-run", {"action": "store_true"}), ("--no-foreground-guard", {"action": "store_true"}),
    ("--device", {"default": None}), ("--click-mode", {"default": "physical", "choices": ["physical", "fast_restore", "background_msg"]}),
    ("--capture-mode", {"default": "on_demand", "choices": ["on_demand", "stream"]}),
    ("--capture-fps", {"type": float, "default": 2.0}), ("--capture-interval", {"type": float, "default": 0.35}),
    ("--lazy-vision", {"action": "store_true"}), ("--elevate", {"dest": "elevated", "action": "store_true", "default": None}),
    ("--no-elevate", {"dest": "elevated", "action": "store_false"}),
    ("--overlay", {"dest": "overlay", "action": "store_true", "default": False}), ("--no-overlay", {"dest": "overlay", "action": "store_false"}),
    ("--legacy-daemon", {"dest": "legacy_daemon", "action": "store_true", "default": False}),
    ("--log-file", {"default": None}), ("--foreground", {"action": "store_true"}), ("--wait-ready", {"type": float, "default": 40.0}), ]


def _add_opts(parser: argparse.ArgumentParser, specs: Sequence[tuple], *, hidden: bool = False) -> None:
    # spec 形如 (flag, kwargs) 或 (flag, alias, kwargs)；kwargs 恒为最后一项
    for spec in specs:
        flags, kwargs = spec[:-1], spec[-1]
        if isinstance(flags, str):
            flags = (flags,)
        parser.add_argument(*flags, help=argparse.SUPPRESS if hidden else None, **kwargs)


def _add_sub_table(sub: Any, table: Dict[str, tuple], parents: List[Any]) -> None:
    for name, (help_txt, opts) in table.items():
        _add_opts(sub.add_parser(name, parents=parents, help=help_txt), opts)


def _build_parser() -> argparse.ArgumentParser:
    p = _JsonArgumentParser(prog="cw", description="崩坏：星穹铁道「货币战争」视觉感知与拟人操控 CLI（Agent 决策层专用接口）")
    p.add_argument("--host", default=None, help=f"后端地址（默认 {DEFAULT_DAEMON_HOST}）")
    p.add_argument("--port", type=int, default=None, help=f"后端端口（默认 {UNIFIED_API_PORT} 统一后端；legacy 默认 {DEFAULT_DAEMON_PORT}，可用 CW_BRIDGE_PORT/CW_DAEMON_PORT 覆盖，且必须显式 CW_ALLOW_LEGACY_DAEMON=1）")
    p.add_argument("--direct", action="store_true", default=False, help="跳过常驻后端，直接在当前进程执行（离线单图测试）")
    p.add_argument("--pretty", action="store_true", default=False, help="格式化缩进输出 JSON")
    p.add_argument("--verbose", action="store_true", default=False, help="向 stderr 输出详细诊断日志")

    # 子命令共享父解析器（SUPPRESS 避免覆盖前置参数，实现全局/动作参数前后置皆可）
    g = _JsonArgumentParser(add_help=False)
    _add_opts(g, [("--host", {"default": argparse.SUPPRESS}), ("--port", {"type": int, "default": argparse.SUPPRESS}),
                  ("--direct", {"action": "store_true", "default": argparse.SUPPRESS}), ("--pretty", {"action": "store_true", "default": argparse.SUPPRESS}),
                  ("--verbose", {"action": "store_true", "default": argparse.SUPPRESS})], hidden=True)
    act_extra = _JsonArgumentParser(add_help=False)
    _add_opts(act_extra, [ ("--dry-run", {"action": "store_true", "default": argparse.SUPPRESS}),
        ("--observe-after", {"action": "store_true", "default": argparse.SUPPRESS}), ("--observe-delay", {"type": float, "default": argparse.SUPPRESS}),
        ("--observe-with-hints", {"dest": "observe_with_hints", "action": "store_true", "default": argparse.SUPPRESS}),
        ("--observe-compact", {"dest": "observe_compact", "action": "store_true", "default": argparse.SUPPRESS}),
        ("--observe-full", {"dest": "observe_compact", "action": "store_false", "default": argparse.SUPPRESS}),
        ("--observe-fields", {"dest": "observe_fields", "default": argparse.SUPPRESS}),
        ("--thought", "--thinking", {"dest": "thought", "default": argparse.SUPPRESS}),
        ("--thought-b64", "--thinking-b64", {"dest": "thought_b64", "default": argparse.SUPPRESS}),
        ("--next-plan", "--plan", {"dest": "next_plan", "default": argparse.SUPPRESS}),
        ("--next-plan-b64", "--plan-b64", {"dest": "next_plan_b64", "default": argparse.SUPPRESS}),
        ("--output", {"dest": "output_text", "default": argparse.SUPPRESS}),
        ("--output-b64", {"dest": "output_b64", "default": argparse.SUPPRESS}),
    ], hidden=True)

    sub = p.add_subparsers(dest="command", required=True)
    p_daemon = sub.add_parser("daemon", parents=[g], help="管理常驻后端（已统一收编到桌面端 FastAPI :18765）")
    sub_d = p_daemon.add_subparsers(dest="daemon_cmd", required=True)
    _add_opts(sub_d.add_parser("start", parents=[g], help="启动/复用桌面端统一后端"), DAEMON_START_ARGS)
    _add_opts(sub_d.add_parser("restart", parents=[g], help="重启桌面端统一后端"), DAEMON_START_ARGS)
    sub_d.add_parser("status", parents=[g], help="查看后端状态")
    sub_d.add_parser("stop", parents=[g], help="停止后端（由桌面端托管，需关闭桌面端）")
    p_rel = sub_d.add_parser("release", parents=[g], help="Release active agent takeover lock")
    p_rel.add_argument("--reason", default="cli_release")

    p_st = sub.add_parser("status", parents=[g], help="查询游戏窗口、捕获状态、视觉模型与权限状态")
    p_st.add_argument("--lite", action="store_true", help="精简状态输出")

    p_cfg = sub.add_parser("config", parents=[g], help="动态修改运行中后端的安全/操控配置")
    _add_opts(p_cfg, [("--dry-run", {"choices": ["true", "false"], "default": None}), ("--require-foreground", {"choices": ["true", "false"], "default": None}),
                      ("--click-mode", {"choices": ["physical", "fast_restore", "background_msg"], "default": None}),
                      ("--capture-mode", {"choices": ["on_demand", "stream"], "default": None}), ("--capture-fps", {"type": float, "default": None}),
                      ("--capture-interval", {"type": float, "default": None}),
                      ("--target-matches", {"type": int, "default": None})])

    p_obs = sub.add_parser("observe", parents=[g], help="捕获画面（或读取离线图片）并返回结构化视觉感知 JSON")
    _add_opts(p_obs, [ ("--image", {"default": None}), ("--no-ocr", {"action": "store_true"}),
        ("--with-hints", {"action": "store_true"}), ("--compact", {"dest": "compact", "action": "store_true", "default": True}),
        ("--full", {"dest": "compact", "action": "store_false"}), ("--lite", {"action": "store_true"}), ("--fields", {"default": None}),
        ("--diagnostics", {"action": "store_true"}), ("--save-annotated", {"nargs": "?", "const": "temp", "default": None}),
        ("--auto-daemon", {"action": "store_true"}), ])

    p_act = sub.add_parser("act", parents=[g], help="按语义句柄或坐标执行拟人模拟操作")
    _add_opts(p_act, [ ("--dry-run", {"action": "store_true", "default": False}),
        ("--observe-after", {"action": "store_true", "default": False}), ("--observe-delay", {"type": float, "default": 0.28}),
        ("--observe-with-hints", "--with-hints", {"dest": "observe_with_hints", "action": "store_true", "default": False}),
        ("--observe-compact", "--compact", {"dest": "observe_compact", "action": "store_true", "default": True}),
        ("--observe-full", {"dest": "observe_compact", "action": "store_false"}), ("--observe-fields", {"dest": "observe_fields", "default": None}),
        ("--thought", "--thinking", {"dest": "thought", "default": None}),
        ("--thought-b64", "--thinking-b64", {"dest": "thought_b64", "default": None}),
        ("--next-plan", "--plan", {"dest": "next_plan", "default": None}),
        ("--next-plan-b64", "--plan-b64", {"dest": "next_plan_b64", "default": None}),
        ("--output", {"dest": "output_text", "default": None}),
        ("--output-b64", {"dest": "output_b64", "default": None}), ])
    _add_sub_table(p_act.add_subparsers(dest="act_cmd", required=True), ACT_SPEC, [g, act_extra])

    q_extra = _JsonArgumentParser(add_help=False)
    _add_opts(q_extra, [("--max-chars", {"dest": "max_chars", "type": int, "default": argparse.SUPPRESS})], hidden=True)
    p_q = sub.add_parser("query", parents=[g, q_extra], help="只读查询赛季 SSOT 角色/羁绊/装备/配方/攻略")
    _add_sub_table(p_q.add_subparsers(dest="query_cmd", required=True), QUERY_SPEC, [g, q_extra])

    p_c = sub.add_parser("coach", parents=[g], help="多模态 LLM 监考与实时战略指导")
    _add_sub_table(p_c.add_subparsers(dest="coach_cmd", required=True), COACH_SPEC, [g])

    p_ov = sub.add_parser("overlay", parents=[g], help="管理桌面端右上角 Tauri 思维链悬浮窗")
    _add_sub_table(p_ov.add_subparsers(dest="overlay_cmd", required=True), OVERLAY_SPEC, [g])
    return p

#: 动作 -> {argparse dest: (运行时段名, 类型)}；类型 None=原样透传，bool=始终下发
ACT_PARAMS: Dict[str, Dict[str, tuple]] = { "buy": {"index": ("index", int), "handle": ("handle", None), "use_hotkey": ("use_hotkey", bool)},
    "refresh": {"index": ("index", int), "use_hotkey": ("use_hotkey", bool)},
    "buy_exp": {"times": ("times", int), "delay": ("delay_s", float), "use_hotkey": ("use_hotkey", bool)},
    "toggle_shop": {"settle": ("settle_s", float)},
    "battle": {"force": ("force", bool)},
    "advance": {"force": ("force", bool)},
    "pick_card": {"index": ("index", int), "handle": ("handle", None), "confirm": ("confirm", bool), "delay": ("delay_s", float)},
    "deploy": {"bench": ("bench", int), "to": ("to", None), "src_handle": ("from", None)}, "swap": {"a": ("a", None), "b": ("b", None)},
    "sell": {"target": ("target", None), "bench": ("bench", int)}, "equip": {"bag": ("bag", int), "to": ("to", None), "src_handle": ("from", None)},
    "click_item": {"target": ("target", None), "bench": ("bench", int), "bag": ("bag", int)},
    "pickup_mineral": {"index": ("index", int), "handle": ("handle", None), "pickup_all": ("all", bool), "rescan": ("rescan", bool), "delay": ("delay_s", float)},
    "pickup_all_minerals": {"rescan": ("rescan", bool), "delay": ("delay_s", float)},
    "roll_and_buy": {"targets": ("targets", None), "max_rolls": ("max_rolls", int), "min_gold": ("min_gold", int), "max_buys": ("max_buys", int), "stop_on_hit": ("stop_on_hit", bool), "use_hotkeys": ("use_hotkeys", bool), "settle": ("settle_s", float), "buy_delay": ("buy_delay_s", float)},
    "roll_until": {"targets": ("targets", None), "max_rolls": ("max_rolls", int), "min_gold": ("min_gold", int), "max_buys": ("max_buys", int), "stop_on_hit": ("stop_on_hit", bool), "use_hotkeys": ("use_hotkeys", bool), "settle": ("settle_s", float), "buy_delay": ("buy_delay_s", float)},
    "click": {"x": ("x", float), "y": ("y", float), "normalized": ("normalized", bool)},
    "drag": {"x1": ("x1", float), "y1": ("y1", float), "x2": ("x2", float), "y2": ("y2", float), "normalized": ("normalized", bool)},
    "key": {"key": ("key", None)}, "wait": {"seconds": ("seconds", float)},
    "retract": {"src_handle": ("from", None), "to": ("to", None)}, "set_protagonist": {"src_handle": ("from", None), "to": ("to", None)},
    "hover": {"hold": ("hold_s", float), "handle": ("handle", None), "x": ("x", float), "y": ("y", float), "normalized": ("normalized", bool)},
    "scroll": {"clicks": ("clicks", int), "delta": ("delta", int), "handle": ("handle", None), "x": ("x", float), "y": ("y", float), "normalized": ("normalized", bool)},
    "reset_abort": {"confirm": ("confirm", bool)}, }

#: coach guide 的逗号分隔列表参数
_CSV_KEYS = ("support_bonds", "preferred_roles", "forbidden_roles", "priority_items", "avoid_items", "bosses_observed", "affixes_observed")


def _act_params(args: argparse.Namespace) -> tuple:
    """把 argparse 命名空间压成运行时段名参数表（特殊命令单独处理）。"""
    cmd = str(args.act_cmd).strip().lower().replace("-", "_")
    if cmd == "wait_until":
        params: Dict[str, Any] = { "until": str(getattr(args, "until", "ready") or "ready"),
            "timeout_s": float(getattr(args, "timeout", 45.0)), "poll_interval_s": float(getattr(args, "interval", 2.5)),
            "confirm_frames": max(1, int(getattr(args, "confirm_frames", 2) or 2)),
            "compact": bool(getattr(args, "observe_compact", True)), "with_hints": bool(getattr(args, "observe_with_hints", False)),
            "lite": bool(getattr(args, "lite", False)), }
        fields = _parse_fields_arg(getattr(args, "fields", None) or getattr(args, "observe_fields", None))
        if fields:
            params["fields"] = fields
        return cmd, params
    if cmd == "pickup_all_minerals":
        return "pickup_mineral", {
            "all": True,
            "rescan": bool(getattr(args, "rescan", False)),
            "delay_s": float(getattr(args, "delay", 0.14)),
        }
    if cmd == "batch":
        return cmd, _batch_params(args)
    params = {}
    for dest, (key, conv) in ACT_PARAMS.get(cmd, {}).items():
        val = getattr(args, dest, None)
        if conv is bool:
            params[key] = bool(val)
        elif val is None or (conv is None and not val):
            continue
        else:
            params[key] = conv(val) if conv is not None else val
    return cmd, params


def _batch_params(args: argparse.Namespace) -> Dict[str, Any]:
    raw = getattr(args, "actions_json", None)
    if getattr(args, "actions_b64", None):
        raw = _decode_b64_text(getattr(args, "actions_b64", None))
    elif getattr(args, "actions_stdin", False):
        raw = sys.stdin.read()
    elif getattr(args, "actions_file", None):
        raw = Path(args.actions_file).expanduser().read_text(encoding="utf-8")
    elif raw == "-":
        raw = sys.stdin.read()
    elif isinstance(raw, str) and raw.startswith("@") and len(raw) > 1:
        raw = Path(raw[1:]).expanduser().read_text(encoding="utf-8")
    if not raw or not str(raw).strip():
        raise ValueError("batch 需要提供 --json JSON数组（或 --json - 从 stdin 读取）或 --file 路径")
    actions = json.loads(raw)
    opts: Dict[str, Any] = {}
    if isinstance(actions, dict):
        opts = dict(actions)
        actions = opts.pop("actions", None)
    if not isinstance(actions, list) or not actions:
        raise ValueError("batch 需要非空 JSON 动作数组（或带 actions 字段的对象）")
    return { "actions": actions,
        "delay_s": float(opts.get("delay_s", args.delay)),
        "stop_on_error": bool(opts.get("stop_on_error", not bool(getattr(args, "continue_on_error", False)))),
        "allow_shifting_handles": bool(opts.get("allow_shifting_handles", bool(getattr(args, "allow_shifting_handles", False)))), }


def _coach_params(args: argparse.Namespace) -> Dict[str, Any]:
    cmd = str(args.coach_cmd).strip().lower().replace("-", "_")
    if cmd == "poll":
        return {"match_id": str(args.match_id or ""), "since_seq": int(args.since_seq or 0),
                "since_offset": int(args.since_offset or 0), "limit": int(args.limit or 60), "log_path": str(args.log_path or "")}
    if cmd == "capture_milestone":
        return {"tag": str(args.tag or "manual_vlm"), "reason": str(args.reason or ""), "match_id": str(args.match_id or ""), "stage": str(args.stage or ""),
                "image_path": str(args.image_path or "")}
    if cmd == "guide":
        params: Dict[str, Any] = {}
        raw_j = str(args.payload_json or "").strip()
        if raw_j:
            parsed = json.loads(sys.stdin.read() if raw_j == "-" else raw_j)
            if isinstance(parsed, dict):
                params.update(parsed)
        for key in ("match_id", "primary_carry", "main_bond", "reasoning"):
            if getattr(args, key, ""):
                params[key] = str(getattr(args, key))
        for key in _CSV_KEYS:
            val = str(getattr(args, key, "") or "").strip()
            if val:
                params[key] = [x.strip() for x in val.split(",") if x.strip()]
        if getattr(args, "tempo_mode", "") and ("tempo_mode" not in params or args.tempo_mode != "auto"):
            params["tempo_mode"] = str(args.tempo_mode)
        return params
    if cmd == "record_match":
        raw = str(args.payload_file or "").strip()
        if raw:
            raw = Path(raw).expanduser().read_text(encoding="utf-8")
        else:
            raw = str(args.payload_json or "").strip()
            if raw == "-":
                raw = sys.stdin.read()
        if not raw:
            raise ValueError("record-match 需要 --json JSON 或 --file 路径")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("record-match JSON 必须是对象")
        return parsed
    if cmd == "lessons":
        return {"query": str(args.query or ""), "limit": int(args.limit or 15), "max_chars": int(args.max_chars or 1500)}
    if cmd == "record_lesson":
        text = str(args.lesson or "")
        if text.strip() == "-":
            text = sys.stdin.read()
        return {"lesson": text, "match_id": str(args.match_id or ""), "primary_carry": str(args.primary_carry or ""),
                "main_bond": str(args.main_bond or ""), "outcome": str(args.outcome or ""),
                "rank_grade": str(args.rank_grade or ""), "pinned": bool(args.pinned)}
    if cmd == "prune_lessons":
        return {"keep": int(args.keep or 10), "match_id": str(args.match_id or ""), "clear_non_pinned": bool(args.clear_non_pinned)}
    return {}


def _daemon_reply(args: argparse.Namespace, backend: Dict[str, Any], pretty: bool) -> int:
    """daemon 生命周期统一回执：唯一后端由桌面端托管，绝不自行拉起/击杀进程。"""
    host = str(backend.get("host") or UNIFIED_API_HOST)
    port = int(backend.get("port") or UNIFIED_API_PORT)
    cmd = str(args.daemon_cmd)
    is_reachable = backend.get("mode") != "absent" and bool(backend.get("reachable", True))
    if cmd == "status":
        if is_reachable:
            st = make_backend_client(backend).health(timeout_s=1.0) or {}
            if st:
                _emit_json({"ok": True, "running": True, "mode": backend.get("mode"), "unified_backend": backend.get("mode") == "unified_api", "host": host,
                            "port": port, "api_prefix": backend.get("api_prefix"), "status": st}, pretty=pretty)
                return 0
        _emit_json({"ok": True, "running": False, "mode": "absent", "host": host, "port": port, "unified_backend_port": UNIFIED_API_PORT,
                    "hint": "请先打开货币战争桌面端（CurrencyWarDesktop）启动唯一后端", "state_file": read_daemon_state()}, pretty=pretty)
        return 0
    if cmd == "release":
        if not is_reachable:
            _emit_json(_desktop_backend_hint(), pretty=pretty)
            return 1
        res = make_backend_client(backend).post("/release", {"reason": str(getattr(args, "reason", "cli_release") or "cli_release")}, timeout_s=5.0)
        _emit_json(res, pretty=pretty)
        return 0 if res.get("ok") else 1
    if cmd == "stop":
        _emit_json({"ok": True, "stopped": False, "mode": backend.get("mode"), "unified_backend": True,
                    "message": "统一后端由桌面端托管：请直接关闭货币战争桌面端（CurrencyWarDesktop）以停止后端"}, pretty=pretty)
        return 0
    if is_reachable:
        _emit_json({"ok": True, "already_running": True, "unified_backend": True, "host": host, "port": port, "api_prefix": UNIFIED_AGENT_PREFIX,
                    "message": f"已连接桌面端统一后端 ({host}:{port})，无需再起独立守护进程"}, pretty=pretty)
        return 0
    _emit_json(_desktop_backend_hint(), pretty=pretty)
    return 1


def _observe_payload(args: argparse.Namespace) -> Dict[str, Any]:
    return {"image_path": args.image, "run_ocr": not bool(args.no_ocr), "save_annotated": args.save_annotated,
            "with_hints": bool(args.with_hints), "compact": bool(args.compact), "lite": bool(getattr(args, "lite", False)),
            "fields": _parse_fields_arg(getattr(args, "fields", None)), "diagnostics": bool(getattr(args, "diagnostics", False))}


def _main_impl(argv: Optional[Sequence[str]] = None) -> int:
    _force_utf8_stdio()
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except _CliHelpRequested:
        _emit_json({"ok": True, "reason": "help", "help_written_to": "stderr"})
        return 0
    except _CliUsageError as exc:
        _emit_json({"ok": False, "error": str(exc), "reason": "cli_usage_error"})
        return 2
    _configure_stderr_logging(verbose=bool(args.verbose), log_file=getattr(args, "log_file", None))
    pretty, command = bool(args.pretty), args.command

    if command == "daemon":
        return _daemon_reply(args, _active_backend(args), pretty)

    if command == "status":
        want_lite = bool(getattr(args, "lite", False))
        backend = _active_backend(args)
        client = _try_daemon_client(args, strict=False)
        if client is not None:
            st = client.health(timeout_s=2.0, lite=want_lite) or {"ok": False, "error": "health check failed"}
            if isinstance(st, dict):
                st.setdefault("mode", backend.get("mode"))
                st.setdefault("unified_backend", backend.get("mode") == "unified_api")
                if backend.get("mode") == "unified_api":
                    st.setdefault("host", backend.get("host"))
                    st.setdefault("port", backend.get("port"))
            _emit_json(st, pretty=pretty)
            return 0 if st.get("ok") else 1
        bridge = _load_bridge_cls()(lazy_vision=True)
        try:
            st = bridge.status(lite=want_lite)
        finally:
            bridge.close()
        st.update({"daemon": {"running": False}, "mode": "absent", "unified_backend": False, "hint": _desktop_backend_hint()["error"]})
        _emit_json(st, pretty=pretty)
        return 0

    if command == "config":
        client = _try_daemon_client(args)
        if client is None:
            _emit_json(_desktop_backend_hint(), pretty=pretty)
            return 1
        payload: Dict[str, Any] = {}
        for flag, key in (("dry_run", "dry_run"), ("require_foreground", "require_foreground"), ("click_mode", "click_mode"), ("capture_mode", "capture_mode")):
            val = getattr(args, flag, None)
            if val is not None:
                payload[key] = (val == "true") if key in ("dry_run", "require_foreground") else val
        if args.capture_fps is not None:
            payload["capture_fps"] = float(args.capture_fps)
        if args.capture_interval is not None:
            payload["capture_min_interval_s"] = float(args.capture_interval)
        if getattr(args, "target_matches", None) is not None:
            payload["target_matches"] = int(args.target_matches)
        res = client.post("/config", payload)
        _emit_json(res, pretty=pretty)
        return 0 if res.get("ok") else 1

    if command == "observe":
        client = _try_daemon_client(args)
        if client is None and not args.direct and not args.image:
            # 实时视觉必须走统一后端（零重复模型加载）；离线单图测试仍可用 --image 直跑
            _emit_json(_desktop_backend_hint(), pretty=pretty)
            return 1
        if client is not None:
            res = client.post("/observe", _observe_payload(args), timeout_s=45.0)
        else:
            bridge = _load_bridge_cls()(lazy_vision=True)
            try:
                payload = _observe_payload(args)
                res = bridge.observe(image_path=payload.pop("image_path"), **payload)
            finally:
                bridge.close()
        _emit_json(res, pretty=pretty)
        return 0 if res.get("ok") else 1

    if command == "act":
        try:
            act_name, params = _act_params(args)
        except Exception as exc:
            _emit_json({"ok": False, "error": f"动作参数解析失败: {exc}", "reason": "invalid_params"}, pretty=pretty)
            return 1
        obs_fields = _parse_fields_arg(getattr(args, "observe_fields", None))
        client = _try_daemon_client(args)
        if client is not None:
            payload: Dict[str, Any] = { "action": act_name, "params": params, "dry_run": True if args.dry_run else None,
                "observe_after": bool(args.observe_after), "observe_delay_s": float(args.observe_delay),
                "observe_with_hints": bool(getattr(args, "observe_with_hints", False)), "observe_compact": bool(getattr(args, "observe_compact", True)),
                "observe_fields": obs_fields, }
            for attr, b64_attr, key in (("thought", "thought_b64", "thinking"), ("next_plan", "next_plan_b64", "next_plan"), ("output_text", "output_b64", "output")):
                val = _decode_b64_text(getattr(args, b64_attr, None)) if getattr(args, b64_attr, None) else getattr(args, attr, None)
                if val:
                    payload[key] = str(val)
            act_timeout = 45.0
            if act_name == "wait_until":
                act_timeout = max(45.0, float(params.get("timeout_s", 45.0)) + 15.0)
            elif act_name in ("roll_and_buy", "roll_until"):
                act_timeout = max(45.0, float(params.get("max_rolls", 10)) * 2.5 + 25.0)
            elif act_name == "wait":
                act_timeout = max(45.0, float(params.get("seconds", 0.3)) + 15.0)
            res = client.post("/act", payload, timeout_s=act_timeout)
            _emit_json(res, pretty=pretty)
            return 0 if res.get("ok") else 1
        if not args.direct:
            # 离线/无后端：实机键鼠必须走桌面端统一后端，绝不在 CLI 进程里私自注入
            _emit_json(_desktop_backend_hint(), pretty=pretty)
            return 1
        if any(getattr(args, a, None) for a in ("thought", "next_plan", "output_text")):
            push_file_feed_fallback(thinking=str(getattr(args, "thought", "") or ""), next_plan=str(getattr(args, "next_plan", "") or ""),
                                    output=str(getattr(args, "output_text", "") or ""), action=act_name)
        bridge = _load_bridge_cls()(dry_run=bool(args.dry_run), lazy_vision=True)
        try:
            res = bridge.execute(act_name, params, dry_run=True if args.dry_run else None, observe_after=bool(args.observe_after),
                                 observe_delay_s=float(args.observe_delay), observe_with_hints=bool(getattr(args, "observe_with_hints", False)),
                                 observe_compact=bool(getattr(args, "observe_compact", True)), observe_fields=obs_fields)
        finally:
            bridge.close()
        _emit_json(res, pretty=pretty)
        return 0 if res.get("ok") else 1

    if command == "query":
        # CLI 子命令用连字符（special-rules），运行时统一用下划线 kind；equipment 映射为 item
        kind = str(args.query_cmd).strip().lower().replace("-", "_")
        if kind in ("equipment", "equip", "items"):
            kind = "item"
        name = str(getattr(args, "name_opt", "") or getattr(args, "name", "") or "")
        bond = str(getattr(args, "bond", "") or "")
        limit = int(getattr(args, "limit", 10) or 10)
        offset = max(0, int(getattr(args, "offset", 0) or 0))
        max_chars = getattr(args, "max_chars", None)
        if max_chars is None and kind == "lessons":
            max_chars = 1500
        payload = {"kind": kind, "name": name, "bond": bond, "limit": limit, "offset": offset}
        if max_chars is not None:
            payload["max_chars"] = int(max_chars)
        client = _try_daemon_client(args)
        if client is not None:
            res = client.post("/query", payload, timeout_s=10.0)
        else:
            bridge = _load_bridge_cls()(lazy_vision=True)
            try:
                res = bridge.query( kind, name=name, bond=bond, limit=limit, offset=offset,
                    max_chars=None if max_chars is None else int(max_chars))
            finally:
                bridge.close()
        _emit_json(res, pretty=pretty)
        return 0 if res.get("ok") else 1

    if command == "coach":
        try:
            c_cmd = str(args.coach_cmd).strip().lower().replace("-", "_")
            c_params = _coach_params(args)
        except Exception as exc:
            _emit_json({"ok": False, "error": f"coach 参数解析失败: {exc}", "reason": "invalid_params"}, pretty=pretty)
            return 1
        client = _try_daemon_client(args)
        if client is not None:
            res = client.post("/coach", {"command": c_cmd, "params": c_params}, timeout_s=20.0)
        else:
            bridge = _load_bridge_cls()(lazy_vision=True)
            try:
                res = bridge.coach(c_cmd, c_params)
            finally:
                bridge.close()
        _emit_json(res, pretty=pretty)
        return 0 if res.get("ok") else 1

    if command == "overlay":
        return _overlay_reply(args, _try_daemon_client(args), pretty)
    return 1


def _overlay_reply(args: argparse.Namespace, client: Optional[BridgeHttpClient], pretty: bool) -> int:
    """悬浮窗命令统一走桌面端 Tauri HUD；后端离线时读本地 feed 文件兜底。"""
    cmd = str(args.overlay_cmd)
    if cmd == "status":
        if client is not None:
            _emit_json({"ok": True, "mode": "tauri_hud", "running": True, "unified_backend": True,
                        "feed": client.get("/overlay/feed?since=0", timeout_s=3.0) or {}, "message": TAURI_HUD_MESSAGE}, pretty=pretty)
            return 0
        _emit_json({"ok": True, "mode": "tauri_hud", "running": False, "unified_backend": False,
                    "offline_fallback": True, "feed": read_file_feed_snapshot(since=0) or {}, "message": "桌面端统一后端未运行；已读取本地 feed 文件兜底"}, pretty=pretty)
        return 0
    if cmd == "open":
        if client is not None:
            res = client.post("/overlay/open", {}, timeout_s=3.0)
            res.setdefault("mode", "tauri_hud")
        else:
            res = {"ok": True, "mode": "tauri_hud", "running": False, "spawned": False, "message": f"{TAURI_HUD_MESSAGE}；当前桌面端统一后端未运行，打开桌面端后悬浮窗会自动出现"}
        _emit_json(res, pretty=pretty)
        return 0 if res.get("ok") else 1
    if cmd == "close":
        if client is not None:
            res = client.post("/overlay/close", {"clear": True}, timeout_s=3.0)
        else:
            from core.agent_bridge.overlay_feed import get_overlay_feed_path
            from core.infra.atomic_io import atomic_write_json

            feed_p = get_overlay_feed_path()
            if feed_p.is_file():
                atomic_write_json(feed_p, {"ok": True, "seq": 0, "latest_next_plan": "", "hud": {}, "entries": []})
            res = {"ok": True, "mode": "tauri_hud", "stopped": False, "cleared": True,
                   "message": "已清空本局悬浮窗播报（Tauri 悬浮窗由桌面端托管，按 F9 可随时显隐/折叠）"}
        _emit_json(res, pretty=pretty)
        return 0 if res.get("ok") else 1
    if cmd == "clear":
        if client is not None:
            res = client.post("/overlay/clear", {}, timeout_s=3.0)
        else:
            from core.agent_bridge.overlay_feed import get_overlay_feed_path
            from core.infra.atomic_io import atomic_write_json

            feed_p = get_overlay_feed_path()
            if feed_p.is_file():
                atomic_write_json(feed_p, {"ok": True, "seq": 0, "latest_next_plan": "", "hud": {}, "entries": []})
            res = {"ok": True, "cleared": True, "file_cleared": True, "mode": "tauri_hud"}
        _emit_json(res, pretty=pretty)
        return 0 if res.get("ok") else 1
    thinking_txt = _decode_b64_text(getattr(args, "thinking_b64", "")) if getattr(args, "thinking_b64", "") else str(args.thinking or "")
    plan_txt = _decode_b64_text(getattr(args, "plan_b64", "")) if getattr(args, "plan_b64", "") else str(args.next_plan or "")
    output_txt = _decode_b64_text(getattr(args, "output_b64", "")) if getattr(args, "output_b64", "") else str(args.output or "")
    pos_txt = str(getattr(args, "text_pos", "") or "").strip()
    if pos_txt and not output_txt:
        output_txt = pos_txt
    if bool(getattr(args, "stdin", False)):
        raw_in = sys.stdin.read().strip()
        if raw_in:
            try:
                parsed_in = json.loads(raw_in)
            except Exception:
                parsed_in = None
            if isinstance(parsed_in, dict):
                thinking_txt = str(parsed_in.get("thinking") or parsed_in.get("thought") or thinking_txt)
                plan_txt = str(parsed_in.get("next_plan") or parsed_in.get("plan") or plan_txt)
                output_txt = str(parsed_in.get("output") or parsed_in.get("text") or output_txt)
            elif not thinking_txt:
                thinking_txt = raw_in
    payload = {"thinking": thinking_txt, "next_plan": plan_txt, "output": output_txt}
    if client is not None:
        res = client.post("/overlay/push", payload, timeout_s=3.0)
    else:
        res = push_file_feed_fallback(**payload)
        res["offline_fallback"] = True
    res["overlay"] = {"mode": "tauri_hud", "running": client is not None, "message": TAURI_HUD_MESSAGE}
    _emit_json(res, pretty=pretty)
    return 0 if res.get("ok") else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI 主入口：后端 busy 时输出结构化 daemon_busy 回执（绝不静默降级为实机注入）。"""
    try:
        return _main_impl(argv)
    except DaemonBusyError as exc:
        _emit_json({"ok": False, "reason": "daemon_busy", "host": exc.host, "port": exc.port, "error": str(exc)}, pretty=False)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
