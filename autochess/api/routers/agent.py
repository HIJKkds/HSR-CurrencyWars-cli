"""api/routers/agent.py - Agent Bridge 统一后端（/api/v1/agent/*）"""
from __future__ import annotations
import logging, math, tempfile, threading, time
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Body, HTTPException, Request
from core.agent_bridge.overlay_feed import OverlayFeedStore, get_overlay_feed_path
from core.agent_bridge.runtime import CurrencyWarsBridge

logger = logging.getLogger("CurrencyWarAPI.Agent")
router = APIRouter(prefix="/api/v1/agent", tags=["agent"])

#: 统一后端事件主题（Tauri 悬浮窗订阅 /ws/events 后按此主题过滤）
AGENT_FEED_TOPIC = "agent.feed"
#: Tauri 悬浮窗承接思考与输出的标准回执文案（overlay open/close 共用）
TAURI_HUD_MESSAGE = "Agent 思考与输出已直接推送到桌面端右上角 Tauri 悬浮窗（按 F9 显隐）"
_HUD = {"mode": "tauri_hud", "running": True, "message": TAURI_HUD_MESSAGE}

def _parse_int(value: Any, *, default: int, name: str, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    if isinstance(value, bool):
        raise HTTPException(status_code=400, detail={"ok": False, "code": "invalid_params", "reason": "invalid_params",
                                                    "param": name, "message": f"非法整数参数 {name}: {value!r}"})
    try:
        if isinstance(value, float) and not value.is_integer():
            raise ValueError("non-integer float")
        num = int(value)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail={"ok": False, "code": "invalid_params", "reason": "invalid_params",
                                                    "param": name, "message": f"非法整数参数 {name}: {value!r}"})
    if lo is not None: num = max(lo, num)
    if hi is not None: num = min(hi, num)
    return num

def _parse_float(value: Any, *, default: float, name: str, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    if isinstance(value, bool):
        raise HTTPException(status_code=400, detail={"ok": False, "code": "invalid_params", "reason": "invalid_params",
                                                    "param": name, "message": f"非法数值参数 {name}: {value!r}"})
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail={"ok": False, "code": "invalid_params", "reason": "invalid_params",
                                                    "param": name, "message": f"非法数值参数 {name}: {value!r}"})
    if not math.isfinite(num):
        raise HTTPException(status_code=400, detail={"ok": False, "code": "invalid_params", "reason": "invalid_params",
                                                    "param": name, "message": f"非法数值参数 {name}: {value!r}"})
    if lo is not None: num = max(lo, num)
    if hi is not None: num = min(hi, num)
    return num

def _validate_project_or_temp_path(raw_path: Any, project_root: Path) -> Optional[str]:
    raw = str(raw_path or "").strip()
    if not raw:
        return None
    proj_root = project_root.resolve()
    tmp_root = Path(tempfile.gettempdir()).resolve()
    cand = Path(raw).expanduser()
    if not cand.is_absolute():
        cand = proj_root / cand
    try:
        resolved = cand.resolve()
    except (OSError, RuntimeError):
        return "path_outside_project"
    if resolved.is_relative_to(proj_root) or resolved.is_relative_to(tmp_root):
        return None
    return "path_outside_project"

_OBSERVE_KEYS = ("image_path", "run_ocr", "with_hints", "compact", "lite", "fields", "diagnostics", "save_annotated")
# 仅等待/解除熔断的动作不触发物理键鼠接管，避免 Coach 监考或纯只读等待意外中断自动对局
_NON_TAKEOVER_ACTIONS = frozenset({"wait", "wait_until", "reset_abort"})
_ACT_ENVELOPE_KEYS = frozenset({
    "action", "action_type", "dry_run", "observe_after", "observe_delay_s", "observe_with_hints", "observe_compact",
    "observe_fields", "thought", "thinking", "next_plan", "plan", "output",
})

class AgentBridgeService:
    """桌面端统一后端的 Agent Bridge 托管服务（线程安全、懒加载、视觉模型单实例）。"""
    def __init__(self, *, ctx: Any = None, engine_service: Any = None, event_bus: Any = None,
                 project_root: Optional[Path] = None, persist_feed: bool = True) -> None:
        self.ctx = ctx
        self.engine_service = engine_service if engine_service is not None else getattr(ctx, "engine_service", None)
        self.event_bus = event_bus if event_bus is not None else getattr(ctx, "event_bus", None)
        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent.parent
        self._lock = threading.RLock()
        self._bridge: Optional[CurrencyWarsBridge] = None
        self._closed = False
        self._recognizer_from_bridge = False
        # Agent 接管互斥锁：Play 模式实机控制时置位，自动停止并禁止启动内置自动对局（Coach 模式不置位）
        self._takeover_active: bool = False
        self._takeover_since: Optional[float] = None
        self._takeover_reason: str = ""
        self.feed = OverlayFeedStore(persist_path=get_overlay_feed_path() if persist_feed else None)
    @staticmethod
    def _first(payload: Dict[str, Any], *keys: str) -> str:
        """按顺序取第一个非空 payload 字段（兼容 thought/thinking、plan/next_plan 等别名）。"""
        for key in keys:
            value = str(payload.get(key) or "").strip()
            if value: return value
        return ""

    @staticmethod
    def _integrity() -> Dict[str, Any]:
        from core.infra.elevation import get_process_integrity_level, is_admin
        il = get_process_integrity_level()
        return {"admin": bool(is_admin()), "integrity_level": il.get("label"), "ui_access": il.get("ui_access")}

    def is_takeover_active(self) -> bool:
        """当前是否处于外部 Agent 实机接管态（置位期间禁止启动/恢复内置自动对局）。"""
        with self._lock: return bool(self._takeover_active)
    def uses_recognizer(self, recognizer: Any) -> bool:
        """判断给定识别器是否正被 AgentBridge 持有（防止 EngineService.stop() 误释放共享模型）。"""
        if recognizer is None: return False
        with self._lock:
            return bool(self._bridge is not None and getattr(self._bridge, "_recognizer", None) is recognizer)
    def _publish_engine_status(self) -> None:
        es = self.engine_service
        if es is not None and self.event_bus is not None and hasattr(es, "get_engine_status"):
            try: self.event_bus.publish("engine.status", es.get_engine_status().model_dump())
            except Exception as exc: logger.warning("广播 engine.status 失败（已忽略）: %s", exc)
    def claim_takeover(self, *, reason: str = "agent_act") -> Dict[str, Any]:
        """进入外部 Agent 实机接管态，并自动安全停止任何运行中的内置自动对局（绝不关闭 18765）。"""
        reason_str = str(reason or "agent_act")
        # 先在锁内置位 _takeover_active，杜绝停止内置引擎的空窗期内被并发 start() 绕过（TOCTOU 防护）
        with self._lock:
            already = bool(self._takeover_active)
            prev_since = self._takeover_since
            prev_reason = self._takeover_reason
            self._takeover_active = True
            if not already:
                self._takeover_since = round(time.time(), 3)
            self._takeover_reason = reason_str
        stopped_engine = False
        es = self.engine_service
        if es is not None:
            need_stop = (
                getattr(es, "_engine_state", "idle") in ("running", "starting", "paused", "stopping")
                or getattr(es, "_stopping_runner", None) is not None
            )
            if need_stop:
                try:
                    logger.info("检测到外部 Agent 接管操控 (%s)，自动停止内置自动对局以彻底隔离键鼠与推理模型",
                                reason_str)
                    es.stop()
                except Exception as exc:
                    logger.warning("Agent 接管时停止内置自动对局异常: %s", exc)
                cur_state = getattr(es, "_engine_state", "idle")
                cur_stopping = getattr(es, "_stopping_runner", None)
                if cur_state != "idle" or cur_stopping is not None:
                    with self._lock:
                        self._takeover_active = already
                        self._takeover_since = prev_since
                        self._takeover_reason = prev_reason
                    self._publish_engine_status()
                    return {
                        "ok": False,
                        "agent_takeover": False,
                        "reason": "engine_stop_timeout",
                        "engine_state": cur_state,
                        "error": f"内置自动对局尚未完全退出 (state={cur_state})，暂不能安全接管",
                        "message": f"内置自动对局尚未完全退出 (state={cur_state})，请稍后重试",
                    }
                stopped_engine = True
                if hasattr(es, "add_log"):
                    try: es.add_log("外部 Agent 已接管操控，内置自动对局已自动停止并隔离", "info")
                    except Exception: pass
        self._publish_engine_status()
        if not already or stopped_engine: self.publish_feed()
        return {
            "ok": True, "agent_takeover": True, "takeover_since": self._takeover_since,
            "reason": self._takeover_reason, "auto_engine_stopped": stopped_engine,
            "message": ("已进入 Agent 接管模式并自动停止内置自动对局（内置推理模型已隔离）" if stopped_engine
                        else "已进入 Agent 接管模式（内置自动对局已锁定隔离）"),
        }
    def release_takeover(self, *, reason: str = "manual") -> Dict[str, Any]:
        """退出外部 Agent 实机接管态，解除对内置自动对局的启动锁定。"""
        with self._lock:
            was_active = bool(self._takeover_active)
            self._takeover_active, self._takeover_since, self._takeover_reason = False, None, ""
        es = self.engine_service
        if was_active and es is not None and hasattr(es, "add_log"):
            try: es.add_log("已释放 Agent 接管，可重新启动内置自动对局", "info")
            except Exception: pass
        self._publish_engine_status()
        self.publish_feed()
        return {"ok": True, "agent_takeover": False, "was_active": was_active,
                "reason": str(reason or "manual"), "message": "已释放 Agent 接管，桌面端内置自动对局已解锁"}
    def _peek_engine_recognizer(self) -> Any:
        """读取 EngineService 已持有的识别器（不触发加载，避免启动即吃 1.65GB）。"""
        es = self.engine_service
        if es is None: return None
        lock = getattr(es, "_lock", None)
        try:
            if lock is not None:
                with lock: return getattr(es, "_recognizer", None)
            return getattr(es, "_recognizer", None)
        except Exception: return None
    def _adopt_bridge_recognizer(self) -> None:
        """若 bridge 先加载了识别器，则回挂给 EngineService 共享，杜绝第二份模型。"""
        bridge, es = self._bridge, self.engine_service
        if bridge is None or es is None: return
        rec = getattr(bridge, "_recognizer", None)
        if rec is None: return
        lock = getattr(es, "_lock", None)
        try:
            if lock is not None:
                with lock:
                    if getattr(es, "_recognizer", None) is None:
                        es._recognizer = rec; self._recognizer_from_bridge = True
            elif getattr(es, "_recognizer", None) is None:
                es._recognizer = rec; self._recognizer_from_bridge = True
        except Exception as exc:
            logger.warning("回挂共享视觉识别器失败（不影响本次调用）: %s", exc)
    def ensure_bridge(self) -> CurrencyWarsBridge:
        """懒创建唯一 CurrencyWarsBridge，并共享 EngineService 已有识别器（若已加载）。"""
        with self._lock:
            if self._closed: raise RuntimeError("AgentBridgeService 已关闭")
            if self._bridge is None:
                self._bridge = CurrencyWarsBridge(
                    dry_run=False, lazy_vision=True, recognizer=self._peek_engine_recognizer(),
                    capture_mode="on_demand", capture_fps=2.0, capture_min_interval_s=0.35)
            return self._bridge
    @property
    def bridge(self) -> Optional[CurrencyWarsBridge]:
        return self._bridge
    def shared_recognizer(self) -> Any:
        """返回全进程唯一识别器（bridge 优先，其次 EngineService）。"""
        rec = getattr(self._bridge, "_recognizer", None) if self._bridge is not None else None
        return rec if rec is not None else self._peek_engine_recognizer()
    def close(self) -> None:
        """仅释放本服务独有的资源：共享识别器与共享采集器一律摘链，绝不误释放。"""
        with self._lock:
            bridge, self._bridge, self._closed = self._bridge, None, True
        if bridge is None: return
        try:
            es = self.engine_service
            engine_rec = getattr(es, "_recognizer", None) if es is not None else None
            if bridge._recognizer is not None and (bridge._recognizer is engine_rec or self._recognizer_from_bridge):
                bridge._recognizer = None  # 识别器归 EngineService 托管（含回挂场景），此处只摘链不释放
            # 采集器是进程级共享单例：摘链避免 stop() 打断引擎正在使用的采集线程
            bridge._capturer = None
            bridge.close()
        except Exception as exc:
            logger.warning("关闭 AgentBridge 异常（已忽略）: %s", exc)
    def publish_feed(self, snapshot: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """向 Tauri 悬浮窗广播一次最新 feed 快照（/ws/events 主题 agent.feed）。"""
        snap = dict(snapshot) if isinstance(snapshot, dict) else self.get_feed_snapshot(since=0)
        snap["takeover"] = self.is_takeover_active()
        if self.event_bus is not None:
            try: self.event_bus.publish(AGENT_FEED_TOPIC, snap)
            except Exception as exc: logger.warning("广播 agent.feed 失败（已忽略）: %s", exc)
        return snap
    def push_feed(self, *, thinking: str = "", next_plan: str = "", output: str = "", action: str = "",
                  kind: str = "", ok: Optional[bool] = None, dry_run: Optional[bool] = None) -> Dict[str, Any]:
        """写入思考/计划/输出并立即广播（无内容时跳过，不打扰悬浮窗）。"""
        res = self.feed.push(thinking=thinking, next_plan=next_plan, output=output, action=action,
                             kind=kind, ok=ok, dry_run=dry_run)
        if not res.get("skipped"): self.publish_feed()
        return res
    def get_feed_snapshot(self, since: Any = 0) -> Dict[str, Any]:
        since_val = _parse_int(since, default=0, name="since", lo=0)
        snap = self.feed.snapshot(since=since_val)
        snap["takeover"] = self.is_takeover_active()
        return snap
    def update_hud(self, obs: Dict[str, Any], *, dry_run: Optional[bool] = None) -> None:
        if not isinstance(obs, dict): return
        try:
            self.feed.update_hud({
                **obs,
                "dry_run": bool(dry_run) if dry_run is not None else bool(getattr(self._bridge, "dry_run", False)),
            })
        except Exception: pass
    def _is_native_engine_running(self) -> bool:
        es = self.engine_service
        if es is None:
            return False
        return (
            getattr(es, "_engine_state", "idle") in ("running", "starting", "paused", "stopping")
            or getattr(es, "_stopping_runner", None) is not None
        )

    def observe(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {k: payload[k] for k in _OBSERVE_KEYS if k in payload and payload[k] is not None}
        if "image_path" not in kwargs and payload.get("image"): kwargs["image_path"] = payload["image"]
        if kwargs.get("image_path") and _validate_project_or_temp_path(kwargs["image_path"], self.project_root):
            return {
                "ok": False,
                "reason": "path_outside_project",
                "error": f"image_path 越界（仅允许项目目录或系统临时目录）: {kwargs['image_path']}",
            }
        if (not kwargs.get("image_path")) and self._is_native_engine_running() and (not self.is_takeover_active()):
            return {
                "ok": False,
                "reason": "native_engine_running",
                "error": "Native auto-battle engine is running; use cw_coach(command='poll') for non-intrusive monitoring or stop/takeover before live cw_observe.",
            }
        bridge = self.ensure_bridge()
        res = bridge.observe(**kwargs)
        self._adopt_bridge_recognizer()
        if isinstance(res, dict) and res.get("ok"): self.update_hud(res)
        self.publish_feed()
        return res
    def act(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        bridge = self.ensure_bridge()
        action = str(payload.get("action") or payload.get("action_type") or "").strip()
        if not action:
            raise HTTPException(status_code=400, detail={"code": "INVALID_ACTION", "message": "缺少 action"})
        action_norm = action.lower().replace("-", "_")
        if action_norm == "wait_until" and self._is_native_engine_running() and (not self.is_takeover_active()):
            return {
                "ok": False,
                "reason": "native_engine_running",
                "error": "Native auto-battle engine is running; avoid wait_until live polling and use cw_coach(command='poll') instead.",
            }
        eff_dry_req = bool(payload.get("dry_run", False)) or bool(getattr(bridge, "dry_run", False))
        # Play 模式实机控制动作自动声明 Agent 接管：立刻停掉并锁定内置自动对局，杜绝推理模型抢鼠标
        if (not eff_dry_req) and (action_norm not in _NON_TAKEOVER_ACTIONS):
            tk = self.claim_takeover(reason=f"act:{action_norm}")
            if not tk.get("ok"):
                return tk
        params = payload.get("params") if isinstance(payload.get("params"), dict) else {
            k: v for k, v in payload.items() if k not in _ACT_ENVELOPE_KEYS}
        thinking, next_plan = self._first(payload, "thinking", "thought"), self._first(payload, "next_plan", "plan")
        output = self._first(payload, "output")
        if thinking or next_plan or output:  # 先推思路，保证悬浮窗在动作执行前就能看到意图
            self.push_feed(thinking=thinking, next_plan=next_plan, output=output, action=action, kind="thought")
        observe_delay_s = _parse_float(payload.get("observe_delay_s"), default=0.25, name="observe_delay_s", lo=0.0, hi=10.0)
        res = bridge.execute(
            action, params, dry_run=payload.get("dry_run"), observe_after=bool(payload.get("observe_after", False)),
            observe_delay_s=observe_delay_s,
            observe_with_hints=bool(payload.get("observe_with_hints", False)),
            observe_compact=bool(payload.get("observe_compact", True)), observe_fields=payload.get("observe_fields"))
        self._adopt_bridge_recognizer()
        summary = str((res or {}).get("message") or action).strip()
        if isinstance(res, dict) and res.get("reason") and not res.get("ok"):
            summary = f"{action} ({res.get('reason')})"
        self.push_feed(action=summary, kind="action", ok=bool((res or {}).get("ok", False)),
                       dry_run=bool((res or {}).get("dry_run", False)))
        obs_after = (res or {}).get("observation")
        if isinstance(obs_after, dict) and obs_after.get("ok"):
            self.update_hud(obs_after, dry_run=bool((res or {}).get("dry_run", False)))
            self.publish_feed()
        return res
    def query(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        limit_val = _parse_int(payload.get("limit"), default=10, name="limit", lo=1, hi=500)
        offset_val = _parse_int(payload.get("offset"), default=0, name="offset", lo=0)
        raw_mc = payload.get("max_chars")
        max_chars_val = None if raw_mc is None else _parse_int(raw_mc, default=0, name="max_chars", lo=1)
        return self.ensure_bridge().query(str(payload.get("kind") or "summary"), name=str(payload.get("name") or ""),
                                          bond=str(payload.get("bond") or ""), limit=limit_val,
                                          offset=offset_val, max_chars=max_chars_val)
    def coach(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        command = str(payload.get("command") or "poll").strip()
        params = payload.get("params") if isinstance(payload.get("params"), dict) else {
            k: v for k, v in payload.items() if k != "command"}
        cmd_norm = command.lower().replace("-", "_")
        if params.get("image_path") and _validate_project_or_temp_path(params["image_path"], self.project_root):
            return {
                "ok": False,
                "reason": "path_outside_project",
                "error": f"image_path 越界（仅允许项目目录或系统临时目录）: {params['image_path']}",
            }
        if params.get("log_path") and _validate_project_or_temp_path(params["log_path"], self.project_root):
            return {
                "ok": False,
                "reason": "path_outside_project",
                "error": f"log_path 越界（仅允许项目目录或系统临时目录）: {params['log_path']}",
            }
        if cmd_norm == "poll":
            if "since_seq" in params:
                params["since_seq"] = _parse_int(params.get("since_seq"), default=0, name="since_seq", lo=0)
            if "since_offset" in params:
                params["since_offset"] = _parse_int(params.get("since_offset"), default=0, name="since_offset", lo=0)
            if "limit" in params:
                params["limit"] = _parse_int(params.get("limit"), default=60, name="limit", lo=1, hi=200)
            elif "log_limit" in params:
                params["log_limit"] = _parse_int(params.get("log_limit"), default=60, name="log_limit", lo=1, hi=200)
        elif cmd_norm == "capture_milestone" and params.get("hp") is not None:
            params["hp"] = _parse_int(params.get("hp"), default=0, name="hp")
        elif cmd_norm == "lessons" and "limit" in params:
            params["limit"] = _parse_int(params.get("limit"), default=15, name="limit", lo=1, hi=200)
        if cmd_norm == "capture_milestone" and (not params.get("image_path")) and self._is_native_engine_running() and (not self.is_takeover_active()):
            return {
                "ok": False,
                "reason": "native_engine_running",
                "error": "Native auto-battle engine is running; live capture_milestone is blocked to prevent concurrent recognizer access (pass image_path or use cw_coach poll).",
            }
        res = self.ensure_bridge().coach(command, params)
        if isinstance(res, dict) and res.get("ok") and command.lower().replace("-", "_") == "guide":
            guidance = res.get("guidance") or {}
            carry = str(guidance.get("primary_carry") or "")
            bond = str(guidance.get("main_bond") or "")
            reasoning = str(guidance.get("reasoning") or "")
            plan_txt = " | ".join(x for x in (f"主C:{carry}" if carry else "", f"主羁绊:{bond}" if bond else "") if x)
            if plan_txt or reasoning:
                self.push_feed(thinking=reasoning, next_plan=plan_txt or "LLM 教练指令已更新",
                               output=f"[Coach] {plan_txt}", action="coach_guide")
        return res
    def configure(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raw_fps = payload.get("capture_fps")
        raw_interval = payload.get("capture_min_interval_s")
        raw_target_matches = payload.get("target_matches")
        fps_val = None if raw_fps is None else _parse_float(raw_fps, default=2.0, name="capture_fps", lo=0.2, hi=30.0)
        interval_val = None if raw_interval is None else _parse_float(
            raw_interval, default=0.35, name="capture_min_interval_s", lo=0.0, hi=5.0)
        target_matches_val = None if raw_target_matches is None else _parse_int(
            raw_target_matches, default=0, name="target_matches", lo=0, hi=999)
        return self.ensure_bridge().configure(
            dry_run=payload.get("dry_run"), require_foreground=payload.get("require_foreground"),
            click_mode=payload.get("click_mode"), capture_mode=payload.get("capture_mode"),
            capture_fps=fps_val, capture_min_interval_s=interval_val, target_matches=target_matches_val)
    def health(self, lite: bool = False) -> Dict[str, Any]:
        bridge = self._bridge
        payload: Dict[str, Any] = {
            "ok": True, "mode": "unified_api", "unified_backend": True, "service": "currency-war-agent-bridge",
            **self._integrity(), "agent_takeover": self.is_takeover_active(),
            "dry_run": bool(getattr(bridge, "dry_run", False)) if bridge is not None else False,
            "fused": bool(getattr(getattr(bridge, "_executor", None), "is_fused", False)),
            "vision_loaded": self.shared_recognizer() is not None, "bridge_ready": bridge is not None,
        }
        if lite: return payload
        if bridge is not None:
            try:
                status = bridge.status()
                payload["status"] = status
                payload["window"] = status.get("window")
                payload["uipi_ok"] = status.get("uipi_ok")
                payload["last_input_diag"] = status.get("last_input_diag")
            except Exception as exc: payload["status_error"] = str(exc)
        else: payload["status"] = None
        payload["overlay"] = dict(_HUD)
        return payload
    def status(self) -> Dict[str, Any]:
        bridge = self._bridge
        if bridge is None:
            from core.infra.elevation import dpi_awareness_state
            return {"ok": True, "mode": "unified_api", "unified_backend": True, "bridge_ready": False,
                    **self._integrity(), "agent_takeover": self.is_takeover_active(),
                    "dpi_awareness": dpi_awareness_state(),
                    "message": "AgentBridge 尚未初始化（首次 observe/act 时懒创建）"}
        try: st = bridge.status()
        except Exception as exc: return {"ok": False, "mode": "unified_api", "error": str(exc)}
        st["mode"] = "unified_api"
        st["unified_backend"] = True
        st["agent_takeover"] = self.is_takeover_active()
        return st

def get_agent_service(request: Request) -> AgentBridgeService:
    ctx = request.app.state.ctx
    service = getattr(ctx, "agent_service", None)
    if service is None:  # 理论上 lifespan 已注入，这里做防御性兜底
        service = AgentBridgeService(ctx=ctx)
        ctx.agent_service = service
    return service

def _svc(request: Request) -> AgentBridgeService:
    return get_agent_service(request)

@router.get("/health")
def agent_health(request: Request, lite: str = "0"):
    return _svc(request).health(lite=bool(_parse_int(lite, default=0, name="lite")))

@router.get("/status")
def agent_status(request: Request):
    return _svc(request).status()

@router.post("/observe")
def agent_observe(request: Request, payload: Dict[str, Any] = Body(default_factory=dict)):
    return _svc(request).observe(dict(payload or {}))

@router.post("/act")
def agent_act(request: Request, payload: Dict[str, Any] = Body(default_factory=dict)):
    return _svc(request).act(dict(payload or {}))

@router.post("/query")
def agent_query(request: Request, payload: Dict[str, Any] = Body(default_factory=dict)):
    return _svc(request).query(dict(payload or {}))

@router.post("/coach")
def agent_coach(request: Request, payload: Dict[str, Any] = Body(default_factory=dict)):
    return _svc(request).coach(dict(payload or {}))

@router.post("/config")
def agent_config(request: Request, payload: Dict[str, Any] = Body(default_factory=dict)):
    return _svc(request).configure(dict(payload or {}))

@router.post("/overlay/push")
def agent_overlay_push(request: Request, payload: Dict[str, Any] = Body(default_factory=dict)):
    body, service = dict(payload or {}), _svc(request)
    res = service.push_feed(thinking=service._first(body, "thinking", "thought"),
                            next_plan=service._first(body, "next_plan", "plan"),
                            output=service._first(body, "output", "message"),
                            action=str(body.get("action") or ""), kind=str(body.get("kind") or ""),
                            ok=body.get("ok"), dry_run=body.get("dry_run"))
    res["overlay"] = dict(_HUD)
    return res

@router.get("/overlay/feed")
def agent_overlay_feed(request: Request, since: str = "0"):
    return _svc(request).get_feed_snapshot(since=since)

@router.post("/overlay/clear")
def agent_overlay_clear(request: Request, _payload: Dict[str, Any] = Body(default_factory=dict)):
    service = _svc(request)
    res = service.feed.clear()
    service.publish_feed()
    return res

@router.post("/overlay/open")
def agent_overlay_open(request: Request, _payload: Dict[str, Any] = Body(default_factory=dict)):
    snap = _svc(request).publish_feed()
    return {"ok": True, **_HUD, "feed_seq": int(snap.get("seq") or 0)}

@router.post("/overlay/close")
def agent_overlay_close(request: Request, payload: Dict[str, Any] = Body(default_factory=dict)):
    body = dict(payload or {})
    service = _svc(request)
    should_clear = body.get("clear", True) is not False
    cleared = False
    if should_clear:
        service.feed.clear()
        service.publish_feed()
        cleared = True
    return {"ok": True, "mode": "tauri_hud", "stopped": False, "cleared": cleared,
            "message": "已清空本局悬浮窗播报（Tauri 悬浮窗由桌面端托管，按 F9 可随时显隐/折叠）" if cleared
            else "Tauri 悬浮窗由桌面端托管，无需关闭独立进程；按 F9 可随时显隐"}

@router.post("/release")
def agent_release(request: Request, payload: Dict[str, Any] = Body(default_factory=dict)):
    return _svc(request).release_takeover(reason=str((payload or {}).get("reason") or "manual_release"))

__all__ = ["AGENT_FEED_TOPIC", "AgentBridgeService", "TAURI_HUD_MESSAGE", "get_agent_service", "router"]